"""Fine-tune a ViT on the berry-disease dataset.

    python train.py --config configs/default.yaml                       # train + evaluate
    python train.py --config configs/default.yaml train.epochs=40 lora.r=8 finetune.strategy=lp_lora
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import f1_score

from vitft.augment import build_transforms
from vitft.config import load_config, save_config
from vitft.data import (LeafDataset, build_split, class_counts, distribution_table, make_loader,
                        make_weighted_sampler)
from vitft.evaluation import run_evaluation
from vitft.imbalance import build_loss, imbalance_report, resolve_strategy
from vitft.model import build_model, build_param_groups, count_params, set_phase, trainable_state
from vitft.runtime import amp_dtype, data_config, get_device, predict, seed_everything


def lr_lambda(total_steps: int, warmup_steps: int, min_ratio: float):
    def f(step):
        if step < warmup_steps:
            return (step + 1) / max(1, warmup_steps)
        t = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("overrides", nargs="*", help="dotted overrides, e.g. train.epochs=40")
    args = ap.parse_args()

    cfg = load_config(args.config, args.overrides)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    save_config(cfg, out / "config.yaml")
    seed_everything(cfg["seed"])
    device, dtype = get_device(), None
    dtype = amp_dtype(cfg, device)
    print(f"[setup] device={device} amp={dtype}")

    # ---- data ----------------------------------------------------------------------------------------------
    paths, labels, class_names, split = build_split(cfg, out)
    n_cls = len(class_names)
    labels = np.asarray(labels)
    (out / "class_names.json").write_text(json.dumps(class_names))
    dist = distribution_table(labels, split, class_names)
    dist.to_csv(out / "class_distribution.csv", index=False)
    print(dist.to_string(index=False))

    train_counts = class_counts(labels[split["train"]].tolist(), n_cls)
    report = imbalance_report(train_counts, class_names)
    (out / "imbalance_report.json").write_text(json.dumps(report, indent=1))
    strategy = resolve_strategy(cfg, report)

    # ---- model + transforms ----------------------------------------------------------------------------------
    torch.manual_seed(cfg["seed"])  # identical init when evaluate.py rebuilds the model
    model = build_model(cfg, n_cls)
    dc = data_config(model)
    train_pre, post, eval_pre = build_transforms(cfg["data"]["img_size"], dc["mean"], dc["std"],
                                                 cfg["augment"]["preset"], cfg["augment"]["disable"])
    root, nw, bs = cfg["data"]["root"], cfg["data"]["num_workers"], cfg["train"]["batch_size"]

    def subset(name, pre):
        ids = split[name]
        return LeafDataset(root, [paths[i] for i in ids], labels[ids].tolist(), pre, post)

    mix_cfg = cfg["augment"]["mixup"]
    use_mix = mix_cfg["mixup_alpha"] > 0 or mix_cfg["cutmix_alpha"] > 0
    sampler = (make_weighted_sampler(labels[split["train"]].tolist(), train_counts, cfg["imbalance"]["sampler_power"])
               if strategy == "sampler" else None)
    train_loader = make_loader(subset("train", train_pre), bs, True, nw, sampler=sampler, drop_last=use_mix)
    val_loader = make_loader(subset("val", eval_pre), bs * 2, False, nw)
    mixup = None
    if use_mix:
        from timm.data import Mixup
        mixup = Mixup(mixup_alpha=mix_cfg["mixup_alpha"], cutmix_alpha=mix_cfg["cutmix_alpha"],
                      prob=mix_cfg["prob"], label_smoothing=0.0, num_classes=n_cls)

    model.to(device)
    tr, tot = count_params(model)
    print(f"[model] {cfg['model']['name']} | strategy={cfg['finetune']['strategy']} | "
          f"trainable {tr / 1e6:.2f}M / {tot / 1e6:.2f}M ({100 * tr / tot:.2f}%)")

    criterion = build_loss(cfg, train_counts, strategy, device)
    val_criterion = nn.CrossEntropyLoss().to(device)  # plain, unweighted: comparable across runs
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)

    # ---- phases ---------------------------------------------------------------------------------------------
    E = cfg["train"]["epochs"]
    ft = cfg["finetune"]["strategy"]
    phases = ([("lp", min(cfg["finetune"]["lp_epochs"], E - 1)), ("lora", None)] if ft == "lp_lora" else [("all", E)])
    if ft == "lp_lora":
        phases[1] = ("lora", E - phases[0][1])

    monitor = cfg["train"]["monitor"]
    sign = -1.0 if monitor == "val_loss" else 1.0
    best, best_epoch, log_rows, epoch_global = -np.inf, -1, [], 0
    t0 = time.time()

    for phase, n_epochs in phases:
        if ft == "lp_lora":
            set_phase(model, phase)
        groups = build_param_groups(model, cfg)
        opt = torch.optim.AdamW(groups, betas=tuple(cfg["optim"]["betas"]))
        steps_per_epoch = len(train_loader)
        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda(
            n_epochs * steps_per_epoch, int(cfg["optim"]["warmup_epochs"] * steps_per_epoch),
            cfg["optim"]["min_lr_ratio"]))
        params = [p for g in groups for p in g["params"]]
        bad = 0
        print(f"[train] phase={phase} epochs={n_epochs} groups=" + ", ".join(
            f"{g['name']}(n={sum(p.numel() for p in g['params']) / 1e6:.2f}M, peak_lr={g['base_lr']:.1e})"
            for g in groups))

        for ep in range(n_epochs):
            epoch_global += 1
            model.train()
            run_loss, seen = 0.0, 0
            for it, (x, y) in enumerate(train_loader):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                if mixup is not None:
                    x, y = mixup(x, y)
                with torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None):
                    loss = criterion(model(x), y)
                opt.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                if cfg["regularization"]["grad_clip"]:
                    nn.utils.clip_grad_norm_(params, cfg["regularization"]["grad_clip"])
                scaler.step(opt)
                scaler.update()
                sched.step()
                run_loss += loss.item() * len(x)
                seen += len(x)
                if cfg["train"]["log_every"] and (it + 1) % cfg["train"]["log_every"] == 0:
                    print(f"  ep{epoch_global} it{it + 1}/{steps_per_epoch} loss={run_loss / seen:.4f}")

            # ---- validation ----
            logits, yv = predict(model, val_loader, device, dtype)
            pred = logits.argmax(1)
            vloss = float(val_criterion(torch.as_tensor(logits).to(device), torch.as_tensor(yv).to(device)))
            row = {"epoch": epoch_global, "phase": phase, "train_loss": run_loss / max(seen, 1), "val_loss": vloss,
                   "val_acc": float((pred == yv).mean()),
                   "val_macro_f1": float(f1_score(yv, pred, average="macro", labels=range(n_cls), zero_division=0)),
                   "lr_head": next((g["lr"] for g in opt.param_groups if g["name"].startswith("head")), float("nan")),
                   "time_min": (time.time() - t0) / 60}
            log_rows.append(row)
            pd.DataFrame(log_rows).to_csv(out / "log.csv", index=False)
            score = sign * row[monitor]
            flag = ""
            if score > best:
                best, best_epoch, bad = score, epoch_global, 0
                state = (trainable_state(model) if cfg["model"]["pretrained"]
                         else {k: v.detach().cpu() for k, v in model.state_dict().items()})
                torch.save({"state": state, "epoch": epoch_global, "metrics": row, "class_names": class_names},
                           out / "best.pt")
                flag = "  * best"
            else:
                bad += 1
            print(f"[epoch {epoch_global:>3}] train_loss={row['train_loss']:.4f} val_loss={row['val_loss']:.4f} "
                  f"val_acc={row['val_acc']:.4f} val_macro_f1={row['val_macro_f1']:.4f}{flag}")
            if bad >= cfg["train"]["patience"]:
                print(f"[train] early stopping (no improvement in {bad} epochs)")
                break

    print(f"[train] done. best epoch={best_epoch} {monitor}={sign * best:.4f}")

    # ---- final evaluation with the best checkpoint -------------------------------------------------------------
    if not args.skip_eval:
        ck = torch.load(out / "best.pt", map_location="cpu")
        res = model.load_state_dict(ck["state"], strict=False)
        assert not res.unexpected_keys, res.unexpected_keys
        run_evaluation(cfg, out, model.to(device), device, dtype, paths, labels, class_names, split, post, eval_pre)


if __name__ == "__main__":
    main()
