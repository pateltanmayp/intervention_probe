#!/usr/bin/env python3
"""Episode-level held-out F1/accuracy vs epoch for the pool1s experiment.

Re-runs the leave-one-task-out folds of ``run_hidden_val_calibrated_pool1s``
(same seed, splits, model, optimizer schedule) but after EVERY epoch applies
the full episode-timing protocol: sweep the threshold on that fold's
validation episodes only, freeze it, evaluate the held-out task's episodes.
No online calibration, no test leakage — the held-out task never influences
its own threshold at any epoch.

Outputs (into the experiment dir):
  epoch_curves_episode_level.json   per fold × epoch × k metrics
  epoch_curves_episode_level.png    curves at each k (per-fold + mean)
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.run_hidden_val_calibrated import (
    episode_rows,
    eval_at_threshold,
    predict_batched,
)
from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_val_calibrated_pool1s import (
    DEFAULT_DATA,
    build_or_load_windowed_full_inference,
    pool_per_second,
    pool_suffix,
)
from intervention_mlp.Model.task_heldout_robot import sweep_best
from intervention_mlp.Model.train_eval_robot import stratified_episode_split
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.features import apply_feature_norm, normalize_train_stats


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--pool-steps",
        type=int,
        default=0,
        help="Steps averaged per pooled step (0 = round(fps); 1 = no pooling).",
    )
    p.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    bundle = torch.load(args.data, weights_only=False)
    meta = bundle["meta"]
    fps = float(meta["fps"])
    steps_per_sec = args.pool_steps or int(round(fps * 1.0))
    suffix = pool_suffix(steps_per_sec, fps)
    if args.output_dir is None:
        args.output_dir = (
            REPO_ROOT / "experiments" / "HiddenMLP" / f"val_calibrated_win5s_{suffix}"
        )
    feats = pool_per_second(bundle["H_pool"].float(), steps_per_sec)
    feat_shape = (int(feats.shape[1]),)
    y: torch.Tensor = bundle["y"].float()
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    ep_task = dict(zip(episode_names, list(meta["episode_task"])))

    inf_cache = Path(str(args.data)).with_name(
        Path(args.data).stem + f"_full_inference_{suffix}.pt"
    )
    inf_bundle = build_or_load_windowed_full_inference(
        meta, inf_cache, steps_per_sec=steps_per_sec
    )
    feats_inf = inf_bundle["H_flat"].float()
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(
        inf_bundle["meta"]["window_start_sec"], dtype=np.float64
    )

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    tasks = sorted(set(ep_task.values()))
    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]

    curves: dict[str, list[dict]] = {}
    for t in tasks:
        test_eps = [n for n in episode_names if ep_task[n] == t]
        train_eps_all = [n for n in episode_names if ep_task[n] != t]
        tr_set, va_set, _ = stratified_episode_split(
            train_eps_all,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        tr_mask = np.isin(episode_ids, list(tr_set))
        va_mask = np.isin(episode_ids, list(va_set))

        tr_t = torch.from_numpy(tr_mask)
        Xn, mean, std = normalize_train_stats(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        feats_inf_n = apply_feature_norm(feats_inf, mean, std)

        model = build_hidden_model(
            "flat", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
        ).to(device)

        n_pos = float((ytr == 1).sum().item())
        n_neg = float((ytr == 0).sum().item())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1e-6)], device=device)
        loader = DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=(device.type == "cuda"),
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs
        )
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        print(f"\n=== Hold out task {t} === train {int(tr_mask.sum())} windows")
        rows: list[dict] = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            probs_all = predict_batched(
                model, feats_inf_n, device, batch_size=args.batch_size
            ).numpy()
            val_rows = episode_rows(
                sorted(va_set),
                episode_ids=episode_ids_inf,
                window_start=window_start_inf,
                probs_all=probs_all,
                human_first=human_first,
            )
            test_rows = episode_rows(
                test_eps,
                episode_ids=episode_ids_inf,
                window_start=window_start_inf,
                probs_all=probs_all,
                human_first=human_first,
            )
            row: dict = {"epoch": epoch}
            for k in args.ks:
                val_best = sweep_best(
                    val_rows, thresholds, window_sec=window_sec, k=k
                )
                thr = float(val_best["threshold"])
                held = eval_at_threshold(
                    test_rows, threshold=thr, window_sec=window_sec, k=k
                )
                row[str(k)] = {
                    "val_threshold": thr,
                    "val_f1": val_best["f1"],
                    "heldout_f1": held["f1"],
                    "heldout_accuracy": held["accuracy"],
                    "TP": held["TP"],
                    "FP": held["FP"],
                    "FN": held["FN"],
                    "TN": held["TN"],
                }
            rows.append(row)
            r1 = row[str(1.0)] if str(1.0) in row else row[str(args.ks[0])]
            print(
                f"  epoch {epoch:3d} | k=±1s thr={r1['val_threshold']:.2f} "
                f"val_ep_F1={r1['val_f1']:.3f} -> heldout ep F1={r1['heldout_f1']:.3f} "
                f"acc={r1['heldout_accuracy']:.3f}"
            )
        curves[f"task{t}"] = rows

        del model, Xn, Xtr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "epoch_curves_episode_level.json").write_text(
        json.dumps({"ks": args.ks, "curves": curves}, indent=2), encoding="utf-8"
    )

    # ---- plot: rows = metric (F1, accuracy), cols = k ----
    folds = sorted(curves, key=lambda s: int(s[4:]))
    cmap = plt.get_cmap("tab10")
    fig, axes = plt.subplots(
        2, len(args.ks), figsize=(5.0 * len(args.ks), 8), sharex=True, sharey=True
    )
    axes = np.atleast_2d(axes)
    for j, k in enumerate(args.ks):
        for row_i, metric in enumerate(("heldout_f1", "heldout_accuracy")):
            ax = axes[row_i][j]
            for i, name in enumerate(folds):
                h = curves[name]
                ep = [r["epoch"] for r in h]
                ax.plot(
                    ep,
                    [r[str(k)][metric] for r in h],
                    color=cmap(i),
                    lw=1.1,
                    alpha=0.65,
                    label=name,
                )
            ep = [r["epoch"] for r in curves[folds[0]]]
            mean = np.mean(
                [[r[str(k)][metric] for r in curves[n]] for n in folds], axis=0
            )
            ax.plot(ep, mean, color="black", lw=2.5, label="mean (10 folds)")
            ax.grid(alpha=0.3)
            ax.set_ylim(0, 1)
            label = "F1" if metric == "heldout_f1" else "accuracy"
            ax.set_title(f"Held-out episode {label}, k=±{k:g}s")
            if row_i == 1:
                ax.set_xlabel("epoch")
    axes[0][-1].legend(fontsize=7, ncol=2, loc="upper right")
    fig.suptitle(
        f"Windowed hidden MLP ({suffix}) — EPISODE-level held-out metrics vs epoch\n"
        "threshold re-swept each epoch on validation episodes only (frozen for held-out)",
        fontsize=12,
    )
    fig.tight_layout()
    fig.savefig(out / "epoch_curves_episode_level.png", dpi=200)
    print(f"\nSaved -> {out}/epoch_curves_episode_level.{{json,png}}")


if __name__ == "__main__":
    main()
