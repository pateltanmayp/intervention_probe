#!/usr/bin/env python3
"""Train the all-task intervention model used by the Inference package.

Same architecture and hyperparameters as the ``val_calibrated_1frame_soft``
experiment (1-frame soft labels, arch ``single``: 1024-D hidden_final
token-mean -> MLP [2048, 1024, 512, 256], dropout 0.5, AdamW lr 3e-4, weight
decay 1e-3, batch 256, 5 epochs, seed 42), but trained on ALL 10 tasks at
once instead of leave-one-task-out. No online calibration.

Protocol:

1. Hold out a stratified validation set (``--val-frac-of-train`` of the
   episodes, sampled across all tasks, stratified by has-intervention).
2. Train for ``--epochs`` epochs; after every epoch record the validation
   accuracy/F1 both window-level (best-F1 threshold on windows — the metric
   used to select the final weights) and episode-level (threshold swept on
   the validation episodes' full score curves, first-crossing timing label
   at k=±1 s — the deployment metric).
3. Restore the best window-val-F1 weights, sweep the deployment threshold on
   the validation episodes, and save everything the inference pipeline needs
   into one artifact: ``all_task_model.pt`` (weights, feature normalization,
   thresholds, config, splits).
4. Write ``val_metrics_per_epoch.png`` (accuracy/F1 vs epoch), the raw
   per-epoch numbers, and ``results.json``.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import copy
import json
from datetime import datetime, timezone
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.robot_mlp import best_f1_binary_metrics
from intervention_mlp.Model.run_hidden_val_calibrated import (
    DEFAULT_DATA,
    episode_rows,
    eval_at_threshold,
    predict_batched,
)
from intervention_mlp.Model.task_heldout_robot import sweep_best
from intervention_mlp.Model.train_eval_robot import stratified_episode_split
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.build_single_frame_soft_dataset import (
    build_or_load_full_inference_bundle,
)
from intervention_mlp.Utility.features import (
    apply_feature_norm,
    load_hidden_features,
    normalize_train_stats,
)

DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "HiddenMLP" / "all_task_inference"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--inference-data", type=Path, default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, "single")
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    ep_task = dict(zip(episode_names, list(meta["episode_task"])))

    inf_cache = args.inference_data or Path(str(args.data)).with_name(
        Path(args.data).stem + "_full_inference.pt"
    )
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache, force=False)
    feats_inf, _ = load_hidden_features(inf_bundle, "single")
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

    # ---- stratified train/val split: per task x has-intervention, so every
    #      task is represented in the validation set ----
    tr_set: set[str] = set()
    va_set: set[str] = set()
    for t in sorted(set(ep_task.values())):
        task_eps = [n for n in episode_names if ep_task[n] == t]
        tr_task, va_task, _ = stratified_episode_split(
            task_eps,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed + t,
        )
        tr_set |= set(tr_task)
        va_set |= set(va_task)
    val_tasks = sorted({ep_task[n] for n in va_set})
    tr_mask = np.isin(episode_ids, list(tr_set))
    va_mask = np.isin(episode_ids, list(va_set))
    tr_t = torch.from_numpy(tr_mask)
    Xn, mean, std = normalize_train_stats(feats, tr_t)
    Xtr, ytr = Xn[tr_t], y[tr_t]
    Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
    feats_inf_n = apply_feature_norm(feats_inf, mean, std)

    print(f"Device: {device} | input_dim={feat_shape[0]} | out={out}")
    print(
        f"Episodes: {len(episode_names)} across {len(set(ep_task.values()))} tasks | "
        f"train {len(tr_set)} eps ({int(tr_mask.sum())} windows) | "
        f"val {len(va_set)} eps ({int(va_mask.sum())} windows, tasks {val_tasks})"
    )

    model = build_hidden_model(
        "single", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
    ).to(device)
    n_params = int(sum(pp.numel() for pp in model.parameters()))

    # ---- training loop (mirrors train_eval_robot.train_model) with
    #      per-epoch episode-level validation metrics on top ----
    n_pos = float(ytr.sum().item())
    n_neg = float((1.0 - ytr).clamp(min=0).sum().item())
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
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    best_win_f1, best_epoch, best_state = -1.0, -1, None
    epoch_metrics: list[dict] = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * xb.size(0)
        scheduler.step()
        train_loss = running / max(len(ytr), 1)

        # window-level val metrics (weight-selection metric)
        val_probs = predict_batched(model, Xva, device, batch_size=args.batch_size)
        val_logits = torch.logit(val_probs.clamp(1e-6, 1 - 1e-6))
        win = best_f1_binary_metrics(val_logits, yva, thr_step=args.thr_step)

        # episode-level val metrics (deployment metric)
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
        ep_best = sweep_best(val_rows, thresholds, window_sec=window_sec, k=args.k)

        epoch_metrics.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "window_val_f1": float(win["f1"]),
            "window_val_accuracy": float(win["accuracy"]),
            "window_val_threshold": float(win["threshold"]),
            "episode_val_f1": float(ep_best["f1"]),
            "episode_val_accuracy": float(ep_best["accuracy"]),
            "episode_val_threshold": float(ep_best["threshold"]),
        })
        print(
            f"epoch {epoch:2d} | loss {train_loss:.4f} | "
            f"window val F1={win['f1']:.4f} acc={win['accuracy']:.4f} | "
            f"episode val F1={ep_best['f1']:.4f} acc={ep_best['accuracy']:.4f} "
            f"@ thr={ep_best['threshold']:g}"
        )
        if float(win["f1"]) > best_win_f1:
            best_win_f1 = float(win["f1"])
            best_epoch = epoch
            best_state = copy.deepcopy(
                {k: v.detach().cpu() for k, v in model.state_dict().items()}
            )

    model.load_state_dict(best_state)
    print(f"Loaded best window-val-F1 model (epoch {best_epoch}, F1 {best_win_f1:.4f}).")

    # ---- final deployment threshold: sweep on the validation EPISODES ----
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
    final_ep = sweep_best(val_rows, thresholds, window_sec=window_sec, k=args.k)
    thr = float(final_ep["threshold"])
    final_at_thr = eval_at_threshold(
        val_rows, threshold=thr, window_sec=window_sec, k=args.k
    )
    val_probs = predict_batched(model, Xva, device, batch_size=args.batch_size)
    win_final = best_f1_binary_metrics(
        torch.logit(val_probs.clamp(1e-6, 1 - 1e-6)), yva, thr_step=args.thr_step
    )
    print(
        f"Final (best epoch {best_epoch}) episode-level val: "
        f"F1={final_ep['f1']:.4f} acc={final_ep['accuracy']:.4f} @ thr={thr:g} | "
        f"window-level thr={win_final['threshold']:g}"
    )

    # ---- save the inference artifact ----
    artifact = {
        "model_state": best_state,
        "arch": "single",
        "hidden_dims": list(args.hidden),
        "dropout": args.dropout,
        "feat_shape": list(feat_shape),
        "feature_mean": mean.cpu(),
        "feature_std": std.cpu(),
        "threshold": thr,
        "threshold_info": {
            "rule": "best F1 over first-crossing timing labels on the held-out "
                    "validation episodes (all tasks)",
            "tolerance_k_sec": args.k,
            "window_sec": window_sec,
            "thr_step": args.thr_step,
            "val_f1_at_threshold": float(final_ep["f1"]),
            "val_accuracy_at_threshold": float(final_ep["accuracy"]),
        },
        "window_threshold": float(win_final["threshold"]),
        "trained_on": "all 10 tasks (episode-level stratified split, no task heldout)",
        "best_epoch": best_epoch,
        "input_spec": "1024-D hidden_final token-mean vector (z-scored internally)",
        "config": {
            "data": str(args.data),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "hidden": list(args.hidden),
            "seed": args.seed,
            "val_frac_of_train": args.val_frac_of_train,
            "num_parameters": n_params,
        },
        "splits": {"train": sorted(tr_set), "val": sorted(va_set)},
        "created_utc": datetime.now(timezone.utc).isoformat(),
    }
    torch.save(artifact, out / "all_task_model.pt")
    print(f"Saved inference artifact -> {out / 'all_task_model.pt'}")
    # Bundled copy next to the scorer, so the Inference folder is portable.
    bundled = Path(__file__).resolve().parent / "all_task_model.pt"
    torch.save(artifact, bundled)
    print(f"Saved bundled copy      -> {bundled}")

    (out / "results.json").write_text(
        json.dumps(
            {
                "experiment_name": "all_task_inference_model",
                "created_utc": artifact["created_utc"],
                "architecture": {
                    "arch": "single",
                    "input_dim": int(feat_shape[0]),
                    "hidden_layers": list(args.hidden),
                    "dropout": args.dropout,
                    "num_parameters": n_params,
                },
                "training": artifact["config"],
                "split": {
                    "n_train_episodes": len(tr_set),
                    "n_val_episodes": len(va_set),
                    "val_tasks_present": val_tasks,
                    "stratified_by": "has_intervention, sampled across all tasks",
                },
                "epoch_metrics": epoch_metrics,
                "best_epoch": best_epoch,
                "final_validation": {
                    "episode_level": {**final_at_thr, "threshold": thr},
                    "window_level_best_f1": {
                        kk: float(vv) for kk, vv in win_final.items()
                    },
                },
                "deployment_threshold": thr,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # ---- accuracy/F1 vs epoch graph (episode-level validation metrics) ----
    SURFACE, PRIMARY, SECONDARY = "#fcfcfb", "#0b0b0b", "#52514e"
    BLUE, ORANGE = "#2a78d6", "#eb6834"
    epochs_x = [m["epoch"] for m in epoch_metrics]
    f1s = [m["episode_val_f1"] for m in epoch_metrics]
    accs = [m["episode_val_accuracy"] for m in epoch_metrics]
    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=300)
    fig.patch.set_facecolor(SURFACE)
    ax.set_facecolor(SURFACE)
    ax.plot(epochs_x, f1s, color=BLUE, lw=2, marker="o", ms=5, label="F1 (validation episodes)")
    ax.plot(epochs_x, accs, color=ORANGE, lw=2, marker="o", ms=5,
            label="Accuracy (validation episodes)")
    ax.annotate(
        f"selected: epoch {best_epoch}\n(best window-level val F1)",
        xy=(best_epoch, f1s[best_epoch - 1]),
        xytext=(best_epoch - 0.1, f1s[best_epoch - 1] - 0.055),
        ha="right", fontsize=9, color=PRIMARY,
        arrowprops=dict(arrowstyle="-", color=SECONDARY, lw=0.8),
    )
    ax.set_xlabel("Epoch", color=PRIMARY)
    ax.set_ylabel("Metric (all-task validation set)", color=PRIMARY)
    ax.set_title(
        "All-task model: validation F1 and accuracy vs epoch\n"
        f"(episode-level, threshold swept per epoch, k=±{args.k:g} s)",
        color=PRIMARY, fontsize=11,
    )
    ax.set_xticks(epochs_x)
    ax.grid(True, color="#e8e7e3", lw=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(SECONDARY)
    ax.tick_params(colors=SECONDARY, labelsize=9)
    leg = ax.legend(loc="lower right", fontsize=9, frameon=False)
    for t in leg.get_texts():
        t.set_color(PRIMARY)
    fig.tight_layout()
    fig.savefig(out / "val_metrics_per_epoch.png", dpi=300)
    print(f"Saved graph -> {out / 'val_metrics_per_epoch.png'}")


if __name__ == "__main__":
    main()
