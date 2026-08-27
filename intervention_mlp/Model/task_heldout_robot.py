#!/usr/bin/env python3
"""Leave-one-task-out (task-heldout) generalization for the intervention MLP.

For each of the 10 libero10 tasks we train an ``InterventionMLP`` on ALL
episodes of the other 9 tasks and evaluate on the held-out task's episodes.
Because every episode is held out exactly once, the per-episode timed
predictions from all 10 folds are pooled into a single test set, and we sweep
the score threshold to produce ONE episode-level timing F1-vs-threshold curve
(at a fixed timing tolerance k).

Outputs (default ``experiments/MLP/task_heldout``):
  * ``task_heldout_f1_vs_threshold.png`` -- pooled F1/precision/recall vs threshold
  * ``task_heldout.json`` -- sweep table, best point, per-episode + per-task rows
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Model.train_eval_robot import (
    first_positive_time,
    f1_from_counts,
    fbeta_from_counts,
    plot_f1_vs_threshold,
    stratified_episode_split,
    timed_label,
    train_model,
)
from intervention_mlp.Model.robot_mlp import InterventionMLP

from intervention_mlp import REPO_ROOT  # noqa: E402
DEFAULT_DATA = REPO_ROOT / "datasets" / "libero10_debounce_fps3_win5s_15states_slide1s.pt"
DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "MLP" / "task_heldout"

METRIC_CSV_KEYS = [
    "epoch",
    "lr",
    "train_loss",
    "train_accuracy",
    "train_precision",
    "train_recall",
    "train_f1",
    "train_threshold",
    "train_auc",
    "val_loss",
    "val_accuracy",
    "val_precision",
    "val_recall",
    "val_f1",
    "val_threshold",
    "val_auc",
    "test_loss",
    "test_accuracy",
    "test_precision",
    "test_recall",
    "test_f1",
    "test_threshold",
    "test_auc",
]


def save_epoch_metrics(
    history: list[dict[str, Any]],
    out_stem: Path,
    *,
    title_suffix: str,
) -> None:
    """Write CSV + JSON + accuracy/F1 plot for one training run."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    (out_stem.with_suffix(".json")).write_text(json.dumps(history, indent=2), encoding="utf-8")
    with out_stem.with_suffix(".csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_CSV_KEYS, extrasaction="ignore")
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k, "") for k in METRIC_CSV_KEYS})

    if not history:
        return
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
    epochs_x = [r["epoch"] for r in history]
    for ax, metric, title in zip(axes, ("accuracy", "f1"), ("Accuracy", "F1")):
        for split, color in (("train", "#4c78a8"), ("val", "#f58518"), ("test", "#54a24b")):
            key = f"{split}_{metric}"
            if any(key in r for r in history):
                ax.plot(
                    epochs_x,
                    [r.get(key, float("nan")) for r in history],
                    "-o",
                    color=color,
                    label=split,
                    markersize=3,
                    linewidth=1.5,
                )
        ax.set_xlabel("Epoch")
        ax.set_ylabel(title)
        ax.set_title(f"Window-level {title} per epoch (best-F1 thr, {title_suffix})")
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out_stem.with_suffix(".png"), dpi=150)
    plt.close(fig)


def sweep_best(
    episodes: list[dict[str, Any]],
    thresholds: list[float],
    *,
    window_sec: float,
    k: float,
    beta: float = 1.0,
) -> dict[str, Any]:
    """Sweep thresholds; return the best-F_β operating point (β=1 → F1)."""
    best: dict[str, Any] | None = None
    for thr in thresholds:
        counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for ep in episodes:
            model_t = first_positive_time(
                ep["probs"], ep["starts"], threshold=thr, window_sec=window_sec
            )
            counts[timed_label(human_t=ep["human_first_sec"], model_t=model_t, k=k)] += 1
        tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
        f1 = f1_from_counts(tp, fp, fn)
        fbeta = fbeta_from_counts(tp, fp, fn, beta=beta)
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        row = {
            "threshold": thr,
            **counts,
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "fbeta": fbeta,
            "beta": beta,
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        }
        if best is None or fbeta > best["fbeta"] + 1e-9:
            best = row
    return best or {
        "threshold": 0.0,
        "f1": 0.0,
        "fbeta": 0.0,
        "beta": beta,
        "TP": 0,
        "FP": 0,
        "FN": 0,
        "TN": 0,
    }


def plot_best_f1_bars(
    labels: list[str],
    f1s: list[float],
    accs: list[float],
    thrs: list[float],
    path: Path,
    *,
    k: float,
    param_name: str = "thr",
    title: str | None = None,
    f1_legend: str | None = None,
    acc_legend: str | None = None,
) -> None:
    # Per-task means (computed before appending the summary group).
    mean_f1 = float(np.mean(f1s)) if f1s else 0.0
    mean_acc = float(np.mean(accs)) if accs else 0.0
    n_task = len(labels)

    # Append a single summary group: the per-task MEAN (threshold is tuned per
    # task at inference, so this is the achievable operating point).
    labels = list(labels) + ["MEAN"]
    f1s = list(f1s) + [mean_f1]
    accs = list(accs) + [mean_acc]
    thrs = list(thrs) + [None]

    fig, ax = plt.subplots(figsize=(12, 5.4))
    x = np.arange(len(labels)).astype(float)
    x[n_task:] += 0.6  # small gap before the summary group
    w = 0.4
    f1_legend = f1_legend or f"best F1"
    acc_legend = acc_legend or f"accuracy @ best-F1 {param_name}"
    ax.bar(x - w / 2, f1s, w, color="#4c78a8", edgecolor="black", linewidth=0.6, label=f1_legend)
    ax.bar(x + w / 2, accs, w, color="#f58518", edgecolor="black", linewidth=0.6, label=acc_legend)
    # Emphasize the summary group with a hatch.
    ax.bar(x[n_task] - w / 2, f1s[n_task], w, fill=False, edgecolor="black", hatch="///", linewidth=0.6)
    ax.bar(x[n_task] + w / 2, accs[n_task], w, fill=False, edgecolor="black", hatch="///", linewidth=0.6)
    for xi, f1, thr in zip(x, f1s, thrs):
        label = f"{f1:.2f}" if thr is None else f"{f1:.2f}\n@{thr:.2f}"
        ax.text(xi - w / 2, f1 + 0.015, label, ha="center", va="bottom", fontsize=7.5)
    for xi, acc in zip(x, accs):
        ax.text(xi + w / 2, acc + 0.015, f"{acc:.2f}", ha="center", va="bottom", fontsize=7.5)
    ax.axvline((x[n_task - 1] + x[n_task]) / 2, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, labels)
    ax.set_xlabel("Held-out task (trained on the other 9)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.12)
    ax.set_title(
        title
        or f"Task-heldout generalization: best F1 & accuracy per held-out task (k=\u00b1{k:g}s)"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="upper right", ncol=2, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--k", type=float, default=5.0, help="Single timing tolerance (sec).")
    p.add_argument(
        "--ks",
        type=float,
        nargs="+",
        default=None,
        help=(
            "Evaluate multiple timing tolerances from one training run. Each "
            "tolerance is written to output-dir/tolerance_<k>s/."
        ),
    )
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument(
        "--epoch-log-dir",
        type=Path,
        default=None,
        help="Root directory for per-held-out-task epoch logs. "
        "Writes <dir>/task{N}/epoch_metrics.{csv,json,png}. "
        "Default: <output-dir>/../log when output-dir ends in task_heldout "
        "under debounceV2, else <output-dir>/log.",
    )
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
    print(f"Device: {device}")

    bundle = torch.load(args.data, weights_only=False)
    X_flat: torch.Tensor = bundle["X_flat"].float()
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])                 # per-sample folder name
    sample_task = np.asarray(bundle["task"].numpy())             # per-sample task id
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    episode_task: list[int] = list(meta["episode_task"])

    # First human intervention time per episode (None if none).
    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}
    ep_task = dict(zip(episode_names, episode_task))

    tasks = sorted(set(episode_task))
    print(f"Tasks: {tasks} | episodes: {len(episode_names)} | windows: {len(y)}")

    # Pooled per-episode predictions across all folds (each episode once).
    per_episode: list[dict[str, Any]] = []
    if args.epoch_log_dir is not None:
        epoch_log_dir = args.epoch_log_dir
    elif (
        args.output_dir.name == "task_heldout"
        and args.output_dir.parent.name == "debounceV2"
    ):
        epoch_log_dir = args.output_dir.parent / "log"
    else:
        epoch_log_dir = args.output_dir / "log"
    epoch_log_dir.mkdir(parents=True, exist_ok=True)

    for t in tasks:
        test_eps = [n for n in episode_names if ep_task[n] == t]
        train_eps_all = [n for n in episode_names if ep_task[n] != t]
        if not test_eps or not train_eps_all:
            continue
        # Carve a small validation set from the training tasks for early stopping.
        tr_set, va_set, _ = stratified_episode_split(
            train_eps_all, has_intervention,
            test_frac=0.0, val_frac_of_train=args.val_frac_of_train, seed=args.seed,
        )
        tr_mask = np.isin(episode_ids, list(tr_set))
        va_mask = np.isin(episode_ids, list(va_set))
        te_mask = sample_task == t

        Xtr_raw = X_flat[torch.from_numpy(tr_mask)]
        mean = Xtr_raw.mean(dim=0, keepdim=True)
        std = Xtr_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
        Xn = (X_flat - mean) / std

        Xtr, ytr = Xn[torch.from_numpy(tr_mask)], y[torch.from_numpy(tr_mask)]
        Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
        Xte, yte = Xn[torch.from_numpy(te_mask)], y[torch.from_numpy(te_mask)]

        model = InterventionMLP(
            in_dim=X_flat.shape[1], hidden_dims=tuple(args.hidden), dropout=args.dropout
        ).to(device)
        print(
            f"\n=== Hold out task {t} === train windows {int(tr_mask.sum())} "
            f"(val {int(va_mask.sum())}) | test task episodes {len(test_eps)} "
            f"windows {int(te_mask.sum())}"
        )
        history = train_model(
            model, Xtr, ytr, Xva, yva, device=device,
            epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
            weight_decay=args.weight_decay, patience=args.patience,
            log_every=args.log_every,
            Xte=Xte, yte=yte, thr_step=args.thr_step,
        )
        task_log_stem = epoch_log_dir / f"task{t}" / "epoch_metrics"
        save_epoch_metrics(
            history,
            task_log_stem,
            title_suffix=f"held-out task {t}",
        )
        print(f"  saved epoch metrics -> {task_log_stem}.{{csv,json,png}}")

        with torch.no_grad():
            model.eval()
            probs_test = torch.sigmoid(model(Xn[torch.from_numpy(te_mask)].to(device)).cpu()).numpy()
        starts_test = window_start[te_mask]
        eids_test = episode_ids[te_mask]
        for name in test_eps:
            sel = eids_test == name
            per_episode.append(
                {
                    "episode": name,
                    "task": int(t),
                    "human_first_sec": human_first[name],
                    "starts": starts_test[sel],
                    "probs": probs_test[sel],
                }
            )

    # ---------------- Evaluate one or more timing tolerances ----------------
    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    per_episode_json = [
        {k: v for k, v in ep.items() if k not in ("starts", "probs")}
        for ep in per_episode
    ]
    tolerances = args.ks if args.ks is not None else [args.k]
    for tolerance in tolerances:
        rows: list[dict[str, Any]] = []
        f1s: list[float] = []
        precisions: list[float] = []
        recalls: list[float] = []
        for thr in thresholds:
            counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
            for ep in per_episode:
                model_t = first_positive_time(
                    ep["probs"], ep["starts"], threshold=thr, window_sec=window_sec
                )
                counts[
                    timed_label(
                        human_t=ep["human_first_sec"], model_t=model_t, k=tolerance
                    )
                ] += 1
            tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = f1_from_counts(tp, fp, fn)
            acc = (tp + tn) / max(tp + fp + fn + tn, 1)
            rows.append(
                {
                    "threshold": thr,
                    **counts,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "accuracy": acc,
                }
            )
            f1s.append(f1)
            precisions.append(precision)
            recalls.append(recall)

        best_i = int(np.argmax(f1s))
        best = rows[best_i]
        print(
            f"\nPOOLED task-heldout (k=\u00b1{tolerance:g}s): "
            f"best F1={best['f1']:.3f} @ thr={best['threshold']} "
            f"(TP={best['TP']} FP={best['FP']} FN={best['FN']} TN={best['TN']}) "
            f"over {len(per_episode)} episodes"
        )

        per_task_best: list[dict[str, Any]] = []
        for t in tasks:
            eps_t = [ep for ep in per_episode if ep["task"] == t]
            if not eps_t:
                continue
            best_t = sweep_best(
                eps_t, thresholds, window_sec=window_sec, k=tolerance
            )
            best_t = {"task": int(t), "num_episodes": len(eps_t), **best_t}
            per_task_best.append(best_t)
            print(
                f"  task {t}: best F1={best_t['f1']:.3f} "
                f"@ thr={best_t['threshold']} "
                f"(TP={best_t['TP']} FP={best_t['FP']} "
                f"FN={best_t['FN']} TN={best_t['TN']}, "
                f"n={best_t['num_episodes']})"
            )

        # When evaluating multiple k's, write everything into one folder with
        # k in the filename (no per-tolerance subdirs).
        out = args.output_dir
        out.mkdir(parents=True, exist_ok=True)
        suffix = f"_k{tolerance:g}s" if args.ks is not None else ""
        plot_f1_vs_threshold(
            thresholds,
            f1s,
            precisions,
            recalls,
            out / f"task_heldout_f1_vs_threshold{suffix}.png",
            k=tolerance,
        )
        plot_best_f1_bars(
            [f"task {r['task']}" for r in per_task_best],
            [r["f1"] for r in per_task_best],
            [r["accuracy"] for r in per_task_best],
            [r["threshold"] for r in per_task_best],
            out / f"task_heldout_best_f1_per_task{suffix}.png",
            k=tolerance,
        )
        (out / f"task_heldout{suffix}.json").write_text(
            json.dumps(
                {
                    "protocol": (
                        "leave-one-task-out: train on 9 tasks, test on held-out "
                        "task; pooled over folds"
                    ),
                    "tolerance_k_sec": tolerance,
                    "features": "robot_state X_flat only (hidden states unused)",
                    "num_episodes": len(per_episode),
                    "best_pooled": best,
                    "per_task_best": per_task_best,
                    "sweep": rows,
                    "per_episode": per_episode_json,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved tolerance {tolerance:g}s graphs -> {out}")


if __name__ == "__main__":
    main()
