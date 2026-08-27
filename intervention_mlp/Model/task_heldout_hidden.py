#!/usr/bin/env python3
"""Leave-one-task-out generalization for the hidden-state intervention net.

Mirrors ``MLP/task_heldout_generalization.py`` but trains
``InterventionHiddenNet`` on VLA ``hidden_final`` windows.

Default outputs: ``experiments/HiddenMLP/debounceV2/task_heldout``
(+ ``../log/task{N}/epoch_metrics.*``).
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT  # noqa: E402

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times  # noqa: E402
from intervention_mlp.Utility.features import load_hidden_features, normalize_train_stats  # noqa: E402
from intervention_mlp.Model.hidden_mlp import build_hidden_model  # noqa: E402
from intervention_mlp.Model.task_heldout_robot import (  # noqa: E402
    plot_best_f1_bars,
    save_epoch_metrics,
    sweep_best,
)
from intervention_mlp.Model.train_eval_robot import (  # noqa: E402
    f1_from_counts,
    first_positive_time,
    plot_f1_vs_threshold,
    stratified_episode_split,
    timed_label,
    train_model,
)


@torch.no_grad()
def _predict_batched(model, X, device, batch_size=64):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True)
        outs.append(torch.sigmoid(model(xb)).cpu())
    return torch.cat(outs, dim=0)

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "debounceV2_1frame_soft" / "task_heldout"
)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--arch", choices=("structured", "flat", "pool_flat", "single"), default="single")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--k", type=float, default=5.0)
    p.add_argument("--ks", type=float, nargs="+", default=None)
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--epoch-log-dir", type=Path, default=None)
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
    print(f"Device: {device} | arch={args.arch}")

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    episode_task: list[int] = list(meta["episode_task"])
    ep_task = dict(zip(episode_names, episode_task))

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    tasks = sorted(set(episode_task))
    print(f"Tasks: {tasks} | episodes: {len(episode_names)} | windows: {len(y)}")
    print(f"Feature tensor: {tuple(feats.shape)}")

    if args.epoch_log_dir is not None:
        epoch_log_dir = args.epoch_log_dir
    elif (
        args.output_dir.name == "task_heldout"
        and "debounceV2" in args.output_dir.parent.name
    ):
        epoch_log_dir = args.output_dir.parent / "log"
    else:
        epoch_log_dir = args.output_dir / "log"
    epoch_log_dir.mkdir(parents=True, exist_ok=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    per_episode: list[dict[str, Any]] = []
    for t in tasks:
        test_eps = [n for n in episode_names if ep_task[n] == t]
        train_eps_all = [n for n in episode_names if ep_task[n] != t]
        if not test_eps or not train_eps_all:
            continue
        tr_set, va_set, _ = stratified_episode_split(
            train_eps_all,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        tr_mask = np.isin(episode_ids, list(tr_set))
        va_mask = np.isin(episode_ids, list(va_set))
        te_mask = sample_task == t

        tr_t = torch.from_numpy(tr_mask)
        Xn, _, _ = normalize_train_stats(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
        Xte, yte = Xn[torch.from_numpy(te_mask)], y[torch.from_numpy(te_mask)]

        model = build_hidden_model(
            args.arch,
            h_shape=feat_shape,
            hidden_dims=tuple(args.hidden),
            dropout=args.dropout,
            d_model=args.d_model,
        ).to(device)
        print(
            f"\n=== Hold out task {t} === train {int(tr_mask.sum())} "
            f"(val {int(va_mask.sum())}) | test eps {len(test_eps)} "
            f"windows {int(te_mask.sum())} | params "
            f"{sum(p.numel() for p in model.parameters()) / 1e6:.2f}M"
        )
        history = train_model(
            model,
            Xtr,
            ytr,
            Xva,
            yva,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            log_every=args.log_every,
            Xte=Xte,
            yte=yte,
            thr_step=args.thr_step,
        )
        save_epoch_metrics(
            history,
            epoch_log_dir / f"task{t}" / "epoch_metrics",
            title_suffix=f"held-out task {t} [{args.arch}]",
        )

        with torch.no_grad():
            probs_test = _predict_batched(
                model,
                Xn[torch.from_numpy(te_mask)],
                device,
                batch_size=args.batch_size,
            ).numpy()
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

    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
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
            rows.append(
                {
                    "threshold": thr,
                    **counts,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
                }
            )
            f1s.append(f1)
            precisions.append(precision)
            recalls.append(recall)

        best = rows[int(np.argmax(f1s))]
        print(
            f"\nPOOLED task-heldout (k=\u00b1{tolerance:g}s): "
            f"best F1={best['f1']:.3f} @ thr={best['threshold']} "
            f"(TP={best['TP']} FP={best['FP']} FN={best['FN']} TN={best['TN']})"
        )

        per_task_best: list[dict[str, Any]] = []
        for t in tasks:
            eps_t = [ep for ep in per_episode if ep["task"] == t]
            if not eps_t:
                continue
            best_t = sweep_best(eps_t, thresholds, window_sec=window_sec, k=tolerance)
            best_t = {"task": int(t), "num_episodes": len(eps_t), **best_t}
            per_task_best.append(best_t)
            print(
                f"  task {t}: best F1={best_t['f1']:.3f} "
                f"@ thr={best_t['threshold']} "
                f"(TP={best_t['TP']} FP={best_t['FP']} FN={best_t['FN']} TN={best_t['TN']})"
            )

        suffix = f"_k{tolerance:g}s"
        plot_f1_vs_threshold(
            thresholds,
            f1s,
            precisions,
            recalls,
            args.output_dir / f"task_heldout_f1_vs_threshold{suffix}.png",
            k=tolerance,
        )
        plot_best_f1_bars(
            [str(r["task"]) for r in per_task_best],
            [r["f1"] for r in per_task_best],
            [
                (r["TP"] + r["TN"]) / max(r["TP"] + r["FP"] + r["FN"] + r["TN"], 1)
                for r in per_task_best
            ],
            [r["threshold"] for r in per_task_best],
            args.output_dir / f"task_heldout_best_f1_per_task{suffix}.png",
            k=tolerance,
        )
        (args.output_dir / f"task_heldout{suffix}.json").write_text(
            json.dumps(
                {
                    "arch": args.arch,
                    "tolerance_k_sec": tolerance,
                    "best_pooled": best,
                    "sweep": rows,
                    "per_task_best": per_task_best,
                    "per_episode": [
                        {k: v for k, v in ep.items() if k not in ("starts", "probs")}
                        for ep in per_episode
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        print(f"Saved tolerance {tolerance:g}s graphs -> {args.output_dir}")


if __name__ == "__main__":
    main()
