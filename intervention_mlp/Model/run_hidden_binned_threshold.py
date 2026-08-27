#!/usr/bin/env python3
"""Hidden-MLP with **binned time-varying thresholds** (val-calibrated).

Protocol
--------
1. Leave-one-task-out (+ optional random split), same training as val-calibrated.
2. Split each trajectory into ``n_bins`` equal **relative-time** halves
   (n=2 → first half / second half of that episode).
3. On **validation only**, sweep per-bin thresholds to maximize episode timing
   **accuracy** at tolerance k (for n=2: full grid; no test leakage).
4. Detect at first time ``s_t ≥ δ_{bin(t)}``; evaluate held-out / test at those
   fixed thresholds.

Default layout::

    experiments/HiddenMLP/binned_thr_2bins_1frame_soft/
      experiment_config.json
      tolerance_0.5s/
      tolerance_1s/
      tolerance_2s/
      log/  random_split/
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from datetime import datetime, timezone
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.robot_mlp import best_f1_binary_metrics, binary_metrics
from intervention_mlp.Model.task_heldout_robot import plot_best_f1_bars, save_epoch_metrics
from intervention_mlp.Model.train_eval_robot import (
    f1_from_counts,
    plot_confusion,
    plot_confusion_fp_split,
    stratified_episode_split,
    timed_label,
    train_model,
)
from intervention_mlp.Utility.binned_threshold import (
    calibrate_binned_thresholds,
    first_positive_binned,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.features import load_hidden_features, normalize_train_stats

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "binned_thr_2bins_1frame_soft"
)


@torch.no_grad()
def predict_batched(model, X, device, batch_size=256):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True)
        outs.append(torch.sigmoid(model(xb)).cpu())
    return torch.cat(outs, dim=0)


def episode_rows(
    names: list[str],
    *,
    episode_ids: np.ndarray,
    window_start: np.ndarray,
    probs_all: np.ndarray,
    human_first: dict[str, float | None],
    ep_task: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for name in names:
        idx = np.where(episode_ids == name)[0]
        row: dict[str, Any] = {
            "episode": name,
            "human_first_sec": human_first[name],
            "starts": window_start[idx],
            "probs": probs_all[idx],
        }
        if ep_task is not None:
            row["task"] = int(ep_task[name])
        rows.append(row)
    return rows


def eval_binned(
    episodes: list[dict[str, Any]],
    *,
    thresholds: list[float],
    window_sec: float,
    k: float,
) -> dict[str, Any]:
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for ep in episodes:
        model_t = first_positive_binned(
            ep["probs"],
            ep["starts"],
            thresholds=thresholds,
            window_sec=window_sec,
        )
        counts[timed_label(human_t=ep["human_first_sec"], model_t=model_t, k=k)] += 1
    tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
    return {
        "thresholds": list(thresholds),
        **counts,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": f1_from_counts(tp, fp, fn),
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
    }


def fp_split_binned(
    episodes: list[dict[str, Any]],
    *,
    thresholds: list[float],
    window_sec: float,
    k: float,
) -> dict[str, int]:
    out = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    for ep in episodes:
        model_t = first_positive_binned(
            ep["probs"],
            ep["starts"],
            thresholds=thresholds,
            window_sec=window_sec,
        )
        human_t = ep["human_first_sec"]
        lab = timed_label(human_t=human_t, model_t=model_t, k=k)
        if lab == "TP":
            out["tp"] += 1
        elif lab == "FN":
            out["fn"] += 1
        elif lab == "TN":
            out["tn"] += 1
        elif human_t is None:
            out["fp_no_human"] += 1
        elif model_t is not None and model_t < human_t:
            out["fp_early"] += 1
        else:
            out["fp_late"] += 1
    return out


def tolerance_dir(out: _Path, k: float) -> _Path:
    d = out / f"tolerance_{k:g}s"
    d.mkdir(parents=True, exist_ok=True)
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=_Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=_Path, default=DEFAULT_OUTPUT)
    p.add_argument("--n-bins", type=int, default=2, help="Relative-time bins (2=halves).")
    p.add_argument(
        "--calibrate-on",
        choices=("val", "test"),
        default="val",
        help="Where to sweep bin thresholds: validation (no leakage) or test/held-out (oracle).",
    )
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--arch", choices=("structured", "flat", "pool_flat", "single"), default="single")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--skip-random-split", action="store_true")
    args = p.parse_args()

    if args.n_bins < 1:
        raise SystemExit("--n-bins must be ≥1")

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(exist_ok=True)

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = _Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    episode_task: list[int] = list(meta["episode_task"])
    ep_task = dict(zip(episode_names, episode_task))

    label_mode = "soft_gaussian" if (
        meta.get("mode") in ("single_frame_soft", "context_frame_soft")
        or "gaussian_sigma_sec" in meta
    ) else "unknown"

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    tasks = sorted(set(episode_task))
    thr_grid = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    print(f"Device: {device} | arch={args.arch} | n_bins={args.n_bins} | out={out}")
    print(
        f"Thresholds: sweep on {args.calibrate_on.upper()} episode accuracy "
        f"({'ORACLE / test leakage' if args.calibrate_on == 'test' else 'no test leakage'})"
    )

    probe = build_hidden_model(
        args.arch,
        h_shape=feat_shape,
        hidden_dims=tuple(args.hidden),
        dropout=args.dropout,
        d_model=args.d_model,
    )
    n_params = int(sum(p.numel() for p in probe.parameters()))
    del probe

    fold_records: list[dict[str, Any]] = []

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
        Xn, mean, std = normalize_train_stats(feats, tr_t)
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
            f"(val {int(va_mask.sum())}) | test eps {len(test_eps)}"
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
            out / "log" / f"task{t}" / "epoch_metrics",
            title_suffix=f"held-out task {t} [binned thr n={args.n_bins}]",
        )
        probs_all = predict_batched(model, Xn, device, batch_size=args.batch_size).numpy()
        val_rows = episode_rows(
            sorted(va_set),
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )
        test_rows = episode_rows(
            test_eps,
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
            ep_task=ep_task,
        )

        fold: dict[str, Any] = {
            "held_out_task": int(t),
            "n_train_windows": int(tr_mask.sum()),
            "n_val_windows": int(va_mask.sum()),
            "n_test_windows": int(te_mask.sum()),
            "n_test_episodes": len(test_eps),
            "by_k": {},
        }
        for k in args.ks:
            calib_rows = test_rows if args.calibrate_on == "test" else val_rows
            cal_best = calibrate_binned_thresholds(
                calib_rows,
                n_bins=args.n_bins,
                thresholds_grid=thr_grid,
                window_sec=window_sec,
                k=k,
                timed_label_fn=timed_label,
                objective="accuracy",
            )
            thrs = [float(x) for x in cal_best["thresholds"]]
            # When calibrating on test/held-out, reported metrics are on that same set (oracle).
            test_metrics = eval_binned(
                test_rows, thresholds=thrs, window_sec=window_sec, k=k
            )
            fold["by_k"][str(k)] = {
                "calibration_split": args.calibrate_on,
                "calibration": {
                    "thresholds": thrs,
                    "accuracy": cal_best["accuracy"],
                    "f1": cal_best["f1"],
                    "TP": cal_best["TP"],
                    "FP": cal_best["FP"],
                    "FN": cal_best["FN"],
                    "TN": cal_best["TN"],
                },
                # Keep legacy key name for downstream aggregation.
                "val_calibration": {
                    "thresholds": thrs,
                    "accuracy": cal_best["accuracy"],
                    "f1": cal_best["f1"],
                    "TP": cal_best["TP"],
                    "FP": cal_best["FP"],
                    "FN": cal_best["FN"],
                    "TN": cal_best["TN"],
                },
                "heldout_at_val_thr": test_metrics,
            }
            print(
                f"  k=±{k:g}s | {args.calibrate_on}-best acc={cal_best['accuracy']:.3f} "
                f"@ thr={thrs} -> heldout F1={test_metrics['f1']:.3f} "
                f"acc={test_metrics['accuracy']:.3f}"
            )
        fold_records.append(fold)
        del model, Xn, Xtr, Xva, Xte
        if device.type == "cuda":
            torch.cuda.empty_cache()

    task_heldout_summary: dict[str, Any] = {}
    for k in args.ks:
        k_dir = tolerance_dir(out, k)
        per_task: list[dict[str, Any]] = []
        for fold in fold_records:
            t = fold["held_out_task"]
            row = fold["by_k"][str(k)]["heldout_at_val_thr"]
            val_cal = fold["by_k"][str(k)]["val_calibration"]
            per_task.append(
                {
                    "task": t,
                    "num_episodes": fold["n_test_episodes"],
                    "calibrate_on": args.calibrate_on,
                    "val_calibrated_thresholds": val_cal["thresholds"],
                    "cal_accuracy_at_calibration": val_cal["accuracy"],
                    "val_accuracy_at_calibration": val_cal["accuracy"],
                    "val_f1_at_calibration": val_cal["f1"],
                    "val_calibrated_threshold": float(
                        np.mean(val_cal["thresholds"])
                    ),
                    **row,
                }
            )
        pooled = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for r in per_task:
            for key in pooled:
                pooled[key] += int(r[key])
        tp, fp, fn, tn = pooled["TP"], pooled["FP"], pooled["FN"], pooled["TN"]
        pooled_metrics = {
            **pooled,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "f1": f1_from_counts(tp, fp, fn),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "threshold_rule": (
                f"per-fold {args.n_bins}-bin thr maximizing {args.calibrate_on} "
                f"episode accuracy"
                + (" [ORACLE]" if args.calibrate_on == "test" else "")
            ),
        }
        cal_tag = "test/held-out" if args.calibrate_on == "test" else "val"
        plot_best_f1_bars(
            [str(r["task"]) for r in per_task],
            [r["f1"] for r in per_task],
            [r["accuracy"] for r in per_task],
            [r["val_calibrated_threshold"] for r in per_task],
            k_dir / "task_heldout_f1_per_task.png",
            k=k,
            param_name="mean-δ",
            title=(
                f"Task-heldout: F1 & accuracy @ {cal_tag}-selected {args.n_bins}-bin "
                f"thresholds (k=±{k:g}s)"
                + (" [ORACLE / test leakage]" if args.calibrate_on == "test" else "")
            ),
            f1_legend="timing F1",
            acc_legend=f"accuracy @ {cal_tag}-best bins",
        )
        (k_dir / "task_heldout.json").write_text(
            json.dumps(
                {
                    "tolerance_k_sec": k,
                    "n_bins": args.n_bins,
                    "calibrate_on": args.calibrate_on,
                    "threshold_calibration": (
                        f"{args.calibrate_on}_binned_accuracy"
                        + ("_oracle" if args.calibrate_on == "test" else "")
                    ),
                    "bin_rule": (
                        f"relative time τ=t/T_ep; bins "
                        f"[i/{args.n_bins}, (i+1)/{args.n_bins})"
                    ),
                    "pooled_heldout": pooled_metrics,
                    "per_task": per_task,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        task_heldout_summary[str(k)] = {
            "pooled_heldout": pooled_metrics,
            "per_task": per_task,
            "output_dir": str(k_dir),
        }
        print(
            f"\nPOOLED heldout (k=±{k:g}s, {args.n_bins}-bin val thr): "
            f"F1={pooled_metrics['f1']:.3f} acc={pooled_metrics['accuracy']:.3f} "
            f"(TP={tp} FP={fp} FN={fn} TN={tn}) -> {k_dir}"
        )

    random_split_summary: dict[str, Any] | None = None
    if not args.skip_random_split:
        print(f"\n=== Stratified random split ({args.n_bins}-bin val thr) ===")
        train_eps, val_eps, test_eps = stratified_episode_split(
            episode_names,
            has_intervention,
            test_frac=args.test_frac,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        tr_mask = np.isin(episode_ids, list(train_eps))
        va_mask = np.isin(episode_ids, list(val_eps))
        te_mask = np.isin(episode_ids, list(test_eps))
        tr_t = torch.from_numpy(tr_mask)
        Xn, mean, std = normalize_train_stats(feats, tr_t)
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
            out / "log" / "random_split" / "epoch_metrics",
            title_suffix=f"random split [binned thr n={args.n_bins}]",
        )
        probs_all = predict_batched(model, Xn, device, batch_size=args.batch_size).numpy()
        val_rows = episode_rows(
            sorted(val_eps),
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )
        test_rows = episode_rows(
            sorted(test_eps),
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )

        val_logits = torch.logit(
            predict_batched(model, Xva, device, batch_size=args.batch_size).clamp(
                1e-6, 1 - 1e-6
            )
        )
        win_thr = float(
            best_f1_binary_metrics(val_logits, yva, thr_step=args.thr_step)["threshold"]
        )
        test_probs = predict_batched(model, Xte, device, batch_size=args.batch_size)
        test_logits = torch.logit(test_probs.clamp(1e-6, 1 - 1e-6))
        win_metrics = binary_metrics(test_logits, yte, threshold=win_thr)
        (out / "random_split").mkdir(parents=True, exist_ok=True)
        plot_confusion(
            {k: win_metrics[k] for k in ("tp", "fp", "fn", "tn")},
            {k: win_metrics[k] for k in ("accuracy", "precision", "recall", "f1")},
            out / "random_split" / "window_confusion_matrix.png",
            f"Window-level test @ val-F1 thr={win_thr:g}",
        )

        by_k: dict[str, Any] = {}
        for k in args.ks:
            k_dir = tolerance_dir(out, k)
            val_best = calibrate_binned_thresholds(
                test_rows if args.calibrate_on == "test" else val_rows,
                n_bins=args.n_bins,
                thresholds_grid=thr_grid,
                window_sec=window_sec,
                k=k,
                timed_label_fn=timed_label,
                objective="accuracy",
            )
            thrs = [float(x) for x in val_best["thresholds"]]
            test_at_val = eval_binned(
                test_rows, thresholds=thrs, window_sec=window_sec, k=k
            )
            fps = fp_split_binned(
                test_rows, thresholds=thrs, window_sec=window_sec, k=k
            )
            plot_confusion(
                {kk.lower(): test_at_val[kk] for kk in ("TP", "FP", "FN", "TN")},
                {kk: test_at_val[kk] for kk in ("accuracy", "precision", "recall", "f1")},
                k_dir / "episode_confusion_matrix.png",
                f"Episode test @ {args.n_bins}-bin {args.calibrate_on} thr={thrs}, k=±{k:g}s"
                + (" [ORACLE]" if args.calibrate_on == "test" else ""),
            )
            fp_total = fps["fp_no_human"] + fps["fp_early"] + fps["fp_late"]
            plot_confusion_fp_split(
                fps,
                {
                    "accuracy": (fps["tp"] + fps["tn"])
                    / max(fps["tp"] + fps["tn"] + fps["fn"] + fp_total, 1),
                    "precision": fps["tp"] / (fps["tp"] + fp_total)
                    if (fps["tp"] + fp_total)
                    else 0.0,
                    "recall": fps["tp"] / (fps["tp"] + fps["fn"])
                    if (fps["tp"] + fps["fn"])
                    else 0.0,
                    "f1": f1_from_counts(fps["tp"], fp_total, fps["fn"]),
                },
                k_dir / "episode_confusion_matrix_fp_split.png",
                f"Episode test FP-split @ bins={thrs}, k=±{k:g}s",
            )
            (k_dir / "random_split.json").write_text(
                json.dumps(
                    {
                        "tolerance_k_sec": k,
                        "n_bins": args.n_bins,
                        "calibrate_on": args.calibrate_on,
                        "threshold_calibration": (
                            f"{args.calibrate_on}_binned_accuracy"
                            + ("_oracle" if args.calibrate_on == "test" else "")
                        ),
                        "val_calibration": {
                            "thresholds": thrs,
                            "accuracy": val_best["accuracy"],
                            "f1": val_best["f1"],
                        },
                        "test_at_val_thresholds": test_at_val,
                        "fp_split": fps,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            by_k[str(k)] = {
                "val_calibration": {
                    "thresholds": thrs,
                    "accuracy": val_best["accuracy"],
                    "f1": val_best["f1"],
                },
                "test_at_val_thresholds": test_at_val,
                "fp_split": fps,
                "output_dir": str(k_dir),
            }
            print(
                f"  random-split k=±{k:g}s | thr={thrs} "
                f"-> test F1={test_at_val['f1']:.3f} acc={test_at_val['accuracy']:.3f}"
            )

        torch.save(
            {
                "model_state": model.state_dict(),
                "arch": args.arch,
                "hidden_dims": list(args.hidden),
                "dropout": args.dropout,
                "d_model": args.d_model,
                "feat_shape": list(feat_shape),
                "feature_mean": mean.cpu(),
                "feature_std": std.cpu(),
                "window_sec": window_sec,
                "n_bins": args.n_bins,
            },
            out / "random_split" / "intervention_hidden.pt",
        )
        (out / "random_split" / "splits.json").write_text(
            json.dumps(
                {
                    "train": sorted(train_eps),
                    "val": sorted(val_eps),
                    "test": sorted(test_eps),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        random_split_summary = {
            "splits": {
                "n_train": len(train_eps),
                "n_val": len(val_eps),
                "n_test": len(test_eps),
            },
            "window_threshold_val_calibrated": win_thr,
            "window_test_metrics": {
                k: float(v) if isinstance(v, (float, int)) else v
                for k, v in win_metrics.items()
            },
            "by_k": by_k,
        }
        (out / "random_split" / "results.json").write_text(
            json.dumps(random_split_summary, indent=2), encoding="utf-8"
        )

    in_dim = int(feat_shape[0]) if len(feat_shape) == 1 else int(np.prod(feat_shape))
    config = {
        "experiment_name": "hidden_mlp_binned_threshold",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out),
        "architecture": {
            "arch": args.arch,
            "input_dim": in_dim,
            "hidden_layers": list(args.hidden),
            "dropout": args.dropout,
            "num_parameters": n_params,
        },
        "dataset": {
            "path": str(args.data),
            "mode": meta.get("mode"),
            "label_mode": label_mode,
            "n_samples": int(len(y)),
            "window_sec": window_sec,
            "num_episodes": meta.get("num_episodes"),
            "num_tasks": meta.get("num_tasks"),
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "seed": args.seed,
            "device": str(device),
        },
        "binned_threshold": {
            "n_bins": args.n_bins,
            "calibrate_on": args.calibrate_on,
            "bin_rule": (
                f"relative τ=t/T_episode; equal bins "
                f"[i/{args.n_bins}, (i+1)/{args.n_bins})"
            ),
            "calibration": (
                f"sweep on {args.calibrate_on}; maximize episode timing accuracy at k; "
                "n_bins=2 → full thr grid, else coordinate ascent"
                + (
                    " [ORACLE: thresholds fit on eval set]"
                    if args.calibrate_on == "test"
                    else ""
                )
            ),
            "detection": "first t with s_t ≥ δ[bin(t)]",
            "thr_step": args.thr_step,
            "not_tuned_on": [] if args.calibrate_on == "test" else ["heldout_task", "test"],
        },
        "results_summary": {
            "task_heldout": {
                k: {
                    "pooled_f1": task_heldout_summary[k]["pooled_heldout"]["f1"],
                    "pooled_accuracy": task_heldout_summary[k]["pooled_heldout"][
                        "accuracy"
                    ],
                }
                for k in task_heldout_summary
            },
            "random_split": {
                k: {
                    "thresholds": random_split_summary["by_k"][k]["val_calibration"][
                        "thresholds"
                    ],
                    "test_f1": random_split_summary["by_k"][k]["test_at_val_thresholds"][
                        "f1"
                    ],
                    "test_accuracy": random_split_summary["by_k"][k][
                        "test_at_val_thresholds"
                    ]["accuracy"],
                }
                for k in random_split_summary["by_k"]
            }
            if random_split_summary
            else None,
        },
    }
    (out / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (out / "task_heldout_folds.json").write_text(
        json.dumps(fold_records, indent=2), encoding="utf-8"
    )
    print(f"\nAll results saved under {out}")


if __name__ == "__main__":
    main()
