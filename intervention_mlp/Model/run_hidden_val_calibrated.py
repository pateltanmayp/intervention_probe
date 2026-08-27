#!/usr/bin/env python3
"""Hidden-MLP experiment with **validation-only** threshold calibration.

Protocol
--------
1. Leave-one-task-out (and optional stratified random-split CM):
   * train on train episodes; early-stop on val window F1
   * **sweep score threshold on validation episodes only** (episode timing F1)
   * evaluate held-out / test episodes at that fixed threshold (no test retuning)
2. Post-intervention frame truncation (last_τ+3σ) applies to **training data
   only**. Validation / held-out / test scoring uses the **full video**.
3. All artifacts land in one output directory.
4. ``experiment_config.json`` records architecture, dataset, train, and inference
   settings (including that the threshold sweep is on validation, not test).

Default layout::

    experiments/HiddenMLP/val_calibrated_1frame_soft/
      experiment_config.json
      task_heldout_folds.json
      log/
      random_split/
      tolerance_0.5s/   # all plots+json for k=±0.5s
      tolerance_1s/
      tolerance_2s/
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
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.robot_mlp import best_f1_binary_metrics, binary_metrics
from intervention_mlp.Model.task_heldout_robot import (
    plot_best_f1_bars,
    save_epoch_metrics,
    sweep_best,
)
from intervention_mlp.Model.train_eval_robot import (
    f1_from_counts,
    fbeta_from_counts,
    first_positive_time,
    plot_confusion,
    plot_confusion_fp_split,
    plot_f1_vs_threshold,
    stratified_episode_split,
    timed_label,
    train_model,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.build_single_frame_soft_dataset import (
    build_or_load_full_inference_bundle,
)
from intervention_mlp.Utility.features import (
    apply_feature_norm,
    load_hidden_features,
    normalize_train_stats,
)

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "val_calibrated_1frame_soft"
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


def eval_at_threshold(
    episodes: list[dict[str, Any]],
    *,
    threshold: float,
    window_sec: float,
    k: float,
    beta: float = 1.0,
) -> dict[str, Any]:
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for ep in episodes:
        model_t = first_positive_time(
            ep["probs"], ep["starts"], threshold=threshold, window_sec=window_sec
        )
        counts[timed_label(human_t=ep["human_first_sec"], model_t=model_t, k=k)] += 1
    tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
    return {
        "threshold": threshold,
        **counts,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": f1_from_counts(tp, fp, fn),
        "fbeta": fbeta_from_counts(tp, fp, fn, beta=beta),
        "beta": beta,
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
    }


def fp_split_at_threshold(
    episodes: list[dict[str, Any]],
    *,
    threshold: float,
    window_sec: float,
    k: float,
) -> dict[str, int]:
    out = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    for ep in episodes:
        model_t = first_positive_time(
            ep["probs"], ep["starts"], threshold=threshold, window_sec=window_sec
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


def tolerance_dir(out: Path, k: float) -> Path:
    """``<out>/tolerance_<k>s/`` for all artifacts at timing tolerance k."""
    d = out / f"tolerance_{k:g}s"
    d.mkdir(parents=True, exist_ok=True)
    return d


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--arch", choices=("structured", "flat", "pool_flat", "single"), default="single")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.2, help="Random-split test frac.")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument(
        "--skip-random-split",
        action="store_true",
        help="Only run leave-one-task-out (skip stratified random-split CM).",
    )
    p.add_argument(
        "--inference-data",
        type=Path,
        default=None,
        help=(
            "Full-video feature cache for inference (no post-intervention mask). "
            "Built automatically next to --data if omitted."
        ),
    )
    p.add_argument(
        "--rebuild-inference-data",
        action="store_true",
        help="Force rebuild of the full-video inference feature cache.",
    )
    p.add_argument(
        "--f-beta",
        type=float,
        default=1.0,
        help=(
            "F_β for validation threshold calibration (β=1 → F1; β>1 weights recall / "
            "reduces FN more). Held-out metrics still report F1 and F_β."
        ),
    )
    args = p.parse_args()
    if args.f_beta <= 0:
        raise SystemExit("--f-beta must be > 0")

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
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    episode_task: list[int] = list(meta["episode_task"])
    ep_task = dict(zip(episode_names, episode_task))

    # Full-video features for val/heldout/test scoring (training stays masked).
    inf_cache = args.inference_data or Path(str(args.data)).with_name(
        Path(args.data).stem + "_full_inference.pt"
    )
    inf_bundle = build_or_load_full_inference_bundle(
        meta, inf_cache, force=args.rebuild_inference_data
    )
    feats_inf, _ = load_hidden_features(inf_bundle, args.arch)
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(inf_bundle["meta"]["window_start_sec"], dtype=np.float64)
    print(
        f"Inference scoring: FULL VIDEO "
        f"({len(feats_inf)} frames vs {len(feats)} train frames)"
    )

    label_mode = "soft" if y.dtype.is_floating_point and float(y.max()) < 1.0 + 1e-6 and float(
        ((y > 0) & (y < 1)).any()
    ) else ("soft_or_hard_float" if y.dtype.is_floating_point else "hard")
    # More reliable soft detection from meta.
    if meta.get("mode") in ("single_frame_soft", "context_frame_soft") or "gaussian_sigma_sec" in meta:
        label_mode = "soft_gaussian"

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    tasks = sorted(set(episode_task))
    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    print(f"Device: {device} | arch={args.arch} | out={out}")
    print(f"Tasks: {tasks} | episodes: {len(episode_names)} | samples: {len(y)}")
    print(
        f"Threshold calibration: VALIDATION only, maximize F_β "
        f"(β={args.f_beta:g})"
        + (" [=F1]" if abs(args.f_beta - 1.0) < 1e-12 else " [recall-weighted]")
    )

    # Probe model for param count / arch dump.
    probe = build_hidden_model(
        args.arch,
        h_shape=feat_shape,
        hidden_dims=tuple(args.hidden),
        dropout=args.dropout,
        d_model=args.d_model,
    )
    n_params = int(sum(p.numel() for p in probe.parameters()))
    del probe

    # ------------------ Leave-one-task-out ------------------
    fold_records: list[dict[str, Any]] = []
    # held-out episode rows tagged with fold val-calibrated thr per k
    heldout_by_k: dict[float, list[dict[str, Any]]] = {k: [] for k in args.ks}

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
            f"(val {int(va_mask.sum())}) | test eps {len(test_eps)} "
            f"windows {int(te_mask.sum())}"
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
            title_suffix=f"held-out task {t} [val-calibrated]",
        )

        probs_all = predict_batched(
            model,
            apply_feature_norm(feats_inf, mean, std),
            device,
            batch_size=args.batch_size,
        ).numpy()
        val_eps_list = episode_rows(
            sorted(va_set),
            episode_ids=episode_ids_inf,
            window_start=window_start_inf,
            probs_all=probs_all,
            human_first=human_first,
        )
        test_eps_list = episode_rows(
            test_eps,
            episode_ids=episode_ids_inf,
            window_start=window_start_inf,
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
            "val_episodes": sorted(va_set),
            "test_episodes": list(test_eps),
            "by_k": {},
        }
        for k in args.ks:
            val_best = sweep_best(
                val_eps_list,
                thresholds,
                window_sec=window_sec,
                k=k,
                beta=args.f_beta,
            )
            thr = float(val_best["threshold"])
            test_metrics = eval_at_threshold(
                test_eps_list,
                threshold=thr,
                window_sec=window_sec,
                k=k,
                beta=args.f_beta,
            )
            fold["by_k"][str(k)] = {
                "val_calibration": val_best,
                "heldout_at_val_thr": test_metrics,
            }
            print(
                f"  k=±{k:g}s | val-best Fβ={val_best['fbeta']:.3f} "
                f"(F1={val_best['f1']:.3f}) @ thr={thr:g} "
                f"-> heldout Fβ={test_metrics['fbeta']:.3f} F1={test_metrics['f1']:.3f} "
                f"(TP={test_metrics['TP']} FP={test_metrics['FP']} "
                f"FN={test_metrics['FN']} TN={test_metrics['TN']})"
            )
            for ep in test_eps_list:
                heldout_by_k[k].append(
                    {
                        **{kk: vv for kk, vv in ep.items() if kk not in ("starts", "probs")},
                        "starts": ep["starts"],
                        "probs": ep["probs"],
                        "val_calibrated_threshold": thr,
                        "fold_task": int(t),
                    }
                )
        fold_records.append(fold)

        # Free GPU before next fold.
        del model, Xn, Xtr, Xva, Xte
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Aggregate plots / JSON per k (grouped under tolerance_<k>s/)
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
                    "val_calibrated_threshold": val_cal["threshold"],
                    "val_f1_at_calibration": val_cal["f1"],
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
            "fbeta": fbeta_from_counts(tp, fp, fn, beta=args.f_beta),
            "beta": args.f_beta,
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "threshold_rule": (
                f"per-fold best-F_β (β={args.f_beta:g}) on validation episodes"
            ),
        }

        plot_best_f1_bars(
            [str(r["task"]) for r in per_task],
            [r["f1"] for r in per_task],
            [r["accuracy"] for r in per_task],
            [r["val_calibrated_threshold"] for r in per_task],
            k_dir / "task_heldout_f1_per_task.png",
            k=k,
            title=(
                f"Task-heldout F1 / acc (val thr = max F_β, β={args.f_beta:g}, "
                f"k=±{k:g}s)"
            ),
            f1_legend="held-out F1",
        )
        (k_dir / "task_heldout.json").write_text(
            json.dumps(
                {
                    "tolerance_k_sec": k,
                    "threshold_calibration": f"validation_only_Fbeta_{args.f_beta:g}",
                    "f_beta": args.f_beta,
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
            f"\nPOOLED heldout (k=±{k:g}s, val-calibrated F_β thr, β={args.f_beta:g}): "
            f"Fβ={pooled_metrics['fbeta']:.3f} F1={pooled_metrics['f1']:.3f} "
            f"(TP={tp} FP={fp} FN={fn} TN={tn}) -> {k_dir}"
        )

    # ------------------ Stratified random split + val-calibrated thr ------------------
    random_split_summary: dict[str, Any] | None = None
    if not args.skip_random_split:
        print("\n=== Stratified random split (val-calibrated threshold) ===")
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
            title_suffix="random split [val-calibrated]",
        )
        probs_all = predict_batched(
            model,
            apply_feature_norm(feats_inf, mean, std),
            device,
            batch_size=args.batch_size,
        ).numpy()
        val_rows = episode_rows(
            sorted(val_eps),
            episode_ids=episode_ids_inf,
            window_start=window_start_inf,
            probs_all=probs_all,
            human_first=human_first,
        )
        test_rows = episode_rows(
            sorted(test_eps),
            episode_ids=episode_ids_inf,
            window_start=window_start_inf,
            probs_all=probs_all,
            human_first=human_first,
        )

        # Window metrics at best-F1 thr on val *window* labels (hard cut 0.5).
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
            val_sweep = []
            for thr in thresholds:
                val_sweep.append(
                    eval_at_threshold(
                        val_rows,
                        threshold=thr,
                        window_sec=window_sec,
                        k=k,
                        beta=args.f_beta,
                    )
                )
            val_best = max(val_sweep, key=lambda r: r["fbeta"])
            thr = float(val_best["threshold"])
            test_sweep = [
                eval_at_threshold(
                    test_rows,
                    threshold=t,
                    window_sec=window_sec,
                    k=k,
                    beta=args.f_beta,
                )
                for t in thresholds
            ]
            test_at_val = eval_at_threshold(
                test_rows,
                threshold=thr,
                window_sec=window_sec,
                k=k,
                beta=args.f_beta,
            )
            fps = fp_split_at_threshold(
                test_rows, threshold=thr, window_sec=window_sec, k=k
            )
            plot_f1_vs_threshold(
                thresholds,
                [r["f1"] for r in val_sweep],
                [r["precision"] for r in val_sweep],
                [r["recall"] for r in val_sweep],
                k_dir / "val_f1_vs_threshold.png",
                k=k,
            )
            plot_f1_vs_threshold(
                thresholds,
                [r["f1"] for r in test_sweep],
                [r["precision"] for r in test_sweep],
                [r["recall"] for r in test_sweep],
                k_dir / "test_f1_vs_threshold_diag.png",
                k=k,
            )
            plot_confusion(
                {kk.lower(): test_at_val[kk] for kk in ("TP", "FP", "FN", "TN")},
                {kk: test_at_val[kk] for kk in ("accuracy", "precision", "recall", "f1")},
                k_dir / "episode_confusion_matrix.png",
                f"Episode test @ val-cal thr={thr:g}, k=±{k:g}s",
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
                f"Episode test FP-split @ val-cal thr={thr:g}, k=±{k:g}s",
            )
            (k_dir / "random_split.json").write_text(
                json.dumps(
                    {
                        "tolerance_k_sec": k,
                        "threshold_calibration": "validation_only",
                        "val_calibration": val_best,
                        "test_at_val_threshold": test_at_val,
                        "fp_split": fps,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            by_k[str(k)] = {
                "val_calibration": val_best,
                "val_sweep": val_sweep,
                "test_at_val_threshold": test_at_val,
                "fp_split": fps,
                "test_sweep_diagnostic_only": test_sweep,
                "output_dir": str(k_dir),
            }
            print(
                f"  random-split k=±{k:g}s | val thr={thr:g} "
                f"(max Fβ={val_best['fbeta']:.3f}) "
                f"-> test Fβ={test_at_val['fbeta']:.3f} F1={test_at_val['f1']:.3f} "
                f"-> {k_dir}"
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
            "window_test_metrics": {k: float(v) if isinstance(v, (float, int)) else v for k, v in win_metrics.items()},
            "by_k": by_k,
        }
        (out / "random_split" / "results.json").write_text(
            json.dumps(random_split_summary, indent=2), encoding="utf-8"
        )

    # ------------------ Master config JSON ------------------
    in_dim = int(feat_shape[0]) if len(feat_shape) == 1 else int(np.prod(feat_shape))
    config = {
        "experiment_name": "hidden_mlp_val_calibrated",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out),
        "architecture": {
            "arch": args.arch,
            "input_feature": "H_flat / mean-pooled hidden_final",
            "input_shape_per_sample": list(feat_shape),
            "input_dim": in_dim,
            "d_model_structured": args.d_model,
            "hidden_layers": list(args.hidden),
            "output": "1 logit (sigmoid → intervene score)",
            "activation": "GELU",
            "normalization": "BatchNorm1d per hidden layer",
            "dropout": args.dropout,
            "num_parameters": n_params,
        },
        "dataset": {
            "path": str(args.data),
            "source_dir": meta.get("source_dir"),
            "mode": meta.get("mode"),
            "label_mode": label_mode,
            "label_rule": meta.get("label_rule"),
            "gaussian_sigma_sec": meta.get("gaussian_sigma_sec"),
            "n_samples": int(len(y)),
            "feature_dim": in_dim,
            "n_tokens": meta.get("n_tokens"),
            "hidden_dim": meta.get("hidden_dim"),
            "window_sec": window_sec,
            "samples_per_window": meta.get("samples_per_window"),
            "fps_or_steps_per_sec": meta.get("steps_per_sec") or meta.get("fps"),
            "annotation_streams": list(streams),
            "num_episodes": meta.get("num_episodes"),
            "num_tasks": meta.get("num_tasks"),
            "y_mean": float(y.mean()),
            "hard_pos_y_ge_0.5": int((y >= 0.5).sum()),
            "soft_mass": float(y.sum()) if y.dtype.is_floating_point else None,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "dropout": args.dropout,
            "patience": args.patience,
            "seed": args.seed,
            "optimizer": "AdamW",
            "lr_schedule": "CosineAnnealingLR",
            "loss": "BCEWithLogitsLoss + pos_weight (soft mass if soft labels)",
            "early_stopping_metric": "val_f1 (best-F1 window thr sweep each epoch)",
            "feature_normalization": "z-score from train split only",
            "val_frac_of_train": args.val_frac_of_train,
            "amp": device.type == "cuda",
            "device": str(device),
        },
        "inference": {
            "threshold_sweep_on": "validation",
            "threshold_not_tuned_on": ["heldout_task", "test"],
            "thr_step": args.thr_step,
            "threshold_objective": (
                f"maximize episode-timing F_β (β={args.f_beta:g}) at fixed k"
            ),
            "f_beta": args.f_beta,
            "predicted_time": "first frame/window with score >= thr "
            "(end = start + window_sec; window_sec=0 for single-frame)",
            "timing_tolerances_k_sec": list(args.ks),
            "per_fold_threshold": True,
            "score_full_episode": True,
            "post_intervention_mask": "training_data_only",
            "inference_feature_cache": str(inf_cache),
            "notes": (
                "Post-intervention truncation (last_τ+3σ) applies only when "
                "building training frames. Validation threshold sweep maximizes "
                f"F_β with β={args.f_beta:g} (β>1 reduces FN relative to F1). "
                "Held-out/test episodes use that fixed thr. "
                "For leave-one-task-out, each fold calibrates thr on that fold's "
                "validation episodes (carved from the 9 train tasks)."
            ),
        },
        "results_summary": {
            "task_heldout": task_heldout_summary,
            "random_split": {
                k: {
                    "val_threshold": random_split_summary["by_k"][k]["val_calibration"][
                        "threshold"
                    ],
                    "test_f1": random_split_summary["by_k"][k]["test_at_val_threshold"][
                        "f1"
                    ],
                }
                for k in random_split_summary["by_k"]
            }
            if random_split_summary
            else None,
        },
    }
    (out / "experiment_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (out / "task_heldout_folds.json").write_text(
        json.dumps(fold_records, indent=2, default=lambda o: None), encoding="utf-8"
    )

    print(f"\nAll results saved under {out}")
    print(f"  experiment_config.json")
    print(f"  tolerance_<k>s/   (task-heldout + random-split plots/json per k)")
    print(f"  log/  random_split/  task_heldout_folds.json")


if __name__ == "__main__":
    main()
