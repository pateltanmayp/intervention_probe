#!/usr/bin/env python3
"""1-frame soft hidden MLP + max-frame-difference feature (val-calibrated).

Same settings as ``run_hidden_val_calibrated`` (1-frame soft labels, arch
``single``, threshold swept on the calibration/validation episodes only —
no online calibration, no test leakage), with two changes:

1. **Reference episodes excluded.** One no-intervention SCS episode per task
   (``datasets/no_intervention_refs.json``) serves as that task's GT
   no-intervention reference video. These 10 episodes are removed from
   training, validation, and testing entirely.
2. **One extra input value.** For each remaining episode, the largest
   difference between any frame of its raw agentview video and any frame of
   its task's reference video (all combinations; L2 on RGB, precomputed by
   ``intervention_mlp/Utility/compute_max_frame_diff.py``) is concatenated
   to the 1024-D hidden feature → **1025-D** input. The scalar is constant
   across an episode's frames.

``--no-diff`` runs the matched baseline: identical episode filtering and
protocol, but without the extra value (1024-D), for a like-for-like
comparison.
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
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.robot_mlp import best_f1_binary_metrics, binary_metrics
from intervention_mlp.Model.run_hidden_val_calibrated import (
    DEFAULT_DATA,
    episode_rows,
    eval_at_threshold,
    fp_split_at_threshold,
    predict_batched,
    tolerance_dir,
)
from intervention_mlp.Model.task_heldout_robot import (
    plot_best_f1_bars,
    save_epoch_metrics,
    sweep_best,
)
from intervention_mlp.Model.train_eval_robot import (
    f1_from_counts,
    fbeta_from_counts,
    plot_confusion,
    plot_confusion_fp_split,
    plot_f1_vs_threshold,
    stratified_episode_split,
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

REFS_JSON = REPO_ROOT / "datasets" / "no_intervention_refs.json"
DIFF_JSON = REPO_ROOT / "datasets" / "max_frame_diff_agentview.json"
PATCH_JSON = REPO_ROOT / "datasets" / "max_frame_diff_patches224.json"


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--ks", type=float, nargs="+", default=[1.0])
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
    p.add_argument("--inference-data", type=Path, default=None)
    p.add_argument("--f-beta", type=float, default=1.0)
    p.add_argument(
        "--no-diff",
        action="store_true",
        help="Baseline: same episode filtering, but WITHOUT the extra value.",
    )
    p.add_argument(
        "--patch-diff",
        action="store_true",
        help=(
            "Concatenate the 14x14 per-patch max frame differences (196 "
            "values, 224px/16px patches) instead of the single scalar."
        ),
    )
    p.add_argument(
        "--norm-diff",
        action="store_true",
        help=(
            "Min-max scale the concatenated diff value(s) to [0,1] over all "
            "included episodes, and exclude them from the train z-score so "
            "the model sees the [0,1] values directly."
        ),
    )
    p.add_argument(
        "--patch-json",
        type=Path,
        default=None,
        help=(
            "With --patch-diff: use this per-patch diff JSON instead of the "
            "default 14x14 patches file (e.g. a coarser grid)."
        ),
    )
    p.add_argument(
        "--variant-name",
        type=str,
        default=None,
        help="Override the variant label used in configs, plots, and default paths.",
    )
    args = p.parse_args()
    if args.no_diff and args.patch_diff:
        raise SystemExit("--no-diff and --patch-diff are mutually exclusive")

    variant = args.variant_name or (
        "framediff_baseline" if args.no_diff
        else "framediff_patch" if args.patch_diff
        else "framediff"
    )
    out = args.output_dir or (
        REPO_ROOT / "experiments" / "HiddenMLP" / f"val_calibrated_1frame_soft_{variant}"
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    out.mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(exist_ok=True)

    refs = json.loads(REFS_JSON.read_text())["refs"]
    ref_names = set(refs.values())
    diff_src = (
        (args.patch_json or PATCH_JSON) if args.patch_diff else DIFF_JSON
    )
    diff_data = json.loads(diff_src.read_text())["episodes"]

    bundle = torch.load(args.data, weights_only=False)
    feats, _ = load_hidden_features(bundle, "single")
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])

    # ---- exclude reference episodes from EVERYTHING ----
    episode_names = [n for n in meta["episode_names"] if n not in ref_names]
    episode_task = [
        t for n, t in zip(meta["episode_names"], meta["episode_task"]) if n not in ref_names
    ]
    ep_task = dict(zip(episode_names, episode_task))
    missing = [n for n in episode_names if n not in diff_data]
    if missing:
        raise SystemExit(f"{len(missing)} episodes missing from {DIFF_JSON}: {missing[:5]}")
    n_dropped = len(meta["episode_names"]) - len(episode_names)

    keep = ~np.isin(episode_ids, sorted(ref_names))
    feats, y = feats[torch.from_numpy(keep)], y[torch.from_numpy(keep)]
    episode_ids = episode_ids[keep]
    sample_task = sample_task[keep]
    window_start = window_start[keep]

    # Full-video features for val/heldout/test scoring.
    inf_cache = args.inference_data or Path(str(args.data)).with_name(
        Path(args.data).stem + "_full_inference.pt"
    )
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache)
    feats_inf, _ = load_hidden_features(inf_bundle, "single")
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(inf_bundle["meta"]["window_start_sec"], dtype=np.float64)
    keep_inf = ~np.isin(episode_ids_inf, sorted(ref_names))
    feats_inf = feats_inf[torch.from_numpy(keep_inf)]
    episode_ids_inf = episode_ids_inf[keep_inf]
    window_start_inf = window_start_inf[keep_inf]

    # ---- concatenate the max-frame-difference value(s) (unless baseline) ----
    diff_norm_stats: dict[str, float] | None = None
    if not args.no_diff:
        if args.patch_diff:
            diff_of = {
                n: np.asarray(diff_data[n]["patch_max_rms"], dtype=np.float32)
                for n in episode_names
            }
        else:
            diff_of = {
                n: np.asarray([diff_data[n]["max_rms"]], dtype=np.float32)
                for n in episode_names
            }
        if args.norm_diff:
            all_vals = np.concatenate([diff_of[n] for n in episode_names])
            dmin = float(all_vals.min())
            dmax = float(all_vals.max())
            scale = max(dmax - dmin, 1e-12)
            diff_of = {n: (v - dmin) / scale for n, v in diff_of.items()}
            diff_norm_stats = {"min": dmin, "max": dmax}
            print(f"Diff min-max normalization: min={dmin:.6f} max={dmax:.6f} -> [0,1]")
        cols = torch.from_numpy(np.stack([diff_of[e] for e in episode_ids]))
        feats = torch.cat([feats, cols], dim=1)
        cols_inf = torch.from_numpy(np.stack([diff_of[e] for e in episode_ids_inf]))
        feats_inf = torch.cat([feats_inf, cols_inf], dim=1)
    feat_shape = (int(feats.shape[1]),)
    n_diff_cols = feat_shape[0] - 1024 if (args.norm_diff and not args.no_diff) else 0

    def norm_train(feats_t: torch.Tensor, tr_t: torch.Tensor):
        """Train z-score; with --norm-diff the diff columns are left as-is."""
        Xn, mean, std = normalize_train_stats(feats_t, tr_t)
        if n_diff_cols:
            mean = mean.clone()
            std = std.clone()
            mean[..., -n_diff_cols:] = 0.0
            std[..., -n_diff_cols:] = 1.0
            Xn = apply_feature_norm(feats_t, mean, std)
        return Xn, mean, std

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    tasks = sorted(set(episode_task))
    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    print(
        f"Device: {device} | variant={variant} | input_dim={feat_shape[0]} | out={out}"
    )
    print(
        f"Episodes: {len(episode_names)} (dropped {n_dropped} refs) | "
        f"samples: {len(y)} | inference frames: {len(feats_inf)}"
    )
    print("Threshold calibration: VALIDATION only (no online calibration)")

    probe = build_hidden_model(
        "single", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
    )
    n_params = int(sum(pp.numel() for pp in probe.parameters()))
    del probe

    # ------------------ Leave-one-task-out ------------------
    fold_records: list[dict[str, Any]] = []
    heldout_curves: dict[int, dict[str, Any]] = {}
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
        Xn, mean, std = norm_train(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
        Xte, yte = Xn[torch.from_numpy(te_mask)], y[torch.from_numpy(te_mask)]

        model = build_hidden_model(
            "single", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
        ).to(device)
        print(
            f"\n=== Hold out task {t} === train {int(tr_mask.sum())} "
            f"(val {int(va_mask.sum())}) | test eps {len(test_eps)} "
            f"frames {int(te_mask.sum())}"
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
            title_suffix=f"held-out task {t} [{variant}]",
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
                val_eps_list, thresholds, window_sec=window_sec, k=k, beta=args.f_beta
            )
            thr = float(val_best["threshold"])
            test_metrics = eval_at_threshold(
                test_eps_list, threshold=thr, window_sec=window_sec, k=k, beta=args.f_beta
            )
            fold["by_k"][str(k)] = {
                "val_calibration": val_best,
                "heldout_at_val_thr": test_metrics,
            }
            print(
                f"  k=±{k:g}s | val-best F1={val_best['f1']:.3f} @ thr={thr:g} "
                f"-> heldout F1={test_metrics['f1']:.3f} "
                f"(TP={test_metrics['TP']} FP={test_metrics['FP']} "
                f"FN={test_metrics['FN']} TN={test_metrics['TN']})"
            )
        fold_records.append(fold)
        heldout_curves[int(t)] = {
            "thr_by_k": {
                kk: fold["by_k"][kk]["val_calibration"]["threshold"]
                for kk in fold["by_k"]
            },
            "episodes": [
                {
                    "name": ep["episode"],
                    "human_first_sec": ep["human_first_sec"],
                    "starts": np.asarray(ep["starts"], dtype=np.float64),
                    "probs": np.asarray(ep["probs"], dtype=np.float32),
                }
                for ep in test_eps_list
            ],
        }

        del model, Xn, Xtr, Xva, Xte
        if device.type == "cuda":
            torch.cuda.empty_cache()

    torch.save(heldout_curves, out / "heldout_curves.pt")
    print(f"Saved per-episode held-out score curves -> {out / 'heldout_curves.pt'}")

    # Aggregate per k
    task_heldout_summary: dict[str, Any] = {}
    for k in args.ks:
        k_dir = tolerance_dir(out, k)
        per_task: list[dict[str, Any]] = []
        for fold in fold_records:
            row = fold["by_k"][str(k)]["heldout_at_val_thr"]
            val_cal = fold["by_k"][str(k)]["val_calibration"]
            per_task.append(
                {
                    "task": fold["held_out_task"],
                    "num_episodes": fold["n_test_episodes"],
                    "val_calibrated_threshold": val_cal["threshold"],
                    "val_f1_at_calibration": val_cal["f1"],
                    **row,
                }
            )
        macro_avg = {
            "f1": float(np.mean([r["f1"] for r in per_task])),
            "accuracy": float(np.mean([r["accuracy"] for r in per_task])),
            "precision": float(np.mean([r["precision"] for r in per_task])),
            "recall": float(np.mean([r["recall"] for r in per_task])),
            "n_tasks": len(per_task),
            "definition": "unweighted mean of per-task held-out metrics",
        }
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
            "threshold_rule": "per-fold best-F1 on validation episodes",
        }
        plot_best_f1_bars(
            [str(r["task"]) for r in per_task],
            [r["f1"] for r in per_task],
            [r["accuracy"] for r in per_task],
            [r["val_calibrated_threshold"] for r in per_task],
            k_dir / "task_heldout_f1_per_task.png",
            k=k,
            title=f"Task-heldout F1 / acc [{variant}] (val thr, k=±{k:g}s)",
            f1_legend="held-out F1",
        )
        (k_dir / "task_heldout.json").write_text(
            json.dumps(
                {
                    "tolerance_k_sec": k,
                    "threshold_calibration": "validation_only",
                    "variant": variant,
                    "mean_heldout": macro_avg,
                    "pooled_heldout": pooled_metrics,
                    "per_task": per_task,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        task_heldout_summary[str(k)] = {
            "mean_heldout": macro_avg,
            "pooled_heldout": pooled_metrics,
            "per_task": per_task,
            "output_dir": str(k_dir),
        }
        print(
            f"\nMEAN heldout (k=±{k:g}s, avg over {macro_avg['n_tasks']} tasks): "
            f"F1={macro_avg['f1']:.3f} acc={macro_avg['accuracy']:.3f}"
        )
        print(
            f"POOLED heldout (k=±{k:g}s): F1={pooled_metrics['f1']:.3f} "
            f"acc={pooled_metrics['accuracy']:.3f} "
            f"(TP={tp} FP={fp} FN={fn} TN={tn}) -> {k_dir}"
        )

    # ------------------ Stratified random split ------------------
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
        Xn, mean, std = norm_train(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
        Xte, yte = Xn[torch.from_numpy(te_mask)], y[torch.from_numpy(te_mask)]

        model = build_hidden_model(
            "single", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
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
            title_suffix=f"random split [{variant}]",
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

        val_logits = torch.logit(
            predict_batched(model, Xva, device, batch_size=args.batch_size).clamp(
                1e-6, 1 - 1e-6
            )
        )
        win_thr = float(
            best_f1_binary_metrics(val_logits, yva, thr_step=args.thr_step)["threshold"]
        )
        test_probs = predict_batched(model, Xte, device, batch_size=args.batch_size)
        win_metrics = binary_metrics(
            torch.logit(test_probs.clamp(1e-6, 1 - 1e-6)), yte, threshold=win_thr
        )
        (out / "random_split").mkdir(parents=True, exist_ok=True)
        plot_confusion(
            {kk: win_metrics[kk] for kk in ("tp", "fp", "fn", "tn")},
            {kk: win_metrics[kk] for kk in ("accuracy", "precision", "recall", "f1")},
            out / "random_split" / "window_confusion_matrix.png",
            f"Window-level test @ val-F1 thr={win_thr:g}",
        )

        by_k: dict[str, Any] = {}
        for k in args.ks:
            k_dir = tolerance_dir(out, k)
            val_sweep = [
                eval_at_threshold(
                    val_rows, threshold=thr, window_sec=window_sec, k=k, beta=args.f_beta
                )
                for thr in thresholds
            ]
            val_best = max(val_sweep, key=lambda r: r["fbeta"])
            thr = float(val_best["threshold"])
            test_at_val = eval_at_threshold(
                test_rows, threshold=thr, window_sec=window_sec, k=k, beta=args.f_beta
            )
            fps_split = fp_split_at_threshold(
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
            plot_confusion(
                {kk.lower(): test_at_val[kk] for kk in ("TP", "FP", "FN", "TN")},
                {kk: test_at_val[kk] for kk in ("accuracy", "precision", "recall", "f1")},
                k_dir / "episode_confusion_matrix.png",
                f"Episode test @ val-cal thr={thr:g}, k=±{k:g}s",
            )
            (k_dir / "random_split.json").write_text(
                json.dumps(
                    {
                        "tolerance_k_sec": k,
                        "threshold_calibration": "validation_only",
                        "variant": variant,
                        "val_calibration": val_best,
                        "test_at_val_threshold": test_at_val,
                        "fp_split": fps_split,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            by_k[str(k)] = {
                "val_calibration": val_best,
                "test_at_val_threshold": test_at_val,
                "fp_split": fps_split,
                "output_dir": str(k_dir),
            }
            print(
                f"  random-split k=±{k:g}s | val thr={thr:g} "
                f"-> test F1={test_at_val['f1']:.3f}"
            )

        torch.save(
            {
                "model_state": model.state_dict(),
                "arch": "single",
                "variant": variant,
                "hidden_dims": list(args.hidden),
                "dropout": args.dropout,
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
            "window_test_metrics": {
                kk: float(vv) if isinstance(vv, (float, int)) else vv
                for kk, vv in win_metrics.items()
            },
            "by_k": by_k,
        }
        (out / "random_split" / "results.json").write_text(
            json.dumps(random_split_summary, indent=2), encoding="utf-8"
        )

    # ------------------ Master config ------------------
    config = {
        "experiment_name": f"hidden_mlp_val_calibrated_1frame_{variant}",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out),
        "reference_episodes": {
            "source": str(REFS_JSON),
            "refs": refs,
            "excluded_from": ["train", "val", "test"],
        },
        "extra_feature": None
        if args.no_diff
        else {
            "name": "max_frame_diff_patches" if args.patch_diff else "max_frame_diff",
            "n_values": int(feat_shape[0]) - 1024,
            "source": str(diff_src),
            "minmax_normalized_to_0_1": bool(args.norm_diff),
            "minmax_stats": diff_norm_stats,
            "definition": (
                "max over ALL (reference frame, target frame) pairs of the L2 "
                "difference between raw agentview RGB frames in [0,1], "
                "normalized by sqrt(n_pixels); reference = the task's "
                "no-intervention SCS episode; constant across an episode's frames"
            ),
        },
        "architecture": {
            "arch": "single",
            "input_feature": "hidden_final (token-mean, 1024-D)"
            + (
                ""
                if args.no_diff
                else f" + max_frame_diff ({int(feat_shape[0]) - 1024})"
            ),
            "input_dim": int(feat_shape[0]),
            "hidden_layers": list(args.hidden),
            "dropout": args.dropout,
            "num_parameters": n_params,
        },
        "dataset": {
            "path": str(args.data),
            "mode": meta.get("mode"),
            "gaussian_sigma_sec": meta.get("gaussian_sigma_sec"),
            "n_samples": int(len(y)),
            "num_episodes": len(episode_names),
            "num_reference_episodes_dropped": n_dropped,
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "seed": args.seed,
            "early_stopping_metric": "val_f1",
            "feature_normalization": (
                "z-score from train split only; diff column(s) min-max scaled "
                "to [0,1] over all episodes and EXCLUDED from the z-score"
                if n_diff_cols
                else "z-score from train split only (incl. diff column)"
            ),
        },
        "inference": {
            "threshold_sweep_on": "validation",
            "online_calibration": False,
            "thr_step": args.thr_step,
            "timing_tolerances_k_sec": list(args.ks),
            "per_fold_threshold": True,
        },
        "results_summary": {
            "task_heldout": task_heldout_summary,
            "random_split": {
                k: {
                    "val_threshold": random_split_summary["by_k"][k]["val_calibration"][
                        "threshold"
                    ],
                    "test_f1": random_split_summary["by_k"][k]["test_at_val_threshold"]["f1"],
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


if __name__ == "__main__":
    main()
