#!/usr/bin/env python3
"""Windowed Hidden-MLP with per-second temporal pooling + val-only threshold.

Variant of ``run_hidden_val_calibrated.py`` for the **windowed** DebounceV2
dataset (5 s @ 3 Hz → T=15 steps): instead of feeding all 15 token-pooled
steps (15 × 1024 = 15360-D), the three steps inside each second are averaged,
reducing the input to **5 × 1024 = 5120-D**.

Protocol (identical to the val-calibrated series — no online calibration):

1. Leave-one-task-out (and stratified random-split):
   * train on train episodes; early-stop on val window F1
   * **sweep score threshold on validation episodes only** (episode timing F1)
   * evaluate held-out / test episodes at that fixed threshold (no test retuning)
2. Post-intervention window truncation applies to **training data only**.
   Validation / held-out / test scoring uses full-video windows (a dedicated
   inference cache built here, no truncation).
3. Output layout mirrors ``experiments/HiddenMLP/val_calibrated_*_soft``::

    experiments/HiddenMLP/val_calibrated_win5s_pool1s/
      experiment_config.json
      task_heldout_folds.json
      log/
      random_split/
      tolerance_0.5s/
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
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.robot_mlp import best_f1_binary_metrics, binary_metrics
from intervention_mlp.Model.run_hidden_val_calibrated import (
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
from intervention_mlp.Utility.build_intervention_dataset import (
    build_window_indices_for_run,
    collect_intervention_times,
    load_hidden_series,
    load_state_series,
)
from intervention_mlp.Utility.features import apply_feature_norm, normalize_train_stats

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_binary_label"
    / "libero10v2_debounce_fps3_win5s_15states_slide1s_with_hidden.pt"
)
DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "HiddenMLP" / "val_calibrated_win5s_pool1s"


def pool_suffix(pool_steps: int, fps: float) -> str:
    """Cache/dir suffix for a temporal pooling factor."""
    if pool_steps == 1:
        return "nopool"
    if pool_steps == int(round(fps)):
        return "pool1s"
    return f"pool{pool_steps}steps"


def pool_per_second(h_pool: torch.Tensor, steps_per_sec: int) -> torch.Tensor:
    """(N, T, D) token-pooled windows → per-second mean → (N, T/steps · D)."""
    n, t, d = h_pool.shape
    if t % steps_per_sec:
        raise ValueError(f"T={t} not divisible by steps_per_sec={steps_per_sec}")
    n_sec = t // steps_per_sec
    pooled = h_pool.reshape(n, n_sec, steps_per_sec, d).mean(dim=2)
    return pooled.reshape(n, n_sec * d).float()


def build_or_load_windowed_full_inference(
    meta: dict[str, Any],
    cache_path: Path,
    *,
    steps_per_sec: int,
    force: bool = False,
) -> dict[str, Any]:
    """Full-video windowed features for inference (no post-intervention cut).

    Same windowing grid as the training bundle (start-aligned, ``stride_sec``),
    but intervened runs are NOT truncated at the last intervention. Features
    are token-mean → per-second mean → flat (n_sec · hidden_dim).
    """
    cache_path = Path(cache_path)
    if cache_path.is_file() and not force:
        bundle = torch.load(cache_path, weights_only=False)
        if bundle.get("meta", {}).get("mask_post_intervention") is False:
            print(
                f"Loaded full-inference bundle -> {cache_path} "
                f"({len(bundle['H_flat'])} windows)"
            )
            return bundle
        print(f"Cache {cache_path} is masked; rebuilding full-inference bundle...")

    source_dir = Path(meta["source_dir"])
    episode_names = list(meta["episode_names"])
    fps = float(meta["fps"])
    window_sec = float(meta["window_sec"])
    start_sec = float(meta.get("start_sec") or 0.0)
    stride_sec = float(meta.get("stride_sec") or 1.0)
    state_dim = int(meta.get("state_dim") or 8)
    log_steps_per_sec = float(meta.get("steps_per_sec") or fps)

    print(
        f"Building full-video windowed inference features for "
        f"{len(episode_names)} episodes (no post-intervention truncation)..."
    )
    feats: list[np.ndarray] = []
    episode_id: list[str] = []
    window_start: list[float] = []
    for name in episode_names:
        run_dir = source_dir / name
        _, times = load_state_series(
            run_dir / "log.json", state_dim=state_dim, steps_per_sec=log_steps_per_sec
        )
        hidden = load_hidden_series(run_dir / "hidden.npz", expected_T=len(times))
        # Empty intervention list → slide across the whole video (no truncation).
        idx_windows, _, starts = build_window_indices_for_run(
            times,
            [],
            fps=fps,
            window_sec=window_sec,
            start_sec=start_sec,
            stride_sec=stride_sec,
        )
        token_mean = hidden.astype(np.float32).mean(axis=1)  # (T, hidden_dim)
        for idxs, start in zip(idx_windows, starts):
            win = token_mean[idxs]  # (n_steps, hidden_dim)
            n_sec = win.shape[0] // steps_per_sec
            pooled = win.reshape(n_sec, steps_per_sec, -1).mean(axis=1)
            feats.append(pooled.reshape(-1))
            episode_id.append(name)
            window_start.append(float(start))

    bundle = {
        "H_flat": torch.from_numpy(np.stack(feats)).float(),
        "meta": {
            "source_dir": str(source_dir),
            "episode_names": episode_names,
            "episode_id": episode_id,
            "window_start_sec": window_start,
            "window_sec": window_sec,
            "fps": fps,
            "start_sec": start_sec,
            "stride_sec": stride_sec,
            "pool_steps_per_sec": steps_per_sec,
            "mask_post_intervention": False,
        },
    }
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, cache_path)
    print(
        f"Wrote full-inference bundle -> {cache_path} "
        f"({len(feats)} windows, {len(episode_names)} episodes)"
    )
    return bundle


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--pool-steps",
        type=int,
        default=0,
        help=(
            "Consecutive steps averaged into one pooled step (0 = one second's "
            "worth, i.e. round(fps); 1 = no temporal pooling)."
        ),
    )
    p.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.2, help="Random-split test frac.")
    p.add_argument("--epochs", type=int, default=20)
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
            "Full-video windowed feature cache for inference (no truncation). "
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
        help="F_β for validation threshold calibration (β=1 → F1).",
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

    bundle = torch.load(args.data, weights_only=False)
    meta = bundle["meta"]
    fps = float(meta["fps"])
    steps_per_sec = args.pool_steps or int(round(fps * 1.0))
    suffix = pool_suffix(steps_per_sec, fps)

    out = args.output_dir or (
        REPO_ROOT / "experiments" / "HiddenMLP" / f"val_calibrated_win5s_{suffix}"
    )
    out.mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(exist_ok=True)

    feats = pool_per_second(bundle["H_pool"].float(), steps_per_sec)
    feat_shape = (int(feats.shape[1]),)
    y: torch.Tensor = bundle["y"].float()
    episode_names_all: list[str] = list(meta["episode_names"])
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_task: list[int] = list(meta["episode_task"])
    ep_task = dict(zip(episode_names_all, episode_task))
    episode_names = episode_names_all

    n_steps = int(meta["samples_per_window"])
    n_sec = n_steps // steps_per_sec
    print(
        f"Per-second pooling: T={n_steps} @ {fps:g} Hz -> {n_sec} pooled steps "
        f"| input dim {feats.shape[1]} (vs {n_steps * int(meta['hidden_dim'])} unpooled)"
    )

    # Full-video windowed features for val/heldout/test scoring.
    inf_cache = args.inference_data or Path(str(args.data)).with_name(
        Path(args.data).stem + f"_full_inference_{suffix}.pt"
    )
    inf_bundle = build_or_load_windowed_full_inference(
        meta, inf_cache, steps_per_sec=steps_per_sec, force=args.rebuild_inference_data
    )
    feats_inf = inf_bundle["H_flat"].float()
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(
        inf_bundle["meta"]["window_start_sec"], dtype=np.float64
    )
    print(
        f"Inference scoring: FULL VIDEO "
        f"({len(feats_inf)} windows vs {len(feats)} train windows)"
    )

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    tasks = sorted(set(episode_task))
    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    print(f"Device: {device} | arch={suffix}_flat | out={out}")
    print(f"Tasks: {tasks} | episodes: {len(episode_names)} | samples: {len(y)}")
    print(
        f"Threshold calibration: VALIDATION only, maximize F_β (β={args.f_beta:g})"
        + (" [=F1]" if abs(args.f_beta - 1.0) < 1e-12 else " [recall-weighted]")
    )

    probe = build_hidden_model(
        "flat", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
    )
    n_params = int(sum(p.numel() for p in probe.parameters()))
    del probe

    # ------------------ Leave-one-task-out ------------------
    fold_records: list[dict[str, Any]] = []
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
            "flat", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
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
            title_suffix=f"held-out task {t} [val-calibrated, {suffix}]",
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
                f"Task-heldout F1 / acc, per-second pooled "
                f"(val thr = max F_β, β={args.f_beta:g}, k=±{k:g}s)"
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
            "flat", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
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
            title_suffix=f"random split [val-calibrated, {suffix}]",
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
            val_sweep = [
                eval_at_threshold(
                    val_rows, threshold=thr, window_sec=window_sec, k=k, beta=args.f_beta
                )
                for thr in thresholds
            ]
            val_best = max(val_sweep, key=lambda r: r["fbeta"])
            thr = float(val_best["threshold"])
            test_sweep = [
                eval_at_threshold(
                    test_rows, threshold=t, window_sec=window_sec, k=k, beta=args.f_beta
                )
                for t in thresholds
            ]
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
            fp_total = (
                fps_split["fp_no_human"] + fps_split["fp_early"] + fps_split["fp_late"]
            )
            plot_confusion_fp_split(
                fps_split,
                {
                    "accuracy": (fps_split["tp"] + fps_split["tn"])
                    / max(fps_split["tp"] + fps_split["tn"] + fps_split["fn"] + fp_total, 1),
                    "precision": fps_split["tp"] / (fps_split["tp"] + fp_total)
                    if (fps_split["tp"] + fp_total)
                    else 0.0,
                    "recall": fps_split["tp"] / (fps_split["tp"] + fps_split["fn"])
                    if (fps_split["tp"] + fps_split["fn"])
                    else 0.0,
                    "f1": f1_from_counts(fps_split["tp"], fp_total, fps_split["fn"]),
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
                        "fp_split": fps_split,
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            by_k[str(k)] = {
                "val_calibration": val_best,
                "val_sweep": val_sweep,
                "test_at_val_threshold": test_at_val,
                "fp_split": fps_split,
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
                "arch": f"{suffix}_flat",
                "hidden_dims": list(args.hidden),
                "dropout": args.dropout,
                "feat_shape": list(feat_shape),
                "feature_mean": mean.cpu(),
                "feature_std": std.cpu(),
                "window_sec": window_sec,
                "pool_steps_per_sec": steps_per_sec,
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

    # ------------------ Master config JSON ------------------
    config = {
        "experiment_name": f"hidden_mlp_val_calibrated_{suffix}",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out),
        "architecture": {
            "arch": f"{suffix}_flat",
            "input_feature": (
                "H_pool (token-mean hidden_final windows) averaged per second: "
                f"(T={n_steps}, D={meta['hidden_dim']}) -> ({n_sec}, {meta['hidden_dim']}) -> flat"
            ),
            "temporal_pooling": (
                "none (raw steps)"
                if steps_per_sec == 1
                else f"mean over each {steps_per_sec} consecutive steps"
            ),
            "input_shape_per_sample": list(feat_shape),
            "input_dim": int(feat_shape[0]),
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
            "mode": "windowed_binary",
            "label_mode": "hard",
            "label_rule": meta.get("label_rule"),
            "n_samples": int(len(y)),
            "feature_dim": int(feat_shape[0]),
            "n_tokens": meta.get("n_tokens"),
            "hidden_dim": meta.get("hidden_dim"),
            "window_sec": window_sec,
            "samples_per_window": meta.get("samples_per_window"),
            "pooled_steps_per_window": n_sec,
            "fps_or_steps_per_sec": meta.get("steps_per_sec") or meta.get("fps"),
            "annotation_streams": list(streams),
            "num_episodes": meta.get("num_episodes"),
            "num_tasks": meta.get("num_tasks"),
            "y_mean": float(y.mean()),
            "hard_pos_y_ge_0.5": int((y >= 0.5).sum()),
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
            "loss": "BCEWithLogitsLoss + pos_weight",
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
            "online_calibration": False,
            "predicted_time": "first window with score >= thr (end = start + window_sec)",
            "timing_tolerances_k_sec": list(args.ks),
            "per_fold_threshold": True,
            "score_full_episode": True,
            "post_intervention_mask": "training_data_only",
            "inference_feature_cache": str(inf_cache),
            "notes": (
                "No online calibration: one threshold per fold, swept on that "
                "fold's validation episodes only and frozen before touching the "
                "held-out task / test episodes (no test leakage). Training "
                "windows keep the builder's post-intervention truncation; "
                "inference windows cover the full video."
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
    (out / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (out / "task_heldout_folds.json").write_text(
        json.dumps(fold_records, indent=2, default=lambda o: None), encoding="utf-8"
    )

    print(f"\nAll results saved under {out}")
    print("  experiment_config.json")
    print("  tolerance_<k>s/   (task-heldout + random-split plots/json per k)")
    print("  log/  random_split/  task_heldout_folds.json")


if __name__ == "__main__":
    main()
