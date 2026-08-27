#!/usr/bin/env python3
"""Hidden-MLP + **functional conformal prediction** (SAFE-style) thresholds.

Protocol
--------
1. Train the intervene-score MLP as usual (leave-one-task-out + optional random split).
2. On **successful** (no-intervention) **validation** episodes, fit a one-sided
   functional CP band ``δ_t = μ_t + q_α · σ_t`` (Xu / SAFE).
3. Sweep significance ``α`` on the **validation** set; pick ``α*`` that maximizes
   balanced accuracy ``(TPR + TNR) / 2`` (SAFE Fig. 9 objective).
4. Evaluate held-out / test at the fixed ``α*`` (no test retuning of α).

Detection: first time ``s_t > δ_t``. Episode metrics follow SAFE (binary detect /
no-detect); timing F1 at tolerances ``k`` is reported as a secondary view.

Default layout::

    experiments/HiddenMLP/functional_cp_1frame_soft/
      experiment_config.json
      task_heldout_folds.json
      log/
      random_split/
      task_heldout/          # pooled LOO plots (SAFE metrics vs α, CMs, …)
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
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.task_heldout_robot import plot_best_f1_bars, save_epoch_metrics
from intervention_mlp.Model.train_eval_robot import (
    f1_from_counts,
    plot_confusion,
    stratified_episode_split,
    timed_label,
    train_model,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.features import load_hidden_features, normalize_train_stats
from intervention_mlp.Utility.functional_cp import (
    build_time_grid,
    detection_metrics,
    episode_cp_label,
    first_exceedance_time,
    fit_functional_cp_band,
    relative_detection_times,
)

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "functional_cp_1frame_soft"
)


@torch.no_grad()
def predict_batched(model, X, device, batch_size=256):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True)
        outs.append(torch.sigmoid(model(xb)).cpu())
    return torch.cat(outs, dim=0)


def episode_curves(
    names: list[str],
    *,
    episode_ids: np.ndarray,
    window_start: np.ndarray,
    probs_all: np.ndarray,
    human_first: dict[str, float | None],
    ep_task: dict[str, int] | None = None,
) -> list[dict[str, Any]]:
    """One row per episode with sorted (time, score) curves."""
    rows: list[dict[str, Any]] = []
    for name in names:
        idx = np.where(episode_ids == name)[0]
        order = np.argsort(window_start[idx])
        times = window_start[idx][order].astype(np.float64)
        scores = probs_all[idx][order].astype(np.float64)
        row: dict[str, Any] = {
            "episode": name,
            "human_first_sec": human_first[name],
            "times": times,
            "scores": scores,
            "duration_sec": float(times[-1]) if len(times) else 0.0,
        }
        if ep_task is not None:
            row["task"] = int(ep_task[name])
        rows.append(row)
    return rows


def eval_cp_episodes(
    episodes: list[dict[str, Any]],
    band,
    *,
    k: float | None = None,
) -> dict[str, Any]:
    """SAFE binary detection metrics (+ optional timing-F1 at tolerance k)."""
    labels: list[str] = []
    detect_times: list[float | None] = []
    timed_counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for ep in episodes:
        det = first_exceedance_time(ep["times"], ep["scores"], band)
        detect_times.append(det)
        labels.append(
            episode_cp_label(human_t=ep["human_first_sec"], detect_t=det)
        )
        if k is not None:
            timed_counts[
                timed_label(human_t=ep["human_first_sec"], model_t=det, k=k)
            ] += 1
    out = detection_metrics(labels)
    out["t_det"] = relative_detection_times(
        detect_times=detect_times,
        durations=[ep["duration_sec"] for ep in episodes],
        human_times=[ep["human_first_sec"] for ep in episodes],
    )
    out["alpha"] = float(band.alpha)
    out["n_calibration"] = int(band.n_calibration)
    out["q"] = float(band.q)
    if k is not None:
        tp, fp, fn, tn = (
            timed_counts["TP"],
            timed_counts["FP"],
            timed_counts["FN"],
            timed_counts["TN"],
        )
        out["timing_k_sec"] = k
        out["timing_TP"] = tp
        out["timing_FP"] = fp
        out["timing_FN"] = fn
        out["timing_TN"] = tn
        out["timing_precision"] = tp / (tp + fp) if (tp + fp) else 0.0
        out["timing_recall"] = tp / (tp + fn) if (tp + fn) else 0.0
        out["timing_f1"] = f1_from_counts(tp, fp, fn)
        out["timing_accuracy"] = (tp + tn) / max(tp + fp + fn + tn, 1)
    return out


def sweep_alpha_on_val(
    val_eps: list[dict[str, Any]],
    *,
    alphas: list[float],
    fps: float,
    grid: np.ndarray | None = None,
    objective: str = "bal_acc",
    k: float | None = None,
) -> tuple[list[dict[str, Any]], float, Any]:
    """Fit CP on val successes for each α; pick α* on validation only.

    ``objective``:
      * ``bal_acc`` — SAFE (TPR+TNR)/2
      * ``timing_f1`` — episode timing F1 at tolerance ``k`` (mirrors thr sweep)
    """
    if objective not in ("bal_acc", "timing_f1"):
        raise ValueError(f"unknown objective {objective!r}")
    if objective == "timing_f1" and k is None:
        raise ValueError("timing_f1 objective requires k")
    success = [ep for ep in val_eps if ep["human_first_sec"] is None]
    if len(success) < 2:
        raise RuntimeError(
            f"need ≥2 successful val episodes for functional CP, got {len(success)}"
        )
    if grid is None:
        grid = build_time_grid(
            [ep["times"] for ep in val_eps],
            fps=fps,
        )
    sweep: list[dict[str, Any]] = []
    best_alpha = alphas[0]
    best_score = -1.0
    best_band = None
    for a in alphas:
        band = fit_functional_cp_band(
            [ep["times"] for ep in success],
            [ep["scores"] for ep in success],
            alpha=a,
            grid=grid,
            fps=fps,
        )
        m = eval_cp_episodes(val_eps, band, k=k if objective == "timing_f1" else None)
        sweep.append(m)
        score = float(m["timing_f1"] if objective == "timing_f1" else m["bal_acc"])
        if score > best_score + 1e-12 or (
            abs(score - best_score) <= 1e-12 and a < best_alpha
        ):
            best_score = score
            best_alpha = float(a)
            best_band = band
    assert best_band is not None
    return sweep, best_alpha, best_band


def tolerance_dir(out: _Path, k: float) -> _Path:
    d = out / f"tolerance_{k:g}s"
    d.mkdir(parents=True, exist_ok=True)
    return d


def detection_f1_acc(m: dict[str, Any]) -> tuple[float, float]:
    """Binary-detect F1 / accuracy from SAFE TP/FP/FN/TN counts."""
    tp, fp, fn, tn = int(m["TP"]), int(m["FP"]), int(m["FN"]), int(m["TN"])
    return f1_from_counts(tp, fp, fn), (tp + tn) / max(tp + fp + fn + tn, 1)


def plot_metrics_vs_alpha(
    alphas: list[float],
    sweep: list[dict[str, Any]],
    path,
    *,
    title: str,
    selected_alpha: float | None = None,
) -> None:
    """SAFE Fig. 9 style: TNR / TPR / Bal-acc vs α."""
    tnr = [m["tnr"] for m in sweep]
    tpr = [m["tpr"] for m in sweep]
    bal = [m["bal_acc"] for m in sweep]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.6), sharex=True)
    series = [
        (axes[0], tnr, "TNR", "True negative rate"),
        (axes[1], tpr, "TPR", "True positive rate"),
        (axes[2], bal, "Bal-acc", "Balanced accuracy"),
    ]
    for ax, ys, ylab, subt in series:
        ax.plot(alphas, ys, marker="o", lw=1.8, ms=5, color="#1f4e79")
        ax.set_xlabel("α (significance)")
        ax.set_ylabel(ylab)
        ax.set_title(subt)
        ax.set_ylim(-0.02, 1.02)
        ax.grid(True, alpha=0.3)
        if ylab == "TNR":
            ax.plot(
                alphas,
                [1.0 - a for a in alphas],
                ls="--",
                color="gray",
                lw=1.2,
                label="1 − α (nominal)",
            )
            ax.legend(fontsize=8, loc="best")
        if selected_alpha is not None:
            ax.axvline(selected_alpha, color="#c45c26", ls=":", lw=1.4, label=f"α*={selected_alpha:g}")
            if ylab != "TNR":
                ax.legend(fontsize=8, loc="best")
    fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_band_overlay(
    success_eps: list[dict[str, Any]],
    fail_eps: list[dict[str, Any]],
    band,
    path,
    *,
    title: str,
    max_curves: int = 12,
) -> None:
    """Visualize μ± band and a few success/fail score curves."""
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.fill_between(
        band.grid_sec,
        np.full_like(band.upper, -0.02),
        band.upper,
        color="#9ecae1",
        alpha=0.45,
        label=f"CP band Cα (α={band.alpha:g})",
    )
    ax.plot(band.grid_sec, band.mu, color="#08519c", lw=1.5, label="μ_t (success)")
    ax.plot(band.grid_sec, band.upper, color="#08519c", lw=1.2, ls="--", label="δ_t = upper")
    rng = np.random.default_rng(0)
    for ep in success_eps[:max_curves]:
        ax.plot(ep["times"], ep["scores"], color="#2ca02c", alpha=0.35, lw=0.9)
    fail_show = fail_eps
    if len(fail_show) > max_curves:
        idx = rng.choice(len(fail_show), size=max_curves, replace=False)
        fail_show = [fail_eps[i] for i in idx]
    for ep in fail_show:
        ax.plot(ep["times"], ep["scores"], color="#d62728", alpha=0.45, lw=1.0)
    ax.set_xlabel("time (s)")
    ax.set_ylabel("intervene score s_t")
    ax.set_ylim(-0.02, 1.05)
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_bal_acc_bars(
    labels: list[str],
    bal_accs: list[float],
    alphas: list[float],
    path,
    *,
    title: str,
) -> None:
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(labels)), 4))
    x = np.arange(len(labels))
    bars = ax.bar(x, bal_accs, color="#4c78a8", edgecolor="white")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=45, ha="right")
    ax.set_ylabel("Balanced accuracy")
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    for b, a, v in zip(bars, alphas, bal_accs):
        ax.text(
            b.get_x() + b.get_width() / 2,
            min(v + 0.03, 1.02),
            f"α*={a:g}\n{v:.2f}",
            ha="center",
            va="bottom",
            fontsize=7,
        )
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=_Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=_Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--arch", choices=("structured", "flat", "pool_flat", "single"), default="single")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5],
        help="Significance levels to sweep (α* chosen on validation bal-acc).",
    )
    p.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0],
                   help="Timing tolerances: for each k, α* maximizes val timing F1 (like thr sweep).")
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
    p.add_argument("--thr-step", type=float, default=0.02, help="Window early-stop thr step.")
    p.add_argument("--skip-random-split", action="store_true")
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

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(exist_ok=True)
    held_dir = out / "task_heldout"
    held_dir.mkdir(exist_ok=True)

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
    fps = float(meta.get("steps_per_sec") or meta.get("fps") or 3.0)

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
    alphas = [float(a) for a in args.alphas]
    print(f"Device: {device} | arch={args.arch} | out={out}")
    print(f"Tasks: {tasks} | episodes: {len(episode_names)} | α grid: {alphas}")
    print("α selection: VALIDATION bal-acc only (held-out/test use fixed α*)")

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
    # For pooled val α-sweep diagnostic: accumulate per-α counts on val.
    pooled_val_by_alpha: dict[float, dict[str, int]] = {
        a: {"TP": 0, "TN": 0, "FP": 0, "FN": 0} for a in alphas
    }
    pooled_held_by_alpha: dict[float, dict[str, int]] = {
        a: {"TP": 0, "TN": 0, "FP": 0, "FN": 0} for a in alphas
    }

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
        n_succ_va = sum(1 for n in va_set if not has_intervention[n])
        print(
            f"\n=== Hold out task {t} === train {int(tr_mask.sum())} "
            f"(val {int(va_mask.sum())}, succ_eps={n_succ_va}) | "
            f"test eps {len(test_eps)}"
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
            title_suffix=f"held-out task {t} [functional CP]",
        )

        probs_all = predict_batched(model, Xn, device, batch_size=args.batch_size).numpy()
        val_rows = episode_curves(
            sorted(va_set),
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )
        test_rows = episode_curves(
            test_eps,
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
            ep_task=ep_task,
        )
        grid = build_time_grid(
            [ep["times"] for ep in val_rows + test_rows],
            fps=fps,
        )
        val_sweep, alpha_star, band_star = sweep_alpha_on_val(
            val_rows, alphas=alphas, fps=fps, grid=grid, objective="bal_acc"
        )
        held_at_star = eval_cp_episodes(test_rows, band_star)

        # Per-k: α* = argmax val timing-F1 (mirrors constant-threshold protocol).
        by_k: dict[str, Any] = {}
        success_val = [ep for ep in val_rows if ep["human_first_sec"] is None]
        for k in args.ks:
            val_k_sweep, a_k, band_k = sweep_alpha_on_val(
                val_rows,
                alphas=alphas,
                fps=fps,
                grid=grid,
                objective="timing_f1",
                k=k,
            )
            held_k = eval_cp_episodes(test_rows, band_k, k=k)
            val_best = next(m for m in val_k_sweep if abs(m["alpha"] - a_k) < 1e-12)
            by_k[str(k)] = {
                "alpha_star": a_k,
                "val_calibration": {
                    "alpha": a_k,
                    "timing_f1": val_best["timing_f1"],
                    "timing_accuracy": val_best["timing_accuracy"],
                    "timing_TP": val_best["timing_TP"],
                    "timing_FP": val_best["timing_FP"],
                    "timing_FN": val_best["timing_FN"],
                    "timing_TN": val_best["timing_TN"],
                },
                "heldout_at_val_alpha": {
                    "alpha": a_k,
                    "f1": held_k["timing_f1"],
                    "accuracy": held_k["timing_accuracy"],
                    "precision": held_k["timing_precision"],
                    "recall": held_k["timing_recall"],
                    "TP": held_k["timing_TP"],
                    "FP": held_k["timing_FP"],
                    "FN": held_k["timing_FN"],
                    "TN": held_k["timing_TN"],
                    "bal_acc": held_k["bal_acc"],
                    "tpr": held_k["tpr"],
                    "tnr": held_k["tnr"],
                },
            }
            print(
                f"  k=±{k:g}s | val-best timing F1={val_best['timing_f1']:.3f} "
                f"@ α*={a_k:g} -> heldout F1={held_k['timing_f1']:.3f} "
                f"acc={held_k['timing_accuracy']:.3f}"
            )

        # Full α sweeps for pooling / Fig-9 style plots.
        held_sweep: list[dict[str, Any]] = []
        for a, vm in zip(alphas, val_sweep):
            for key in ("TP", "TN", "FP", "FN"):
                pooled_val_by_alpha[a][key] += int(vm[key])
            band_a = fit_functional_cp_band(
                [ep["times"] for ep in success_val],
                [ep["scores"] for ep in success_val],
                alpha=a,
                grid=grid,
                fps=fps,
            )
            hm = eval_cp_episodes(test_rows, band_a)
            held_sweep.append(hm)
            for key in ("TP", "TN", "FP", "FN"):
                pooled_held_by_alpha[a][key] += int(hm[key])

        fold_dir = held_dir / f"task{t}"
        fold_dir.mkdir(parents=True, exist_ok=True)
        plot_metrics_vs_alpha(
            alphas,
            val_sweep,
            fold_dir / "val_metrics_vs_alpha.png",
            title=f"Val metrics vs α (hold out task {t})",
            selected_alpha=alpha_star,
        )
        plot_metrics_vs_alpha(
            alphas,
            held_sweep,
            fold_dir / "heldout_metrics_vs_alpha_diag.png",
            title=f"Held-out metrics vs α — diagnostic only (task {t})",
            selected_alpha=alpha_star,
        )
        plot_band_overlay(
            success_val,
            [ep for ep in val_rows if ep["human_first_sec"] is not None],
            band_star,
            fold_dir / "val_cp_band.png",
            title=f"Val CP band α*={alpha_star:g} (hold out task {t})",
        )

        fold = {
            "held_out_task": int(t),
            "n_train_windows": int(tr_mask.sum()),
            "n_val_windows": int(va_mask.sum()),
            "n_test_windows": int(te_mask.sum()),
            "n_test_episodes": len(test_eps),
            "n_val_success_episodes": len(success_val),
            "alpha_star_bal_acc": alpha_star,
            "alpha_star": alpha_star,  # SAFE / Fig-9 selection
            "val_sweep": val_sweep,
            "heldout_sweep_diagnostic": held_sweep,
            "heldout_at_alpha_star": held_at_star,
            "by_k": by_k,
            "band": {
                "alpha": band_star.alpha,
                "q": band_star.q,
                "n_calibration": band_star.n_calibration,
                "grid_sec": band_star.grid_sec.tolist(),
                "upper": band_star.upper.tolist(),
                "mu": band_star.mu.tolist(),
            },
        }
        fold_records.append(fold)
        print(
            f"  α*(bal-acc)={alpha_star:g} "
            f"(val bal-acc={val_sweep[alphas.index(alpha_star)]['bal_acc']:.3f}) "
            f"-> heldout bal-acc={held_at_star['bal_acc']:.3f} "
            f"TPR={held_at_star['tpr']:.3f} TNR={held_at_star['tnr']:.3f} "
            f"(TP={held_at_star['TP']} FP={held_at_star['FP']} "
            f"FN={held_at_star['FN']} TN={held_at_star['TN']})"
        )

        del model, Xn, Xtr, Xva, Xte
        if device.type == "cuda":
            torch.cuda.empty_cache()
    def _from_counts(c: dict[str, int]) -> dict[str, float | int]:
        tp, tn, fp, fn = c["TP"], c["TN"], c["FP"], c["FN"]
        tpr = tp / (tp + fn) if (tp + fn) else 0.0
        tnr = tn / (tn + fp) if (tn + fp) else 0.0
        return {
            **c,
            "tpr": tpr,
            "tnr": tnr,
            "fpr": fp / (fp + tn) if (fp + tn) else 0.0,
            "bal_acc": 0.5 * (tpr + tnr),
            "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
        }

    pooled_val_sweep = [_from_counts(pooled_val_by_alpha[a]) | {"alpha": a} for a in alphas]
    pooled_held_sweep = [_from_counts(pooled_held_by_alpha[a]) | {"alpha": a} for a in alphas]
    # Global α* from pooled validation bal-acc (tie → smaller α). Also report per-fold α*.
    best_bal = -1.0
    pooled_alpha_star = alphas[0]
    for a in alphas:
        bal = float(_from_counts(pooled_val_by_alpha[a])["bal_acc"])
        if bal > best_bal + 1e-12 or (abs(bal - best_bal) <= 1e-12 and a < pooled_alpha_star):
            best_bal = bal
            pooled_alpha_star = a

    plot_metrics_vs_alpha(
        alphas,
        pooled_val_sweep,
        held_dir / "pooled_val_metrics_vs_alpha.png",
        title="Pooled val metrics vs α (all LOO folds)",
        selected_alpha=pooled_alpha_star,
    )
    plot_metrics_vs_alpha(
        alphas,
        pooled_held_sweep,
        held_dir / "pooled_heldout_metrics_vs_alpha_diag.png",
        title="Pooled held-out metrics vs α — diagnostic only",
        selected_alpha=pooled_alpha_star,
    )

    # Per-fold α* evaluation (primary protocol).
    per_task = []
    pooled_star = {"TP": 0, "TN": 0, "FP": 0, "FN": 0}
    for fold in fold_records:
        m = fold["heldout_at_alpha_star"]
        per_task.append(
            {
                "task": fold["held_out_task"],
                "num_episodes": fold["n_test_episodes"],
                "alpha_star": fold["alpha_star"],
                **{k: m[k] for k in ("TP", "TN", "FP", "FN", "tpr", "tnr", "bal_acc", "accuracy", "t_det")},
            }
        )
        for key in pooled_star:
            pooled_star[key] += int(m[key])
    pooled_star_metrics = _from_counts(pooled_star)
    pooled_star_metrics["alpha_selection"] = "per_fold_val_bal_acc"
    pooled_at_global = _from_counts(pooled_held_by_alpha[pooled_alpha_star])
    pooled_at_global["alpha_star_pooled_val"] = pooled_alpha_star

    plot_bal_acc_bars(
        [str(r["task"]) for r in per_task],
        [r["bal_acc"] for r in per_task],
        [r["alpha_star"] for r in per_task],
        held_dir / "task_heldout_bal_acc_per_task.png",
        title="Held-out bal-acc @ per-fold α* (val bal-acc)",
    )
    # SAFE binary-detect F1 / accuracy @ val bal-acc α* (same layout as thr bars).
    det_f1s, det_accs, det_alphas = [], [], []
    for r in per_task:
        f1, acc = detection_f1_acc(
            {k: r[k] for k in ("TP", "FP", "FN", "TN")}
        )
        det_f1s.append(f1)
        det_accs.append(acc)
        det_alphas.append(r["alpha_star"])
        r["f1"] = f1
    plot_best_f1_bars(
        [str(r["task"]) for r in per_task],
        det_f1s,
        det_accs,
        det_alphas,
        held_dir / "task_heldout_f1_per_task.png",
        k=0.0,
        param_name="α",
        title="Task-heldout: detect F1 & accuracy @ val-selected α* (SAFE binary)",
        f1_legend="detect F1 @ α*",
        acc_legend="accuracy @ α*",
    )
    plot_confusion(
        {k.lower(): int(pooled_star[k]) for k in ("TP", "FP", "FN", "TN")},
        {
            "accuracy": float(pooled_star_metrics["accuracy"]),
            "precision": (
                pooled_star["TP"] / (pooled_star["TP"] + pooled_star["FP"])
                if (pooled_star["TP"] + pooled_star["FP"])
                else 0.0
            ),
            "recall": float(pooled_star_metrics["tpr"]),
            "f1": f1_from_counts(
                pooled_star["TP"], pooled_star["FP"], pooled_star["FN"]
            ),
        },
        held_dir / "pooled_heldout_confusion.png",
        "Pooled held-out @ per-fold α* (SAFE detect)",
    )

    # Timing-F1 protocol (mirrors constant-threshold bars): α* from val per k.
    task_heldout_timing_summary: dict[str, Any] = {}
    for k in args.ks:
        k_dir = tolerance_dir(out, k)
        per_task_k: list[dict[str, Any]] = []
        pooled_k = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for fold in fold_records:
            row = fold["by_k"][str(k)]["heldout_at_val_alpha"]
            val_cal = fold["by_k"][str(k)]["val_calibration"]
            per_task_k.append(
                {
                    "task": fold["held_out_task"],
                    "num_episodes": fold["n_test_episodes"],
                    "alpha_star": fold["by_k"][str(k)]["alpha_star"],
                    "val_f1_at_calibration": val_cal["timing_f1"],
                    **row,
                }
            )
            for key in pooled_k:
                pooled_k[key] += int(row[key])
        tp, fp, fn, tn = pooled_k["TP"], pooled_k["FP"], pooled_k["FN"], pooled_k["TN"]
        pooled_metrics_k = {
            **pooled_k,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "f1": f1_from_counts(tp, fp, fn),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "alpha_selection": "per-fold best timing-F1 on validation episodes",
        }
        plot_best_f1_bars(
            [str(r["task"]) for r in per_task_k],
            [r["f1"] for r in per_task_k],
            [r["accuracy"] for r in per_task_k],
            [r["alpha_star"] for r in per_task_k],
            k_dir / "task_heldout_f1_per_task.png",
            k=k,
            param_name="α",
            title=(
                f"Task-heldout: timing F1 & accuracy @ val-selected α* "
                f"(k=±{k:g}s, no test leakage)"
            ),
            f1_legend="best timing F1",
            acc_legend="accuracy @ best-F1 α*",
        )
        (k_dir / "task_heldout.json").write_text(
            json.dumps(
                {
                    "tolerance_k_sec": k,
                    "alpha_calibration": "validation_only_timing_f1",
                    "pooled_heldout": pooled_metrics_k,
                    "per_task": per_task_k,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        task_heldout_timing_summary[str(k)] = {
            "pooled_heldout": pooled_metrics_k,
            "per_task": per_task_k,
            "output_dir": str(k_dir),
        }
        print(
            f"\nPOOLED heldout timing (k=±{k:g}s, val-selected α*): "
            f"F1={pooled_metrics_k['f1']:.3f} "
            f"(TP={tp} FP={fp} FN={fn} TN={tn}) -> {k_dir}"
        )

    (held_dir / "task_heldout.json").write_text(
        json.dumps(
            {
                "alpha_selection": "per_fold maximize val bal-acc",
                "pooled_heldout_at_per_fold_alpha_star": pooled_star_metrics,
                "pooled_alpha_star_from_val": pooled_alpha_star,
                "pooled_heldout_at_global_alpha_star": pooled_at_global,
                "pooled_val_sweep": pooled_val_sweep,
                "pooled_heldout_sweep_diagnostic": pooled_held_sweep,
                "per_task": per_task,
                "timing_f1_by_k": task_heldout_timing_summary,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\nPOOLED heldout @ per-fold α*: bal-acc={pooled_star_metrics['bal_acc']:.3f} "
        f"TPR={pooled_star_metrics['tpr']:.3f} TNR={pooled_star_metrics['tnr']:.3f} "
        f"(TP={pooled_star['TP']} FP={pooled_star['FP']} "
        f"FN={pooled_star['FN']} TN={pooled_star['TN']})"
    )
    print(
        f"Pooled-val α*={pooled_alpha_star:g} -> heldout bal-acc="
        f"{pooled_at_global['bal_acc']:.3f} (diagnostic global-α)"
    )

    # ------------------ Stratified random split ------------------
    random_split_summary: dict[str, Any] | None = None
    if not args.skip_random_split:
        print("\n=== Stratified random split (functional CP, val-selected α) ===")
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
            title_suffix="random split [functional CP]",
        )
        probs_all = predict_batched(model, Xn, device, batch_size=args.batch_size).numpy()
        val_rows = episode_curves(
            sorted(val_eps),
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )
        test_rows = episode_curves(
            sorted(test_eps),
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )
        grid = build_time_grid(
            [ep["times"] for ep in val_rows + test_rows],
            fps=fps,
        )
        val_sweep, alpha_star, band_star = sweep_alpha_on_val(
            val_rows, alphas=alphas, fps=fps, grid=grid, objective="bal_acc"
        )
        success_val = [ep for ep in val_rows if ep["human_first_sec"] is None]
        test_sweep = []
        for a in alphas:
            band_a = fit_functional_cp_band(
                [ep["times"] for ep in success_val],
                [ep["scores"] for ep in success_val],
                alpha=a,
                grid=grid,
                fps=fps,
            )
            test_sweep.append(eval_cp_episodes(test_rows, band_a))
        test_at_star = eval_cp_episodes(test_rows, band_star)

        rs_by_k: dict[str, Any] = {}
        for k in args.ks:
            k_dir = tolerance_dir(out, k)
            val_k_sweep, a_k, band_k = sweep_alpha_on_val(
                val_rows,
                alphas=alphas,
                fps=fps,
                grid=grid,
                objective="timing_f1",
                k=k,
            )
            test_k = eval_cp_episodes(test_rows, band_k, k=k)
            val_best = next(m for m in val_k_sweep if abs(m["alpha"] - a_k) < 1e-12)
            rs_by_k[str(k)] = {
                "alpha_star": a_k,
                "val_calibration": {
                    "alpha": a_k,
                    "timing_f1": val_best["timing_f1"],
                    "timing_accuracy": val_best["timing_accuracy"],
                },
                "test_at_val_alpha": {
                    "alpha": a_k,
                    "f1": test_k["timing_f1"],
                    "accuracy": test_k["timing_accuracy"],
                    "precision": test_k["timing_precision"],
                    "recall": test_k["timing_recall"],
                    "TP": test_k["timing_TP"],
                    "FP": test_k["timing_FP"],
                    "FN": test_k["timing_FN"],
                    "TN": test_k["timing_TN"],
                },
            }
            plot_confusion(
                {
                    "tp": int(test_k["timing_TP"]),
                    "fp": int(test_k["timing_FP"]),
                    "fn": int(test_k["timing_FN"]),
                    "tn": int(test_k["timing_TN"]),
                },
                {
                    "accuracy": float(test_k["timing_accuracy"]),
                    "precision": float(test_k["timing_precision"]),
                    "recall": float(test_k["timing_recall"]),
                    "f1": float(test_k["timing_f1"]),
                },
                k_dir / "random_split_episode_confusion.png",
                f"Random-split test @ val α*={a_k:g}, k=±{k:g}s",
            )
            (k_dir / "random_split.json").write_text(
                json.dumps(rs_by_k[str(k)], indent=2), encoding="utf-8"
            )
            print(
                f"  random-split k=±{k:g}s | val α*={a_k:g} "
                f"-> test timing F1={test_k['timing_f1']:.3f}"
            )

        rs_dir = out / "random_split"
        rs_dir.mkdir(parents=True, exist_ok=True)
        plot_metrics_vs_alpha(
            alphas,
            val_sweep,
            rs_dir / "val_metrics_vs_alpha.png",
            title="Val TNR / TPR / Bal-acc vs α (random split)",
            selected_alpha=alpha_star,
        )
        plot_metrics_vs_alpha(
            alphas,
            test_sweep,
            rs_dir / "test_metrics_vs_alpha_diag.png",
            title="Test metrics vs α — diagnostic only (α* from val)",
            selected_alpha=alpha_star,
        )
        plot_band_overlay(
            success_val,
            [ep for ep in val_rows if ep["human_first_sec"] is not None],
            band_star,
            rs_dir / "val_cp_band.png",
            title=f"Val CP band α*={alpha_star:g}",
        )
        plot_confusion(
            {k.lower(): int(test_at_star[k]) for k in ("TP", "FP", "FN", "TN")},
            {
                "accuracy": float(test_at_star["accuracy"]),
                "precision": (
                    test_at_star["TP"] / (test_at_star["TP"] + test_at_star["FP"])
                    if (test_at_star["TP"] + test_at_star["FP"])
                    else 0.0
                ),
                "recall": float(test_at_star["tpr"]),
                "f1": f1_from_counts(
                    int(test_at_star["TP"]),
                    int(test_at_star["FP"]),
                    int(test_at_star["FN"]),
                ),
            },
            rs_dir / "test_confusion.png",
            f"Test @ val-selected α*={alpha_star:g}",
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
                "alpha_star": alpha_star,
                "cp_band": {
                    "grid_sec": band_star.grid_sec,
                    "upper": band_star.upper,
                    "mu": band_star.mu,
                    "sigma": band_star.sigma,
                    "q": band_star.q,
                    "alpha": band_star.alpha,
                },
            },
            rs_dir / "intervention_hidden_cp.pt",
        )
        (rs_dir / "splits.json").write_text(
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
                "n_val_success": len(success_val),
            },
            "alpha_star_bal_acc": alpha_star,
            "val_sweep": val_sweep,
            "test_sweep_diagnostic": test_sweep,
            "test_at_alpha_star": test_at_star,
            "by_k": rs_by_k,
        }
        (rs_dir / "results.json").write_text(
            json.dumps(random_split_summary, indent=2), encoding="utf-8"
        )
        print(
            f"  α*(bal-acc)={alpha_star:g} -> test bal-acc={test_at_star['bal_acc']:.3f} "
            f"TPR={test_at_star['tpr']:.3f} TNR={test_at_star['tnr']:.3f}"
        )

    # ------------------ Master config ------------------
    in_dim = int(feat_shape[0]) if len(feat_shape) == 1 else int(np.prod(feat_shape))
    config = {
        "experiment_name": "hidden_mlp_functional_cp",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "output_dir": str(out),
        "reference": (
            "SAFE (NeurIPS'25) / Xu et al. functional CP: one-sided band on "
            "successful calibration rollouts; δ_t = μ_t + q_α σ_t; detect if s_t > δ_t"
        ),
        "architecture": {
            "arch": args.arch,
            "input_shape_per_sample": list(feat_shape),
            "input_dim": in_dim,
            "hidden_layers": list(args.hidden),
            "dropout": args.dropout,
            "num_parameters": n_params,
        },
        "dataset": {
            "path": str(args.data),
            "source_dir": meta.get("source_dir"),
            "mode": meta.get("mode"),
            "label_mode": label_mode,
            "gaussian_sigma_sec": meta.get("gaussian_sigma_sec"),
            "n_samples": int(len(y)),
            "window_sec": window_sec,
            "fps": fps,
            "num_episodes": meta.get("num_episodes"),
            "num_tasks": meta.get("num_tasks"),
        },
        "training": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "patience": args.patience,
            "seed": args.seed,
            "val_frac_of_train": args.val_frac_of_train,
            "device": str(device),
        },
        "functional_cp": {
            "alpha_grid": alphas,
            "alpha_selection_safe": "maximize validation balanced accuracy (TPR+TNR)/2",
            "alpha_selection_timing": (
                "per k: maximize validation episode timing F1 "
                "(same protocol as constant-threshold sweep)"
            ),
            "alpha_not_tuned_on": ["heldout_task", "test"],
            "calibration_episodes": "validation successes (no human intervention)",
            "band": "one-sided upper: μ_t + q_α · σ_t (simultaneous max residual)",
            "detection": "first t with s_t > δ_t",
            "primary_metrics": ["tpr", "tnr", "bal_acc", "t_det"],
            "timing_tolerances_k_sec": list(args.ks),
            "paper_default_alpha_note": "SAFE often uses α=0.15; here α* is val-selected",
        },
        "results_summary": {
            "task_heldout_pooled_bal_acc": pooled_star_metrics["bal_acc"],
            "task_heldout_pooled_tpr": pooled_star_metrics["tpr"],
            "task_heldout_pooled_tnr": pooled_star_metrics["tnr"],
            "pooled_val_alpha_star": pooled_alpha_star,
            "per_task_alpha_star_bal_acc": {
                str(r["task"]): r["alpha_star"] for r in per_task
            },
            "timing_f1_by_k": {
                k: {
                    "pooled_f1": task_heldout_timing_summary[k]["pooled_heldout"]["f1"],
                    "pooled_accuracy": task_heldout_timing_summary[k]["pooled_heldout"][
                        "accuracy"
                    ],
                    "per_task_alpha_star": {
                        str(r["task"]): r["alpha_star"]
                        for r in task_heldout_timing_summary[k]["per_task"]
                    },
                }
                for k in task_heldout_timing_summary
            },
            "random_split_alpha_star_bal_acc": (
                random_split_summary["alpha_star_bal_acc"] if random_split_summary else None
            ),
            "random_split_test_bal_acc": (
                random_split_summary["test_at_alpha_star"]["bal_acc"]
                if random_split_summary
                else None
            ),
            "random_split_timing_by_k": (
                {
                    k: {
                        "alpha_star": random_split_summary["by_k"][k]["alpha_star"],
                        "test_f1": random_split_summary["by_k"][k]["test_at_val_alpha"][
                            "f1"
                        ],
                    }
                    for k in random_split_summary["by_k"]
                }
                if random_split_summary
                else None
            ),
        },
    }
    (out / "experiment_config.json").write_text(
        json.dumps(config, indent=2), encoding="utf-8"
    )
    (out / "task_heldout_folds.json").write_text(
        json.dumps(
            [
                {
                    k: v
                    for k, v in fold.items()
                    if k != "band"  # keep folds.json smaller; band lives in fold dirs
                }
                | {
                    "band_meta": {
                        "alpha": fold["band"]["alpha"],
                        "q": fold["band"]["q"],
                        "n_calibration": fold["band"]["n_calibration"],
                    }
                }
                for fold in fold_records
            ],
            indent=2,
        ),
        encoding="utf-8",
    )
    # Save full bands separately.
    (held_dir / "fold_bands.json").write_text(
        json.dumps({str(f["held_out_task"]): f["band"] for f in fold_records}, indent=2),
        encoding="utf-8",
    )

    print(f"\nAll results saved under {out}")
    print("  experiment_config.json")
    print("  task_heldout/   (Fig-9 style plots, detect F1/acc bars, per-task α*)")
    print("  tolerance_<k>s/ (timing F1/acc bars @ val-selected α*, like thr sweep)")
    print("  random_split/   (val-selected α*, metrics vs α)")
    print("  log/")


if __name__ == "__main__":
    main()
