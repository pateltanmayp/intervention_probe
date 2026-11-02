#!/usr/bin/env python3
"""Hidden-MLP (1-frame, soft labels) with **online** threshold calibration.

Where ``run_hidden_val_calibrated.py`` freezes one threshold swept on validation
and applies it unchanged to held-out data, this experiment lets the threshold
**adapt as held-out episodes stream in**.

Protocol
--------
1. *Model* — identical to the val-calibrated experiment: 1-frame 1024-D
   mean-pooled ``hidden_final``, soft Gaussian labels, leave-one-task-out.
   Post-intervention truncation applies to training only; all scoring uses the
   full video. Nothing about the score model changes — only the decision rule.
2. *Streaming* — each held-out task is a stream. Episodes arrive one at a time;
   at step ``i`` the calibrator commits to ``θ_i``, the episode is scored and
   labeled at tolerance ``k``, and only then is the ground truth revealed so
   ``θ_{i+1}`` can be updated. This is prequential (test-then-train) evaluation:
   ``θ_i`` depends only on episodes ``1..i-1``, so the accuracy is leakage-free.
3. *Arrival order* — a 20-episode stream is short enough that order matters, so
   every method is run over many seeded permutations; we report mean ± std.
4. *Hyperparameters* — γ / α_target / window are chosen on **validation
   streams only**. To keep the warm-start threshold from being fit on the same
   episodes it is then judged on, each fold's validation set is split in half:
   ``θ_0`` is swept on one half and the other half is streamed, and vice versa.
   The winning configuration transfers unchanged to the test streams.

Methods compared at a fixed tolerance ``k`` (default ±1 s)::

    static    frozen validation threshold                      (baseline)
    ogd       error-driven step, FP-subtype-aware sign         (online)
    aci       adaptive conformal inference on false alarms     (online)
    rolling   re-sweep on a sliding buffer of labeled episodes (online)
    oracle    threshold swept on the test stream itself        (upper bound)

Default outputs: ``experiments/HiddenMLP/online_calibrated_1frame_soft/``.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.task_heldout_robot import save_epoch_metrics
from intervention_mlp.Model.train_eval_robot import (
    plot_confusion,
    stratified_episode_split,
    train_model,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.build_single_frame_soft_dataset import (
    build_or_load_full_inference_bundle,
    onesided_gaussian_labels,
    soft_gaussian_labels,
    time_to_intervention_targets,
)
from intervention_mlp.Utility.features import (
    apply_feature_norm,
    load_hidden_features,
    normalize_train_stats,
)
from intervention_mlp.Utility.online_calibration import (
    ACICalibrator,
    DirectionalOGDCalibrator,
    EpisodeCurve,
    OnlineCalibrator,
    RollingWindowCalibrator,
    StaticCalibrator,
    counts_to_metrics,
    evaluate_streams,
    fp_subtype,
    paired_bootstrap,
    sweep_static_threshold,
)

# Built by Utility/build_resample_robot_features.py.
DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_resample_robot"
    / "current_delta_resample_robot_h2076.pt"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "online_calibrated_1frame_soft"
)

METHOD_COLORS = {
    "static": "#8c8c8c",
    "ogd": "#4c78a8",
    "aci": "#f58518",
    "rolling": "#54a24b",
    "oracle": "#b279a2",
}

# These figures carry dense per-task bar labels that alias badly when scaled
# down for slides or a paper; 300 keeps them legible at print size.
PLOT_DPI = 300

# "oracle" is the internal key but a misleading legend: it is the best
# *constant* θ chosen in hindsight, not an upper bound. A time-varying rule has
# strictly more freedom and can legitimately beat it, so the label has to say
# "constant" or readers will read every such case as a bug.
METHOD_LABELS = {
    "static": "static",
    "ogd": "ogd",
    "aci": "aci",
    "rolling": "rolling",
    "oracle": "best CONSTANT θ (hindsight)",
}


# --------------------------------------------------------------------------- #
# Stream groups
# --------------------------------------------------------------------------- #
@dataclass
class StreamGroup:
    """One independent stream: its episodes, warm start, and CP calibration pool."""

    label: str
    episodes: list[EpisodeCurve]
    theta0: float
    pool: list[float] = field(default_factory=list)


def build_curves(
    names: list[str],
    *,
    episode_ids: np.ndarray,
    window_start: np.ndarray,
    probs_all: np.ndarray,
    human_first: dict[str, float | None],
    window_sec: float,
    ep_task: dict[str, int] | None = None,
) -> list[EpisodeCurve]:
    curves: list[EpisodeCurve] = []
    for name in names:
        idx = np.where(episode_ids == name)[0]
        curves.append(
            EpisodeCurve(
                name=name,
                times=window_start[idx],
                scores=probs_all[idx],
                human_first_sec=human_first[name],
                window_sec=window_sec,
                task=int(ep_task[name]) if ep_task else None,
            )
        )
    return curves


def curves_to_json(curves: list[EpisodeCurve]) -> list[dict[str, Any]]:
    return [
        {
            "name": c.name,
            "times": c.times.astype(np.float32),
            "scores": c.scores.astype(np.float32),
            "human_first_sec": c.human_first_sec,
            "task": c.task,
            "window_sec": c.window_sec,
        }
        for c in curves
    ]


def curves_from_json(rows: list[dict[str, Any]]) -> list[EpisodeCurve]:
    return [
        EpisodeCurve(
            name=r["name"],
            times=np.asarray(r["times"], dtype=np.float64),
            scores=np.asarray(r["scores"], dtype=np.float64),
            human_first_sec=r["human_first_sec"],
            window_sec=float(r["window_sec"]),
            task=r["task"],
        )
        for r in rows
    ]


# --------------------------------------------------------------------------- #
# Phase 1: train folds and cache per-episode score curves
# --------------------------------------------------------------------------- #
def check_stored_labels(
    meta: dict[str, Any],
    episode_ids: np.ndarray,
    intervention_times: dict[str, list[float]],
    stored_y: torch.Tensor,
) -> np.ndarray:
    """Rebuild the stored Gaussian and return frame times.

    A mismatch means frame times and annotations are misaligned, so any
    relabeling would be wrong too.
    """
    times = np.asarray(meta["sample_time_sec"], dtype=np.float64)
    stored_sigma = float(meta["gaussian_sigma_sec"])
    gauss = np.zeros(len(times), dtype=np.float32)
    for name, its in intervention_times.items():
        m = episode_ids == name
        gauss[m] = soft_gaussian_labels(times[m], its, sigma=stored_sigma)
    err = float(np.abs(gauss - stored_y.numpy()).max())
    if err > 1e-5:
        raise ValueError(f"rebuilt Gaussian labels differ from bundle y (max |Δ|={err:.3g})")
    return times


def onesided_labels(
    meta: dict[str, Any],
    episode_ids: np.ndarray,
    intervention_times: dict[str, list[float]],
    stored_y: torch.Tensor,
    *,
    sigma: float,
) -> torch.Tensor:
    """Relabel every frame with the one-sided target."""
    times = check_stored_labels(meta, episode_ids, intervention_times, stored_y)
    y = np.zeros(len(times), dtype=np.float32)
    for name, its in intervention_times.items():
        m = episode_ids == name
        y[m] = onesided_gaussian_labels(times[m], its, sigma=sigma)
    return torch.from_numpy(y)


def tti_labels(
    meta: dict[str, Any],
    episode_ids: np.ndarray,
    intervention_times: dict[str, list[float]],
    stored_y: torch.Tensor,
    *,
    horizon: float,
    gamma: float | None = None,
) -> tuple[torch.Tensor, np.ndarray]:
    """Time-to-intervention targets and the training-row mask (drops frames after t*)."""
    times = check_stored_labels(meta, episode_ids, intervention_times, stored_y)
    y = np.zeros(len(times), dtype=np.float32)
    keep = np.ones(len(times), dtype=bool)
    for name, its in intervention_times.items():
        m = episode_ids == name
        y[m], keep[m] = time_to_intervention_targets(
            times[m], its, horizon=horizon, gamma=gamma, fps=float(meta["fps"])
        )
    return torch.from_numpy(y), keep


def train_and_cache_curves(args: argparse.Namespace, out: Path) -> dict[str, Any]:
    """Train LOTO folds (+ a random split) and cache every episode's score curve.

    The online calibrators only ever consume score curves, so caching them lets
    the whole calibration study be re-run without retraining.
    """
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    ep_task = dict(zip(episode_names, list(meta["episode_task"])))

    # Full-video features for scoring; training data stays post-intervention masked.
    inf_cache = args.inference_data or Path(str(args.data)).with_name(
        Path(args.data).stem + "_full_inference.pt"
    )
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache, force=False)
    feats_inf, _ = load_hidden_features(inf_bundle, args.arch)
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(
        inf_bundle["meta"]["window_start_sec"], dtype=np.float64
    )

    human_first: dict[str, float | None] = {}
    intervention_times: dict[str, list[float]] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        intervention_times[name] = its
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    train_keep = np.ones(len(y), dtype=bool)
    if args.label_rule == "onesided":
        y = onesided_labels(
            meta, episode_ids, intervention_times, y, sigma=args.label_sigma
        )
    elif args.label_rule in ("tti", "hj"):
        y, train_keep = tti_labels(
            meta, episode_ids, intervention_times, y, horizon=args.tti_horizon,
            gamma=args.hj_gamma if args.label_rule == "hj" else None,
        )
    loss = "mse" if args.label_rule in ("tti", "hj") else "bce"

    print(f"Device: {device} | arch={args.arch} | label_rule={args.label_rule}")
    print(
        f"Episodes {len(episode_names)} ({sum(has_intervention.values())} intervened) "
        f"| train frames {len(feats)} | full-video frames {len(feats_inf)}"
    )

    def fit_fold(
        tr_set: set[str], va_set: set[str], te_names: list[str], tag: str
    ) -> dict[str, Any]:
        tr_mask = np.isin(episode_ids, list(tr_set)) & train_keep
        va_mask = np.isin(episode_ids, list(va_set)) & train_keep
        tr_t = torch.from_numpy(tr_mask)
        Xn, mean, std = normalize_train_stats(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        va_t = torch.from_numpy(va_mask)
        Xva, yva = Xn[va_t], y[va_t]

        model = build_hidden_model(
            args.arch,
            h_shape=feat_shape,
            hidden_dims=tuple(args.hidden),
            dropout=args.dropout,
            d_model=args.d_model,
        ).to(device)
        print(
            f"\n=== {tag} === train windows {int(tr_mask.sum())} "
            f"(val {int(va_mask.sum())}) | stream episodes {len(te_names)}"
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
            thr_step=args.thr_step,
            loss=loss,
        )
        save_epoch_metrics(
            history, out / "log" / tag / "epoch_metrics", title_suffix=tag
        )

        model.eval()
        probs: list[torch.Tensor] = []
        Xinf = apply_feature_norm(feats_inf, mean, std)
        with torch.no_grad():
            for i in range(0, len(Xinf), args.batch_size):
                xb = Xinf[i : i + args.batch_size].to(device, non_blocking=True)
                probs.append(torch.sigmoid(model(xb)).cpu())
        probs_all = torch.cat(probs).numpy()

        kw = dict(
            episode_ids=episode_ids_inf,
            window_start=window_start_inf,
            probs_all=probs_all,
            human_first=human_first,
            window_sec=window_sec,
            ep_task=ep_task,
        )
        record = {
            "tag": tag,
            "val": curves_to_json(build_curves(sorted(va_set), **kw)),
            "test": curves_to_json(build_curves(te_names, **kw)),
            "n_train_windows": int(tr_mask.sum()),
            "n_val_windows": int(va_mask.sum()),
        }
        del model, Xn, Xtr, Xva, Xinf
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return record

    # ---- Leave-one-task-out ----
    folds: list[dict[str, Any]] = []
    for t in sorted(set(ep_task.values())):
        te_names = [n for n in episode_names if ep_task[n] == t]
        train_all = [n for n in episode_names if ep_task[n] != t]
        if not te_names or not train_all:
            continue
        tr_set, va_set, _ = stratified_episode_split(
            train_all,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        rec = fit_fold(tr_set, va_set, te_names, f"task{t}")
        rec["held_out_task"] = int(t)
        folds.append(rec)

    # ---- Stratified random split (one longer stream, no task shift) ----
    random_split = None
    if not args.skip_random_split:
        tr_set, va_set, te_set = stratified_episode_split(
            episode_names,
            has_intervention,
            test_frac=args.test_frac,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        random_split = fit_fold(tr_set, va_set, sorted(te_set), "random_split")

    cache = {
        "folds": folds,
        "random_split": random_split,
        "window_sec": window_sec,
        "config": {
            "data": str(args.data),
            "arch": args.arch,
            "hidden": list(args.hidden),
            "dropout": args.dropout,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "label_rule": args.label_rule,
            "label_sigma": args.label_sigma if args.label_rule == "onesided" else None,
            "tti_horizon_sec": args.tti_horizon if args.label_rule == "tti" else None,
            "hj_gamma": args.hj_gamma if args.label_rule == "hj" else None,
            "fps": float(meta["fps"]),
            "loss": loss,
            "feature_meta": {
                key: meta.get(key)
                for key in (
                    "feature_variant",
                    "feature_transform",
                    "feature_dim",
                    "context_frames",
                    "causal_left_padding",
                    "source_feature_rule",
                    "temporal_std_unbiased",
                )
                if key in meta
            },
        },
    }
    torch.save(cache, out / "score_curves.pt")
    print(f"\nCached score curves -> {out / 'score_curves.pt'}")
    return cache


# --------------------------------------------------------------------------- #
# Phase 2: calibrator configurations
# --------------------------------------------------------------------------- #
def method_grid() -> dict[str, list[dict[str, Any]]]:
    """Hyperparameter grid per online method (searched on validation streams)."""
    ogd = [
        {"gamma": g, "directional": d}
        for g in (0.01, 0.02, 0.05, 0.1, 0.15)
        for d in (True, False)
    ]
    aci = [
        {"alpha_target": a, "gamma": g, "err_source": s}
        for a in (0.05, 0.1, 0.2, 0.3, 0.4)
        for g in (0.02, 0.05, 0.1)
        for s in ("success_only", "all")
    ]
    rolling = [
        {"window": w, "min_buffer": 5, "objective": o}
        for w in (8, 12, 20, 32)
        for o in ("f1", "accuracy")
    ]
    return {"ogd": ogd, "aci": aci, "rolling": rolling}


def make_factory(
    method: str,
    params: dict[str, Any],
    groups: list[StreamGroup],
    *,
    thresholds: np.ndarray,
    k: float,
) -> Callable[[int], OnlineCalibrator]:
    """Fresh calibrator per stream, warm-started from that stream's own θ₀."""

    def factory(idx: int) -> OnlineCalibrator:
        g = groups[idx]
        if method == "static":
            return StaticCalibrator(g.theta0)
        if method == "ogd":
            return DirectionalOGDCalibrator(g.theta0, **params)
        if method == "aci":
            return ACICalibrator(
                pool=list(g.pool), fallback_theta=g.theta0, **params
            )
        if method == "rolling":
            return RollingWindowCalibrator(
                g.theta0, thresholds=thresholds, k=k, **params
            )
        raise ValueError(f"unknown method {method!r}")

    return factory


def make_groups(
    fold_curves: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    thresholds: np.ndarray,
    *,
    k: float,
    objective: str = "accuracy",
) -> list[StreamGroup]:
    """θ₀ from each fold's validation sweep; CP pool from its validation successes."""
    groups: list[StreamGroup] = []
    for label, val_curves, test_curves in fold_curves:
        best = sweep_static_threshold(val_curves, thresholds, k=k, objective=objective)
        groups.append(
            StreamGroup(
                label=label,
                episodes=test_curves,
                theta0=float(best["threshold"]),
                pool=[c.peak_score for c in val_curves if not c.intervened],
            )
        )
    return groups


def make_selection_groups(
    fold_curves: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    thresholds: np.ndarray,
    *,
    k: float,
    seed: int,
    objective: str = "accuracy",
) -> list[StreamGroup]:
    """Validation-only streams for hyperparameter search.

    Each fold's validation episodes are split in half: θ₀ is swept on one half
    and the other half is streamed (and vice versa), so the warm start is never
    fit on the episodes it is scored against. Test data is untouched.
    """
    groups: list[StreamGroup] = []
    for f_idx, (label, val_curves, _) in enumerate(fold_curves):
        if len(val_curves) < 4:
            continue
        rng = np.random.default_rng(seed + 1000 * f_idx)
        perm = rng.permutation(len(val_curves))
        half = len(val_curves) // 2
        parts = [[val_curves[i] for i in perm[:half]], [val_curves[i] for i in perm[half:]]]
        for h in (0, 1):
            fit, stream = parts[h], parts[1 - h]
            if not fit or not stream:
                continue
            best = sweep_static_threshold(fit, thresholds, k=k, objective=objective)
            groups.append(
                StreamGroup(
                    label=f"{label}/half{h}",
                    episodes=stream,
                    theta0=float(best["threshold"]),
                    pool=[c.peak_score for c in fit if not c.intervened],
                )
            )
    return groups


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_method_comparison(
    results: dict[str, dict[str, Any]],
    oracle: dict[str, Any],
    path: Path,
    *,
    k: float,
) -> None:
    methods = [m for m in ("static", "ogd", "aci", "rolling") if m in results]
    accs = [results[m]["accuracy_mean"] for m in methods]
    errs = [results[m]["accuracy_std"] for m in methods]
    f1s = [results[m]["f1_mean"] for m in methods]
    f1errs = [results[m]["f1_std"] for m in methods]

    fig, ax = plt.subplots(figsize=(9.5, 5.4))
    x = np.arange(len(methods), dtype=float)
    w = 0.38
    ax.bar(
        x - w / 2, accs, w, yerr=errs, capsize=4,
        color=[METHOD_COLORS[m] for m in methods],
        edgecolor="black", linewidth=0.7, label="accuracy",
    )
    ax.bar(
        x + w / 2, f1s, w, yerr=f1errs, capsize=4,
        color=[METHOD_COLORS[m] for m in methods],
        edgecolor="black", linewidth=0.7, alpha=0.5, hatch="//", label="F1",
    )
    for xi, a, e in zip(x, accs, errs):
        ax.text(xi - w / 2, a + e + 0.015, f"{a:.3f}", ha="center", fontsize=8.5)
    for xi, f, e in zip(x, f1s, f1errs):
        ax.text(xi + w / 2, f + e + 0.015, f"{f:.3f}", ha="center", fontsize=8.5)

    ax.axhline(
        results["static"]["accuracy_mean"], color="#8c8c8c",
        linestyle="--", linewidth=1.2, label="static accuracy (baseline)",
    )
    ax.axhline(
        oracle["accuracy"], color=METHOD_COLORS["oracle"],
        linestyle=":", linewidth=1.6,
        label=(
            f"best constant θ in hindsight = {oracle['accuracy']:.3f} "
            "(not achievable online)"
        ),
    )
    ax.set_xticks(x, [m.upper() for m in methods])
    ax.set_ylabel("Episode-level score (prequential)")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Online vs frozen threshold calibration, leave-one-task-out "
        f"(k=±{k:g}s)\nerror bars = std over arrival orders"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_threshold_trajectories(
    results: dict[str, dict[str, Any]],
    path: Path,
    *,
    group_labels: list[str],
    max_panels: int = 4,
) -> None:
    """θ over stream position for one arrival order, on a few folds."""
    n = min(max_panels, len(group_labels))
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), sharey=True)
    axes = np.atleast_1d(axes)

    # Thresholds occupy a narrow high band (scores saturate near 1), so a [0,1]
    # axis would hide the adaptation entirely — scale to the observed range.
    seen: list[float] = []
    for method in ("static", "ogd", "aci", "rolling"):
        if method not in results:
            continue
        for traj in results[method]["example_trajectories"][:n]:
            seen.extend(r["threshold"] for r in traj)
    lo, hi = (min(seen), max(seen)) if seen else (0.0, 1.0)
    pad = max(0.02, 0.15 * (hi - lo))

    for gi in range(n):
        ax = axes[gi]
        for method in ("static", "ogd", "aci", "rolling"):
            if method not in results:
                continue
            trajs = results[method]["example_trajectories"]
            if gi >= len(trajs):
                continue
            traj = trajs[gi]
            ax.plot(
                [r["step"] for r in traj],
                [r["threshold"] for r in traj],
                "-o", markersize=2.6, linewidth=1.4,
                color=METHOD_COLORS[method], label=method,
            )
        ax.set_title(group_labels[gi], fontsize=10)
        ax.set_xlabel("Stream position")
        ax.grid(alpha=0.3)
        ax.set_ylim(max(0.0, lo - pad), min(1.0, hi + pad))
    axes[0].set_ylabel("Threshold θ")
    axes[0].legend(fontsize=8)
    fig.suptitle("Threshold adaptation over the held-out stream (one arrival order)")
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_running_accuracy(
    results: dict[str, dict[str, Any]],
    path: Path,
    *,
    k: float,
) -> None:
    """Prequential running accuracy vs stream position, averaged over folds/orders.

    Streams differ in length (19–21 episodes), so the last few positions are
    supported by only one or two folds. Those are dropped rather than plotted as
    if they were comparable to the rest.
    """
    support = np.asarray(results["static"]["running_accuracy_support"], dtype=float)
    keep = int((support >= 0.5 * support.max()).sum()) if len(support) else 0

    fig, ax = plt.subplots(figsize=(8.5, 5))
    for method in ("static", "ogd", "aci", "rolling"):
        if method not in results:
            continue
        curve = results[method]["running_accuracy_by_step"][:keep]
        ax.plot(
            np.arange(1, len(curve) + 1), curve, "-", linewidth=1.8,
            color=METHOD_COLORS[method], label=method,
        )
    ax.set_xlabel("Stream position (episodes observed)")
    ax.set_ylabel("Running prequential accuracy")
    ax.set_title(
        f"Accuracy as the stream progresses (k=±{k:g}s)\n"
        f"mean over folds and arrival orders (positions with ≥50% fold support)"
    )
    ax.set_ylim(0.45, 0.70)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_per_task(
    per_task: dict[str, dict[str, float]],
    path: Path,
    *,
    k: float,
    methods: list[str],
    metric: str = "accuracy",
) -> None:
    """Per-held-out-task bars, one group per fold plus a MEAN group.

    ``metric`` only changes labelling and the zero-annotation: the caller
    supplies whichever per-fold values it wants plotted.
    """
    labels = sorted(per_task.keys(), key=lambda s: (len(s), s))
    x = np.arange(len(labels) + 1, dtype=float)
    x[-1] += 0.6
    w = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(13, 5.4))
    for mi, method in enumerate(methods):
        vals = [per_task[t][method] for t in labels]
        vals.append(float(np.mean(vals)))
        off = (mi - (len(methods) - 1) / 2) * w
        ax.bar(
            x + off, vals, w, color=METHOD_COLORS[method],
            edgecolor="black", linewidth=0.5,
            label=METHOD_LABELS.get(method, method),
        )
        for xi, v in zip(x + off, vals):
            # A zero bar has no height to sit on and would read as missing
            # data — F1 goes to exactly 0 whenever a fold scores no TP.
            if v <= 1e-12:
                ax.text(xi, 0.012, "0", ha="center", va="bottom", fontsize=6.0,
                        rotation=90, color="#b03030", fontweight="bold")
            else:
                ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.5,
                        rotation=90)
    ax.axvline((x[-2] + x[-1]) / 2, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, labels + ["MEAN"])
    ax.set_xlabel("Held-out task")
    ax.set_ylabel(f"Prequential {metric}")
    ax.set_ylim(0, 1.15)
    ax.set_title(
        f"Per-held-out-task {metric} by calibration method (k=±{k:g}s)\n"
        f"the hindsight bar is the best CONSTANT θ (swept for {metric}) — "
        f"not an upper bound; a time-varying rule can exceed it",
        fontsize=10.5,
    )
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(methods), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--arch", choices=("structured", "flat", "pool_flat", "single"), default="single"
    )
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--k", type=float, default=1.0, help="Timing tolerance in seconds.")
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
    p.add_argument(
        "--permutations", type=int, default=200,
        help="Arrival orders sampled per method on the test streams.",
    )
    p.add_argument(
        "--select-permutations", type=int, default=40,
        help="Arrival orders per config during validation hyperparameter search.",
    )
    p.add_argument(
        "--warm-start-objective",
        choices=("accuracy", "f1"),
        default="accuracy",
        help=(
            "What the validation threshold sweep maximizes. This sets both the "
            "static baseline and the online warm start, so the baseline is "
            "tuned for the same metric the experiment reports. 'f1' reproduces "
            "run_hidden_val_calibrated.py exactly."
        ),
    )
    p.add_argument("--skip-random-split", action="store_true")
    p.add_argument("--inference-data", type=Path, default=None)
    p.add_argument(
        "--label-rule",
        choices=("bundle", "onesided", "tti", "hj"),
        default="bundle",
        help=(
            "'bundle' trains on the dataset's stored y; 'onesided' holds y=1 after t*; "
            "'tti' regresses 1 - min(t*-t, H)/H with MSE, dropping frames after t*; "
            "'hj' does the same with gamma^(frames to t*)."
        ),
    )
    p.add_argument("--label-sigma", type=float, default=1.0)
    p.add_argument("--tti-horizon", type=float, default=5.0, help="H in seconds for 'tti'.")
    p.add_argument("--hj-gamma", type=float, default=0.9, help="Per-frame discount for 'hj'.")
    p.add_argument(
        "--retrain", action="store_true",
        help="Retrain even if score_curves.pt already exists.",
    )
    p.add_argument(
        "--curves-only",
        action="store_true",
        help=(
            "Train/cache the LOTO score curves and stop before the online "
            "calibration study."
        ),
    )
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(exist_ok=True)

    k = float(args.k)
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)

    # ---------------- Phase 1: score curves ----------------
    cache_path = out / "score_curves.pt"
    if cache_path.is_file() and not args.retrain:
        print(f"Loading cached score curves <- {cache_path}")
        cache = torch.load(cache_path, weights_only=False)
    else:
        cache = train_and_cache_curves(args, out)

    fold_curves = [
        (
            f"task{f['held_out_task']}",
            curves_from_json(f["val"]),
            curves_from_json(f["test"]),
        )
        for f in cache["folds"]
    ]
    print(
        f"\nStreams: {len(fold_curves)} held-out tasks, "
        f"{sum(len(t) for _, _, t in fold_curves)} episodes total | k=±{k:g}s"
    )
    if args.curves_only:
        print("Curves-only mode: skipping all online calibration.")
        return

    # ---------------- Phase 2: hyperparameters on validation streams ----------------
    sel_groups = make_selection_groups(
        fold_curves,
        thresholds,
        k=k,
        seed=args.seed,
        objective=args.warm_start_objective,
    )
    print(
        f"Hyperparameter search on {len(sel_groups)} validation half-streams "
        f"({sum(len(g.episodes) for g in sel_groups)} episodes, "
        f"{args.select_permutations} orders/config)"
    )

    grid = method_grid()
    selected: dict[str, dict[str, Any]] = {}
    selection_log: dict[str, list[dict[str, Any]]] = {}
    for method, configs in grid.items():
        rows: list[dict[str, Any]] = []
        for params in configs:
            res = evaluate_streams(
                [g.episodes for g in sel_groups],
                make_factory(method, params, sel_groups, thresholds=thresholds, k=k),
                k=k,
                n_permutations=args.select_permutations,
                seed=args.seed,
            )
            rows.append(
                {
                    "params": params,
                    "val_accuracy": res["accuracy_mean"],
                    "val_f1": res["f1_mean"],
                }
            )
        rows.sort(key=lambda r: (-r["val_accuracy"], -r["val_f1"]))
        selected[method] = rows[0]["params"]
        selection_log[method] = rows
        print(
            f"  {method:8s} -> {rows[0]['params']} "
            f"(val acc {rows[0]['val_accuracy']:.4f}, F1 {rows[0]['val_f1']:.4f})"
        )

    # ---------------- Phase 3: evaluate on held-out streams ----------------
    groups = make_groups(
        fold_curves, thresholds, k=k, objective=args.warm_start_objective
    )
    print(
        f"\nWarm-start thresholds (validation-swept for "
        f"{args.warm_start_objective}, per fold):"
    )
    print("  " + "  ".join(f"{g.label}={g.theta0:.2f}" for g in groups))

    methods = ["static", "ogd", "aci", "rolling"]
    results: dict[str, dict[str, Any]] = {}
    for method in methods:
        params = selected.get(method, {})
        res = evaluate_streams(
            [g.episodes for g in groups],
            make_factory(method, params, groups, thresholds=thresholds, k=k),
            k=k,
            n_permutations=args.permutations,
            seed=args.seed + 5000,
        )
        res["params"] = params
        # Per-fold accuracy: same streams, scored one fold at a time.
        per_fold: dict[str, float] = {}
        per_fold_f1: dict[str, float] = {}
        for g in groups:
            sub = evaluate_streams(
                [g.episodes],
                make_factory(method, params, [g], thresholds=thresholds, k=k),
                k=k,
                n_permutations=args.permutations,
                seed=args.seed + 5000,
            )
            per_fold[g.label] = sub["accuracy_mean"]
            # Free: the same sub-result already carries F1 over the same orders.
            per_fold_f1[g.label] = sub["f1_mean"]
        res["per_fold_accuracy"] = per_fold
        res["per_fold_f1"] = per_fold_f1
        results[method] = res
        print(
            f"  {method:8s} acc {res['accuracy_mean']:.4f} ± {res['accuracy_std']:.4f} "
            f"| F1 {res['f1_mean']:.4f} | pooled P {res['pooled']['precision']:.3f} "
            f"R {res['pooled']['recall']:.3f}"
        )

    # Continuity check: the same static baseline warm-started from the other
    # sweep objective (``f1`` reproduces run_hidden_val_calibrated.py).
    alt_obj = "f1" if args.warm_start_objective == "accuracy" else "accuracy"
    alt_groups = make_groups(fold_curves, thresholds, k=k, objective=alt_obj)
    alt_static = evaluate_streams(
        [g.episodes for g in alt_groups],
        make_factory("static", {}, alt_groups, thresholds=thresholds, k=k),
        k=k,
        n_permutations=1,
        seed=args.seed + 5000,
    )
    print(
        f"  {'static[' + alt_obj + ']':8s} acc {alt_static['accuracy_mean']:.4f} "
        f"| F1 {alt_static['f1_mean']:.4f}   (baseline warm-started on {alt_obj})"
    )

    # Best constant threshold per stream, chosen in hindsight on the stream itself.
    # This is NOT a universal upper bound: it is the best *constant* θ, and a
    # time-varying rule can legitimately exceed it.
    oracle_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    oracle_per_fold: dict[str, float] = {}
    oracle_per_fold_f1: dict[str, float] = {}
    for g in groups:
        best = sweep_static_threshold(g.episodes, thresholds, k=k, objective="accuracy")
        oracle_per_fold[g.label] = best["accuracy"]
        # Sweep AGAIN for F1. Reading F1 off the accuracy-optimal θ understates
        # the constant-threshold reference — on task8 that reads 0.154 where a
        # genuine F1 sweep reaches 0.364 — which would make an online method
        # look like it beat a bound it never actually cleared.
        best_f1 = sweep_static_threshold(g.episodes, thresholds, k=k, objective="f1")
        oracle_per_fold_f1[g.label] = best_f1["f1"]
        for key, src in (("tp", "TP"), ("fp", "FP"), ("fn", "FN"), ("tn", "TN")):
            oracle_counts[key] += int(best[src])
    # The actual ceiling for a time-varying rule: an episode is winnable if ANY
    # θ on the grid labels it correctly. This is what the online methods are
    # really competing against, and it sits well above the best constant θ —
    # which is why beating that constant is possible without any leakage.
    ceiling_per_fold: dict[str, float] = {}
    for g in groups:
        won = 0
        for ep in g.episodes:
            won += any(
                fp_subtype(
                    human_t=ep.human_first_sec,
                    model_t=ep.first_positive(float(t)),
                    k=k,
                ) in ("tp", "tn")
                for t in thresholds
            )
        ceiling_per_fold[g.label] = won / max(len(g.episodes), 1)

    oracle = counts_to_metrics(oracle_counts)
    oracle["per_fold_accuracy"] = oracle_per_fold
    oracle["per_fold_f1"] = oracle_per_fold_f1
    oracle["per_fold_f1_note"] = (
        "swept for F1 independently of the accuracy sweep; reading F1 off the "
        "accuracy-optimal theta understates this reference"
    )
    oracle["per_fold_accuracy_ceiling"] = ceiling_per_fold
    oracle["ceiling_definition"] = (
        "fraction of episodes some theta labels correctly — the true upper "
        "bound for any time-varying rule, unlike the best-constant reference"
    )
    oracle["definition"] = (
        "best CONSTANT threshold per stream, swept in hindsight on that stream; "
        "a time-varying rule can exceed it"
    )
    print(f"  {'best-const':8s} acc {oracle['accuracy']:.4f} | F1 {oracle['f1']:.4f}")

    # ---------------- Paired robustness vs the frozen baseline ----------------
    # Arrival orders are shared across methods (same seed sequence), so the
    # per-permutation deltas are paired; episodes are the unit resampled.
    static_perm = np.asarray(
        [m["accuracy"] for m in results["static"]["per_permutation"]]
    )
    significance: dict[str, dict[str, float]] = {}
    for method in methods:
        if method == "static":
            continue
        perm = np.asarray([m["accuracy"] for m in results[method]["per_permutation"]])
        boot = paired_bootstrap(
            results[method]["episode_accuracy"],
            results["static"]["episode_accuracy"],
            seed=args.seed,
        )
        boot["win_rate_vs_static"] = float((perm - static_perm > 0).mean())
        significance[method] = boot

    # ---------------- Control: random split (no task shift) ----------------
    # One longer stream drawn from the same task distribution as training. If the
    # LOTO gain really comes from cross-task miscalibration, it should shrink here.
    random_split: dict[str, Any] = {}
    if cache.get("random_split"):
        rs = cache["random_split"]
        rs_groups = make_groups(
            [("random_split", curves_from_json(rs["val"]), curves_from_json(rs["test"]))],
            thresholds,
            k=k,
            objective=args.warm_start_objective,
        )
        print(
            f"\nControl — stratified random split "
            f"({len(rs_groups[0].episodes)} episodes, no task shift):"
        )
        for method in methods:
            res = evaluate_streams(
                [rs_groups[0].episodes],
                make_factory(
                    method, selected.get(method, {}), rs_groups, thresholds=thresholds, k=k
                ),
                k=k,
                n_permutations=args.permutations,
                seed=args.seed + 5000,
            )
            random_split[method] = {
                "accuracy_mean": res["accuracy_mean"],
                "accuracy_std": res["accuracy_std"],
                "f1_mean": res["f1_mean"],
                "pooled": res["pooled"],
            }
            print(
                f"  {method:8s} acc {res['accuracy_mean']:.4f} ± "
                f"{res['accuracy_std']:.4f} | F1 {res['f1_mean']:.4f}"
            )
        rs_best = sweep_static_threshold(
            rs_groups[0].episodes, thresholds, k=k, objective="accuracy"
        )
        random_split["best_constant_hindsight"] = rs_best
        random_split["warm_start_threshold"] = rs_groups[0].theta0
        print(f"  {'best-const':8s} acc {rs_best['accuracy']:.4f}")

    # ---------------- Outputs ----------------
    plot_method_comparison(results, oracle, out / "method_comparison.png", k=k)
    plot_threshold_trajectories(
        results,
        out / "threshold_trajectories.png",
        group_labels=[g.label for g in groups],
    )
    plot_running_accuracy(results, out / "running_accuracy.png", k=k)
    for metric, per_fold_key, oracle_src, fname in (
        ("accuracy", "per_fold_accuracy", oracle_per_fold, "per_task_accuracy.png"),
        ("F1", "per_fold_f1", oracle_per_fold_f1, "per_task_f1.png"),
    ):
        per_task = {
            g.label: {m: results[m][per_fold_key][g.label] for m in methods}
            for g in groups
        }
        for g in groups:
            per_task[g.label]["oracle"] = oracle_src[g.label]
        plot_per_task(
            per_task, out / fname, k=k,
            methods=methods + ["oracle"], metric=metric,
        )
    for method in methods:
        pooled = results[method]["pooled"]
        plot_confusion(
            {key: int(pooled[key.upper()]) for key in ("tp", "fp", "fn", "tn")},
            {key: pooled[key] for key in ("accuracy", "precision", "recall", "f1")},
            out / f"confusion_{method}.png",
            f"{method.upper()} — pooled over {args.permutations} arrival orders "
            f"(k=±{k:g}s)",
            dpi=PLOT_DPI,
        )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tolerance_k_sec": k,
        "protocol": {
            "evaluation": "prequential (test-then-train); theta_i uses only episodes 1..i-1",
            "streams": "leave-one-task-out; one stream per held-out task",
            "arrival_orders": args.permutations,
            "hyperparameter_selection": (
                "validation half-streams only (theta_0 swept on one half, other "
                "half streamed, and vice versa); test data never used for tuning"
            ),
            "scoring": "full video (no post-intervention truncation)",
            "warm_start": "each stream starts at its fold's validation-swept threshold",
        },
        "model": cache["config"],
        "warm_start_objective": args.warm_start_objective,
        "selected_hyperparameters": selected,
        "static_alt_warm_start": {
            "objective": alt_obj,
            "accuracy": alt_static["accuracy_mean"],
            "f1": alt_static["f1_mean"],
            "pooled": alt_static["pooled"],
            "thresholds": {g.label: g.theta0 for g in alt_groups},
            "note": (
                "'f1' reproduces the existing run_hidden_val_calibrated.py "
                "baseline protocol"
            ),
        },
        "results": {
            m: {
                "params": results[m]["params"],
                "accuracy_mean": results[m]["accuracy_mean"],
                "accuracy_std": results[m]["accuracy_std"],
                "accuracy_min": results[m]["accuracy_min"],
                "accuracy_max": results[m]["accuracy_max"],
                "f1_mean": results[m]["f1_mean"],
                "f1_std": results[m]["f1_std"],
                "pooled": results[m]["pooled"],
                "pooled_fp_split": results[m]["pooled_fp_split"],
                "per_fold_accuracy": results[m]["per_fold_accuracy"],
                "per_fold_f1": results[m]["per_fold_f1"],
            }
            for m in methods
        },
        "best_constant_hindsight": oracle,
        "significance_vs_static": significance,
        "random_split_control": random_split,
        "warm_start_thresholds": {g.label: g.theta0 for g in groups},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (out / "hyperparameter_search.json").write_text(
        json.dumps(selection_log, indent=2), encoding="utf-8"
    )
    (out / "example_trajectories.json").write_text(
        json.dumps(
            {m: results[m]["example_trajectories"] for m in methods},
            indent=2,
            default=str,
        ),
        encoding="utf-8",
    )

    # ---------------- Console summary ----------------
    static_acc = results["static"]["accuracy_mean"]
    print(f"\n{'='*72}")
    print(f"ONLINE CALIBRATION — leave-one-task-out, k=±{k:g}s")
    print(f"{'='*72}")
    print(f"{'method':10s} {'accuracy':>16s} {'F1':>8s} {'prec':>7s} {'rec':>7s} {'vs static':>11s}")
    for method in methods:
        r = results[method]
        delta = r["accuracy_mean"] - static_acc
        print(
            f"{method:10s} {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} "
            f"{r['f1_mean']:8.4f} {r['pooled']['precision']:7.3f} "
            f"{r['pooled']['recall']:7.3f} {delta:+11.4f}"
        )
    print(
        f"{'best-const':10s} {oracle['accuracy']:.4f}          "
        f"{oracle['f1']:8.4f} {oracle['precision']:7.3f} {oracle['recall']:7.3f} "
        f"{oracle['accuracy'] - static_acc:+11.4f}   (hindsight, not achievable online)"
    )
    print(f"\nPaired robustness vs the frozen baseline (episodes resampled):")
    for method, s in significance.items():
        print(
            f"  {method:8s} delta {s['delta']:+.4f}  95% CI "
            f"[{s['ci_low']:+.4f}, {s['ci_high']:+.4f}]  p≈{s['p_value']:.3f}  "
            f"| beats static in {100 * s['win_rate_vs_static']:.1f}% of arrival orders"
        )
    print(
        f"\nStatic baseline warm-started on {alt_obj} instead: "
        f"acc {alt_static['accuracy_mean']:.4f}, F1 {alt_static['f1_mean']:.4f}"
    )
    print(
        f"Selected on validation: "
        + ", ".join(f"{m}={selected[m]}" for m in ("ogd", "aci", "rolling") if m in selected)
    )
    print(f"\nSaved everything to {out}")


if __name__ == "__main__":
    main()
