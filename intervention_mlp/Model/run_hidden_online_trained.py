#!/usr/bin/env python3
"""Online **training** + online calibration for the intervention discriminator.

``run_hidden_online_calibrated.py`` adapts only the decision threshold: the score
model is frozen after pre-training and every method argues over where to cut its
output. That caps the whole family at the score model's fixed ranking of frames —
measured at 0.807 pooled accuracy for an omniscient per-episode threshold, and no
causal rule reaches it.

This experiment lets the **model** adapt too. As held-out episodes stream in and
their ground truth is revealed, the MLP is fine-tuned on them and the calibrator
is re-fit to the updated model's score distribution.

Protocol (prequential, leakage-free)
------------------------------------
At step ``i`` the model weights ``W_i`` and threshold ``θ_i`` depend only on
episodes ``1..i-1`` (plus the fold's pre-training and validation data). The
arriving episode is scored with ``W_i``, labeled at ``θ_i``, and only afterwards
is its ground truth revealed and used to produce ``W_{i+1}`` and ``θ_{i+1}``.
Test-then-train, so reported accuracy is never fit on what it scores.

Design (2×2 over what adapts)
-----------------------------
``static``       frozen model, frozen θ                     (baseline)
``aci``          frozen model, adaptive θ                   (calibration only)
``train_static`` adaptive model, frozen θ                   (training only)
``train_aci``    adaptive model, adaptive θ                 (both)
``train_resweep`` adaptive model, θ re-swept on the re-scored buffer

The 2×2 is the point: ``train_static`` and ``aci`` isolate each effect, so the
combination can be checked for whether it actually adds anything over the better
single lever rather than being assumed to.

Why the calibrator must be re-fit after each update
----------------------------------------------------
Fine-tuning moves the score distribution, so a threshold — and ACI's conformal
pool of peak scores — computed under the old weights is stale. After each model
update the buffered episodes are **re-scored** under the current model and the
calibrator's state is rebuilt from those fresh scores. Skipping this silently
compares a new model against an old model's operating point.

Fine-tuning choices that matter at this scale
----------------------------------------------
* **Replay over the whole buffer**, not just the newest episode — one episode of
  ~70 frames would otherwise pull the model off its pre-training solution.
* **BatchNorm frozen in eval mode.** The trunk is BatchNorm1d; letting it update
  running statistics from a buffer of a few episodes corrupts the normalization
  the pre-trained weights depend on.
* **Low LR relative to pre-training**, selected on validation streams only.
* **Optional L2-SP** pull toward the pre-trained weights, an explicit knob on how
  far the model may drift from a solution fit on 9 tasks' worth of data.

Outputs: ``experiments/HiddenMLP/online_trained_1frame_soft/``.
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
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.train_eval_robot import (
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
from intervention_mlp.Utility.online_calibration import (
    ACICalibrator,
    EpisodeCurve,
    counts_to_metrics,
    fp_subtype,
    sweep_static_threshold,
)
from intervention_mlp.Utility.reproducibility import (
    PNG_STABLE_METADATA,
    enable_full_determinism,
    env_fingerprint,
    hash_json_obj,
    write_json_stable,
)

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "online_trained_1frame_soft"
)

PLOT_DPI = 300
METHOD_COLORS = {
    "static": "#8c8c8c",
    "aci": "#f58518",
    "train_static": "#4c78a8",
    "train_aci": "#e45756",
    "train_resweep": "#54a24b",
}
METHOD_LABELS = {
    "static": "static\n(frozen model, frozen θ)",
    "aci": "aci\n(frozen model, adaptive θ)",
    "train_static": "train+static\n(adaptive model, frozen θ)",
    "train_aci": "train+aci\n(both adaptive)",
    "train_resweep": "train+resweep\n(both adaptive)",
}
# Which lever each method turns on — drives the 2x2 read-out.
ADAPTS_MODEL = {"train_static", "train_aci", "train_resweep"}
ADAPTS_THETA = {"aci", "train_aci", "train_resweep"}


# --------------------------------------------------------------------------- #
# Per-episode index over the feature bundles
# --------------------------------------------------------------------------- #
@dataclass
class EpisodeIndex:
    """Row indices into a feature tensor, grouped by episode name."""

    rows: dict[str, np.ndarray]
    times: dict[str, np.ndarray]

    @classmethod
    def build(cls, meta: dict[str, Any]) -> "EpisodeIndex":
        ids = np.asarray(meta["episode_id"])
        starts = np.asarray(meta["window_start_sec"], dtype=np.float64)
        rows: dict[str, np.ndarray] = {}
        times: dict[str, np.ndarray] = {}
        for name in dict.fromkeys(ids.tolist()):
            idx = np.where(ids == name)[0]
            order = np.argsort(starts[idx], kind="mergesort")
            rows[name] = idx[order]
            times[name] = starts[idx][order]
        return cls(rows=rows, times=times)


@dataclass
class FoldData:
    """Everything one leave-one-task-out fold needs to run a stream."""

    label: str
    held_out_task: int
    base_state: dict[str, torch.Tensor]
    mean: torch.Tensor
    std: torch.Tensor
    theta0: float
    val_pool: list[float]
    val_names: list[str]
    test_names: list[str]
    # Frames the base model was pre-trained on, for rehearsal against drift.
    pretrain_rows: np.ndarray = field(repr=False, default=None)


# --------------------------------------------------------------------------- #
# The online learner
# --------------------------------------------------------------------------- #
class OnlineLearner:
    """Scores episodes with the current model and fine-tunes on revealed ones."""

    def __init__(
        self,
        fold: FoldData,
        *,
        model_factory,
        feats_train: torch.Tensor,
        y_train: torch.Tensor,
        idx_train: EpisodeIndex,
        feats_inf: torch.Tensor,
        idx_inf: EpisodeIndex,
        device: torch.device,
        lr: float,
        epochs_per_episode: int,
        batch_size: int,
        l2_sp: float,
        adapt_model: bool,
        rehearsal: float = 0.0,
        head_only: bool = False,
    ) -> None:
        self.fold = fold
        self.device = device
        self.feats_train = feats_train
        self.y_train = y_train
        self.idx_train = idx_train
        self.feats_inf = feats_inf
        self.idx_inf = idx_inf
        self.lr = lr
        self.epochs_per_episode = epochs_per_episode
        self.batch_size = batch_size
        self.l2_sp = l2_sp
        self.adapt_model = adapt_model
        self.rehearsal = float(rehearsal)
        self.head_only = bool(head_only)

        self.model = model_factory().to(device)
        self.model.load_state_dict(fold.base_state)
        self.model.eval()

        # Head-only: freeze the trunk. With ~70 frames per arriving episode the
        # full 4.8M-parameter model has far more capacity than the stream can
        # constrain, so restricting to the final layer is the cheapest guard
        # against the update destroying pre-trained structure.
        params = list(self.model.parameters())
        if adapt_model and head_only:
            for p in params:
                p.requires_grad_(False)
            last = None
            for m in self.model.modules():
                if isinstance(m, nn.Linear):
                    last = m
            for p in last.parameters():
                p.requires_grad_(True)
            trainable = list(last.parameters())
        else:
            trainable = params

        self.anchor = (
            [p.detach().clone() for p in trainable]
            if (adapt_model and l2_sp > 0) else None
        )
        self.trainable = trainable
        self.optimizer = (
            torch.optim.AdamW(trainable, lr=lr, weight_decay=0.0)
            if adapt_model else None
        )
        self.buffer: list[str] = []
        self.n_updates = 0

    # -- scoring ---------------------------------------------------------- #
    @torch.no_grad()
    def score_episode(self, name: str) -> np.ndarray:
        self.model.eval()
        rows = self.idx_inf.rows[name]
        x = self.feats_inf[rows].to(self.device, non_blocking=True)
        return torch.sigmoid(self.model(x)).float().cpu().numpy()

    def curve(self, name: str, human_first: float | None, task: int | None) -> EpisodeCurve:
        return EpisodeCurve(
            name=name,
            times=self.idx_inf.times[name],
            scores=self.score_episode(name),
            human_first_sec=human_first,
            window_sec=0.0,
            task=task,
        )

    # -- fine-tuning ------------------------------------------------------ #
    def observe(self, name: str) -> None:
        """Absorb a revealed episode: buffer it, then fine-tune on the buffer."""
        self.buffer.append(name)
        if not self.adapt_model:
            return

        rows = np.concatenate([self.idx_train.rows[n] for n in self.buffer])
        # Rehearsal: mix in frames the base model was pre-trained on. Without
        # it the update sees only the held-out task and drifts off the solution
        # that nine tasks' worth of data paid for.
        if self.rehearsal > 0 and self.fold.pretrain_rows is not None:
            n_reh = int(round(len(rows) * self.rehearsal))
            if n_reh > 0:
                g = np.random.default_rng(9000 + self.n_updates)
                pick = g.choice(self.fold.pretrain_rows, size=n_reh, replace=False)
                rows = np.concatenate([rows, pick])
        x = self.feats_train[rows].to(self.device)
        y = self.y_train[rows].to(self.device)

        pos = float(y.sum().item())
        neg = float((1.0 - y).clamp(min=0).sum().item())
        pos_weight = torch.tensor([neg / max(pos, 1e-6)], device=self.device)
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # train() for dropout, but BatchNorm stays in eval: a buffer of a few
        # episodes cannot re-estimate running stats without wrecking them.
        self.model.train()
        for m in self.model.modules():
            if isinstance(m, nn.BatchNorm1d):
                m.eval()

        n = len(rows)
        g = torch.Generator(device="cpu")
        g.manual_seed(1234 + self.n_updates)
        for _ in range(self.epochs_per_episode):
            perm = torch.randperm(n, generator=g)
            for s in range(0, n, self.batch_size):
                sel = perm[s : s + self.batch_size]
                if len(sel) < 2:
                    continue
                self.optimizer.zero_grad(set_to_none=True)
                loss = criterion(self.model(x[sel]), y[sel])
                if self.anchor is not None:
                    sp = sum(
                        ((p - a) ** 2).sum()
                        for p, a in zip(self.trainable, self.anchor)
                    )
                    loss = loss + self.l2_sp * sp
                loss.backward()
                self.optimizer.step()
        self.model.eval()
        self.n_updates += 1


# --------------------------------------------------------------------------- #
# One prequential stream
# --------------------------------------------------------------------------- #
def run_stream(
    fold: FoldData,
    order: list[str],
    *,
    method: str,
    learner_kwargs: dict[str, Any],
    human_first: dict[str, float | None],
    ep_task: dict[str, int],
    thresholds: np.ndarray,
    k: float,
    aci_params: dict[str, Any],
) -> dict[str, Any]:
    """Score each arriving episode, then update model and calibrator."""
    adapt_model = method in ADAPTS_MODEL
    learner = OnlineLearner(fold, adapt_model=adapt_model, **learner_kwargs)

    calib = None
    if method in ("aci", "train_aci"):
        calib = ACICalibrator(
            pool=list(fold.val_pool), fallback_theta=fold.theta0, **aci_params
        )

    theta = fold.theta0
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    subtypes = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    traj: list[dict[str, Any]] = []

    for step, name in enumerate(order):
        # ---- commit BEFORE seeing the label ----
        if calib is not None:
            theta = float(calib.threshold())
        ep = learner.curve(name, human_first[name], ep_task.get(name))
        model_t = ep.first_positive(theta)
        sub = fp_subtype(human_t=ep.human_first_sec, model_t=model_t, k=k)
        counts["fp" if sub.startswith("fp") else sub] += 1
        subtypes[sub] += 1
        traj.append(
            {
                "step": step, "episode": name, "threshold": theta,
                "label": "FP" if sub.startswith("fp") else sub.upper(),
                "subtype": sub,
            }
        )

        # ---- ground truth revealed: update model, then re-fit calibration ----
        if calib is not None:
            calib.update(ep, model_t=model_t, subtype=sub, threshold=theta)
        learner.observe(name)

        if adapt_model and learner.buffer:
            # The model moved, so every score computed under the old weights is
            # stale. Re-score the buffer and rebuild the calibrator's view of the
            # distribution before it is asked for the next threshold.
            fresh = [
                learner.curve(n, human_first[n], ep_task.get(n))
                for n in learner.buffer
            ]
            if calib is not None:
                calib.pool = list(fold.val_pool) + [
                    c.peak_score for c in fresh if not c.intervened
                ]
            if method == "train_resweep":
                best = sweep_static_threshold(
                    fresh, thresholds, k=k, objective="accuracy"
                )
                theta = float(best["threshold"])
        elif method == "train_resweep":
            theta = fold.theta0

    return {"counts": counts, "fp_split": subtypes, "trajectory": traj}


# --------------------------------------------------------------------------- #
# Phase 1: pre-train and checkpoint the base fold models
# --------------------------------------------------------------------------- #
def build_base_models(args: argparse.Namespace, out: Path) -> dict[str, Any]:
    """Train one model per leave-one-task-out fold and keep the weights.

    The calibration-only experiment discarded these, which is why its results
    cannot be rebuilt. Fine-tuning needs a starting point, so they are cached.
    """
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    episode_names = list(meta["episode_names"])
    ep_task = dict(zip(episode_names, list(meta["episode_task"])))
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])

    inf_cache = Path(str(args.data)).with_name(Path(args.data).stem + "_full_inference.pt")
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache, force=False)
    feats_inf, _ = load_hidden_features(inf_bundle, args.arch)
    idx_inf = EpisodeIndex.build(inf_bundle["meta"])

    human_first = {
        n: (lambda t: float(min(t)) if t else None)(
            collect_intervention_times(
                source_dir / n / "timestamp_annotations.json", streams=streams
            )
        )
        for n in episode_names
    }
    has_iv = {n: human_first[n] is not None for n in episode_names}

    folds: list[dict[str, Any]] = []
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)

    for t in sorted(set(ep_task.values())):
        te = [n for n in episode_names if ep_task[n] == t]
        rest = [n for n in episode_names if ep_task[n] != t]
        if not te or not rest:
            continue
        tr_set, va_set, _ = stratified_episode_split(
            rest, has_iv, test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train, seed=args.seed,
        )
        tr_mask = torch.from_numpy(np.isin(episode_ids, list(tr_set)))
        va_mask = torch.from_numpy(np.isin(episode_ids, list(va_set)))
        Xn, mean, std = normalize_train_stats(feats, tr_mask)

        model = build_hidden_model(
            args.arch, h_shape=feat_shape, hidden_dims=tuple(args.hidden),
            dropout=args.dropout, d_model=args.d_model,
        ).to(device)
        print(f"\n=== base model task{t} === train {int(tr_mask.sum())} frames")
        train_model(
            model, Xn[tr_mask], y[tr_mask], Xn[va_mask], y[va_mask],
            device=device, epochs=args.epochs, batch_size=args.batch_size,
            lr=args.lr, weight_decay=args.weight_decay, patience=args.patience,
            log_every=args.epochs, thr_step=args.thr_step,
        )

        # Validation curves under the base model: warm-start θ and the CP pool.
        model.eval()
        Xinf = apply_feature_norm(feats_inf, mean, std)
        val_curves: list[EpisodeCurve] = []
        with torch.no_grad():
            for n in sorted(va_set):
                rows = idx_inf.rows[n]
                p = torch.sigmoid(model(Xinf[rows].to(device))).float().cpu().numpy()
                val_curves.append(
                    EpisodeCurve(n, idx_inf.times[n], p, human_first[n], 0.0, ep_task[n])
                )
        best = sweep_static_threshold(
            val_curves, thresholds, k=args.k, objective="accuracy"
        )
        folds.append(
            {
                "label": f"task{t}",
                "held_out_task": int(t),
                "state": {kk: v.detach().cpu() for kk, v in model.state_dict().items()},
                "mean": mean.cpu(),
                "std": std.cpu(),
                "theta0": float(best["threshold"]),
                "val_pool": [c.peak_score for c in val_curves if not c.intervened],
                "val_names": sorted(va_set),
                "test_names": sorted(te),
                "pretrain_rows": np.where(tr_mask.numpy())[0],
            }
        )
        print(f"  theta0={best['threshold']:.2f} (val accuracy {best['accuracy']:.3f})")
        del model, Xn, Xinf
        if device.type == "cuda":
            torch.cuda.empty_cache()

    cache = {
        "folds": folds,
        "feat_shape": list(feat_shape),
        "config": {
            "arch": args.arch, "hidden": list(args.hidden), "dropout": args.dropout,
            "epochs": args.epochs, "lr": args.lr, "weight_decay": args.weight_decay,
            "batch_size": args.batch_size, "seed": args.seed, "k": args.k,
        },
    }
    torch.save(cache, out / "base_models.pt")
    print(f"\nCached base models -> {out / 'base_models.pt'}")
    return cache


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_methods(results: dict[str, dict[str, Any]], path: Path, *, k: float) -> None:
    methods = [m for m in METHOD_COLORS if m in results]
    accs = [results[m]["accuracy_mean"] for m in methods]
    errs = [results[m]["accuracy_std"] for m in methods]
    f1s = [results[m]["f1_mean"] for m in methods]
    f1e = [results[m]["f1_std"] for m in methods]

    x = np.arange(len(methods), dtype=float)
    w = 0.38
    fig, ax = plt.subplots(figsize=(11.5, 6.0))
    ax.bar(x - w / 2, accs, w, yerr=errs, capsize=4,
           color=[METHOD_COLORS[m] for m in methods],
           edgecolor="black", linewidth=0.7, label="accuracy")
    ax.bar(x + w / 2, f1s, w, yerr=f1e, capsize=4,
           color=[METHOD_COLORS[m] for m in methods], alpha=0.5, hatch="//",
           edgecolor="black", linewidth=0.7, label="F1")
    for xi, v, e in zip(x, accs, errs):
        ax.text(xi - w / 2, v + e + 0.015, f"{v:.4f}", ha="center", fontsize=8)
    for xi, v, e in zip(x, f1s, f1e):
        ax.text(xi + w / 2, v + e + 0.015, f"{v:.4f}", ha="center", fontsize=8)
    ax.axhline(results["static"]["accuracy_mean"], color="#8c8c8c",
               linestyle="--", linewidth=1.2,
               label=f"static accuracy = {results['static']['accuracy_mean']:.4f}")
    ax.set_xticks(x, [METHOD_LABELS[m] for m in methods], fontsize=8)
    ax.set_ylabel("Prequential episode-level score")
    ax.set_ylim(0, 1.02)
    ax.set_title(
        f"Online training + online calibration, leave-one-task-out (k=±{k:g}s)\n"
        f"test-then-train; error bars = std over arrival orders"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def plot_per_task(results: dict[str, dict[str, Any]], path: Path, *, k: float) -> None:
    methods = [m for m in METHOD_COLORS if m in results]
    labels = sorted(results[methods[0]]["per_fold_accuracy"], key=lambda s: (len(s), s))
    x = np.arange(len(labels) + 1, dtype=float)
    x[-1] += 0.6
    w = 0.8 / max(len(methods), 1)
    fig, ax = plt.subplots(figsize=(13.5, 5.6))
    for mi, m in enumerate(methods):
        vals = [results[m]["per_fold_accuracy"][t] for t in labels]
        vals.append(float(np.mean(vals)))
        off = (mi - (len(methods) - 1) / 2) * w
        ax.bar(x + off, vals, w, color=METHOD_COLORS[m], edgecolor="black",
               linewidth=0.5, label=METHOD_LABELS[m].replace("\n", " "))
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.0, rotation=90)
    ax.axvline((x[-2] + x[-1]) / 2, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, labels + ["MEAN"])
    ax.set_xlabel("Held-out task")
    ax.set_ylabel("Prequential accuracy")
    ax.set_ylim(0, 1.18)
    ax.set_title(f"Per-held-out-task accuracy (k=±{k:g}s)")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(methods), fontsize=7.5)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Hyperparameter selection on validation streams
# --------------------------------------------------------------------------- #
# ft_lr = 0 marks a frozen-model reference. Two of them are needed: comparing a
# fine-tuned+ACI config against a frozen+FIXED-theta baseline would credit
# fine-tuning with ACI's threshold adaptation, so the isolating reference is
# frozen model + ACI.
FT_GRID = [
    {"ft_lr": 0.0, "rehearsal": 0.0, "head_only": False, "l2_sp": 0.0,
     "_method": "static"},
    {"ft_lr": 0.0, "rehearsal": 0.0, "head_only": False, "l2_sp": 0.0,
     "_method": "aci"},
    {"ft_lr": 1e-6, "rehearsal": 0.0, "head_only": True, "l2_sp": 0.0},
    {"ft_lr": 1e-5, "rehearsal": 0.0, "head_only": True, "l2_sp": 0.0},
    {"ft_lr": 1e-4, "rehearsal": 0.0, "head_only": True, "l2_sp": 0.0},
    {"ft_lr": 1e-5, "rehearsal": 2.0, "head_only": True, "l2_sp": 0.0},
    {"ft_lr": 1e-4, "rehearsal": 2.0, "head_only": True, "l2_sp": 0.0},
    {"ft_lr": 1e-6, "rehearsal": 0.0, "head_only": False, "l2_sp": 0.0},
    {"ft_lr": 1e-5, "rehearsal": 2.0, "head_only": False, "l2_sp": 0.0},
    {"ft_lr": 1e-5, "rehearsal": 4.0, "head_only": False, "l2_sp": 1e-3},
]


def run_selection(
    args, folds, model_factory, feats, feats_inf_raw, y_train_all,
    idx_train, idx_inf, human_first, ep_task, thresholds, k,
    aci_params, device, out,
) -> int:
    """Sweep fine-tune settings on validation half-streams.

    Each fold's validation episodes are split in half: θ₀ is swept on one half
    and the other half is streamed, so the warm start is never fit on what it
    scores. Test episodes are untouched — the selected configuration transfers
    to them unchanged.
    """
    print(f"\nSELECTION on validation half-streams "
          f"({args.select_permutations} orders/config)")
    print("NOTE: validation episodes come from the nine PRE-TRAINING tasks, so "
          "they do not carry the task shift the test streams have. Settings "
          "chosen here may not be optimal for a genuinely unseen task.\n")

    sel_folds: list[FoldData] = []
    for f in folds:
        names = list(f.val_names)
        if len(names) < 4:
            continue
        rng = np.random.default_rng(args.seed + 1000 * f.held_out_task)
        perm = rng.permutation(len(names))
        half = len(names) // 2
        parts = [[names[i] for i in perm[:half]], [names[i] for i in perm[half:]]]
        for h in (0, 1):
            fit, stream = parts[h], parts[1 - h]
            if not fit or not stream:
                continue
            feats_inf = (feats_inf_raw.to(device) - f.mean) / f.std
            curves = []
            model = model_factory().to(device)
            model.load_state_dict(f.base_state)
            model.eval()
            with torch.no_grad():
                for n in fit:
                    pr = torch.sigmoid(
                        model(feats_inf[idx_inf.rows[n]])
                    ).float().cpu().numpy()
                    curves.append(EpisodeCurve(
                        n, idx_inf.times[n], pr, human_first[n], 0.0, ep_task[n]))
            best = sweep_static_threshold(
                curves, thresholds, k=k, objective="accuracy")
            sel_folds.append(FoldData(
                label=f"{f.label}/half{h}", held_out_task=f.held_out_task,
                base_state=f.base_state, mean=f.mean, std=f.std,
                theta0=float(best["threshold"]),
                val_pool=[c.peak_score for c in curves if not c.intervened],
                val_names=fit, test_names=stream,
                pretrain_rows=f.pretrain_rows,
            ))
            del model

    rows: list[dict[str, Any]] = []
    for cfg in FT_GRID:
        method = cfg.get("_method", "train_aci")
        accs = []
        for r in range(args.select_permutations):
            rng = np.random.default_rng(args.seed + r)
            pc = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            for f in sel_folds:
                feats_inf = (feats_inf_raw.to(device) - f.mean) / f.std
                feats_tr = (feats.to(device) - f.mean) / f.std
                order = [f.test_names[i] for i in rng.permutation(len(f.test_names))]
                res = run_stream(
                    f, order, method=method,
                    learner_kwargs=dict(
                        model_factory=model_factory, feats_train=feats_tr,
                        y_train=y_train_all, idx_train=idx_train,
                        feats_inf=feats_inf, idx_inf=idx_inf, device=device,
                        lr=max(cfg["ft_lr"], 1e-12),
                        epochs_per_episode=args.ft_epochs,
                        batch_size=args.ft_batch_size, l2_sp=cfg["l2_sp"],
                        rehearsal=cfg["rehearsal"], head_only=cfg["head_only"],
                    ),
                    human_first=human_first, ep_task=ep_task,
                    thresholds=thresholds, k=k, aci_params=aci_params,
                )
                for kk in pc:
                    pc[kk] += res["counts"][kk]
            accs.append(counts_to_metrics(pc)["accuracy"])
        m = float(np.mean(accs))
        rows.append({"params": cfg, "val_accuracy": m,
                     "val_std": float(np.std(accs))})
        tag = (f"  <- FROZEN MODEL ref ({method})" if cfg["ft_lr"] == 0.0 else "")
        print(f"  {method:12s} lr={cfg['ft_lr']:<7g} reh={cfg['rehearsal']:<4g} "
              f"head_only={str(cfg['head_only']):<5s} l2sp={cfg['l2_sp']:<6g} "
              f"-> val acc {m:.4f} +/- {np.std(accs):.4f}{tag}")

    ref_static = next(r for r in rows
                      if r["params"].get("_method") == "static")["val_accuracy"]
    ref_aci = next(r for r in rows
                   if r["params"].get("_method") == "aci")["val_accuracy"]
    tuned = [r for r in rows if r["params"]["ft_lr"] > 0.0]
    tuned.sort(key=lambda r: -r["val_accuracy"])
    print(f"\nfrozen model + fixed theta (static) : {ref_static:.4f}")
    print(f"frozen model + ACI theta            : {ref_aci:.4f}   "
          f"<- the isolating reference")
    print(f"best fine-tuned + ACI               : {tuned[0]['val_accuracy']:.4f}  "
          f"{ {k: v for k, v in tuned[0]['params'].items() if not k.startswith('_')} }")
    print(f"\n  gain from THRESHOLD adaptation alone : {ref_aci - ref_static:+.4f}")
    print(f"  additional gain from FINE-TUNING     : "
          f"{tuned[0]['val_accuracy'] - ref_aci:+.4f}")
    write_json_stable(out / "finetune_selection.json",
                      {"grid": rows,
                       "frozen_static_reference": ref_static,
                       "frozen_aci_reference": ref_aci,
                       "selected": tuned[0]["params"],
                       "gain_threshold_only": ref_aci - ref_static,
                       "gain_finetune_over_aci": tuned[0]["val_accuracy"] - ref_aci,
                       "note": "validation half-streams; test never used"})
    return 0


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> int:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--arch", default="single")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--permutations", type=int, default=30,
                   help="Arrival orders per method (online training makes each "
                        "stream far costlier than the calibration-only study).")
    p.add_argument("--ft-lr", type=float, default=1e-5, help="Fine-tune LR.")
    p.add_argument("--ft-epochs", type=int, default=1,
                   help="Passes over the replay buffer per revealed episode.")
    p.add_argument("--ft-batch-size", type=int, default=128)
    p.add_argument("--l2-sp", type=float, default=0.0,
                   help="L2 pull toward pre-trained weights (0 disables).")
    p.add_argument("--rehearsal", type=float, default=0.0,
                   help="Pre-training frames mixed in, as a multiple of buffer size.")
    p.add_argument("--head-only", action="store_true",
                   help="Fine-tune only the final linear layer.")
    p.add_argument("--retrain", action="store_true")
    p.add_argument("--methods", nargs="+", default=list(METHOD_COLORS))
    p.add_argument(
        "--select", action="store_true",
        help="Sweep fine-tune hyperparameters on VALIDATION half-streams and "
             "exit. Test episodes are never touched.",
    )
    p.add_argument("--select-permutations", type=int, default=8)
    args = p.parse_args()

    det = enable_full_determinism(args.seed)
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    k = float(args.k)
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)

    # ---- Phase 1: base models ----
    cache_path = out / "base_models.pt"
    if cache_path.is_file() and not args.retrain:
        print(f"Loading base models <- {cache_path}")
        cache = torch.load(cache_path, weights_only=False)
    else:
        cache = build_base_models(args, out)

    # ---- shared feature tensors ----
    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y_train_all = bundle["y"].float()
    meta = bundle["meta"]
    idx_train = EpisodeIndex.build(meta)
    episode_names = list(meta["episode_names"])
    ep_task = dict(zip(episode_names, list(meta["episode_task"])))
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    inf_cache = Path(str(args.data)).with_name(Path(args.data).stem + "_full_inference.pt")
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache, force=False)
    feats_inf_raw, _ = load_hidden_features(inf_bundle, args.arch)
    idx_inf = EpisodeIndex.build(inf_bundle["meta"])
    human_first = {
        n: (lambda t: float(min(t)) if t else None)(
            collect_intervention_times(
                source_dir / n / "timestamp_annotations.json", streams=streams
            )
        )
        for n in episode_names
    }

    aci_params = {"alpha_target": 0.4, "gamma": 0.02, "err_source": "all"}

    def model_factory():
        return build_hidden_model(
            args.arch, h_shape=tuple(cache["feat_shape"]),
            hidden_dims=tuple(args.hidden), dropout=args.dropout, d_model=args.d_model,
        )

    folds: list[FoldData] = []
    for f in cache["folds"]:
        folds.append(
            FoldData(
                label=f["label"], held_out_task=f["held_out_task"],
                base_state={kk: v.to(device) for kk, v in f["state"].items()},
                mean=f["mean"].to(device), std=f["std"].to(device),
                theta0=f["theta0"], val_pool=f["val_pool"],
                val_names=f["val_names"], test_names=f["test_names"],
                pretrain_rows=f.get("pretrain_rows"),
            )
        )

    # ---- optional: hyperparameter selection on validation half-streams ----
    if args.select:
        return run_selection(
            args, folds, model_factory, feats, feats_inf_raw, y_train_all,
            idx_train, idx_inf, human_first, ep_task, thresholds, k,
            aci_params, device, out,
        )

    print(f"\nDevice {device} | {len(folds)} folds | "
          f"{sum(len(f.test_names) for f in folds)} held-out episodes | "
          f"{args.permutations} arrival orders | k=±{k:g}s")
    print(f"Fine-tune: lr={args.ft_lr} epochs/ep={args.ft_epochs} "
          f"batch={args.ft_batch_size} l2_sp={args.l2_sp} "
          f"rehearsal={args.rehearsal} head_only={args.head_only}")

    # ---- Phase 2: prequential streams ----
    results: dict[str, dict[str, Any]] = {}
    for method in args.methods:
        pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        pooled_fp = {kk: 0 for kk in
                     ("tp", "fn", "tn", "fp_no_human", "fp_early", "fp_late")}
        per_perm: list[dict[str, Any]] = []
        per_fold_hits: dict[str, list[int]] = {f.label: [0, 0] for f in folds}

        for r in range(args.permutations):
            rng = np.random.default_rng(args.seed + r)
            pc = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
            for f in folds:
                # Normalize with THIS fold's stats; features differ per fold.
                feats_inf = (feats_inf_raw.to(device) - f.mean) / f.std
                feats_tr = (feats.to(device) - f.mean) / f.std
                order = [f.test_names[i] for i in rng.permutation(len(f.test_names))]
                res = run_stream(
                    f, order, method=method,
                    learner_kwargs=dict(
                        model_factory=model_factory,
                        feats_train=feats_tr, y_train=y_train_all,
                        idx_train=idx_train, feats_inf=feats_inf, idx_inf=idx_inf,
                        device=device, lr=args.ft_lr,
                        epochs_per_episode=args.ft_epochs,
                        batch_size=args.ft_batch_size, l2_sp=args.l2_sp,
                        rehearsal=args.rehearsal, head_only=args.head_only,
                    ),
                    human_first=human_first, ep_task=ep_task,
                    thresholds=thresholds, k=k, aci_params=aci_params,
                )
                for kk in pc:
                    pc[kk] += res["counts"][kk]
                for kk in pooled_fp:
                    pooled_fp[kk] += res["fp_split"][kk]
                hits = sum(1 for t in res["trajectory"] if t["label"] in ("TP", "TN"))
                per_fold_hits[f.label][0] += hits
                per_fold_hits[f.label][1] += len(res["trajectory"])
            for kk in pooled:
                pooled[kk] += pc[kk]
            per_perm.append(counts_to_metrics(pc))
            if (r + 1) % 5 == 0 or r == 0:
                acc = np.mean([m["accuracy"] for m in per_perm])
                print(f"  {method:14s} order {r+1:3d}/{args.permutations}  "
                      f"running acc {acc:.4f}")

        accs = np.array([m["accuracy"] for m in per_perm])
        f1s = np.array([m["f1"] for m in per_perm])
        results[method] = {
            "accuracy_mean": float(accs.mean()),
            "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
            "accuracy_min": float(accs.min()), "accuracy_max": float(accs.max()),
            "f1_mean": float(f1s.mean()),
            "f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
            "pooled": counts_to_metrics(pooled),
            "pooled_fp_split": pooled_fp,
            "per_fold_accuracy": {
                kk: v[0] / max(v[1], 1) for kk, v in per_fold_hits.items()
            },
            "adapts_model": method in ADAPTS_MODEL,
            "adapts_threshold": method in ADAPTS_THETA,
        }
        print(f"  {method:14s} acc {accs.mean():.4f} ± "
              f"{results[method]['accuracy_std']:.4f} | F1 {f1s.mean():.4f}")

    # ---- report ----
    base = results.get("static", {}).get("accuracy_mean", float("nan"))
    print("\n" + "=" * 74)
    print(f"ONLINE TRAINING + CALIBRATION — leave-one-task-out, k=±{k:g}s")
    print("=" * 74)
    print(f"{'method':16s}{'model':>7s}{'theta':>7s}{'accuracy':>19s}{'F1':>9s}"
          f"{'vs static':>11s}")
    for m in args.methods:
        if m not in results:
            continue
        r = results[m]
        print(f"{m:16s}{'adapt' if r['adapts_model'] else 'fixed':>7s}"
              f"{'adapt' if r['adapts_threshold'] else 'fixed':>7s}"
              f"{r['accuracy_mean']:11.4f} ± {r['accuracy_std']:.4f}"
              f"{r['f1_mean']:9.4f}{r['accuracy_mean'] - base:+11.4f}")

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tolerance_k_sec": k,
        "protocol": {
            "evaluation": "prequential (test-then-train): W_i and theta_i use only episodes 1..i-1",
            "streams": "leave-one-task-out; one stream per held-out task",
            "arrival_orders": args.permutations,
            "online_training": (
                "fine-tune on a replay buffer of all revealed episodes in the "
                "stream; BatchNorm frozen in eval mode"
            ),
            "recalibration": (
                "after each model update the buffer is re-scored under the "
                "current weights and the calibrator state rebuilt"
            ),
            "design": "2x2 over {model fixed/adaptive} x {threshold fixed/adaptive}",
        },
        "finetune": {
            "lr": args.ft_lr, "epochs_per_episode": args.ft_epochs,
            "batch_size": args.ft_batch_size, "l2_sp": args.l2_sp,
            "rehearsal": args.rehearsal, "head_only": args.head_only,
            "batchnorm": "frozen (eval mode) during fine-tuning",
            "replay": "all revealed episodes in the current stream",
        },
        "aci_params": aci_params,
        "base_model": cache["config"],
        "warm_start_thresholds": {f.label: f.theta0 for f in folds},
        "results": results,
        "determinism": det,
        "environment": env_fingerprint(),
    }
    summary["content_sha256"] = hash_json_obj(
        {kk: vv for kk, vv in summary.items() if kk != "generated_utc"}
    )
    write_json_stable(out / "summary.json", summary)

    plot_methods(results, out / "method_comparison.png", k=k)
    plot_per_task(results, out / "per_task_accuracy.png", k=k)
    print(f"\nSaved -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
