#!/usr/bin/env python3
"""Online calibration of the gate-relative (additive) exponential threshold.

The frozen score curves and active-3s gripper gates of the additive
exponential experiment are reused; nothing is retrained.  The decision rule is
``theta(tau) = c + a*exp(-b*tau)`` with ``tau`` the time since the start of
the gate interval containing the sample.  Held-out episodes stream in
prequentially (test-then-train): parameters are committed before each episode
is scored and only then updated from its revealed label.

Update rule (``exp_ogd``) — ``b`` stays frozen; ``(a, c)`` move by the chain
rule through the threshold at the gate-relative error location ``tau*`` with
weight ``w = exp(-b*tau*)``:

* ``fp_no_human`` / ``fp_early`` at crossing ``tau*``:  ``c += g``, ``a += g*w``
* ``fn`` (and ``fp_late`` when directional): ``c -= g``, ``a -= g*w`` at the
  nearest-miss point — the in-gate sample within ±k of the human mark where
  ``score - theta`` is largest.  If no gated sample exists in that window the
  episode is unwinnable by thresholding and no update is made.
* ``tp`` / ``tn``: no update.  After every step ``(a, c)`` are projected back
  to ``a >= 0``, ``c in [0, 1]``, ``a + c <= 1`` (``a`` shrinks first).

Methods compared at k=±1 s: ``static`` (frozen validation-searched additive
params), ``const_ogd`` (scalar-threshold DirectionalOGD on the same gated
curves — does adapting the exponential beat adapting a constant?), and
``exp_ogd``.  Hyperparameters are selected on validation half-streams only,
exactly as in ``run_hidden_online_calibrated``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential import (
    LOCAL_AC_STEPS,
    broad_candidates,
    canonical,
    local_candidates,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    DEFAULT_CURVES,
    DEFAULT_SOURCE,
    GateGeometry,
    build_geometry_map,
    candidate_metrics,
    first_crossing,
    search_params,
    theta_at,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    EXPECTED_CURVES_HASH,
    build_gated_folds,
)
from intervention_mlp.Utility.gripper_activity import run_internal_assertions
from intervention_mlp.Utility.online_calibration import (
    DirectionalOGDCalibrator,
    EpisodeCurve,
    conformal_quantile,
    counts_to_metrics,
    fp_subtype,
    paired_bootstrap,
    sweep_static_threshold,
)
from intervention_mlp.Utility.reproducibility import hash_score_curves

DEFAULT_ADDITIVE = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_ORACLE = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "oracle_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_OUTPUT = REPO_ROOT / "experiments/HiddenMLP/online_gated_exponential_additive"

METHOD_COLORS = {
    "static": "#8c8c8c",
    "const_ogd": "#54a24b",
    "exp_ogd": "#4c78a8",
    "exp_aci": "#f58518",
    "exp_pa": "#e45756",
    "prefix_ftl": "#72b7b2",
    "hedge": "#eeca3b",
    "batch_refit": "#9d755d",
    "batch_retrain": "#e377c2",
    "hindsight": "#b279a2",
}
METHOD_LABELS = {
    "static": "static (frozen a,b,c)",
    "const_ogd": "scalar-θ OGD",
    "exp_ogd": "exponential (a,c) OGD",
    "exp_aci": "exponential ACI (floor c)",
    "exp_pa": "PA margin (a,c)",
    "prefix_ftl": "prefix FTL (+val prior)",
    "hedge": "hedge (experts)",
    "batch_refit": "batch refit every 5 (val+seen)",
    "batch_retrain": "batch RETRAIN every 5",
    "hindsight": "best exp params (hindsight)",
}
ALL_METHODS = (
    "static", "const_ogd", "exp_ogd", "exp_aci", "exp_pa", "prefix_ftl", "hedge",
    "batch_refit",
)
# A-priori expert portfolio for hedge: constants across the typical operating
# band plus bumps spanning the decay regimes seen in validation searches.
# Chosen without reference to any held-out data.
HEDGE_ARCHETYPES = (
    (0.0, 0.0, 0.86),
    (0.0, 0.0, 0.90),
    (0.0, 0.0, 0.92),
    (0.0, 0.0, 0.94),
    (0.0, 0.0, 0.96),
    (0.10, 1.2, 0.86),
    (0.20, 1.2, 0.76),
    (0.30, 0.1, 0.65),
    (0.15, 0.4, 0.80),
    (0.10, 0.05, 0.85),
)
PLOT_DPI = 300


# --------------------------------------------------------------------------- #
# Calibrators over exponential parameters
# --------------------------------------------------------------------------- #
class ExponentialCalibrator:
    """Expose (a, b, c), then absorb one labeled episode."""

    def params(self) -> tuple[float, float, float]:
        raise NotImplementedError

    def update(
        self,
        episode: EpisodeCurve,
        geometry: GateGeometry,
        *,
        model_t: float | None,
        hit_index: int | None,
        subtype: str,
        k: float,
    ) -> None:
        """Absorb ground truth for the episode just scored."""

    def state(self) -> dict[str, Any]:
        return {}


class StaticExponential(ExponentialCalibrator):
    name = "static"

    def __init__(self, params0: Sequence[float]) -> None:
        self._params = tuple(float(v) for v in params0)

    def params(self) -> tuple[float, float, float]:
        return self._params


class ExponentialOGD(ExponentialCalibrator):
    """Directional OGD on (a, c) with frozen decay rate b.

    The step at gate-relative error time tau* follows the chain rule:
    d(theta)/dc = 1 and d(theta)/da = exp(-b*tau*), so a mistake at a gate
    onset moves the bump and the floor together while a mistake deep inside a
    gate moves essentially only the floor.
    """

    name = "exp_ogd"

    def __init__(
        self,
        params0: Sequence[float],
        *,
        gamma: float,
        directional: bool = True,
    ) -> None:
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        self.a, self.b, self.c = (float(v) for v in params0)
        self.gamma = float(gamma)
        self.directional = bool(directional)

    def params(self) -> tuple[float, float, float]:
        return (self.a, self.b, self.c)

    def _project(self) -> None:
        self.c = float(min(max(self.c, 0.0), 1.0))
        self.a = float(min(max(self.a, 0.0), 1.0))
        if self.a + self.c > 1.0:
            self.a = 1.0 - self.c

    def update(self, episode, geometry, *, model_t, hit_index, subtype, k) -> None:
        if subtype in ("tp", "tn"):
            return
        ends, rel, enabled = geometry
        raise_like = subtype in ("fp_no_human", "fp_early") or (
            subtype == "fp_late" and not self.directional
        )
        if raise_like:
            assert hit_index is not None
            sign = +1.0
            tau = float(rel[hit_index])
        else:  # fn, or fp_late under the directional rule
            human = episode.human_first_sec
            assert human is not None
            window = enabled & (ends >= human - k) & (ends <= human + k)
            if not window.any():
                return  # no gated sample where a timely fire could exist
            sign = -1.0
            thetas = theta_at(rel, (self.a, self.b, self.c))
            gaps = episode.scores - thetas
            indices = np.flatnonzero(window)
            tau = float(rel[indices[int(np.argmax(gaps[indices]))]])
        w = float(np.exp(-self.b * tau))
        self.c += sign * self.gamma
        self.a += sign * self.gamma * w
        self._project()

    def state(self) -> dict[str, Any]:
        return {
            "gamma": self.gamma,
            "directional": self.directional,
            "a": self.a,
            "b": self.b,
            "c": self.c,
        }


class ScalarOGD(ExponentialCalibrator):
    """DirectionalOGDCalibrator wrapped as the constant member (a=0, b=0, c=θ)."""

    name = "const_ogd"

    def __init__(self, theta0: float, *, gamma: float, directional: bool = True) -> None:
        self.inner = DirectionalOGDCalibrator(
            theta0, gamma=gamma, directional=directional
        )

    def params(self) -> tuple[float, float, float]:
        return (0.0, 0.0, float(self.inner.threshold()))

    def update(self, episode, geometry, *, model_t, hit_index, subtype, k) -> None:
        self.inner.update(
            episode,
            model_t=model_t,
            subtype=subtype,
            threshold=self.inner.threshold(),
        )

    def state(self) -> dict[str, Any]:
        return self.inner.state()


class ExponentialPA(ExponentialCalibrator):
    """Passive-aggressive margin updates on (a, c) with frozen b.

    Where ExponentialOGD steps by a fixed gamma, this steps by exactly the
    threshold change needed to flip the mistaken episode (capped at c_cap):
    the raise that kills a spurious crossing, or the drop that creates a
    timely one at the nearest-miss point.  Correct episodes leave the
    parameters untouched (passive).
    """

    name = "exp_pa"

    def __init__(
        self,
        params0: Sequence[float],
        *,
        c_cap: float,
        directional: bool = True,
    ) -> None:
        if c_cap <= 0:
            raise ValueError(f"c_cap must be > 0, got {c_cap}")
        self.a, self.b, self.c = (float(v) for v in params0)
        self.c_cap = float(c_cap)
        self.directional = bool(directional)

    def params(self) -> tuple[float, float, float]:
        return (self.a, self.b, self.c)

    def _project(self) -> None:
        self.c = float(min(max(self.c, 0.0), 1.0))
        self.a = float(min(max(self.a, 0.0), 1.0))
        if self.a + self.c > 1.0:
            self.a = 1.0 - self.c

    def update(self, episode, geometry, *, model_t, hit_index, subtype, k) -> None:
        if subtype in ("tp", "tn"):
            return
        ends, rel, enabled = geometry
        raise_like = subtype in ("fp_no_human", "fp_early") or (
            subtype == "fp_late" and not self.directional
        )
        thetas = theta_at(rel, (self.a, self.b, self.c))
        if raise_like:
            assert hit_index is not None
            sign = +1.0
            tau = float(rel[hit_index])
            gap = float(episode.scores[hit_index] - thetas[hit_index]) + 1e-6
        else:  # fn, or fp_late under the directional rule
            human = episode.human_first_sec
            assert human is not None
            window = enabled & (ends >= human - k) & (ends <= human + k)
            if not window.any():
                return
            sign = -1.0
            gaps = episode.scores - thetas
            indices = np.flatnonzero(window)
            best = indices[int(np.argmax(gaps[indices]))]
            tau = float(rel[best])
            gap = float(thetas[best] - episode.scores[best])
        w = float(np.exp(-self.b * tau))
        step = min(self.c_cap, max(gap, 0.0) / (1.0 + w * w))
        self.c += sign * step
        self.a += sign * step * w
        self._project()

    def state(self) -> dict[str, Any]:
        return {
            "c_cap": self.c_cap,
            "directional": self.directional,
            "a": self.a,
            "b": self.b,
            "c": self.c,
        }


def build_counterfactual_outcomes(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    candidates: Sequence[tuple[float, float, float]],
    *,
    k: float,
) -> dict[str, np.ndarray]:
    """For each episode: a bool vector of which candidates classify it correctly.

    Uses the full score curve, so one labeled episode grades EVERY candidate at
    once — the information the sign-based updates throw away.
    """
    params = np.asarray(candidates, dtype=np.float64)
    outcomes: dict[str, np.ndarray] = {}
    for episode in episodes:
        ends, rel, _ = geometry[episode.name]
        threshold = (
            params[:, 2, None]
            + params[:, 0, None] * np.exp(-params[:, 1, None] * rel[None, :])
        )
        crossed = episode.scores[None, :] >= threshold
        any_crossed = crossed.any(axis=1)
        first = crossed.argmax(axis=1)
        model_t = np.where(any_crossed, ends[first], np.nan)
        if episode.human_first_sec is None:
            correct = ~any_crossed
        else:
            with np.errstate(invalid="ignore"):
                correct = any_crossed & (
                    np.abs(model_t - episode.human_first_sec) <= k
                )
        outcomes[episode.name] = correct
    return outcomes


def ftl_candidates(params0: Sequence[float]) -> list[tuple[float, float, float]]:
    """Broad grid plus the warm start's local refinement neighborhoods."""
    candidates = set(broad_candidates())
    candidates.add(canonical(params0))
    for step in LOCAL_AC_STEPS:
        candidates.update(local_candidates(params0, step))
    return sorted(candidates)


class PrefixFTL(ExponentialCalibrator):
    """Follow-the-leader over a candidate grid, smoothed by a validation prior.

    Each candidate's score is a pseudo-count blend: the warm-start fit set
    contributes ``prior_weight`` pseudo-episodes at its validation accuracy,
    and every revealed test episode contributes its counterfactual 0/1
    outcome.  The played candidate is the current leader, so by stream end the
    selection approaches what the hindsight oracle would pick.
    """

    name = "prefix_ftl"

    def __init__(self, ctx: dict[str, Any], *, prior_weight: float) -> None:
        if prior_weight <= 0:
            raise ValueError(f"prior_weight must be > 0, got {prior_weight}")
        self.candidates: np.ndarray = ctx["candidates"]
        self.val_acc: np.ndarray = ctx["val_acc"]
        self.outcomes: dict[str, np.ndarray] = ctx["outcomes"]
        self.m = float(prior_weight)
        self.wins = np.zeros(len(self.candidates), dtype=np.float64)
        self.n = 0

    def params(self) -> tuple[float, float, float]:
        score = (self.m * self.val_acc + self.wins) / (self.m + self.n)
        index = int(np.argmax(score))
        a, b, c = self.candidates[index]
        return (float(a), float(b), float(c))

    def update(self, episode, geometry, *, model_t, hit_index, subtype, k) -> None:
        correct = self.outcomes.get(episode.name)
        if correct is not None:
            self.wins += correct
            self.n += 1

    def state(self) -> dict[str, Any]:
        return {"prior_weight": self.m, "n_observed": self.n}


class HedgeExperts(ExponentialCalibrator):
    """Multiplicative weights over a small expert portfolio of parameter vectors.

    Full-information Hedge: every revealed episode grades every expert
    counterfactually.  The played expert is the current weight leader; ties
    keep the warm start (expert 0).
    """

    name = "hedge"

    def __init__(self, ctx: dict[str, Any], *, eta: float) -> None:
        if eta <= 0:
            raise ValueError(f"eta must be > 0, got {eta}")
        self.experts: np.ndarray = ctx["experts"]
        self.outcomes: dict[str, np.ndarray] = ctx["outcomes"]
        self.eta = float(eta)
        self.log_weights = np.zeros(len(self.experts), dtype=np.float64)

    def params(self) -> tuple[float, float, float]:
        index = int(np.argmax(self.log_weights))
        a, b, c = self.experts[index]
        return (float(a), float(b), float(c))

    def update(self, episode, geometry, *, model_t, hit_index, subtype, k) -> None:
        correct = self.outcomes.get(episode.name)
        if correct is not None:
            self.log_weights -= self.eta * (1.0 - correct.astype(np.float64))

    def state(self) -> dict[str, Any]:
        return {"eta": self.eta, "leader": int(np.argmax(self.log_weights))}


class BatchRefit(ExponentialCalibrator):
    """Every ``batch_size`` revealed episodes, refit (a, b, c) on ALL data.

    The refit is the deterministic grid search over the full validation set
    plus every observed test episode, all weighted equally — "just recalibrate
    with the new data" — computed instantly from precomputed counterfactual
    outcomes.  Between refits the parameters stay frozen.
    """

    name = "batch_refit"

    def __init__(
        self,
        ctx: dict[str, Any],
        params0: Sequence[float],
        *,
        batch_size: int = 5,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        self.candidates: np.ndarray = ctx["candidates"]
        self.val_wins: np.ndarray = ctx["val_acc"] * float(ctx["n_fit"])
        self.n_fit = float(ctx["n_fit"])
        self.outcomes: dict[str, np.ndarray] = ctx["outcomes"]
        self.batch_size = int(batch_size)
        self.current = tuple(float(v) for v in params0)
        self.wins = np.zeros(len(self.candidates), dtype=np.float64)
        self.n = 0

    def params(self) -> tuple[float, float, float]:
        return self.current

    def update(self, episode, geometry, *, model_t, hit_index, subtype, k) -> None:
        correct = self.outcomes.get(episode.name)
        if correct is None:
            return
        self.wins += correct
        self.n += 1
        if self.n % self.batch_size == 0:
            score = (self.val_wins + self.wins) / (self.n_fit + self.n)
            index = int(np.argmax(score))
            a, b, c = self.candidates[index]
            self.current = (float(a), float(b), float(c))

    def state(self) -> dict[str, Any]:
        return {
            "batch_size": self.batch_size,
            "n_observed": self.n,
            "params": list(self.current),
        }


def conformal_floor_score(
    episode: EpisodeCurve, geometry: GateGeometry, a: float, b: float
) -> float:
    """Largest floor c at which the episode still triggers under shape (a, b).

    The episode fires iff c <= max over in-gate samples of
    ``score(tau) - a*exp(-b*tau)``, so this scalar plays exactly the role peak
    scores play for the scalar ACI calibrator (and reduces to the gated peak
    score at a=0).  Episodes with no gated samples can never fire: -1.0.
    """
    _, rel, enabled = geometry
    if not enabled.any():
        return -1.0
    values = episode.scores[enabled] - a * np.exp(-b * rel[enabled])
    return float(np.max(values))


class ExponentialACI(ExponentialCalibrator):
    """Adaptive conformal inference on the floor c with frozen shape (a, b).

    c is the conformal ``1 - alpha_t`` quantile of ``conformal_floor_score``
    values from successful episodes; ``alpha_t`` is driven toward the target
    false-alarm rate by ``alpha_{t+1} = alpha_t + gamma*(alpha_target - err_t)``,
    mirroring ACICalibrator's two err sources.
    """

    name = "exp_aci"

    def __init__(
        self,
        shape: tuple[float, float],
        pool: Sequence[float],
        *,
        alpha_target: float,
        gamma: float,
        err_source: str = "success_only",
        fallback_c: float = 0.9,
        alpha_min: float = 1e-3,
        alpha_max: float = 0.999,
    ) -> None:
        if not (0.0 < alpha_target < 1.0):
            raise ValueError(f"alpha_target must be in (0,1), got {alpha_target}")
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        if err_source not in ("success_only", "all"):
            raise ValueError(f"unknown err_source {err_source!r}")
        self.a, self.b = (float(v) for v in shape)
        self.pool = [float(v) for v in pool]
        self.alpha_target = float(alpha_target)
        self.alpha = float(alpha_target)
        self.gamma = float(gamma)
        self.err_source = err_source
        self.fallback_c = float(fallback_c)
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)

    def params(self) -> tuple[float, float, float]:
        if not self.pool:
            return (self.a, self.b, self.fallback_c)
        c = conformal_quantile(self.pool, self.alpha)
        return (self.a, self.b, float(min(max(c, 0.0), 1.0)))

    def update(self, episode, geometry, *, model_t, hit_index, subtype, k) -> None:
        if not episode.intervened:
            self.pool.append(
                conformal_floor_score(episode, geometry, self.a, self.b)
            )
        if self.err_source == "success_only":
            if episode.intervened:
                return
            err = 1.0 if model_t is not None else 0.0
        else:
            err = 1.0 if subtype.startswith("fp") else 0.0
        self.alpha = float(
            np.clip(
                self.alpha + self.gamma * (self.alpha_target - err),
                self.alpha_min,
                self.alpha_max,
            )
        )

    def state(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "alpha_target": self.alpha_target,
            "gamma": self.gamma,
            "err_source": self.err_source,
            "n_pool": len(self.pool),
            "a": self.a,
            "b": self.b,
        }


# --------------------------------------------------------------------------- #
# Prequential evaluation with parametric thresholds
# --------------------------------------------------------------------------- #
def run_prequential(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    calibrator: ExponentialCalibrator,
    *,
    k: float,
) -> dict[str, Any]:
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    subtypes = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    trajectory: list[dict[str, Any]] = []
    for step, episode in enumerate(episodes):
        params = calibrator.params()  # committed BEFORE seeing the label
        model_t, _, _, hit_index = first_crossing(
            episode, geometry[episode.name], params
        )
        sub = fp_subtype(human_t=episode.human_first_sec, model_t=model_t, k=k)
        subtypes[sub] += 1
        counts["fp" if sub.startswith("fp") else sub] += 1
        trajectory.append(
            {
                "step": step,
                "episode": episode.name,
                "task": episode.task,
                "a": params[0],
                "b": params[1],
                "c": params[2],
                "human_first_sec": episode.human_first_sec,
                "model_first_sec": model_t,
                "label": "FP" if sub.startswith("fp") else sub.upper(),
                "subtype": sub,
                "running_accuracy": (counts["tp"] + counts["tn"]) / (step + 1),
            }
        )
        calibrator.update(
            episode,
            geometry[episode.name],
            model_t=model_t,
            hit_index=hit_index,
            subtype=sub,
            k=k,
        )
    return {
        "counts": counts,
        "fp_split": subtypes,
        "trajectory": trajectory,
        "final_state": calibrator.state(),
        **counts_to_metrics(counts),
    }


def evaluate_streams(
    groups: Sequence[Sequence[EpisodeCurve]],
    geometry: dict[str, GateGeometry],
    make_calibrator: Callable[[int], ExponentialCalibrator],
    *,
    k: float,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Mirror of online_calibration.evaluate_streams for parametric thresholds."""
    per_perm: list[dict[str, float | int]] = []
    pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pooled_fp = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    example_trajectories: list[list[dict[str, Any]]] = []
    max_len = max((len(g) for g in groups), default=0)
    ra_sum = np.zeros(max_len, dtype=np.float64)
    ra_cnt = np.zeros(max_len, dtype=np.float64)
    ep_correct: dict[str, list[int]] = {}
    for r in range(n_permutations):
        rng = np.random.default_rng(seed + r)
        perm_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for g_idx, group in enumerate(groups):
            order = rng.permutation(len(group))
            stream = [group[i] for i in order]
            res = run_prequential(stream, geometry, make_calibrator(g_idx), k=k)
            for key in perm_counts:
                perm_counts[key] += res["counts"][key]
            for key in pooled_fp:
                pooled_fp[key] += res["fp_split"][key]
            for row in res["trajectory"]:
                ra_sum[row["step"]] += row["running_accuracy"]
                ra_cnt[row["step"]] += 1.0
                slot = ep_correct.setdefault(row["episode"], [0, 0])
                slot[0] += 1 if row["label"] in ("TP", "TN") else 0
                slot[1] += 1
            if r == 0:
                example_trajectories.append(res["trajectory"])
        for key in pooled:
            pooled[key] += perm_counts[key]
        per_perm.append(counts_to_metrics(perm_counts))
    accs = np.asarray([m["accuracy"] for m in per_perm], dtype=np.float64)
    f1s = np.asarray([m["f1"] for m in per_perm], dtype=np.float64)
    return {
        "n_permutations": n_permutations,
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "accuracy_min": float(accs.min()),
        "accuracy_max": float(accs.max()),
        "f1_mean": float(f1s.mean()),
        "f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "pooled": counts_to_metrics(pooled),
        "pooled_fp_split": pooled_fp,
        "per_permutation": per_perm,
        "example_trajectories": example_trajectories,
        "running_accuracy_by_step": list(np.divide(ra_sum, np.maximum(ra_cnt, 1.0))),
        "running_accuracy_support": list(ra_cnt),
        "episode_accuracy": {
            name: hits / max(total, 1) for name, (hits, total) in ep_correct.items()
        },
    }


# --------------------------------------------------------------------------- #
# Stream groups
# --------------------------------------------------------------------------- #
@dataclass
class ExpStreamGroup:
    label: str
    episodes: list[EpisodeCurve]
    params0: tuple[float, float, float]
    theta0: float  # constant warm start for the scalar-OGD reference
    aci_pool: list[float] = field(default_factory=list)
    fit_episodes: list[EpisodeCurve] = field(default_factory=list)


def make_groups(
    gated_folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    geometry: dict[str, GateGeometry],
    thresholds: np.ndarray,
    *,
    k: float,
) -> list[ExpStreamGroup]:
    """Warm starts from each fold's own validation episodes (accuracy objective)."""
    groups: list[ExpStreamGroup] = []
    for label, val, test in gated_folds:
        best, _ = search_params(val, geometry, k=k, objective="accuracy")
        params0 = tuple(best["params"])
        constant = sweep_static_threshold(val, thresholds, k=k, objective="accuracy")
        groups.append(
            ExpStreamGroup(
                label=label,
                episodes=test,
                params0=params0,
                theta0=float(constant["threshold"]),
                aci_pool=[
                    conformal_floor_score(
                        ep, geometry[ep.name], params0[0], params0[1]
                    )
                    for ep in val
                    if not ep.intervened
                ],
                fit_episodes=list(val),
            )
        )
    return groups


def make_selection_groups(
    gated_folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    geometry: dict[str, GateGeometry],
    thresholds: np.ndarray,
    *,
    k: float,
    seed: int,
) -> list[ExpStreamGroup]:
    """Validation half-streams: warm start fit on one half, stream the other."""
    groups: list[ExpStreamGroup] = []
    for f_idx, (label, val, _) in enumerate(gated_folds):
        if len(val) < 4:
            continue
        rng = np.random.default_rng(seed + 1000 * f_idx)
        perm = rng.permutation(len(val))
        half = len(val) // 2
        parts = [[val[i] for i in perm[:half]], [val[i] for i in perm[half:]]]
        for h in (0, 1):
            fit, stream = parts[h], parts[1 - h]
            if not fit or not stream:
                continue
            best, _ = search_params(fit, geometry, k=k, objective="accuracy")
            params0 = tuple(best["params"])
            constant = sweep_static_threshold(fit, thresholds, k=k, objective="accuracy")
            groups.append(
                ExpStreamGroup(
                    label=f"{label}/half{h}",
                    episodes=stream,
                    params0=params0,
                    theta0=float(constant["threshold"]),
                    aci_pool=[
                        conformal_floor_score(
                            ep, geometry[ep.name], params0[0], params0[1]
                        )
                        for ep in fit
                        if not ep.intervened
                    ],
                    fit_episodes=list(fit),
                )
            )
    return groups


def build_method_contexts(
    groups: Sequence[ExpStreamGroup],
    geometry: dict[str, GateGeometry],
    *,
    k: float,
) -> dict[str, dict[str, Any]]:
    """Per-stream precomputation for prefix_ftl and hedge (fit data only)."""
    contexts: dict[str, dict[str, Any]] = {}
    for g in groups:
        candidates = ftl_candidates(g.params0)
        rows = candidate_metrics(g.fit_episodes, geometry, candidates, k=k)
        experts: list[tuple[float, float, float]] = [canonical(g.params0)]
        for archetype in HEDGE_ARCHETYPES:
            if archetype not in experts:
                experts.append(archetype)
        contexts[g.label] = {
            "ftl": {
                "candidates": np.asarray(candidates, dtype=np.float64),
                "val_acc": np.asarray([r["accuracy"] for r in rows], dtype=np.float64),
                "n_fit": len(g.fit_episodes),
                "outcomes": build_counterfactual_outcomes(
                    g.episodes, geometry, candidates, k=k
                ),
            },
            "hedge": {
                "experts": np.asarray(experts, dtype=np.float64),
                "outcomes": build_counterfactual_outcomes(
                    g.episodes, geometry, experts, k=k
                ),
            },
        }
    return contexts


def make_factory(
    method: str,
    params: dict[str, Any],
    groups: Sequence[ExpStreamGroup],
    contexts: dict[str, dict[str, Any]] | None = None,
) -> Callable[[int], ExponentialCalibrator]:
    def factory(idx: int) -> ExponentialCalibrator:
        g = groups[idx]
        if method == "static":
            return StaticExponential(g.params0)
        if method == "exp_ogd":
            return ExponentialOGD(g.params0, **params)
        if method == "exp_pa":
            return ExponentialPA(g.params0, **params)
        if method == "const_ogd":
            return ScalarOGD(g.theta0, **params)
        if method == "exp_aci":
            return ExponentialACI(
                (g.params0[0], g.params0[1]),
                list(g.aci_pool),
                fallback_c=g.params0[2],
                **params,
            )
        if method == "prefix_ftl":
            assert contexts is not None
            return PrefixFTL(contexts[g.label]["ftl"], **params)
        if method == "batch_refit":
            assert contexts is not None
            return BatchRefit(contexts[g.label]["ftl"], g.params0, **params)
        if method == "hedge":
            assert contexts is not None
            return HedgeExperts(contexts[g.label]["hedge"], **params)
        raise ValueError(f"unknown method {method!r}")

    return factory


def method_grid() -> dict[str, list[dict[str, Any]]]:
    gammas = (0.005, 0.01, 0.02, 0.05, 0.1)
    return {
        "exp_ogd": [
            {"gamma": g, "directional": d} for g in gammas for d in (True, False)
        ],
        "const_ogd": [
            {"gamma": g, "directional": d} for g in gammas for d in (True, False)
        ],
        "exp_aci": [
            {"alpha_target": a, "gamma": g, "err_source": s}
            for a in (0.05, 0.1, 0.2, 0.3, 0.4)
            for g in (0.02, 0.05, 0.1)
            for s in ("success_only", "all")
        ],
        "exp_pa": [
            {"c_cap": c, "directional": d}
            for c in (0.01, 0.02, 0.05, 0.1, 0.25)
            for d in (True, False)
        ],
        "prefix_ftl": [{"prior_weight": m} for m in (5.0, 10.0, 20.0, 40.0, 80.0)],
        "hedge": [{"eta": e} for e in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0)],
        # Fixed by protocol ("batches of 5"), not tuned.
        "batch_refit": [{"batch_size": 5}],
    }


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_method_comparison(
    results: dict[str, dict[str, Any]],
    hindsight: dict[str, Any],
    path: Path,
    *,
    k: float,
) -> None:
    methods = [m for m in ALL_METHODS if m in results]
    accs = [results[m]["accuracy_mean"] for m in methods]
    errs = [results[m]["accuracy_std"] for m in methods]
    f1s = [results[m]["f1_mean"] for m in methods]
    f1errs = [results[m]["f1_std"] for m in methods]
    fig, ax = plt.subplots(figsize=(13, 5.6))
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
        linestyle="--", linewidth=1.2, label="static accuracy (frozen additive)",
    )
    ax.axhline(
        hindsight["accuracy"], color=METHOD_COLORS["hindsight"],
        linestyle=":", linewidth=1.6,
        label=(
            f"best exp params in hindsight = {hindsight['accuracy']:.3f} "
            "(oracle, not achievable online)"
        ),
    )
    ax.set_xticks(x, [METHOD_LABELS[m] for m in methods], rotation=10, fontsize=8.5)
    ax.set_ylabel("Episode-level score (prequential)")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Online (a,c) adaptation of the gate-relative exponential threshold "
        f"(k=±{k:g}s)\nerror bars = std over arrival orders"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_param_trajectories(
    results: dict[str, dict[str, Any]],
    path: Path,
    *,
    group_labels: list[str],
    max_panels: int = 4,
) -> None:
    """Gate-onset threshold (a+c) and floor (c) over one arrival order."""
    trajs = results["exp_ogd"]["example_trajectories"]
    n = min(max_panels, len(trajs))
    fig, axes = plt.subplots(1, n, figsize=(4.2 * n, 3.8), sharey=True)
    axes = np.atleast_1d(axes)
    for gi in range(n):
        ax = axes[gi]
        traj = trajs[gi]
        steps = [row["step"] for row in traj]
        onset = [row["a"] + row["c"] for row in traj]
        floor = [row["c"] for row in traj]
        ax.plot(steps, onset, "-o", markersize=2.6, color="#d62728",
                label="gate-onset θ = a+c")
        ax.plot(steps, floor, "-o", markersize=2.6, color="#4c78a8",
                label="floor θ = c")
        static = results["static"]["example_trajectories"][gi]
        ax.plot(
            [row["step"] for row in static],
            [row["a"] + row["c"] for row in static],
            "--", color="#8c8c8c", linewidth=1.0, label="frozen a+c",
        )
        ax.set_title(group_labels[gi], fontsize=10)
        ax.set_xlabel("Stream position")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("threshold")
    axes[0].legend(fontsize=8)
    fig.suptitle(
        "Exponential-parameter adaptation over the held-out stream (one arrival order)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=PLOT_DPI)
    plt.close(fig)


def plot_running_accuracy(
    results: dict[str, dict[str, Any]], path: Path, *, k: float
) -> None:
    support = np.asarray(results["static"]["running_accuracy_support"], dtype=float)
    keep = int((support >= 0.5 * support.max()).sum()) if len(support) else 0
    fig, ax = plt.subplots(figsize=(8.5, 5))
    for method in ALL_METHODS:
        if method not in results:
            continue
        curve = results[method]["running_accuracy_by_step"][:keep]
        ax.plot(
            np.arange(1, len(curve) + 1), curve, "-", linewidth=1.8,
            color=METHOD_COLORS[method], label=METHOD_LABELS[method],
        )
    ax.set_xlabel("Stream position (episodes observed)")
    ax.set_ylabel("Running prequential accuracy")
    ax.set_title(
        f"Accuracy as the stream progresses (k=±{k:g}s)\n"
        f"mean over folds and arrival orders (positions with ≥50% fold support)"
    )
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
) -> None:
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
            edgecolor="black", linewidth=0.5, label=METHOD_LABELS[method],
        )
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6.5, rotation=90)
    ax.axvline((x[-2] + x[-1]) / 2, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, labels + ["MEAN"])
    ax.set_xlabel("Held-out task")
    ax.set_ylabel("Prequential accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title(
        f"Per-held-out-task accuracy by calibration method (k=±{k:g}s)\n"
        "hindsight = best exponential params searched on the stream itself",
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
def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--additive-dir", type=Path, default=DEFAULT_ADDITIVE)
    parser.add_argument("--oracle-dir", type=Path, default=DEFAULT_ORACLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--k", type=float, default=1.0)
    parser.add_argument("--thr-step", type=float, default=0.02)
    parser.add_argument("--permutations", type=int, default=200)
    parser.add_argument("--select-permutations", type=int, default=40)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--expect-curves-sha256", default=EXPECTED_CURVES_HASH)
    args = parser.parse_args()
    if args.epsilon != 0.005 or args.tail_sec != 3.0:
        raise ValueError("this experiment requires epsilon=0.005 and tail-sec=3.0")
    run_internal_assertions()
    k = float(args.k)
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)
    out: Path = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    cache = torch.load(args.curves, weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    if curves_hash != args.expect_curves_sha256:
        raise ValueError(f"score curve hash mismatch: {curves_hash}")
    folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    gated_folds, gates, _ = build_gated_folds(
        folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    geometry = build_geometry_map(gated_folds, gates)

    # ---------------- Hyperparameters on validation half-streams ----------------
    sel_groups = make_selection_groups(
        gated_folds, geometry, thresholds, k=k, seed=args.seed
    )
    sel_contexts = build_method_contexts(sel_groups, geometry, k=k)
    print(
        f"Hyperparameter search on {len(sel_groups)} validation half-streams "
        f"({sum(len(g.episodes) for g in sel_groups)} episodes, "
        f"{args.select_permutations} orders/config)"
    )
    selected: dict[str, dict[str, Any]] = {}
    selection_log: dict[str, list[dict[str, Any]]] = {}
    for method, configs in method_grid().items():
        rows: list[dict[str, Any]] = []
        for params in configs:
            res = evaluate_streams(
                [g.episodes for g in sel_groups],
                geometry,
                make_factory(method, params, sel_groups, sel_contexts),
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
            f"  {method:10s} -> {rows[0]['params']} "
            f"(val acc {rows[0]['val_accuracy']:.4f}, F1 {rows[0]['val_f1']:.4f})"
        )

    # ---------------- Held-out streams ----------------
    groups = make_groups(gated_folds, geometry, thresholds, k=k)
    print("\nWarm-start exponential parameters (validation-searched, accuracy):")
    for g in groups:
        a, b, c = g.params0
        print(f"  {g.label}: a={a:g} b={b:g} c={c:g} | constant θ0={g.theta0:.2f}")

    # Cross-check the warm starts against the stored additive experiment.
    additive_path = args.additive_dir / "results.json"
    additive = json.loads(additive_path.read_text(encoding="utf-8"))
    stored = additive["results"][f"k{k:g}_accuracy"]["parameters"]
    warm_start_matches = all(
        (g.params0[0], g.params0[1], g.params0[2])
        == (stored[g.label]["a"], stored[g.label]["b"], stored[g.label]["c"])
        for g in groups
    )
    print(f"Warm starts match stored additive experiment: {warm_start_matches}")

    contexts = build_method_contexts(groups, geometry, k=k)
    methods = list(ALL_METHODS)
    results: dict[str, dict[str, Any]] = {}
    for method in methods:
        params = selected.get(method, {})
        res = evaluate_streams(
            [g.episodes for g in groups],
            geometry,
            make_factory(method, params, groups, contexts),
            k=k,
            n_permutations=args.permutations,
            seed=args.seed + 5000,
        )
        res["params"] = params
        per_fold: dict[str, float] = {}
        for g in groups:
            sub = evaluate_streams(
                [g.episodes],
                geometry,
                make_factory(method, params, [g], contexts),
                k=k,
                n_permutations=args.permutations,
                seed=args.seed + 5000,
            )
            per_fold[g.label] = sub["accuracy_mean"]
        res["per_fold_accuracy"] = per_fold
        results[method] = res
        print(
            f"  {method:10s} acc {res['accuracy_mean']:.4f} ± {res['accuracy_std']:.4f} "
            f"| F1 {res['f1_mean']:.4f} | pooled P {res['pooled']['precision']:.3f} "
            f"R {res['pooled']['recall']:.3f}"
        )

    # Hindsight reference: best exponential params searched on each test stream
    # (this is exactly the stored oracle experiment; recomputed and cross-checked).
    hindsight_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    hindsight_per_fold: dict[str, float] = {}
    for g in groups:
        best, _ = search_params(g.episodes, geometry, k=k, objective="accuracy")
        hindsight_per_fold[g.label] = float(best["accuracy"])
        hindsight_counts["tp"] += int(best["TP"])
        hindsight_counts["fp"] += int(best["FP"])
        hindsight_counts["fn"] += int(best["FN"])
        hindsight_counts["tn"] += int(best["TN"])
    hindsight = counts_to_metrics(hindsight_counts)
    hindsight["per_fold_accuracy"] = hindsight_per_fold
    oracle_path = args.oracle_dir / "results.json"
    if oracle_path.is_file():
        oracle_headline = json.loads(oracle_path.read_text(encoding="utf-8"))["headline"]
        hindsight["matches_stored_oracle"] = all(
            int(hindsight[f]) == int(oracle_headline[f]) for f in ("TP", "FP", "FN", "TN")
        )
    print(
        f"  {'hindsight':10s} acc {hindsight['accuracy']:.4f} | F1 {hindsight['f1']:.4f}"
        f" (matches stored oracle: {hindsight.get('matches_stored_oracle')})"
    )

    # ---------------- Paired robustness vs the frozen baseline ----------------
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

    # ---------------- Outputs ----------------
    plot_method_comparison(results, hindsight, out / "method_comparison.png", k=k)
    plot_param_trajectories(
        results, out / "param_trajectories.png", group_labels=[g.label for g in groups]
    )
    plot_running_accuracy(results, out / "running_accuracy.png", k=k)
    per_task = {
        g.label: {m: results[m]["per_fold_accuracy"][g.label] for m in methods}
        for g in groups
    }
    for g in groups:
        per_task[g.label]["hindsight"] = hindsight_per_fold[g.label]
    plot_per_task(
        per_task, out / "per_task_accuracy.png", k=k, methods=methods + ["hindsight"]
    )

    summary = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tolerance_k_sec": k,
        "protocol": {
            "evaluation": "prequential (test-then-train); params_i uses only episodes 1..i-1",
            "streams": "leave-one-task-out; one stream per held-out task",
            "arrival_orders": args.permutations,
            "threshold_rule": (
                "theta(tau)=c+a*exp(-b*tau); tau is time since the start of the "
                "gate interval containing the sample; b is frozen online"
            ),
            "update_rule": (
                "directional OGD on (a,c): eager errors raise (c+=g, a+=g*w), "
                "slow errors lower at the nearest-miss point within ±k of the "
                "human mark; w=exp(-b*tau*); projection to a>=0, c in [0,1], "
                "a+c<=1 (a shrinks first)"
            ),
            "hyperparameter_selection": (
                "validation half-streams only (warm start searched on one half, "
                "other half streamed, and vice versa); test data never used"
            ),
            "warm_start": (
                "each stream starts at its fold's validation-searched additive "
                "exponential parameters"
            ),
            "gate": {"epsilon_m": args.epsilon, "tail_sec": args.tail_sec},
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "additive_dir": str(args.additive_dir),
            "oracle_dir": str(args.oracle_dir),
        },
        "warm_start_parameters": {
            g.label: {"a": g.params0[0], "b": g.params0[1], "c": g.params0[2],
                      "constant_theta0": g.theta0}
            for g in groups
        },
        "warm_start_matches_stored_additive": warm_start_matches,
        "selected_hyperparameters": selected,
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
            }
            for m in methods
        },
        "hindsight_exponential": hindsight,
        "significance_vs_static": significance,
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

    static_acc = results["static"]["accuracy_mean"]
    print(f"\n{'='*72}")
    print(f"ONLINE EXPONENTIAL CALIBRATION — leave-one-task-out, k=±{k:g}s")
    print(f"{'='*72}")
    print(f"{'method':12s} {'accuracy':>16s} {'F1':>8s} {'vs static':>11s}")
    for method in methods:
        r = results[method]
        print(
            f"{method:12s} {r['accuracy_mean']:.4f} ± {r['accuracy_std']:.4f} "
            f"{r['f1_mean']:8.4f} {r['accuracy_mean'] - static_acc:+11.4f}"
        )
    print(
        f"{'hindsight':12s} {hindsight['accuracy']:.4f}          "
        f"{hindsight['f1']:8.4f} {hindsight['accuracy'] - static_acc:+11.4f}"
        "   (searched on the stream itself)"
    )
    print("\nPaired robustness vs the frozen additive baseline:")
    for method, s in significance.items():
        print(
            f"  {method:10s} delta {s['delta']:+.4f}  95% CI "
            f"[{s['ci_low']:+.4f}, {s['ci_high']:+.4f}]  p≈{s['p_value']:.3f}  "
            f"| beats static in {100 * s['win_rate_vs_static']:.1f}% of arrival orders"
        )
    print(f"\nSaved everything to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
