#!/usr/bin/env python3
"""Online (streaming) threshold calibration for the intervention discriminator.

Where ``run_hidden_val_calibrated.py`` freezes one threshold swept on validation,
here the threshold **adapts as held-out episodes arrive**. Evaluation is
*prequential* (test-then-train): at step ``i`` the calibrator commits to
``θ_i``, the episode is scored and labeled with it, and only afterwards is the
ground truth revealed and ``θ_{i+1}`` computed. ``θ_i`` therefore depends only
on episodes ``1..i-1`` (plus validation) — the reported accuracy is leakage-free.

Calibrators
-----------
``StaticCalibrator``
    Frozen validation threshold (the baseline this experiment is measured against).
``DirectionalOGDCalibrator``
    Error-driven online gradient step on θ. The FP subtype decides the sign:
    a *late* fire means the model was too conservative, so unlike an early /
    no-human fire it **lowers** θ.
``ACICalibrator``
    Adaptive conformal inference (Gibbs & Candès, 2021) on the false-alarm rate:
    ``α_{t+1} = α_t + γ (α_target − err_t)`` with θ the ``1−α_t`` conformal
    quantile of a growing pool of successful-episode peak scores. Uses the same
    finite-sample quantile level as ``functional_cp.py``.
``RollingWindowCalibrator``
    Re-sweeps θ on a sliding buffer of the most recently labeled episodes.

Episode scoring uses :class:`EpisodeCurve`, whose ``first_positive`` is an
``O(log T)`` binary search over the running maximum of the score curve. It is
exactly equivalent to ``train_eval_robot.first_positive_time`` at
``consecutive=1`` (the running max is non-decreasing, so the first index where
it crosses θ is the first frame that crosses θ).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

import numpy as np

from intervention_mlp.Model.train_eval_robot import TIME_EPS, f1_from_counts, timed_label

# Update θ in this direction after each FP subtype / miss.
#   fp_no_human : fired on a successful episode      -> too eager, raise θ
#   fp_early    : fired > k before the human marker  -> too eager, raise θ
#   fp_late     : fired > k after the human marker   -> too slow,  LOWER θ
#   fn          : never fired though the human did   -> too slow,  lower θ
_RAISE = ("fp_no_human", "fp_early")
_LOWER = ("fp_late", "fn")


# --------------------------------------------------------------------------- #
# Episode score curves
# --------------------------------------------------------------------------- #
@dataclass
class EpisodeCurve:
    """Time-ordered score curve for one episode with O(log T) threshold queries."""

    name: str
    times: np.ndarray  # (T,) seconds
    scores: np.ndarray  # (T,) intervene probability
    human_first_sec: float | None
    window_sec: float = 0.0
    task: int | None = None
    _running_max: np.ndarray = field(init=False, repr=False)
    _grid_cache: dict[bytes, np.ndarray] = field(
        init=False, repr=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        order = np.argsort(np.asarray(self.times, dtype=np.float64), kind="mergesort")
        self.times = np.asarray(self.times, dtype=np.float64)[order]
        self.scores = np.asarray(self.scores, dtype=np.float64)[order]
        if len(self.times) == 0:
            raise ValueError(f"episode {self.name!r} has no frames")
        self._running_max = np.maximum.accumulate(self.scores)

    @property
    def intervened(self) -> bool:
        return self.human_first_sec is not None

    @property
    def peak_score(self) -> float:
        return float(self._running_max[-1])

    @property
    def duration_sec(self) -> float:
        return float(self.times[-1])

    def first_positive(self, threshold: float) -> float | None:
        """Time of the first frame with ``score >= threshold`` (``None`` if never)."""
        i = int(np.searchsorted(self._running_max, threshold, side="left"))
        if i >= len(self.times):
            return None
        return float(self.times[i] + self.window_sec)

    def grid_first_positive(self, thresholds: np.ndarray) -> np.ndarray:
        """``first_positive`` over a whole threshold grid; ``NaN`` where it never fires.

        One vectorized ``searchsorted`` over the running max, cached per grid —
        this is what keeps the rolling-window re-sweep affordable.
        """
        key = thresholds.tobytes()
        hit = self._grid_cache.get(key)
        if hit is None:
            idx = np.searchsorted(self._running_max, thresholds, side="left")
            out = np.full(len(thresholds), np.nan, dtype=np.float64)
            ok = idx < len(self.times)
            out[ok] = self.times[idx[ok]] + self.window_sec
            self._grid_cache[key] = out
            hit = out
        return hit


def grid_counts(
    model_times: np.ndarray,
    human_times: np.ndarray,
    *,
    k: float,
) -> dict[str, np.ndarray]:
    """Timed confusion counts per threshold, vectorized over episodes.

    ``model_times`` is ``(n_episodes, n_thresholds)`` and ``human_times`` is
    ``(n_episodes,)``; ``NaN`` means "did not intervene". The four cases mirror
    ``train_eval_robot.timed_label`` exactly and partition every episode.
    """
    has_m = ~np.isnan(model_times)  # (E, T)
    has_h = ~np.isnan(human_times)[:, None]  # (E, 1)
    within = np.abs(model_times - human_times[:, None]) <= k + TIME_EPS
    tp = has_h & has_m & within
    tn = ~has_h & ~has_m
    fp = has_m & (~has_h | ~within)
    fn = has_h & ~has_m
    return {
        "tp": tp.sum(axis=0),
        "fp": fp.sum(axis=0),
        "fn": fn.sum(axis=0),
        "tn": tn.sum(axis=0),
    }


def grid_f1(counts: dict[str, np.ndarray]) -> np.ndarray:
    tp = counts["tp"].astype(np.float64)
    denom = tp + 0.5 * (counts["fp"] + counts["fn"])
    return np.divide(tp, denom, out=np.zeros_like(tp), where=denom > 0)


def grid_accuracy(counts: dict[str, np.ndarray]) -> np.ndarray:
    correct = (counts["tp"] + counts["tn"]).astype(np.float64)
    total = correct + counts["fp"] + counts["fn"]
    return np.divide(correct, np.maximum(total, 1.0))


GRID_OBJECTIVES = {"f1": grid_f1, "accuracy": grid_accuracy}


def stack_episode_grid(
    episodes: Sequence[EpisodeCurve], thresholds: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """``(model_times (E,T), human_times (E,))`` for a set of episodes."""
    model_times = np.stack([ep.grid_first_positive(thresholds) for ep in episodes])
    human_times = np.asarray(
        [np.nan if ep.human_first_sec is None else ep.human_first_sec for ep in episodes],
        dtype=np.float64,
    )
    return model_times, human_times


def fp_subtype(*, human_t: float | None, model_t: float | None, k: float) -> str:
    """Timed label, with the FP cell split into no-human / early / late."""
    label = timed_label(human_t=human_t, model_t=model_t, k=k)
    if label != "FP":
        return label.lower()
    if human_t is None:
        return "fp_no_human"
    if model_t is not None and model_t < human_t:
        return "fp_early"
    return "fp_late"


# --------------------------------------------------------------------------- #
# Calibrators
# --------------------------------------------------------------------------- #
class OnlineCalibrator:
    """Base class: expose a threshold, then absorb one labeled episode."""

    name = "base"

    def threshold(self) -> float:
        raise NotImplementedError

    def update(
        self,
        episode: EpisodeCurve,
        *,
        model_t: float | None,
        subtype: str,
        threshold: float,
    ) -> None:
        """Absorb ground truth for the episode just scored."""

    def state(self) -> dict[str, Any]:
        return {}


class StaticCalibrator(OnlineCalibrator):
    """Frozen validation-calibrated threshold (no adaptation)."""

    name = "static"

    def __init__(self, theta0: float) -> None:
        self.theta = float(theta0)

    def threshold(self) -> float:
        return self.theta


class DirectionalOGDCalibrator(OnlineCalibrator):
    """Additive error-driven update with FP-subtype-aware sign.

    ``directional=False`` recovers the naive rule where every FP raises θ; it is
    kept so validation selection can show whether the sign logic actually helps.
    """

    name = "ogd"

    def __init__(
        self,
        theta0: float,
        *,
        gamma: float,
        directional: bool = True,
        lo: float = 0.0,
        hi: float = 1.0,
    ) -> None:
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        self.theta = float(np.clip(theta0, lo, hi))
        self.gamma = float(gamma)
        self.directional = bool(directional)
        self.lo = float(lo)
        self.hi = float(hi)

    def threshold(self) -> float:
        return self.theta

    def update(self, episode, *, model_t, subtype, threshold) -> None:
        if subtype in _RAISE:
            step = +self.gamma
        elif subtype == "fn":
            step = -self.gamma
        elif subtype == "fp_late":
            step = +self.gamma if not self.directional else -self.gamma
        else:  # tp / tn — the operating point worked, leave it alone.
            return
        self.theta = float(np.clip(self.theta + step, self.lo, self.hi))

    def state(self) -> dict[str, Any]:
        return {"gamma": self.gamma, "directional": self.directional}


def conformal_quantile(pool: Sequence[float], alpha: float) -> float:
    """Finite-sample conformal ``1-α`` quantile (same convention as functional_cp)."""
    arr = np.asarray(pool, dtype=np.float64)
    n = len(arr)
    if n == 0:
        raise ValueError("empty calibration pool")
    level = float(np.ceil((n + 1) * (1.0 - alpha)) / n)
    if level >= 1.0:
        return float(np.max(arr))
    if level <= 0.0:
        return float(np.min(arr))
    return float(np.quantile(arr, level, method="higher"))


class ACICalibrator(OnlineCalibrator):
    """Adaptive conformal inference on the false-alarm rate (Gibbs & Candès).

    θ is the conformal ``1−α_t`` quantile of peak intervene-scores from
    *successful* episodes; the pool grows as successful episodes stream in.
    ``α_t`` is driven toward the target false-alarm rate by
    ``α_{t+1} = α_t + γ (α_target − err_t)``.

    ``err_source``:
      * ``success_only`` — classic: an error is firing on a successful episode,
        and α only updates on successful episodes.
      * ``all`` — any FP (including a mistimed fire on an intervened episode)
        counts, so α updates on every episode. Adapts faster on streams that
        are mostly intervened.
    """

    name = "aci"

    def __init__(
        self,
        *,
        pool: Sequence[float],
        alpha_target: float,
        gamma: float,
        err_source: str = "success_only",
        alpha_min: float = 1e-3,
        alpha_max: float = 0.999,
        fallback_theta: float = 0.5,
    ) -> None:
        if not (0.0 < alpha_target < 1.0):
            raise ValueError(f"alpha_target must be in (0,1), got {alpha_target}")
        if gamma <= 0:
            raise ValueError(f"gamma must be > 0, got {gamma}")
        if err_source not in ("success_only", "all"):
            raise ValueError(f"unknown err_source {err_source!r}")
        self.pool = [float(x) for x in pool]
        self.alpha_target = float(alpha_target)
        self.alpha = float(alpha_target)
        self.gamma = float(gamma)
        self.err_source = err_source
        self.alpha_min = float(alpha_min)
        self.alpha_max = float(alpha_max)
        self.fallback_theta = float(fallback_theta)

    def threshold(self) -> float:
        if not self.pool:
            return self.fallback_theta
        return conformal_quantile(self.pool, self.alpha)

    def update(self, episode, *, model_t, subtype, threshold) -> None:
        if not episode.intervened:
            # Grow the calibration pool with the newly confirmed success.
            self.pool.append(episode.peak_score)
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
        }


class RollingWindowCalibrator(OnlineCalibrator):
    """Re-sweep θ on a sliding buffer of the most recently labeled episodes.

    Falls back to the validation threshold until ``min_buffer`` episodes have
    been observed. ``objective`` selects what the sweep maximizes on the buffer
    (timing F1 or accuracy at tolerance ``k``).
    """

    name = "rolling"

    def __init__(
        self,
        theta0: float,
        *,
        window: int,
        thresholds: Sequence[float],
        k: float,
        min_buffer: int = 5,
        objective: str = "f1",
    ) -> None:
        if window < 1:
            raise ValueError(f"window must be >= 1, got {window}")
        if objective not in GRID_OBJECTIVES:
            raise ValueError(f"unknown objective {objective!r}")
        self.objective = objective
        self.theta = float(theta0)
        self.theta0 = float(theta0)
        self.window = int(window)
        self.thresholds = np.asarray(thresholds, dtype=np.float64)
        self.k = float(k)
        self.min_buffer = int(min_buffer)
        self.buffer: list[EpisodeCurve] = []

    def threshold(self) -> float:
        return self.theta

    def update(self, episode, *, model_t, subtype, threshold) -> None:
        self.buffer.append(episode)
        if len(self.buffer) > self.window:
            self.buffer = self.buffer[-self.window :]
        if len(self.buffer) < self.min_buffer:
            return
        model_times, human_times = stack_episode_grid(self.buffer, self.thresholds)
        score = GRID_OBJECTIVES[self.objective](
            grid_counts(model_times, human_times, k=self.k)
        )
        self.theta = float(self.thresholds[int(np.argmax(score))])

    def state(self) -> dict[str, Any]:
        return {
            "window": self.window,
            "objective": self.objective,
            "n_buffer": len(self.buffer),
        }


# --------------------------------------------------------------------------- #
# Prequential evaluation
# --------------------------------------------------------------------------- #
def counts_to_metrics(counts: dict[str, int]) -> dict[str, float | int]:
    tp, fp = int(counts.get("tp", 0)), int(counts.get("fp", 0))
    fn, tn = int(counts.get("fn", 0)), int(counts.get("tn", 0))
    total = max(tp + fp + fn + tn, 1)
    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "TN": tn,
        "n": tp + fp + fn + tn,
        "accuracy": (tp + tn) / total,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": f1_from_counts(tp, fp, fn),
    }


def run_prequential(
    episodes: Sequence[EpisodeCurve],
    calibrator: OnlineCalibrator,
    *,
    k: float,
) -> dict[str, Any]:
    """Stream ``episodes`` through ``calibrator``; score each before updating."""
    counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    subtypes = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    trajectory: list[dict[str, Any]] = []

    for step, ep in enumerate(episodes):
        thr = float(calibrator.threshold())  # committed BEFORE seeing the label
        model_t = ep.first_positive(thr)
        sub = fp_subtype(human_t=ep.human_first_sec, model_t=model_t, k=k)
        subtypes[sub] += 1
        counts["fp" if sub.startswith("fp") else sub] += 1
        trajectory.append(
            {
                "step": step,
                "episode": ep.name,
                "task": ep.task,
                "threshold": thr,
                "human_first_sec": ep.human_first_sec,
                "model_first_sec": model_t,
                "label": "FP" if sub.startswith("fp") else sub.upper(),
                "subtype": sub,
                "running_accuracy": (counts["tp"] + counts["tn"]) / (step + 1),
            }
        )
        calibrator.update(ep, model_t=model_t, subtype=sub, threshold=thr)

    return {
        "counts": counts,
        "fp_split": subtypes,
        "trajectory": trajectory,
        "final_state": calibrator.state(),
        **counts_to_metrics(counts),
    }


def evaluate_streams(
    groups: Sequence[Sequence[EpisodeCurve]],
    make_calibrator: Callable[[int], OnlineCalibrator],
    *,
    k: float,
    n_permutations: int,
    seed: int,
) -> dict[str, Any]:
    """Run one fresh calibrator per group, over ``n_permutations`` arrival orders.

    Groups are independent streams (one per leave-one-task-out fold): each gets
    its own model, its own warm-start threshold, and its own calibrator instance.
    Counts are pooled across groups within a permutation, so every permutation
    yields one accuracy; we report the mean and spread over arrival orders.
    """
    per_perm: list[dict[str, float | int]] = []
    pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pooled_fp = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    example_trajectories: list[list[dict[str, Any]]] = []

    # Running accuracy at each stream position, accumulated over every group and
    # every arrival order (not just the one kept for the trajectory plot).
    max_len = max((len(g) for g in groups), default=0)
    ra_sum = np.zeros(max_len, dtype=np.float64)
    ra_cnt = np.zeros(max_len, dtype=np.float64)
    # Per-episode correctness across arrival orders, for paired significance tests.
    ep_correct: dict[str, list[int]] = {}

    for r in range(n_permutations):
        rng = np.random.default_rng(seed + r)
        perm_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for g_idx, group in enumerate(groups):
            order = rng.permutation(len(group))
            stream = [group[i] for i in order]
            res = run_prequential(stream, make_calibrator(g_idx), k=k)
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
        # Pooled over every permutation: stable P/R and FP breakdown.
        "pooled": counts_to_metrics(pooled),
        "pooled_fp_split": pooled_fp,
        "per_permutation": per_perm,
        "example_trajectories": example_trajectories,
        "running_accuracy_by_step": list(
            np.divide(ra_sum, np.maximum(ra_cnt, 1.0))
        ),
        "running_accuracy_support": list(ra_cnt),
        # episode -> mean correctness over arrival orders (paired across methods)
        "episode_accuracy": {
            name: hits / max(total, 1) for name, (hits, total) in ep_correct.items()
        },
    }


def paired_bootstrap(
    method_episode_acc: dict[str, float],
    baseline_episode_acc: dict[str, float],
    *,
    n_boot: int = 20_000,
    seed: int = 0,
) -> dict[str, float]:
    """Bootstrap the per-episode accuracy delta vs a baseline, resampling episodes.

    Episodes are the independent unit here (arrival orders are not — every method
    sees the same orders), so the CI reflects how much of the gain would survive
    a different draw of held-out episodes.
    """
    names = sorted(set(method_episode_acc) & set(baseline_episode_acc))
    delta = np.asarray(
        [method_episode_acc[n] - baseline_episode_acc[n] for n in names],
        dtype=np.float64,
    )
    if len(delta) == 0:
        return {"delta": 0.0, "ci_low": 0.0, "ci_high": 0.0, "p_value": 1.0, "n": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(delta), size=(n_boot, len(delta)))
    boot = delta[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    p = 2.0 * min(float((boot <= 0).mean()), float((boot >= 0).mean()))
    return {
        "delta": float(delta.mean()),
        "ci_low": float(lo),
        "ci_high": float(hi),
        "p_value": min(p, 1.0),
        "n": len(delta),
    }


def sweep_static_threshold(
    episodes: Sequence[EpisodeCurve],
    thresholds: Sequence[float],
    *,
    k: float,
    objective: str = "f1",
) -> dict[str, Any]:
    """Best constant threshold over ``episodes`` (used for warm start and oracle)."""
    grid = np.asarray(thresholds, dtype=np.float64)
    model_times, human_times = stack_episode_grid(episodes, grid)
    counts = grid_counts(model_times, human_times, k=k)
    rows = [
        {
            "threshold": float(grid[i]),
            **counts_to_metrics({key: int(counts[key][i]) for key in counts}),
        }
        for i in range(len(grid))
    ]
    return max(rows, key=lambda r: r[objective])
