#!/usr/bin/env python3
"""Functional conformal prediction (CP) bands for time-varying thresholds.

Follows the one-sided functional CP setup used by SAFE (NeurIPS'25) / Xu et al.:
calibrate on **successful** (no-intervention) score curves, then detect when
``s_t > δ_t = μ_t + q_α · σ_t``.

The conformal quantile ``q_α`` of the max standardized residual gives simultaneous
coverage ≈ ``1 − α`` over the whole trajectory for a new successful rollout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np


@dataclass
class FunctionalCPBand:
    """One-sided upper band on a shared time grid."""

    grid_sec: np.ndarray  # (G,)
    mu: np.ndarray  # (G,)
    sigma: np.ndarray  # (G,)
    q: float
    upper: np.ndarray  # (G,)  = mu + q * sigma
    alpha: float
    n_calibration: int

    def delta_at(self, times_sec: np.ndarray) -> np.ndarray:
        """Interpolate ``δ_t`` onto arbitrary episode times."""
        return np.interp(
            times_sec.astype(np.float64),
            self.grid_sec.astype(np.float64),
            self.upper.astype(np.float64),
            left=self.upper[0],
            right=self.upper[-1],
        )


def _interp_curve(
    times: np.ndarray, values: np.ndarray, grid: np.ndarray
) -> np.ndarray:
    return np.interp(grid, times.astype(np.float64), values.astype(np.float64))


def build_time_grid(
    times_list: Sequence[np.ndarray],
    *,
    fps: float = 3.0,
    max_sec: float | None = None,
) -> np.ndarray:
    """Uniform grid covering ``[0, max_sec]`` at ``fps``."""
    if max_sec is None:
        max_sec = float(max(float(t[-1]) if len(t) else 0.0 for t in times_list))
    max_sec = max(max_sec, 1.0 / fps)
    n = int(round(max_sec * fps)) + 1
    return np.linspace(0.0, max_sec, n)


def fit_functional_cp_band(
    success_times: Sequence[np.ndarray],
    success_scores: Sequence[np.ndarray],
    *,
    alpha: float,
    grid: np.ndarray | None = None,
    fps: float = 3.0,
    eps: float = 1e-6,
) -> FunctionalCPBand:
    """Fit one-sided functional CP upper band from successful score curves.

    Parameters
    ----------
    success_times / success_scores
        Per-episode time stamps and intervene scores (same length).
    alpha
        Significance level in (0, 1). Smaller → higher / more conservative band.
    """
    if not success_times:
        raise ValueError("need ≥1 successful calibration episode")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0,1), got {alpha}")

    if grid is None:
        grid = build_time_grid(success_times, fps=fps)
    mats = np.stack(
        [_interp_curve(t, s, grid) for t, s in zip(success_times, success_scores)],
        axis=0,
    )  # (N, G)
    n, g = mats.shape
    mu = mats.mean(axis=0)
    # Adaptive modulation: pointwise std (SAFE / Xu-style scale of residuals).
    sigma = mats.std(axis=0) + eps
    resid = (mats - mu[None, :]) / sigma[None, :]
    # One-sided nonconformity: peak standardized exceedance over the curve.
    R = resid.max(axis=1)
    # Finite-sample conformal quantile level.
    level = float(np.ceil((n + 1) * (1.0 - alpha)) / n)
    if level >= 1.0:
        q = float(np.max(R))
    else:
        q = float(np.quantile(R, level, method="higher"))
    upper = mu + q * sigma
    return FunctionalCPBand(
        grid_sec=grid.astype(np.float64),
        mu=mu.astype(np.float64),
        sigma=sigma.astype(np.float64),
        q=q,
        upper=upper.astype(np.float64),
        alpha=float(alpha),
        n_calibration=n,
    )


def first_exceedance_time(
    times: np.ndarray,
    scores: np.ndarray,
    band: FunctionalCPBand,
) -> float | None:
    """First time ``s_t > δ_t``; ``None`` if never."""
    delta = band.delta_at(times)
    hit = np.where(scores.astype(np.float64) > delta + 1e-12)[0]
    if len(hit) == 0:
        return None
    return float(times[int(hit[0])])


def episode_cp_label(
    *,
    human_t: float | None,
    detect_t: float | None,
) -> str:
    """Binary detection confusion (SAFE-style; ignore timing tolerance).

    Positive = human intervened. Detected = score exceeded CP band at some time.
    """
    gt_pos = human_t is not None
    pred_pos = detect_t is not None
    if gt_pos and pred_pos:
        return "TP"
    if (not gt_pos) and (not pred_pos):
        return "TN"
    if (not gt_pos) and pred_pos:
        return "FP"
    return "FN"


def detection_metrics(
    labels: list[str],
) -> dict[str, float | int]:
    tp = sum(1 for x in labels if x == "TP")
    tn = sum(1 for x in labels if x == "TN")
    fp = sum(1 for x in labels if x == "FP")
    fn = sum(1 for x in labels if x == "FN")
    tpr = tp / (tp + fn) if (tp + fn) else 0.0
    tnr = tn / (tn + fp) if (tn + fp) else 0.0
    fpr = fp / (fp + tn) if (fp + tn) else 0.0
    return {
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "tpr": tpr,
        "tnr": tnr,
        "fpr": fpr,
        "bal_acc": 0.5 * (tpr + tnr),
        "accuracy": (tp + tn) / max(tp + tn + fp + fn, 1),
    }


def relative_detection_times(
    *,
    detect_times: list[float | None],
    durations: list[float],
    human_times: list[float | None],
) -> float:
    """Mean T-det over GT-positive episodes (detect/duration; miss → 1.0)."""
    vals: list[float] = []
    for det, dur, hum in zip(detect_times, durations, human_times):
        if hum is None:
            continue
        d = max(float(dur), 1e-6)
        if det is None:
            vals.append(1.0)
        else:
            vals.append(min(max(float(det) / d, 0.0), 1.0))
    return float(np.mean(vals)) if vals else float("nan")
