#!/usr/bin/env python3
"""Piecewise time-varying thresholds via relative-time bins.

Split each trajectory into ``n_bins`` equal fractions of its own duration
(e.g. n=2 → first half / second half). Assign a constant threshold per bin.
Detection: first time ``s_t ≥ δ_{bin(t)}``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np


def relative_bin(t: float, duration: float, n_bins: int) -> int:
    """Map absolute time ``t`` to bin index in ``[0, n_bins)``."""
    if n_bins < 1:
        raise ValueError(f"n_bins must be ≥1, got {n_bins}")
    d = max(float(duration), 1e-9)
    tau = float(t) / d
    if tau < 0.0:
        return 0
    if tau >= 1.0:
        return n_bins - 1
    return int(tau * n_bins)


def episode_duration(starts: np.ndarray, window_sec: float) -> float:
    """Episode length used for relative binning (last sample end time)."""
    if len(starts) == 0:
        return 1e-9
    return float(np.max(starts) + window_sec)


def first_positive_binned(
    probs: np.ndarray,
    starts: np.ndarray,
    *,
    thresholds: Sequence[float],
    window_sec: float,
) -> float | None:
    """First time score ≥ that bin's threshold.

    Predicted time is ``start + window_sec`` (equals ``start`` when window_sec=0).
    Bin is assigned by relative time ``t_pred / duration``.
    """
    n_bins = len(thresholds)
    if n_bins < 1:
        raise ValueError("need ≥1 threshold")
    order = np.argsort(starts, kind="mergesort")
    duration = episode_duration(starts, window_sec)
    for i in order:
        t_pred = float(starts[i] + window_sec)
        b = relative_bin(t_pred, duration, n_bins)
        if probs[i] >= thresholds[b]:
            return t_pred
    return None


def calibrate_binned_thresholds(
    episodes: list[dict],
    *,
    n_bins: int,
    thresholds_grid: Sequence[float],
    window_sec: float,
    k: float,
    timed_label_fn,
    objective: str = "accuracy",
    max_full_grid: int = 25_000,
) -> dict:
    """Pick per-bin thresholds on the given episodes.

    * ``n_bins == 1``: 1-D sweep
    * ``n_bins`` small enough that ``|grid|^n ≤ max_full_grid``: full product grid
      (auto-coarsens the grid if needed)
    * else: coordinate ascent with several inits
    """
    from itertools import product

    from intervention_mlp.Model.train_eval_robot import f1_from_counts

    grid = [float(x) for x in thresholds_grid]
    if n_bins < 1:
        raise ValueError(n_bins)

    def eval_thrs(thrs: list[float]) -> dict:
        counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for ep in episodes:
            model_t = first_positive_binned(
                ep["probs"],
                ep["starts"],
                thresholds=thrs,
                window_sec=window_sec,
            )
            counts[
                timed_label_fn(
                    human_t=ep["human_first_sec"], model_t=model_t, k=k
                )
            ] += 1
        tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
        return {
            "thresholds": list(thrs),
            **counts,
            "precision": tp / (tp + fp) if (tp + fp) else 0.0,
            "recall": tp / (tp + fn) if (tp + fn) else 0.0,
            "f1": f1_from_counts(tp, fp, fn),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        }

    def score(row: dict) -> float:
        return float(row[objective])

    def better(a: dict, b: dict) -> bool:
        if score(a) > score(b) + 1e-12:
            return True
        if abs(score(a) - score(b)) <= 1e-12 and sum(a["thresholds"]) > sum(
            b["thresholds"]
        ):
            return True
        return False

    if n_bins == 1:
        best = None
        for thr in grid:
            row = eval_thrs([thr])
            if best is None or better(row, best):
                best = row
        return best  # type: ignore[return-value]

    # Prefer full grid when tractable (same as n=2); coarsen if needed.
    g = list(grid)
    while len(g) ** n_bins > max_full_grid and len(g) > 5:
        # Keep endpoints; thin interior.
        g = g[::2]
        if g[-1] != grid[-1]:
            g.append(grid[-1])
    if len(g) ** n_bins <= max_full_grid:
        best = None
        for combo in product(g, repeat=n_bins):
            row = eval_thrs(list(combo))
            if best is None or better(row, best):
                best = row
        # Optional fine coordinate refine on original grid around best.
        thrs = list(best["thresholds"])  # type: ignore[index]
        for _ in range(3):
            improved = False
            for b in range(n_bins):
                local = best
                for thr in grid:
                    cand = list(thrs)
                    cand[b] = thr
                    row = eval_thrs(cand)
                    if better(row, local):
                        local = row
                if better(local, best):
                    best = local
                    thrs = list(best["thresholds"])
                    improved = True
            if not improved:
                break
        return best  # type: ignore[return-value]

    # Large n: coordinate ascent with multiple inits.
    inits = [
        [0.5] * n_bins,
        [0.9] * n_bins,
        [0.94] * n_bins,
        [0.7 + 0.1 * i for i in range(n_bins)],
    ]
    best = None
    for init in inits:
        thrs = [float(x) for x in init]
        cur = eval_thrs(thrs)
        for _ in range(20):
            improved = False
            for b in range(n_bins):
                local = cur
                for thr in grid:
                    cand = list(thrs)
                    cand[b] = thr
                    row = eval_thrs(cand)
                    if better(row, local):
                        local = row
                if better(local, cur):
                    cur = local
                    thrs = list(cur["thresholds"])
                    improved = True
            if not improved:
                break
        if best is None or better(cur, best):
            best = cur
    return best  # type: ignore[return-value]
