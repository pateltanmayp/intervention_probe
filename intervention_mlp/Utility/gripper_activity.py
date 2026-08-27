"""Deterministic gripper-motion gates for episode score curves.

Movement at robot-state sample ``i`` is active when the largest absolute
change in gripper dimensions 6 and 7 from sample ``i - 1`` meets ``epsilon``.
Each such sample opens or refreshes an inclusive interval ending ``tail_sec``
later. Touching and overlapping intervals are merged.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np

from intervention_mlp.Utility.build_intervention_dataset import load_state_series
from intervention_mlp.Utility.online_calibration import EpisodeCurve

Interval = tuple[float, float]


def build_activity_intervals(
    times: np.ndarray,
    gripper: np.ndarray,
    *,
    epsilon: float,
    tail_sec: float,
    episode_end_sec: float | None = None,
) -> list[Interval]:
    """Build merged inclusive activity intervals from two gripper coordinates.

    The first sample cannot qualify because it has no predecessor. Intervals
    starting after ``episode_end_sec`` are discarded and interval ends are
    clamped to it. A qualifying movement exactly at an interval deadline
    refreshes that interval rather than opening a new one.
    """
    times = np.asarray(times, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64)
    if times.ndim != 1 or gripper.shape != (len(times), 2):
        raise ValueError(
            f"expected times (T,) and gripper (T,2), got {times.shape}, {gripper.shape}"
        )
    if len(times) == 0:
        return []
    if np.any(np.diff(times) < 0):
        raise ValueError("times must be nondecreasing")
    if epsilon < 0 or tail_sec < 0:
        raise ValueError("epsilon and tail_sec must be nonnegative")

    movement = np.max(np.abs(np.diff(gripper, axis=0)), axis=1) >= epsilon
    starts = times[1:][movement]
    end_limit = float(times[-1] if episode_end_sec is None else episode_end_sec)

    intervals: list[list[float]] = []
    for raw_start in starts:
        start = float(raw_start)
        if start > end_limit:
            continue
        end = min(start + float(tail_sec), end_limit)
        if intervals and start <= intervals[-1][1]:
            intervals[-1][1] = max(intervals[-1][1], end)
        else:
            intervals.append([start, end])
    return [(start, end) for start, end in intervals]


def times_in_intervals(
    times: np.ndarray,
    intervals: Sequence[Interval],
) -> np.ndarray:
    """Boolean mask for timestamps inside any inclusive interval."""
    times = np.asarray(times, dtype=np.float64)
    mask = np.zeros(times.shape, dtype=bool)
    for start, end in intervals:
        mask |= (times >= float(start)) & (times <= float(end))
    return mask


def gate_episode_curve(
    curve: EpisodeCurve,
    intervals: Sequence[Interval],
) -> EpisodeCurve:
    """Return a curve whose out-of-gate scores can never cross a threshold."""
    mask = times_in_intervals(curve.times + curve.window_sec, intervals)
    scores = np.where(mask, curve.scores, -np.inf)
    return EpisodeCurve(
        name=curve.name,
        times=curve.times.copy(),
        scores=scores,
        human_first_sec=curve.human_first_sec,
        window_sec=curve.window_sec,
        task=curve.task,
    )


def load_episode_gate(
    log_path: Path,
    *,
    episode_end_sec: float,
    epsilon: float,
    tail_sec: float,
    steps_per_sec: float = 3.0,
) -> list[Interval]:
    """Load robot-state dimensions 6 and 7 and construct one episode gate."""
    states, times = load_state_series(
        log_path,
        state_dim=8,
        steps_per_sec=steps_per_sec,
    )
    return build_activity_intervals(
        times,
        states[:, 6:8],
        epsilon=epsilon,
        tail_sec=tail_sec,
        episode_end_sec=episode_end_sec,
    )


def run_internal_assertions() -> None:
    """Small deterministic checks for interval and first-crossing semantics."""
    times = np.arange(8, dtype=np.float64)
    grip = np.zeros((8, 2), dtype=np.float64)
    grip[1:, 0] = [0.006, 0.006, 0.006, 0.012, 0.012, 0.018, 0.018]
    intervals = build_activity_intervals(
        times, grip, epsilon=0.005, tail_sec=2.0, episode_end_sec=7.0
    )
    assert intervals == [(1.0, 3.0), (4.0, 7.0)]

    touching_grip = np.zeros((5, 2), dtype=np.float64)
    touching_grip[1:, 0] = [0.006, 0.006, 0.012, 0.012]
    touching = build_activity_intervals(
        np.arange(5, dtype=np.float64),
        touching_grip,
        epsilon=0.005,
        tail_sec=2.0,
        episode_end_sec=4.0,
    )
    assert touching == [(1.0, 4.0)]

    curve = EpisodeCurve(
        name="check",
        times=np.asarray([0.0, 1.0, 2.0, 3.0]),
        scores=np.asarray([0.9, 0.1, 0.8, 0.7]),
        human_first_sec=None,
    )
    assert gate_episode_curve(curve, [(1.0, 3.0)]).first_positive(0.75) == 2.0

    # A full-video gate must be exactly equivalent to the baseline crossing.
    full = gate_episode_curve(curve, [(curve.times[0], curve.times[-1])])
    for threshold in (0.0, 0.7, 0.8, 0.9, 0.91, 1.0):
        assert full.first_positive(threshold) == curve.first_positive(threshold)
