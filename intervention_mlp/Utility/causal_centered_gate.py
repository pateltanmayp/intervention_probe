"""Causal centered gripper gates for frozen episode score curves.

Each qualifying movement reveals the preceding ``pre_sec`` of scores and opens
an online gate for ``post_sec``.  A historical crossing revealed by movement is
actionable at the movement timestamp, never at its historical score timestamp.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from intervention_mlp.Utility.build_intervention_dataset import load_state_series
from intervention_mlp.Utility.gripper_activity import Interval, times_in_intervals
from intervention_mlp.Utility.online_calibration import EpisodeCurve

_TOL = 1e-9


def qualifying_movement_times(
    times: np.ndarray,
    gripper: np.ndarray,
    *,
    epsilon: float,
    episode_end_sec: float | None = None,
) -> list[float]:
    """Return timestamps whose consecutive g6/g7 delta meets ``epsilon``."""
    times = np.asarray(times, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64)
    if times.ndim != 1 or gripper.shape != (len(times), 2):
        raise ValueError(
            f"expected times (T,) and gripper (T,2), got {times.shape}, {gripper.shape}"
        )
    if np.any(np.diff(times) < 0):
        raise ValueError("times must be nondecreasing")
    if epsilon < 0:
        raise ValueError("epsilon must be nonnegative")
    if len(times) < 2:
        return []
    movement = np.max(np.abs(np.diff(gripper, axis=0)), axis=1) >= epsilon
    out = times[1:][movement]
    if episode_end_sec is not None:
        out = out[out <= float(episode_end_sec) + _TOL]
    return [float(value) for value in out]


def centered_visibility_intervals(
    movement_times: Sequence[float],
    *,
    pre_sec: float,
    post_sec: float,
    episode_end_sec: float,
) -> list[Interval]:
    """Merge clamped centered windows for display and raw diagnostics."""
    if pre_sec < 0 or post_sec < 0:
        raise ValueError("pre_sec and post_sec must be nonnegative")
    intervals: list[list[float]] = []
    for movement_t in sorted(float(value) for value in movement_times):
        if movement_t > episode_end_sec + _TOL:
            continue
        start = max(0.0, movement_t - pre_sec)
        end = min(float(episode_end_sec), movement_t + post_sec)
        if intervals and start <= intervals[-1][1] + _TOL:
            intervals[-1][1] = max(intervals[-1][1], end)
        else:
            intervals.append([start, end])
    return [(start, end) for start, end in intervals]


def causal_action_events(
    score_times: np.ndarray,
    scores: np.ndarray,
    movement_times: Sequence[float],
    *,
    pre_sec: float,
    post_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Build chronological candidate events independent of threshold.

    At movement timestamps, the event score is the maximum score in the newly
    revealed lookback. At score timestamps causally covered by an online gate,
    the event score is the current score. First threshold crossing over these
    events is therefore the effective causal intervention time.
    """
    score_times = np.asarray(score_times, dtype=np.float64)
    scores = np.asarray(scores, dtype=np.float64)
    if score_times.shape != scores.shape or score_times.ndim != 1:
        raise ValueError("score_times and scores must have equal 1-D shapes")
    if np.any(np.diff(score_times) < 0):
        raise ValueError("score_times must be nondecreasing")
    movements = np.asarray(sorted(float(value) for value in movement_times))
    events: list[tuple[float, float]] = []

    for movement_t in movements:
        lookback = (
            (score_times >= movement_t - pre_sec - _TOL)
            & (score_times <= movement_t + _TOL)
        )
        if lookback.any():
            events.append((float(movement_t), float(np.max(scores[lookback]))))

    if len(movements):
        for score_t, score in zip(score_times, scores, strict=True):
            prior = movements[movements <= score_t + _TOL]
            if len(prior) and score_t <= prior[-1] + post_sec + _TOL:
                events.append((float(score_t), float(score)))

    if not events:
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)

    events.sort(key=lambda pair: pair[0])
    event_times: list[float] = []
    event_scores: list[float] = []
    for event_t, score in events:
        if event_times and abs(event_t - event_times[-1]) <= _TOL:
            event_scores[-1] = max(event_scores[-1], score)
        else:
            event_times.append(event_t)
            event_scores.append(score)
    return np.asarray(event_times), np.asarray(event_scores)


@dataclass
class CausalCenteredCurve:
    """Episode curve exposing causal intervention times to existing evaluators."""

    name: str
    times: np.ndarray
    scores: np.ndarray
    human_first_sec: float | None
    movement_times_sec: list[float]
    pre_sec: float
    post_sec: float
    window_sec: float = 0.0
    task: int | None = None
    centered_intervals_sec: list[Interval] = field(init=False)
    _event_times: np.ndarray = field(init=False, repr=False)
    _event_running_max: np.ndarray = field(init=False, repr=False)
    _raw_times: np.ndarray = field(init=False, repr=False)
    _raw_running_max: np.ndarray = field(init=False, repr=False)
    _grid_cache: dict[bytes, np.ndarray] = field(
        init=False, repr=False, default_factory=dict
    )

    def __post_init__(self) -> None:
        order = np.argsort(np.asarray(self.times, dtype=np.float64), kind="mergesort")
        self.times = np.asarray(self.times, dtype=np.float64)[order]
        self.scores = np.asarray(self.scores, dtype=np.float64)[order]
        if not len(self.times):
            raise ValueError(f"episode {self.name!r} has no scores")
        score_times = self.times + self.window_sec
        end = float(score_times[-1])
        self.movement_times_sec = sorted(
            value for value in self.movement_times_sec if value <= end + _TOL
        )
        self.centered_intervals_sec = centered_visibility_intervals(
            self.movement_times_sec,
            pre_sec=self.pre_sec,
            post_sec=self.post_sec,
            episode_end_sec=end,
        )
        event_times, event_scores = causal_action_events(
            score_times,
            self.scores,
            self.movement_times_sec,
            pre_sec=self.pre_sec,
            post_sec=self.post_sec,
        )
        self._event_times = event_times
        self._event_running_max = np.maximum.accumulate(event_scores)
        raw_mask = times_in_intervals(score_times, self.centered_intervals_sec)
        self._raw_times = score_times[raw_mask]
        self._raw_running_max = np.maximum.accumulate(self.scores[raw_mask])

    def first_positive(self, threshold: float) -> float | None:
        index = int(np.searchsorted(self._event_running_max, threshold, side="left"))
        if index >= len(self._event_times):
            return None
        return float(self._event_times[index])

    def raw_gated_first_positive(self, threshold: float) -> float | None:
        """Non-causal diagnostic crossing over centered visibility union."""
        index = int(np.searchsorted(self._raw_running_max, threshold, side="left"))
        if index >= len(self._raw_times):
            return None
        return float(self._raw_times[index])

    def grid_first_positive(self, thresholds: np.ndarray) -> np.ndarray:
        thresholds = np.asarray(thresholds, dtype=np.float64)
        key = thresholds.tobytes()
        cached = self._grid_cache.get(key)
        if cached is None:
            indices = np.searchsorted(self._event_running_max, thresholds, side="left")
            out = np.full(len(thresholds), np.nan, dtype=np.float64)
            valid = indices < len(self._event_times)
            out[valid] = self._event_times[indices[valid]]
            self._grid_cache[key] = out
            cached = out
        return cached


def centered_curve_from_episode(
    curve: EpisodeCurve,
    log_path: Path,
    *,
    epsilon: float,
    pre_sec: float,
    post_sec: float,
    steps_per_sec: float,
) -> CausalCenteredCurve:
    """Load movement from an episode log and wrap one frozen score curve."""
    score_end = float(curve.times[-1] + curve.window_sec)
    states, state_times = load_state_series(
        log_path, state_dim=8, steps_per_sec=steps_per_sec
    )
    movements = qualifying_movement_times(
        state_times,
        states[:, 6:8],
        epsilon=epsilon,
        episode_end_sec=score_end,
    )
    return CausalCenteredCurve(
        name=curve.name,
        times=curve.times.copy(),
        scores=curve.scores.copy(),
        human_first_sec=curve.human_first_sec,
        movement_times_sec=movements,
        pre_sec=pre_sec,
        post_sec=post_sec,
        window_sec=curve.window_sec,
        task=curve.task,
    )


def run_internal_assertions() -> None:
    """Deterministic checks of the required causal and diagnostic semantics."""
    base = dict(
        name="assertion",
        human_first_sec=None,
        movement_times_sec=[2.0, 6.0],
        pre_sec=1.5,
        post_sec=1.5,
    )
    pre_cross = CausalCenteredCurve(
        times=np.asarray([1.0, 2.0, 3.0]),
        scores=np.asarray([0.9, 0.1, 0.1]),
        **base,
    )
    assert pre_cross.raw_gated_first_positive(0.8) == 1.0
    assert pre_cross.first_positive(0.8) == 2.0

    active_cross = CausalCenteredCurve(
        times=np.asarray([2.0, 2.5, 3.0]),
        scores=np.asarray([0.1, 0.9, 0.1]),
        **base,
    )
    assert active_cross.first_positive(0.8) == 2.5

    reopen = CausalCenteredCurve(
        times=np.asarray([4.0, 5.0, 6.0]),
        scores=np.asarray([0.1, 0.9, 0.1]),
        **base,
    )
    assert reopen.raw_gated_first_positive(0.8) == 5.0
    assert reopen.first_positive(0.8) == 6.0

    diagnostic_only = CausalCenteredCurve(
        times=np.asarray([0.5, 1.0, 2.0]),
        scores=np.asarray([0.95, 0.1, 0.1]),
        **base,
    )
    assert diagnostic_only.raw_gated_first_positive(0.9) == 0.5
    assert diagnostic_only.first_positive(0.9) == 2.0
