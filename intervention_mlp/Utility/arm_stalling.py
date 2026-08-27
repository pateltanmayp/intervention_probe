"""Three-state low-motion signal derived from logged LIBERO robot state.

The logged state is not a vector of robot joint angles.  Dimensions 0:3 are
end-effector position, dimensions 3:6 are end-effector axis-angle orientation,
and dimensions 6:8 are gripper positions.  The stalling signal therefore uses
end-effector pose motion (dimensions 0:6) and reports that fact explicitly.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from intervention_mlp.Utility.build_intervention_dataset import load_state_series


@dataclass(frozen=True)
class StallingSeries:
    times: np.ndarray
    total_pose_motion: np.ndarray
    gripper_moving: np.ndarray
    valid_window: np.ndarray

    def stalled(self, threshold: float) -> np.ndarray:
        """Return strict-AND eligibility: low pose motion and no gripper motion."""
        return (
            self.valid_window
            & ~self.gripper_moving
            & (self.total_pose_motion < float(threshold))
        )


def load_three_state_stalling(
    log_path: Path,
    *,
    steps_per_sec: float = 3.0,
    gripper_epsilon: float = 0.005,
    window_states: int = 3,
) -> StallingSeries:
    """Sum absolute end-effector pose changes across a trailing state window.

    For the requested three-state window at index ``i``, total motion is
    ``|s[i-1]-s[i-2]| + |s[i]-s[i-1]|`` summed over pose dimensions 0:6.
    If either transition moves either gripper dimension by more than epsilon,
    the window cannot be marked as stalled.
    """
    if window_states < 2:
        raise ValueError("window_states must be at least 2")
    states, times = load_state_series(
        log_path, state_dim=8, steps_per_sec=steps_per_sec
    )
    delta = np.abs(np.diff(states, axis=0, prepend=states[:1]))
    motion = np.full(len(states), np.inf, dtype=np.float64)
    gripper_moving = np.ones(len(states), dtype=bool)
    valid = np.zeros(len(states), dtype=bool)
    transitions = window_states - 1
    for index in range(transitions, len(states)):
        window_delta = delta[index - transitions + 1 : index + 1]
        motion[index] = float(window_delta[:, :6].sum())
        gripper_moving[index] = bool(
            np.any(window_delta[:, 6:8] > float(gripper_epsilon))
        )
        valid[index] = True
    return StallingSeries(
        times=times,
        total_pose_motion=motion,
        gripper_moving=gripper_moving,
        valid_window=valid,
    )
