#!/usr/bin/env python3
"""Low-motion intervention from logged robot proprio (log.json), not pixels.

``log.json`` stores an 8-dim ``robot_state`` per replan step (aligned to the
3 FPS video). Per the request we use only the first 7 dims. Empirically these
are end-effector pose (xyz + axis-angle) plus part of gripper — not MuJoCo
qvel.

Default signal (``reference="lookahead"``): express every sample in the past
window relative to the state ``lookahead_sec`` later (default 1.0s — about one
action-chunk horizon), then take the mean abs magnitude of those relative
poses. Intervene when that score is strictly below ``threshold``.

Legacy signal (``reference="current"``): relative pose vs episode start, then
mean abs-diff of the last window sample vs every earlier sample.

  1. Sample at ``samples_per_sec`` over the past ``window_sec`` (default 3 Hz).
  2. Score the window under the chosen reference mode.
  3. Intervene when the score is strictly below ``threshold``.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

import numpy as np

from motion_intervention import MotionSample

ReferenceMode = Literal["lookahead", "current"]


@dataclass
class JointMotionConfig:
    window_sec: float = 3.0
    samples_per_sec: float = 3.0
    threshold: float = 0.02
    """Mean abs relative-pose score over the window (7-DoF units)."""
    steps_per_sec: float = 3.0
    """Native log / video rate used to map step index → seconds."""
    context_frames: int | None = None
    """If set, overrides window_sec as the number of samples in the diff window."""
    reference: ReferenceMode = "lookahead"
    """How to position poses in the window before scoring."""
    lookahead_sec: float = 1.0
    """For reference='lookahead': compare window states to state at t+lookahead."""

    @property
    def window_frames(self) -> int:
        if self.context_frames is not None:
            n = int(self.context_frames)
        else:
            n = int(round(self.window_sec * self.samples_per_sec))
        if n < 2:
            raise ValueError("context / window must contain at least 2 samples")
        return n

    @property
    def effective_window_sec(self) -> float:
        return self.window_frames / self.samples_per_sec


def load_joint_state_series(
    log_path: Path,
    *,
    steps_per_sec: float = 3.0,
) -> tuple[np.ndarray, list[float]]:
    """Load first-7 robot_state values and timestamps (sec) from log.json."""
    data = json.loads(Path(log_path).read_text(encoding="utf-8"))
    timesteps = data.get("timesteps") or []
    if not timesteps:
        raise ValueError(f"No timesteps in {log_path}")
    states = np.asarray(
        [np.asarray(t["robot_state"], dtype=float).ravel()[:7] for t in timesteps],
        dtype=np.float64,
    )
    if states.ndim != 2 or states.shape[1] != 7:
        raise ValueError(f"Expected (T,7) joint series, got {states.shape} in {log_path}")
    times: list[float] = []
    for i, t in enumerate(timesteps):
        step = int(t.get("step", i))
        times.append(step / steps_per_sec)
    return states, times


def relative_joint_positions(state: np.ndarray) -> np.ndarray:
    """Integrate step deltas → pose relative to the first sample."""
    if len(state) == 0:
        return state
    # Explicit velocity integration (equivalent to state - state[0]):
    vel = np.diff(state, axis=0, prepend=state[:1])
    vel[0] = 0.0
    return np.cumsum(vel, axis=0)


def _resample_series(
    values: np.ndarray,
    times: list[float],
    samples_per_sec: float,
) -> tuple[np.ndarray, list[float]]:
    """Nearest-neighbor resample onto a uniform time grid."""
    if len(values) == 0:
        return values, []
    duration = float(times[-1])
    step = 1.0 / samples_per_sec
    query: list[float] = []
    t = 0.0
    while t <= duration + 1e-9:
        query.append(round(t, 6))
        t += step
    t_arr = np.asarray(times, dtype=np.float64)
    idxs = [int(np.argmin(np.abs(t_arr - q))) for q in query]
    return values[idxs], query


def _nearest_index_at_or_after(
    sample_times: list[float],
    query_t: float,
    *,
    tol_sec: float = 1e-6,
) -> int | None:
    """Index of nearest sample at time >= query_t; None if past the series."""
    t_arr = np.asarray(sample_times, dtype=np.float64)
    if len(t_arr) == 0 or query_t > float(t_arr[-1]) + tol_sec:
        return None
    # Prefer the first sample at/after query_t; fall back to nearest if all before.
    at_or_after = np.where(t_arr + tol_sec >= query_t)[0]
    if len(at_or_after) == 0:
        return None
    return int(at_or_after[0])


def window_avg_abs_diff_vecs(window: np.ndarray) -> float:
    """Average mean-abs-diff between the last vector and every earlier one."""
    if len(window) < 2:
        raise ValueError("Need at least 2 samples in window")
    last = window[-1]
    diffs = [float(np.mean(np.abs(row - last))) for row in window[:-1]]
    return float(np.mean(diffs))


def window_avg_abs_from_reference(window: np.ndarray, reference: np.ndarray) -> float:
    """Mean over window samples of mean-abs(state - reference)."""
    if len(window) < 1:
        raise ValueError("Need at least 1 sample in window")
    diffs = [float(np.mean(np.abs(row - reference))) for row in window]
    return float(np.mean(diffs))


def run_joint_motion_intervention(
    log_path: Path,
    config: JointMotionConfig,
) -> dict[str, Any]:
    """Sliding-window joint-relative-pose motion scores + first intervention."""
    state, native_times = load_joint_state_series(
        log_path, steps_per_sec=config.steps_per_sec
    )
    if config.reference == "current":
        series_src = relative_joint_positions(state)
    else:
        # Absolute eef pose; relativize per-window to state at t+lookahead.
        series_src = state
    series, sample_times = _resample_series(
        series_src, native_times, config.samples_per_sec
    )
    w = config.window_frames
    samples: list[MotionSample] = []
    first_intervention_time: float | None = None

    for end in range(len(series)):
        t_sec = sample_times[end]
        if end + 1 < w:
            samples.append(
                MotionSample(
                    time_sec=t_sec,
                    avg_motion=None,
                    intervene=False,
                    is_first_intervention=False,
                )
            )
            continue

        window = series[end + 1 - w : end + 1]
        if config.reference == "lookahead":
            ref_idx = _nearest_index_at_or_after(
                sample_times, t_sec + float(config.lookahead_sec)
            )
            if ref_idx is None:
                # Need a future state ~1s later; skip end of episode.
                samples.append(
                    MotionSample(
                        time_sec=t_sec,
                        avg_motion=None,
                        intervene=False,
                        is_first_intervention=False,
                    )
                )
                continue
            avg = window_avg_abs_from_reference(window, series[ref_idx])
        else:
            avg = window_avg_abs_diff_vecs(window)
        intervene = avg < config.threshold
        is_first = False
        if intervene and first_intervention_time is None:
            first_intervention_time = t_sec
            is_first = True
        samples.append(
            MotionSample(
                time_sec=t_sec,
                avg_motion=avg,
                intervene=intervene,
                is_first_intervention=is_first,
            )
        )

    motion_vals = [s.avg_motion for s in samples if s.avg_motion is not None]
    return {
        "log_path": str(Path(log_path).resolve()),
        "config": asdict(config),
        "signal": (
            f"joint_state[:7]_rel_to_t_plus_{config.lookahead_sec:g}s"
            if config.reference == "lookahead"
            else "joint_relative_pose_from_log_robot_state[:7]"
        ),
        "window_frames": w,
        "num_samples": len(samples),
        "intervened": first_intervention_time is not None,
        "intervention_time_sec": first_intervention_time,
        "motion_stats": {
            "min": float(np.min(motion_vals)) if motion_vals else None,
            "max": float(np.max(motion_vals)) if motion_vals else None,
            "mean": float(np.mean(motion_vals)) if motion_vals else None,
            "median": float(np.median(motion_vals)) if motion_vals else None,
        },
        "samples": [asdict(s) for s in samples],
    }


def estimate_thresholds_on_curated(
    manifest_path: Path,
    *,
    window_sec: float = 3.0,
    samples_per_sec: float = 3.0,
    consecutive_ns: list[int] | None = None,
    thresholds: list[float] | None = None,
) -> dict[str, Any]:
    """Grid-search threshold × consecutive_n on curated outcome labels."""
    from experiment_libero10 import ConfusionCounts, _metrics_from_counts

    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = man["entries"]
    consecutive_ns = consecutive_ns or [1, 2, 3, 4, 5, 6, 8]
    thresholds = thresholds or [
        round(x, 3) for x in np.arange(0.008, 0.041, 0.002)
    ]

    # Score each log once (threshold applied later from sample scores).
    scored: list[dict[str, Any]] = []
    base = JointMotionConfig(
        window_sec=window_sec,
        samples_per_sec=samples_per_sec,
        threshold=1e9,  # never intervene while caching scores
    )
    for entry in entries:
        log_path = Path(entry["source_run_path"]) / "log.json"
        result = run_joint_motion_intervention(log_path, base)
        scored.append(
            {
                "video": entry["video"],
                "outcome": entry["outcome"],
                "ground_truth_failed": entry["outcome"] == "failure",
                "log_path": str(log_path),
                "samples": result["samples"],
                "motion_stats": result["motion_stats"],
            }
        )

    grid: list[dict[str, Any]] = []
    for thr in thresholds:
        for n in consecutive_ns:
            counts = ConfusionCounts()
            for video in scored:
                streak = 0
                intervened = False
                t_int: float | None = None
                for sample in video["samples"]:
                    avg = sample.get("avg_motion")
                    if avg is None:
                        streak = 0
                        continue
                    if avg < thr:
                        streak += 1
                        if streak >= n and t_int is None:
                            intervened = True
                            t_int = float(sample["time_sec"])
                    else:
                        streak = 0
                counts.update(
                    ground_truth_failed=video["ground_truth_failed"],
                    intervened=intervened,
                )
            metrics = _metrics_from_counts(counts)
            grid.append(
                {
                    "threshold": thr,
                    "consecutive_n": n,
                    "overall": {
                        "TP": counts.TP,
                        "FP": counts.FP,
                        "FN": counts.FN,
                        "TN": counts.TN,
                    },
                    "metrics": metrics,
                }
            )

    grid_sorted = sorted(
        grid,
        key=lambda r: (
            -r["metrics"]["accuracy"],
            -r["metrics"].get("recall", 0.0),
            r["overall"]["FP"],
        ),
    )
    return {
        "manifest": str(manifest_path.resolve()),
        "window_sec": window_sec,
        "samples_per_sec": samples_per_sec,
        "num_videos": len(scored),
        "best": grid_sorted[0] if grid_sorted else None,
        "grid": grid_sorted,
        "per_video_motion_stats": [
            {
                "video": v["video"],
                "outcome": v["outcome"],
                "motion_stats": v["motion_stats"],
            }
            for v in scored
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Joint-relative-pose low-motion intervention from log.json."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/home/clear/openpi/data/libero/libero_10_debounce_augmented_curated_2/manifest.json"
        ),
    )
    parser.add_argument("--window-sec", type=float, default=3.0)
    parser.add_argument("--samples-per-sec", type=float, default=3.0)
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.02,
        help="Default test threshold (curated estimate ~0.018–0.02).",
    )
    parser.add_argument(
        "--estimate-threshold",
        action="store_true",
        help="Grid-search threshold × consecutive_n on the curated manifest.",
    )
    parser.add_argument(
        "--log",
        type=Path,
        default=None,
        help="Optional single log.json to score under --threshold.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("experiments") / f"joint_motion_threshold_est_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.estimate_threshold:
        est = estimate_thresholds_on_curated(
            args.manifest.resolve(),
            window_sec=args.window_sec,
            samples_per_sec=args.samples_per_sec,
        )
        out = output_dir / "threshold_estimate.json"
        out.write_text(json.dumps(est, indent=2), encoding="utf-8")
        best = est["best"]
        print(f"Wrote {out}")
        if best:
            print(
                f"best thr={best['threshold']} n={best['consecutive_n']} "
                f"acc={best['metrics']['accuracy']:.3f} "
                f"TP={best['overall']['TP']} FP={best['overall']['FP']} "
                f"FN={best['overall']['FN']} TN={best['overall']['TN']}"
            )
            print(f"recommended test threshold: {best['threshold']} (round default 0.02)")
        return

    if args.log is None:
        parser.error("Provide --log PATH or --estimate-threshold")

    config = JointMotionConfig(
        window_sec=args.window_sec,
        samples_per_sec=args.samples_per_sec,
        threshold=args.threshold,
    )
    result = run_joint_motion_intervention(args.log.resolve(), config)
    out = output_dir / f"{args.log.parent.name}_joint_motion.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(
        f"intervened={result['intervened']} "
        f"t={result['intervention_time_sec']} "
        f"stats={result['motion_stats']}"
    )
    print(f"Wrote {out}")


if __name__ == "__main__":
    main()
