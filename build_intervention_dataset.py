#!/usr/bin/env python3
"""Build an MLP-ready intervention dataset from the libero10 debounce set.

For every annotated run under the debounce source dir we read the 3 FPS
proprioceptive ``robot_state`` series from ``log.json`` (8 dims, including the
two gripper dims) and slide a fixed window across the video. Each window is
start-aligned -- it spans ``[t, t + window_sec]`` and is sampled at ``fps`` Hz
(15 states for a 5 s window at 3 Hz) -- and becomes one training point:

  * ``X``     : (N, samples_per_window, state_dim) raw robot states.
  * ``X_flat``: (N, samples_per_window * state_dim) flattened for a plain MLP.
  * ``y``     : (N,) 1 if a human intervention timestamp falls inside the
                window's [t, t + window_sec] span, else 0.
  * ``task``  : (N,) task id per window (for held-out-task evaluation).
  * ``episode``: (N,) episode index per window (for held-out-episode eval).

Windowing rule
--------------
* No-intervention runs: slide the window across the whole video (all label 0).
* Runs with interventions: slide the window from the start, but STOP at the
  window that starts at the last intervention. Everything after that window is
  discarded (e.g. last intervention at t=10 -> final window [10, 10+window],
  label 1, nothing stored beyond it even if the video continues).

Only robot states are used as features -- the task identity is deliberately
kept out of ``X`` so the model learns task-agnostic behavior. ``task`` and
``episode`` are stored as separate aligned dimensions (never fed to the model)
so you can hold out whole tasks or episodes at evaluation time. A label system
lives in ``meta``: ``task_names`` (task id -> instruction) and ``episode_names``
(episode index -> run folder name).

Default parameters:
  FPS = 3, window = 5 s -> 15 states per window, slide stride = 1 s from t = 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

DEFAULT_SOURCE_DIR = Path("/home/clear/openpi/examples/libero/libero10Debounce")


def load_state_series(
    log_path: Path,
    *,
    state_dim: int,
    steps_per_sec: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (states (T, state_dim), times_sec (T,)) from a log.json."""
    data = json.loads(log_path.read_text(encoding="utf-8"))
    timesteps = data.get("timesteps") or []
    if not timesteps:
        raise ValueError(f"No timesteps in {log_path}")
    states = np.asarray(
        [np.asarray(t["robot_state"], dtype=np.float64).ravel()[:state_dim] for t in timesteps],
        dtype=np.float64,
    )
    if states.shape[1] != state_dim:
        raise ValueError(
            f"Expected {state_dim}-dim robot_state, got {states.shape} in {log_path}"
        )
    times = np.asarray(
        [int(t.get("step", i)) / steps_per_sec for i, t in enumerate(timesteps)],
        dtype=np.float64,
    )
    return states, times


def collect_intervention_times(
    annotation_path: Path,
    *,
    streams: tuple[str, ...],
) -> list[float]:
    """All human intervention ``time_sec`` markers across the given streams."""
    data = json.loads(annotation_path.read_text(encoding="utf-8"))
    attempts = data.get("attempts") or {}
    times: list[float] = []
    for stream in streams:
        for attempt in attempts.get(stream) or []:
            for stamp in attempt.get("timestamps") or []:
                times.append(float(stamp["time_sec"]))
    return sorted(times)


def window_sample_offsets(fps: float, window_sec: float) -> np.ndarray:
    """Start-aligned sample offsets (sec): 0, 1/fps, ..., (n-1)/fps."""
    n = int(round(fps * window_sec))
    if n < 2:
        raise ValueError("window must contain at least 2 samples")
    # Sample at exactly `fps` Hz starting at the window's left edge.
    return np.arange(n, dtype=np.float64) / fps


def nearest_indices(times: np.ndarray, query: np.ndarray) -> np.ndarray:
    """Nearest-sample index in `times` for each `query` time."""
    return np.abs(times[None, :] - query[:, None]).argmin(axis=1)


def build_windows_for_run(
    states: np.ndarray,
    times: np.ndarray,
    intervention_times: list[float],
    *,
    fps: float,
    window_sec: float,
    start_sec: float,
    stride_sec: float,
) -> tuple[list[np.ndarray], list[int], list[float]]:
    """Slide start-aligned windows; return (window_states, labels, starts).

    Each window spans ``[start, start + window_sec]`` and is sampled at ``fps``
    Hz. A window is labeled 1 if any intervention marker falls in its span.

    * No interventions: slide until the window no longer fits in the video.
    * With interventions: slide only up to the window that STARTS at the last
      intervention (``max_start = last_intervention``), discarding anything
      after -- even if the video has more frames.
    """
    offsets = window_sample_offsets(fps, window_sec)
    duration = float(times[-1])
    tol = 1e-9

    if intervention_times:
        # Final kept window starts at (or just before, on the grid) the last
        # intervention; nothing beyond it is stored.
        max_start = float(max(intervention_times))
    else:
        # Slide across the whole video (window must fit entirely).
        max_start = duration - float(offsets[-1])

    windows: list[np.ndarray] = []
    labels: list[int] = []
    starts: list[float] = []

    start = start_sec
    while start <= max_start + tol:
        sample_times = start + offsets
        # Require the full window's samples to exist in the recorded series.
        if sample_times[0] >= -tol and sample_times[-1] <= duration + tol:
            idxs = nearest_indices(times, sample_times)
            windows.append(states[idxs])
            lo, hi = start, start + window_sec
            label = int(any(lo <= t <= hi for t in intervention_times))
            labels.append(label)
            starts.append(float(start))
        start += stride_sec

    return windows, labels, starts


def parse_task_id(run_name: str) -> int | None:
    """Extract N from a 'TaskN_...' run folder name."""
    head = run_name.split("_", 1)[0]
    if head.lower().startswith("task"):
        try:
            return int(head[4:])
        except ValueError:
            return None
    return None


def load_task_name(run_dir: Path, task_id: int | None) -> str:
    """Human-readable task name from TaskText.json (fallback to folder id)."""
    task_text = run_dir / "TaskText.json"
    if task_text.exists():
        try:
            data = json.loads(task_text.read_text(encoding="utf-8"))
            instr = str(data.get("task_instruction") or "").strip()
            if instr:
                return instr
        except Exception:  # noqa: BLE001
            pass
    return f"task_{task_id}" if task_id is not None else "unknown"


def build_dataset(
    source_dir: Path,
    *,
    fps: float,
    window_sec: float,
    state_dim: int,
    start_sec: float,
    stride_sec: float,
    streams: tuple[str, ...],
    steps_per_sec: float,
) -> dict[str, Any]:
    run_dirs = sorted(p for p in source_dir.iterdir() if p.is_dir())

    X_list: list[np.ndarray] = []
    y_list: list[int] = []
    start_list: list[float] = []
    episode_idx_list: list[int] = []
    task_id_list: list[int] = []

    # Label system: index -> name lookups shared across samples.
    episode_names: list[str] = []
    task_names: dict[int, str] = {}

    n_runs_used = 0
    n_runs_with_intervention = 0
    skipped: list[str] = []

    for run_dir in run_dirs:
        ann_path = run_dir / "timestamp_annotations.json"
        log_path = run_dir / "log.json"
        if not ann_path.exists() or not log_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        attempts = ann.get("attempts") or {}
        if sum(len(attempts.get(s) or []) for s in attempts) == 0:
            # No annotation pass at all -> unknown ground truth, skip.
            continue

        try:
            states, times = load_state_series(
                log_path, state_dim=state_dim, steps_per_sec=steps_per_sec
            )
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{run_dir.name}: {exc}")
            continue

        intervention_times = collect_intervention_times(ann_path, streams=streams)
        windows, labels, starts = build_windows_for_run(
            states,
            times,
            intervention_times,
            fps=fps,
            window_sec=window_sec,
            start_sec=start_sec,
            stride_sec=stride_sec,
        )
        if not windows:
            continue

        n_runs_used += 1
        if intervention_times:
            n_runs_with_intervention += 1

        # Register this episode + task in the label system (index -> name).
        episode_idx = len(episode_names)
        episode_names.append(run_dir.name)
        task_id = parse_task_id(run_dir.name)
        task_key = -1 if task_id is None else int(task_id)
        if task_key not in task_names:
            task_names[task_key] = load_task_name(run_dir, task_id)

        for w, lab, s in zip(windows, labels, starts):
            X_list.append(w)
            y_list.append(lab)
            start_list.append(s)
            episode_idx_list.append(episode_idx)
            task_id_list.append(task_key)

    if not X_list:
        raise RuntimeError("No windows produced; check source dir and parameters.")

    X = np.asarray(X_list, dtype=np.float32)  # (N, n_samples, state_dim)
    y = np.asarray(y_list, dtype=np.int64)
    X_flat = X.reshape(X.shape[0], -1)
    task = np.asarray(task_id_list, dtype=np.int64)  # per-sample task id
    episode = np.asarray(episode_idx_list, dtype=np.int64)  # per-sample episode idx

    feat_mean = X_flat.mean(axis=0)
    feat_std = X_flat.std(axis=0)

    # Per-episode task id (index-aligned with episode_names) for held-out splits.
    episode_task = [-1] * len(episode_names)
    for e_idx, t_id in zip(episode_idx_list, task_id_list):
        episode_task[e_idx] = t_id

    meta: dict[str, Any] = {
        "description": (
            "Human-intervention discriminator dataset from the libero10 debounce "
            "set. Features are robot proprioceptive states only (task identity "
            "excluded on purpose). Label=1 iff a human intervention marker falls "
            "within the window."
        ),
        "source_dir": str(source_dir),
        "fps": fps,
        "window_sec": window_sec,
        "samples_per_window": int(round(fps * window_sec)),
        "state_dim": state_dim,
        "state_layout": "robot_state[:state_dim] from log.json; dims 6-7 are gripper",
        "window_alignment": "start-aligned; window spans [start, start+window_sec]",
        "start_sec": start_sec,
        "stride_sec": stride_sec,
        "label_rule": (
            "1 if any human intervention time_sec in [start, start+window_sec], "
            "else 0"
        ),
        "intervention_truncation_rule": (
            "runs with interventions are sliced only up to the window starting at "
            "the last intervention (last window = [last_intervention, "
            "last_intervention+window_sec]); later data is discarded"
        ),
        "annotation_streams": list(streams),
        "steps_per_sec": steps_per_sec,
        "num_samples": int(X.shape[0]),
        "num_positive": int(y.sum()),
        "num_negative": int((y == 0).sum()),
        "num_runs_used": n_runs_used,
        "num_runs_with_intervention": n_runs_with_intervention,
        "feature_mean_flat": feat_mean.astype(np.float32),
        "feature_std_flat": feat_std.astype(np.float32),
        "skipped": skipped,
        # ---- Label system: index -> human-readable name ----
        # task_names[task_id]      -> task instruction string
        # episode_names[episode]   -> run folder name (e.g. "Task0_FLR_...")
        # episode_task[episode]    -> task_id for that episode
        "task_names": {int(k): v for k, v in sorted(task_names.items())},
        "episode_names": episode_names,
        "episode_task": episode_task,
        "num_episodes": len(episode_names),
        "num_tasks": len(task_names),
        # Per-sample metadata (index-aligned with X / y), NOT model features.
        "window_start_sec": np.asarray(start_list, dtype=np.float32),
        # Back-compat: per-sample episode folder name + task id.
        "episode_id": [episode_names[i] for i in episode_idx_list],
        "task_id": task.copy(),
    }

    return {
        "X": torch.from_numpy(X),
        "X_flat": torch.from_numpy(X_flat),
        "y": torch.from_numpy(y),
        # Aligned label dimensions for held-out task / episode splits.
        "task": torch.from_numpy(task),
        "episode": torch.from_numpy(episode),
        "meta": meta,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE_DIR)
    parser.add_argument("--fps", type=float, default=3.0)
    parser.add_argument("--window-sec", type=float, default=5.0)
    parser.add_argument("--state-dim", type=int, default=8)
    parser.add_argument("--start-sec", type=float, default=0.0)
    parser.add_argument("--stride-sec", type=float, default=1.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument(
        "--streams",
        nargs="+",
        default=["augmented", "raw"],
        help="Annotation streams to union for intervention markers.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path(__file__).resolve().parent / "datasets",
    )
    parser.add_argument("--output-name", type=str, default=None)
    args = parser.parse_args()

    bundle = build_dataset(
        args.source_dir.resolve(),
        fps=args.fps,
        window_sec=args.window_sec,
        state_dim=args.state_dim,
        start_sec=args.start_sec,
        stride_sec=args.stride_sec,
        streams=tuple(args.streams),
        steps_per_sec=args.steps_per_sec,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    name = args.output_name or (
        f"libero10_debounce_fps{args.fps:g}_win{args.window_sec:g}s"
        f"_{bundle['meta']['samples_per_window']}states"
        f"_slide{args.stride_sec:g}s.pt"
    )
    out_path = args.output_dir / name
    torch.save(bundle, out_path)

    m = bundle["meta"]
    print(f"Wrote {out_path}")
    print(
        f"  samples={m['num_samples']} (pos={m['num_positive']}, "
        f"neg={m['num_negative']}) from {m['num_runs_used']} runs "
        f"({m['num_runs_with_intervention']} with interventions)"
    )
    print(
        f"  X shape={tuple(bundle['X'].shape)}  X_flat shape="
        f"{tuple(bundle['X_flat'].shape)}  y shape={tuple(bundle['y'].shape)}"
    )
    print(
        f"  task shape={tuple(bundle['task'].shape)}  "
        f"episode shape={tuple(bundle['episode'].shape)}  "
        f"num_tasks={m['num_tasks']}  num_episodes={m['num_episodes']}"
    )
    if m["skipped"]:
        print(f"  skipped {len(m['skipped'])} run(s): {m['skipped'][:3]} ...")


if __name__ == "__main__":
    main()
