#!/usr/bin/env python3
"""Build a single-frame soft-label hidden-state intervention dataset.

Each logged timestep is one sample (no multi-frame window):

  * ``H`` / ``H_flat`` : mean-pooled VLA ``hidden_final`` → **1024-D**
  * ``H_tokens``       : optional ``(N, 10, 1024)`` before token mean
  * ``X`` / ``X_flat`` : robot state at that frame (8-D)
  * ``y``              : **soft** label in ``[0, 1]`` — max of Gaussians
                         centered at each human intervention time::

                             y(t) = max_i  exp( -(t - τ_i)^2 / (2 σ^2) )

  * ``task`` / ``episode``: split ids (not model features)

Truncation (intervened runs): keep frames with ``t <= last_τ + 3σ`` so the
Gaussian tails are present; no-intervention runs keep the full video
(all ``y=0``).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
MLP_DIR = REPO_ROOT / "MLP"
sys.path.insert(0, str(MLP_DIR))

from build_intervention_dataset import (  # noqa: E402
    collect_intervention_times,
    load_hidden_series,
    load_state_series,
    load_task_name,
    parse_task_id,
)

DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
DEFAULT_OUT = REPO_ROOT / "DebounceV2Data_soft_label_1frame"


def soft_gaussian_labels(
    times: np.ndarray,
    intervention_times: list[float],
    *,
    sigma: float,
) -> np.ndarray:
    """Per-frame soft labels: max Gaussian centered at each intervention."""
    y = np.zeros(len(times), dtype=np.float64)
    if not intervention_times or sigma <= 0:
        return y.astype(np.float32)
    inv_2s2 = 1.0 / (2.0 * sigma * sigma)
    for tau in intervention_times:
        y = np.maximum(y, np.exp(-((times - tau) ** 2) * inv_2s2))
    return y.astype(np.float32)


def frame_keep_mask(
    times: np.ndarray,
    intervention_times: list[float],
    *,
    sigma: float,
    tail_sigmas: float = 3.0,
) -> np.ndarray:
    """Which frames to keep for this run."""
    if not intervention_times:
        return np.ones(len(times), dtype=bool)
    last = float(max(intervention_times))
    cutoff = last + tail_sigmas * sigma
    return times <= cutoff + 1e-9


def build_dataset(
    source_dir: Path,
    *,
    state_dim: int,
    steps_per_sec: float,
    streams: tuple[str, ...],
    sigma: float,
    require_hidden: bool = True,
) -> dict[str, Any]:
    run_dirs = sorted(p for p in source_dir.iterdir() if p.is_dir())

    X_list: list[np.ndarray] = []
    H_tok_list: list[np.ndarray] = []
    y_list: list[float] = []
    time_list: list[float] = []
    episode_idx_list: list[int] = []
    task_id_list: list[int] = []

    episode_names: list[str] = []
    task_names: dict[int, str] = {}

    n_runs_used = 0
    n_runs_with_intervention = 0
    n_runs_with_hidden = 0
    skipped: list[str] = []
    hidden_shape: tuple[int, int] | None = None

    for run_dir in run_dirs:
        ann_path = run_dir / "timestamp_annotations.json"
        log_path = run_dir / "log.json"
        if not ann_path.exists() or not log_path.exists():
            continue
        ann = json.loads(ann_path.read_text(encoding="utf-8"))
        attempts = ann.get("attempts") or {}
        if sum(len(attempts.get(s) or []) for s in attempts) == 0:
            continue

        try:
            states, times = load_state_series(
                log_path, state_dim=state_dim, steps_per_sec=steps_per_sec
            )
        except Exception as exc:  # noqa: BLE001
            skipped.append(f"{run_dir.name}: {exc}")
            continue

        try:
            hidden = load_hidden_series(run_dir / "hidden.npz", expected_T=len(times))
        except Exception as exc:  # noqa: BLE001
            if require_hidden:
                skipped.append(f"{run_dir.name}: {exc}")
                continue
            skipped.append(f"{run_dir.name}: {exc}")
            continue

        if hidden_shape is None:
            hidden_shape = (int(hidden.shape[1]), int(hidden.shape[2]))
        elif (hidden.shape[1], hidden.shape[2]) != hidden_shape:
            skipped.append(
                f"{run_dir.name}: hidden shape {hidden.shape[1:]} != {hidden_shape}"
            )
            continue

        intervention_times = collect_intervention_times(ann_path, streams=streams)
        keep = frame_keep_mask(times, intervention_times, sigma=sigma)
        if not keep.any():
            continue

        soft_y = soft_gaussian_labels(times, intervention_times, sigma=sigma)

        n_runs_used += 1
        n_runs_with_hidden += 1
        if intervention_times:
            n_runs_with_intervention += 1

        episode_idx = len(episode_names)
        episode_names.append(run_dir.name)
        task_id = parse_task_id(run_dir.name)
        task_key = -1 if task_id is None else int(task_id)
        if task_key not in task_names:
            task_names[task_key] = load_task_name(run_dir, task_id)

        for i in np.where(keep)[0]:
            X_list.append(states[i])
            H_tok_list.append(hidden[i])
            y_list.append(float(soft_y[i]))
            time_list.append(float(times[i]))
            episode_idx_list.append(episode_idx)
            task_id_list.append(task_key)

    if not X_list:
        raise RuntimeError("No frames produced; check source dir / --require-hidden.")

    X = np.asarray(X_list, dtype=np.float32)  # (N, state_dim)
    H_tokens = np.asarray(H_tok_list, dtype=np.float16)  # (N, K, D)
    H = H_tokens.astype(np.float32).mean(axis=1)  # (N, D) — 1024-D
    y = np.asarray(y_list, dtype=np.float32)
    task = np.asarray(task_id_list, dtype=np.int64)
    episode = np.asarray(episode_idx_list, dtype=np.int64)
    sample_time = np.asarray(time_list, dtype=np.float32)

    episode_task = [-1] * len(episode_names)
    for e_idx, t_id in zip(episode_idx_list, task_id_list):
        episode_task[e_idx] = t_id

    n_tokens, hidden_dim = int(H_tokens.shape[1]), int(H_tokens.shape[2])
    meta: dict[str, Any] = {
        "description": (
            "Single-frame soft-label intervention dataset. Features are "
            "mean-pooled VLA hidden_final (1024-D) at each logged timestep. "
            "Labels are max-of-Gaussians centered on human interventions."
        ),
        "source_dir": str(source_dir),
        "mode": "single_frame_soft",
        "fps": steps_per_sec,
        "steps_per_sec": steps_per_sec,
        "window_sec": 0.0,  # frame time == predicted intervention time
        "samples_per_window": 1,
        "state_dim": state_dim,
        "hidden_dim": hidden_dim,
        "n_tokens": n_tokens,
        "H_pool_rule": "mean over token axis of hidden_final → 1024-D per frame",
        "label_rule": (
            f"soft y(t)=max_i exp(-(t-τ_i)^2/(2σ^2)) with σ={sigma:g}s; "
            "hard positive iff y>=0.5"
        ),
        "gaussian_sigma_sec": sigma,
        "intervention_truncation_rule": (
            f"intervened runs keep frames with t <= last_τ + 3σ "
            f"(σ={sigma:g}s); no-intervention runs keep full video"
        ),
        "annotation_streams": list(streams),
        "num_samples": int(len(y)),
        "num_soft_mass": float(y.sum()),
        "num_hard_positive": int((y >= 0.5).sum()),
        "num_hard_negative": int((y < 0.5).sum()),
        "y_mean": float(y.mean()),
        "y_max": float(y.max()) if len(y) else 0.0,
        "num_runs_used": n_runs_used,
        "num_runs_with_intervention": n_runs_with_intervention,
        "num_runs_with_hidden": n_runs_with_hidden,
        "require_hidden": require_hidden,
        "feature_mean_flat": H.mean(axis=0).astype(np.float32),
        "feature_std_flat": H.std(axis=0).astype(np.float32),
        "skipped": skipped,
        "task_names": {int(k): v for k, v in sorted(task_names.items())},
        "episode_names": episode_names,
        "episode_task": episode_task,
        "num_episodes": len(episode_names),
        "num_tasks": len(task_names),
        # Align with windowed meta keys used by train/eval scripts:
        "window_start_sec": sample_time,  # frame wall-clock time
        "episode_id": [episode_names[i] for i in episode_idx_list],
        "task_id": task.copy(),
        "sample_time_sec": sample_time,
    }

    return {
        "X": torch.from_numpy(X),
        "X_flat": torch.from_numpy(X),
        "H_tokens": torch.from_numpy(H_tokens),
        "H": torch.from_numpy(H),  # (N, 1024)
        "H_flat": torch.from_numpy(H),  # alias — already 1024-D
        "H_pool": torch.from_numpy(H[:, None, :]),  # (N, 1, 1024) compat
        "y": torch.from_numpy(y),  # float soft labels
        "task": torch.from_numpy(task),
        "episode": torch.from_numpy(episode),
        "meta": meta,
    }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument(
        "--output-name",
        type=str,
        default="libero10v2_debounce_1frame_h1024_softgauss.pt",
    )
    p.add_argument("--state-dim", type=int, default=8)
    p.add_argument("--steps-per-sec", type=float, default=3.0)
    p.add_argument("--streams", nargs="+", default=["augmented", "raw"])
    p.add_argument(
        "--gaussian-sigma",
        type=float,
        default=1.0,
        help="σ (seconds) for soft Gaussian labels centered on interventions.",
    )
    p.add_argument("--require-hidden", action="store_true", default=True)
    p.add_argument(
        "--allow-missing-hidden",
        action="store_true",
        help="Do not require hidden.npz (not recommended for this dataset).",
    )
    args = p.parse_args()

    bundle = build_dataset(
        args.source_dir.resolve(),
        state_dim=args.state_dim,
        steps_per_sec=args.steps_per_sec,
        streams=tuple(args.streams),
        sigma=args.gaussian_sigma,
        require_hidden=not args.allow_missing_hidden,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_path = args.output_dir / args.output_name
    torch.save(bundle, out_path)

    m = bundle["meta"]
    print(f"Wrote {out_path}")
    print(
        f"  samples={m['num_samples']}  hard_pos(y>=0.5)={m['num_hard_positive']}  "
        f"hard_neg={m['num_hard_negative']}  soft_mass={m['num_soft_mass']:.1f}  "
        f"y_mean={m['y_mean']:.4f}"
    )
    print(
        f"  H/H_flat={tuple(bundle['H'].shape)}  H_tokens={tuple(bundle['H_tokens'].shape)}  "
        f"X={tuple(bundle['X'].shape)}  y={tuple(bundle['y'].shape)} dtype={bundle['y'].dtype}"
    )
    print(
        f"  runs={m['num_runs_used']} (intervened={m['num_runs_with_intervention']})  "
        f"σ={args.gaussian_sigma:g}s  episodes={m['num_episodes']}"
    )
    if m["skipped"]:
        print(f"  skipped {len(m['skipped'])}: {m['skipped'][:3]}")


if __name__ == "__main__":
    main()
