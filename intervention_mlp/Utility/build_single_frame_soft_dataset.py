#!/usr/bin/env python3
"""Build a soft-label hidden-state intervention dataset with optional context.

Each sample is labeled at timestep ``t`` (soft Gaussian). Features use the last
``context_frames`` logged steps ending at ``t`` (causal window)::

    frames [t - T + 1, …, t]   (left-pad with the first frame if needed)

  * ``H`` / ``H_pool`` : mean-pooled tokens per frame → ``(N, T, 1024)``
  * ``H_flat``         : flattened → ``(N, T·1024)``  (default MLP input)
  * ``H_tokens``       : ``(N, T, 10, 1024)`` before token mean
  * ``X`` / ``X_flat`` : robot state at ``t`` (8-D); optional ``X_ctx`` ``(N,T,8)``
  * ``y``              : soft label at ``t``::

                             y(t) = max_i  exp( -(t - τ_i)^2 / (2 σ^2) )

``context_frames=1`` recovers the original single-frame dataset.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intervention_mlp import REPO_ROOT  # noqa: E402
from intervention_mlp.Utility.build_intervention_dataset import (  # noqa: E402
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


def onesided_gaussian_labels(
    times: np.ndarray,
    intervention_times: list[float],
    *,
    sigma: float,
) -> np.ndarray:
    """Gaussian rise into the first intervention, held at 1 from then on."""
    y = np.zeros(len(times), dtype=np.float64)
    if not intervention_times or sigma <= 0:
        return y.astype(np.float32)
    first = float(min(intervention_times))
    y = np.exp(-((times - first) ** 2) / (2.0 * sigma * sigma))
    y[times >= first] = 1.0
    return y.astype(np.float32)


def time_to_intervention_targets(
    times: np.ndarray,
    intervention_times: list[float],
    *,
    horizon: float,
    gamma: float | None = None,
    fps: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(1 - min(t* - t, H) / H, keep)`` with ``keep`` False after t*.

    With ``gamma`` the target is instead ``gamma ** ((t* - t) * fps)``, i.e.
    ``(1 - V) / 2`` for the HJ value ``V = 1 - 2 gamma^tau`` under l = +1/-1.
    Runs without intervention get target 0 and keep every frame.
    """
    if not intervention_times:
        return np.zeros(len(times), dtype=np.float32), np.ones(len(times), dtype=bool)
    first = float(min(intervention_times))
    keep = times <= first + 1e-9
    if gamma is not None:
        frames = np.clip(first - times, 0.0, None) * fps
        return np.power(gamma, frames).astype(np.float32), keep
    remaining = np.clip(first - times, 0.0, horizon)
    return (1.0 - remaining / horizon).astype(np.float32), keep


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


def _causal_indices(i: int, t_ctx: int) -> list[int]:
    """Indices for frames ending at ``i`` with left-pad by repeating 0."""
    start = i - t_ctx + 1
    return [max(0, j) for j in range(start, i + 1)]


def build_dataset(
    source_dir: Path,
    *,
    state_dim: int,
    steps_per_sec: float,
    streams: tuple[str, ...],
    sigma: float,
    tail_sigmas: float = 3.0,
    context_frames: int = 1,
    require_hidden: bool = True,
    mask_post_intervention: bool = True,
    episode_names_filter: list[str] | None = None,
) -> dict[str, Any]:
    """Build soft-label hidden features.

    ``mask_post_intervention`` (default True) truncates intervened episodes after
    ``last_τ + tail_sigmas·σ``. That mask is for **training data collection only**. Pass
    ``mask_post_intervention=False`` to keep every frame for full-video inference.
    """
    if context_frames < 1:
        raise ValueError(f"context_frames must be ≥1, got {context_frames}")

    if episode_names_filter is not None:
        run_dirs = [source_dir / n for n in episode_names_filter]
    else:
        run_dirs = sorted(p for p in source_dir.iterdir() if p.is_dir())

    X_list: list[np.ndarray] = []
    X_ctx_list: list[np.ndarray] = []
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
            skipped.append(f"{run_dir.name}: {exc}")
            if require_hidden:
                continue
            continue

        if hidden_shape is None:
            hidden_shape = (int(hidden.shape[1]), int(hidden.shape[2]))
        elif (hidden.shape[1], hidden.shape[2]) != hidden_shape:
            skipped.append(
                f"{run_dir.name}: hidden shape {hidden.shape[1:]} != {hidden_shape}"
            )
            continue

        intervention_times = collect_intervention_times(ann_path, streams=streams)
        if mask_post_intervention:
            keep = frame_keep_mask(
                times,
                intervention_times,
                sigma=sigma,
                tail_sigmas=tail_sigmas,
            )
        else:
            keep = np.ones(len(times), dtype=bool)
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
            idxs = _causal_indices(int(i), context_frames)
            X_list.append(states[i])
            X_ctx_list.append(states[idxs])
            H_tok_list.append(hidden[idxs])  # (T, K, D)
            y_list.append(float(soft_y[i]))
            time_list.append(float(times[i]))
            episode_idx_list.append(episode_idx)
            task_id_list.append(task_key)

    if not X_list:
        raise RuntimeError("No frames produced; check source dir / --require-hidden.")

    X = np.asarray(X_list, dtype=np.float32)  # (N, state_dim)
    X_ctx = np.asarray(X_ctx_list, dtype=np.float32)  # (N, T, state_dim)
    H_tokens = np.asarray(H_tok_list, dtype=np.float16)  # (N, T, K, D)
    # Mean-pool tokens per frame → (N, T, D)
    H_pool = H_tokens.astype(np.float32).mean(axis=2)
    H_flat = H_pool.reshape(H_pool.shape[0], -1).astype(np.float32)  # (N, T*D)
    y = np.asarray(y_list, dtype=np.float32)
    task = np.asarray(task_id_list, dtype=np.int64)
    episode = np.asarray(episode_idx_list, dtype=np.int64)
    sample_time = np.asarray(time_list, dtype=np.float32)

    episode_task = [-1] * len(episode_names)
    for e_idx, t_id in zip(episode_idx_list, task_id_list):
        episode_task[e_idx] = t_id

    n_tokens = int(H_tokens.shape[2])
    hidden_dim = int(H_tokens.shape[3])
    t_ctx = int(context_frames)
    mode = "single_frame_soft" if t_ctx == 1 else "context_frame_soft"

    # Backward-compat: 1-frame H is (N, D); multi-frame H is (N, T, D).
    H_export = H_pool.squeeze(1) if t_ctx == 1 else H_pool

    meta: dict[str, Any] = {
        "description": (
            f"{t_ctx}-frame causal soft-label intervention dataset. Features are "
            f"mean-pooled VLA hidden_final per frame "
            f"({'1024-D' if t_ctx == 1 else f'{t_ctx}×1024 flattened'}). "
            "Labels are max-of-Gaussians centered on human interventions at t "
            "(last frame of the context window)."
        ),
        "source_dir": str(source_dir),
        "mode": mode,
        "fps": steps_per_sec,
        "steps_per_sec": steps_per_sec,
        "window_sec": 0.0,  # predicted time = last-frame wall clock
        "samples_per_window": t_ctx,
        "context_frames": t_ctx,
        "context_rule": (
            f"causal frames [t-{t_ctx}+1 … t], left-pad by repeating frame 0"
        ),
        "state_dim": state_dim,
        "hidden_dim": hidden_dim,
        "n_tokens": n_tokens,
        "H_pool_rule": (
            "mean over token axis of hidden_final → 1024-D per frame; "
            f"stack T={t_ctx} then flatten for H_flat"
        ),
        "label_rule": (
            f"soft y(t)=max_i exp(-(t-τ_i)^2/(2σ^2)) with σ={sigma:g}s; "
            "hard positive iff y>=0.5; t = last frame of context"
        ),
        "gaussian_sigma_sec": sigma,
        "post_intervention_tail_sigmas": tail_sigmas,
        "post_intervention_tail_sec": tail_sigmas * sigma,
        "intervention_truncation_rule": (
            (
                "TRAINING ONLY: intervened runs keep frames with "
                f"t <= last_τ + {tail_sigmas:g}σ "
                f"(σ={sigma:g}s, tail={tail_sigmas * sigma:g}s); "
                "no-intervention runs keep full video"
            )
            if mask_post_intervention
            else (
                "FULL VIDEO (inference): no post-intervention truncation; "
                "every logged frame is scored"
            )
        ),
        "mask_post_intervention": bool(mask_post_intervention),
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
        "feature_mean_flat": H_flat.mean(axis=0).astype(np.float32),
        "feature_std_flat": H_flat.std(axis=0).astype(np.float32),
        "skipped": skipped,
        "task_names": {int(k): v for k, v in sorted(task_names.items())},
        "episode_names": episode_names,
        "episode_task": episode_task,
        "num_episodes": len(episode_names),
        "num_tasks": len(task_names),
        "window_start_sec": sample_time,
        "episode_id": [episode_names[i] for i in episode_idx_list],
        "task_id": task.copy(),
        "sample_time_sec": sample_time,
    }

    return {
        "X": torch.from_numpy(X),
        "X_flat": torch.from_numpy(X),
        "X_ctx": torch.from_numpy(X_ctx),
        "H_tokens": torch.from_numpy(H_tokens),
        "H": torch.from_numpy(H_export.astype(np.float32)),
        "H_flat": torch.from_numpy(H_flat),
        "H_pool": torch.from_numpy(H_pool.astype(np.float32)),
        "y": torch.from_numpy(y),
        "task": torch.from_numpy(task),
        "episode": torch.from_numpy(episode),
        "meta": meta,
    }


def build_or_load_full_inference_bundle(
    train_meta: dict[str, Any],
    cache_path: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    """Full-video features for inference (no post-intervention mask).

    Uses the same episodes / context / streams as the training soft dataset meta.
    """
    cache_path = Path(cache_path)
    if cache_path.is_file() and not force:
        bundle = torch.load(cache_path, weights_only=False)
        meta = bundle.get("meta") or {}
        if meta.get("mask_post_intervention") is False:
            print(f"Loaded full-inference bundle -> {cache_path} ({len(bundle['y'])} frames)")
            return bundle
        print(f"Cache {cache_path} is masked; rebuilding full-inference bundle...")

    source_dir = Path(train_meta["source_dir"])
    episode_names = list(train_meta["episode_names"])
    streams = tuple(train_meta.get("annotation_streams") or ("augmented", "raw"))
    sigma = float(train_meta.get("gaussian_sigma_sec") or 1.0)
    tail_sigmas = float(train_meta.get("post_intervention_tail_sigmas") or 3.0)
    context_frames = int(train_meta.get("context_frames") or train_meta.get("samples_per_window") or 1)
    steps_per_sec = float(train_meta.get("steps_per_sec") or train_meta.get("fps") or 3.0)
    state_dim = int(train_meta.get("state_dim") or 8)

    print(
        f"Building full-inference features for {len(episode_names)} episodes "
        f"(no post-intervention mask)..."
    )
    bundle = build_dataset(
        source_dir,
        state_dim=state_dim,
        steps_per_sec=steps_per_sec,
        streams=streams,
        sigma=sigma,
        tail_sigmas=tail_sigmas,
        context_frames=context_frames,
        require_hidden=True,
        mask_post_intervention=False,
        episode_names_filter=episode_names,
    )
    missing = set(episode_names) - set(bundle["meta"]["episode_names"])
    if missing:
        raise RuntimeError(
            f"Full-inference build missing {len(missing)} episodes, e.g. {sorted(missing)[:5]}"
        )
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(bundle, cache_path)
    print(
        f"Wrote full-inference bundle -> {cache_path} "
        f"({bundle['meta']['num_samples']} frames, "
        f"{bundle['meta']['num_episodes']} episodes)"
    )
    return bundle


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--output-name", type=str, default=None)
    p.add_argument("--state-dim", type=int, default=8)
    p.add_argument("--steps-per-sec", type=float, default=3.0)
    p.add_argument("--streams", nargs="+", default=["augmented", "raw"])
    p.add_argument(
        "--context-frames",
        type=int,
        default=1,
        help="Causal context length T (1 = single-frame, 3 = three frames).",
    )
    p.add_argument(
        "--gaussian-sigma",
        type=float,
        default=1.0,
        help="σ (seconds) for soft Gaussian labels centered on interventions.",
    )
    p.add_argument(
        "--tail-sigmas",
        type=float,
        default=3.0,
        help="Training truncation after the final intervention, measured in σ.",
    )
    p.add_argument("--require-hidden", action="store_true", default=True)
    p.add_argument(
        "--allow-missing-hidden",
        action="store_true",
        help="Do not require hidden.npz (not recommended for this dataset).",
    )
    args = p.parse_args()

    t_ctx = int(args.context_frames)
    out_dir = args.output_dir or (
        REPO_ROOT / f"DebounceV2Data_soft_label_{t_ctx}frame"
    )
    out_name = args.output_name or (
        f"libero10v2_debounce_{t_ctx}frame_h1024_softgauss.pt"
    )

    bundle = build_dataset(
        args.source_dir.resolve(),
        state_dim=args.state_dim,
        steps_per_sec=args.steps_per_sec,
        streams=tuple(args.streams),
        sigma=args.gaussian_sigma,
        tail_sigmas=args.tail_sigmas,
        context_frames=t_ctx,
        require_hidden=not args.allow_missing_hidden,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / out_name
    torch.save(bundle, out_path)

    m = bundle["meta"]
    print(f"Wrote {out_path}")
    print(
        f"  samples={m['num_samples']}  hard_pos(y>=0.5)={m['num_hard_positive']}  "
        f"hard_neg={m['num_hard_negative']}  soft_mass={m['num_soft_mass']:.1f}  "
        f"y_mean={m['y_mean']:.4f}"
    )
    print(
        f"  H={tuple(bundle['H'].shape)}  H_flat={tuple(bundle['H_flat'].shape)}  "
        f"H_tokens={tuple(bundle['H_tokens'].shape)}  "
        f"X={tuple(bundle['X'].shape)}  y={tuple(bundle['y'].shape)}"
    )
    print(
        f"  context_frames={t_ctx}  runs={m['num_runs_used']} "
        f"(intervened={m['num_runs_with_intervention']})  "
        f"σ={args.gaussian_sigma:g}s  episodes={m['num_episodes']}"
    )
    if m["skipped"]:
        print(f"  skipped {len(m['skipped'])}: {m['skipped'][:3]}")


if __name__ == "__main__":
    main()
