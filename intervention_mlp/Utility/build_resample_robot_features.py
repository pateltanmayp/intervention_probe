#!/usr/bin/env python3
"""Append action-resample disagreement and robot-state features to a causal bundle.

Frame ``t`` of a bundle is index ``t`` of the run's ``log.json``, ``hidden.npz``
and ``raw.npz``.  Every extra column uses only data logged at or before ``t``:

  act_std_0..6       log std over 6 chunks (executed + 5 resamples) per action
                     dim, averaged over the 10-step horizon
  act_pos_pairdist   log mean pairwise L2 between chunks' position (dims 0:3)
  act_grip_disagree  fraction of chunks whose mean gripper sign is the minority
  act_exec_dev       log L2 from the executed chunk to the resample mean
  hid_std            log mean (over dims) std across the 5 resample hiddens
  hid_pair_cos       mean pairwise cosine distance between resample hiddens
  x_0..7, dx_0..7    robot state and its one-step difference (0 on frame 0)

Resample hiddens are token-mean pooled and only compared with each other; they
are not on the same scale as ``hidden_final``.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Utility.build_intervention_dataset import load_state_series

DEFAULT_OUTPUT = REPO_ROOT / "DebounceV2Data_resample_robot"
VARIANT = "current_delta_resample_robot"
LOG_EPS = 1e-6
STATE_DIM = 8

EXTRA_NAMES = (
    [f"act_std_{i}" for i in range(7)]
    + ["act_pos_pairdist", "act_grip_disagree", "act_exec_dev", "hid_std", "hid_pair_cos"]
    + [f"x_{i}" for i in range(STATE_DIM)]
    + [f"dx_{i}" for i in range(STATE_DIM)]
)


def mean_pairwise(values: np.ndarray, distance) -> np.ndarray:
    """Mean of ``distance(a, b)`` over all sample pairs; ``values`` is (T, S, ...)."""
    pairs = combinations(range(values.shape[1]), 2)
    return np.mean([distance(values[:, i], values[:, j]) for i, j in pairs], axis=0)


def episode_features(run_dir: Path, steps_per_sec: float) -> np.ndarray:
    """(T, len(EXTRA_NAMES)) extra features for every logged step of one run."""
    with np.load(run_dir / "raw.npz") as raw:
        steps = np.asarray(raw["steps"])
        resampled = np.asarray(raw["chunks"], dtype=np.float64)  # (T, 5, H, 7)
        executed = np.asarray(raw["executed_chunks"], dtype=np.float64)  # (T, H, 7)
    with np.load(run_dir / "hidden.npz") as hid:
        if not np.array_equal(np.asarray(hid["steps"]), steps):
            raise ValueError(f"{run_dir.name}: hidden.npz and raw.npz steps differ")
        hiddens = np.asarray(hid["hidden_resamples"], dtype=np.float32).mean(axis=2)
    states, _ = load_state_series(
        run_dir / "log.json", state_dim=STATE_DIM, steps_per_sec=steps_per_sec
    )
    if not np.array_equal(steps, np.arange(len(steps))) or len(states) != len(steps):
        raise ValueError(f"{run_dir.name}: steps are not 0..T-1 aligned with log.json")

    chunks = np.concatenate([executed[:, None], resampled], axis=1)  # (T, 6, H, 7)
    act_std = np.log(chunks.std(axis=1).mean(axis=1) + LOG_EPS)
    pos = chunks[..., :3].reshape(len(steps), chunks.shape[1], -1)
    pos_pairdist = np.log(
        mean_pairwise(pos, lambda a, b: np.linalg.norm(a - b, axis=-1)) + LOG_EPS
    )
    grip_open = (chunks[..., 6].mean(axis=2) > 0).sum(axis=1)
    grip_disagree = np.minimum(grip_open, chunks.shape[1] - grip_open) / chunks.shape[1]
    exec_dev = np.log(
        np.linalg.norm((executed - resampled.mean(axis=1)).reshape(len(steps), -1), axis=1)
        + LOG_EPS
    )

    hid_std = np.log(hiddens.std(axis=1).mean(axis=1) + LOG_EPS)
    unit = hiddens / np.linalg.norm(hiddens, axis=-1, keepdims=True)
    hid_cos = mean_pairwise(unit, lambda a, b: 1.0 - (a * b).sum(axis=-1))

    dstates = np.diff(states, axis=0, prepend=states[:1])
    columns = [
        act_std,
        pos_pairdist[:, None],
        grip_disagree[:, None],
        exec_dev[:, None],
        hid_std[:, None],
        hid_cos[:, None],
        states,
        dstates,
    ]
    return np.concatenate(columns, axis=1).astype(np.float32)


def build_extras(
    meta: dict[str, Any],
    source_dir: Path,
    cache: dict[str, np.ndarray],
) -> np.ndarray:
    episode_ids = np.asarray(meta["episode_id"])
    steps_per_sec = float(meta["steps_per_sec"])
    frames = np.rint(np.asarray(meta["sample_time_sec"]) * steps_per_sec).astype(int)
    extras = np.zeros((len(episode_ids), len(EXTRA_NAMES)), dtype=np.float32)
    for name in meta["episode_names"]:
        if name not in cache:
            cache[name] = episode_features(source_dir / name, steps_per_sec)
        rows = np.flatnonzero(episode_ids == name)
        if frames[rows].max() >= len(cache[name]):
            raise ValueError(f"{name}: bundle frame beyond logged steps")
        extras[rows] = cache[name][frames[rows]]
    return extras


def process(
    source_path: Path,
    robot_path: Path,
    output_path: Path,
    source_dir: Path | None,
    cache: dict[str, np.ndarray],
) -> None:
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    meta = dict(source["meta"])
    source_dir = source_dir or Path(meta["source_dir"])
    extras = build_extras(meta, source_dir, cache)

    # Robot state must match the X the 1-frame bundles were built with.
    robot = torch.load(robot_path, map_location="cpu", weights_only=False)
    if list(robot["meta"]["episode_id"]) != list(meta["episode_id"]):
        raise ValueError(f"{robot_path} rows do not align with {source_path}")
    x_cols = slice(EXTRA_NAMES.index("x_0"), EXTRA_NAMES.index("x_0") + STATE_DIM)
    if not np.allclose(extras[:, x_cols], robot["X"].numpy(), atol=1e-5):
        raise ValueError("robot state from log.json differs from bundle X")
    if not np.isfinite(extras).all():
        raise ValueError("non-finite extra features")

    features = torch.cat([source["H_flat"].float(), torch.from_numpy(extras)], dim=1)
    meta.update(
        {
            "feature_variant": VARIANT,
            "feature_transform": (
                f"{meta.get('feature_transform', 'source H_flat')} "
                "+ action-resample disagreement + robot state (x, dx)"
            ),
            "feature_dim": int(features.shape[1]),
            "extra_feature_names": EXTRA_NAMES,
            "extra_feature_source": str(source_dir),
            "base_feature_source": str(source_path),
        }
    )
    bundle = {
        "H_flat": features,
        "y": source["y"].float(),
        "task": source["task"].long(),
        "episode": source["episode"].long(),
        "meta": meta,
    }
    torch.save(bundle, output_path)
    print(f"Wrote {output_path} | H_flat={tuple(features.shape)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", type=Path, required=True)
    parser.add_argument("--inference-source", type=Path, required=True)
    parser.add_argument("--robot-train", type=Path, required=True)
    parser.add_argument("--robot-inference", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    dim = 2048 + len(EXTRA_NAMES)
    cache: dict[str, np.ndarray] = {}
    process(
        args.train_source,
        args.robot_train,
        args.output_dir / f"{VARIANT}_h{dim}.pt",
        args.source_dir,
        cache,
    )
    process(
        args.inference_source,
        args.robot_inference,
        args.output_dir / f"{VARIANT}_h{dim}_full_inference.pt",
        args.source_dir,
        cache,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
