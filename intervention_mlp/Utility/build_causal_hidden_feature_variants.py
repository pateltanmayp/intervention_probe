#!/usr/bin/env python3
"""Build compact causal feature variants from frozen 1-frame hidden bundles.

The source bundle already contains one token-mean-pooled 1024-D VLA hidden
vector per inference.  This utility changes only the causal feature presented
to the MLP; labels, episode membership, timestamps, and train/full-video
coverage are preserved exactly.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intervention_mlp import REPO_ROOT

DEFAULT_TRAIN = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame/"
    "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_INFERENCE = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame/"
    "libero10v2_debounce_1frame_h1024_softgauss_full_inference.pt"
)
DEFAULT_OUTPUT = REPO_ROOT / "DebounceV2Data_soft_label_causal_feature_variants"

VARIANTS = {
    "concat2": {
        "description": "chronological concat [h(t-1), h(t)]",
        "context_frames": 2,
        "feature_dim": 2048,
    },
    "concat3": {
        "description": "chronological concat [h(t-2), h(t-1), h(t)]",
        "context_frames": 3,
        "feature_dim": 3072,
    },
    "current_delta": {
        "description": "concat [h(t), h(t)-h(t-1)]",
        "context_frames": 2,
        "feature_dim": 2048,
    },
    "mean_std3": {
        "description": (
            "concat [population_mean(h(t-2:t)), population_std(h(t-2:t))]"
        ),
        "context_frames": 3,
        "feature_dim": 2048,
    },
}


def causal_context(
    hidden: torch.Tensor,
    episode_ids: np.ndarray,
    sample_times: np.ndarray,
    frames: int,
) -> torch.Tensor:
    """Return chronological causal contexts with first-frame left padding."""
    if hidden.ndim != 2 or hidden.shape[1] != 1024:
        raise ValueError(f"expected (N,1024) hidden features, got {tuple(hidden.shape)}")
    contexts = torch.empty(
        (len(hidden), frames, hidden.shape[1]), dtype=torch.float32
    )
    for episode_name in dict.fromkeys(episode_ids.tolist()):
        indexes = np.flatnonzero(episode_ids == episode_name)
        indexes = indexes[np.argsort(sample_times[indexes], kind="stable")]
        if not len(indexes):
            continue
        episode_hidden = hidden[torch.from_numpy(indexes)].float()
        for local_index, global_index in enumerate(indexes):
            source = [
                max(0, local_index - offset)
                for offset in range(frames - 1, -1, -1)
            ]
            contexts[int(global_index)] = episode_hidden[source]
    return contexts


def transform(context: torch.Tensor, variant: str) -> torch.Tensor:
    if variant == "concat2":
        result = context[:, -2:].reshape(len(context), -1)
    elif variant == "concat3":
        result = context[:, -3:].reshape(len(context), -1)
    elif variant == "current_delta":
        previous, current = context[:, -2], context[:, -1]
        result = torch.cat((current, current - previous), dim=1)
    elif variant == "mean_std3":
        last_three = context[:, -3:]
        result = torch.cat(
            (
                last_three.mean(dim=1),
                last_three.std(dim=1, unbiased=False),
            ),
            dim=1,
        )
    else:
        raise ValueError(f"unknown variant: {variant}")
    return result.contiguous().float()


def compact_bundle(
    source: dict[str, Any],
    features: torch.Tensor,
    variant: str,
) -> dict[str, Any]:
    specification = VARIANTS[variant]
    expected_dim = int(specification["feature_dim"])
    if features.shape != (len(source["y"]), expected_dim):
        raise AssertionError(
            f"{variant}: expected {(len(source['y']), expected_dim)}, "
            f"got {tuple(features.shape)}"
        )
    meta = dict(source["meta"])
    meta.update(
        {
            "mode": "causal_hidden_feature_variant",
            "feature_variant": variant,
            "feature_transform": specification["description"],
            "feature_dim": expected_dim,
            "context_frames": int(specification["context_frames"]),
            "causal_left_padding": "repeat first episode frame",
            "source_feature_rule": (
                "one 1024-D vector per VLA inference after mean over 10 hidden tokens"
            ),
            "temporal_std_unbiased": False if variant == "mean_std3" else None,
        }
    )
    return {
        "H_flat": features,
        "y": source["y"].float(),
        "task": source["task"].long(),
        "episode": source["episode"].long(),
        "meta": meta,
    }


def process_source(
    source_path: Path,
    output_dir: Path,
    *,
    inference: bool,
) -> None:
    source = torch.load(source_path, map_location="cpu", weights_only=False)
    hidden = source["H_flat"].float()
    meta = source["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_times = np.asarray(meta["sample_time_sec"], dtype=np.float64)
    if len(hidden) != len(episode_ids) or len(hidden) != len(sample_times):
        raise ValueError("hidden features and metadata rows do not align")

    contexts = {
        frames: causal_context(hidden, episode_ids, sample_times, frames)
        for frames in (2, 3)
    }
    suffix = "_full_inference" if inference else ""
    for variant, specification in VARIANTS.items():
        frames = int(specification["context_frames"])
        features = transform(contexts[frames], variant)
        bundle = compact_bundle(source, features, variant)
        output_path = output_dir / f"{variant}_h{features.shape[1]}{suffix}.pt"
        torch.save(bundle, output_path)
        print(
            f"Wrote {output_path} | H_flat={tuple(features.shape)} "
            f"| episodes={bundle['meta']['num_episodes']}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", type=Path, default=DEFAULT_TRAIN)
    parser.add_argument("--inference-source", type=Path, default=DEFAULT_INFERENCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    process_source(args.train_source, args.output_dir, inference=False)
    process_source(args.inference_source, args.output_dir, inference=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
