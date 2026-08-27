#!/usr/bin/env python3
"""Load / normalize features for HiddenMLP (windowed or single-frame)."""

from __future__ import annotations

from typing import Any

import torch


def load_hidden_features(
    bundle: dict[str, Any],
    arch: str,
) -> tuple[torch.Tensor, tuple[int, ...]]:
    """Return feature tensor + per-sample shape (no batch) for ``build_hidden_model``.

    Single-frame soft bundles expose ``H`` / ``H_flat`` as ``(N, 1024)``.
    Windowed bundles use ``H`` ``(N, T, K, D)`` or ``H_flat`` ``(N, T*D)``.
    """
    arch = arch.lower()
    meta = bundle.get("meta") or {}
    mode = meta.get("mode")
    single = mode == "single_frame_soft" or (
        "H" in bundle and bundle["H"].ndim == 2 and mode != "context_frame_soft"
    )

    if arch == "structured":
        if "H_tokens" in bundle and bundle["H_tokens"].ndim == 4:
            # (N, T, K, D) — works for both single (T=1) and multi-frame context.
            H = bundle["H_tokens"].float()
            if H.shape[1] == 1 and single:
                pass  # already (N,1,K,D)
            return H, tuple(H.shape[1:])
        if single:
            # Single-frame: treat as (N, 1, K, D) if tokens present, else fake K=1.
            if "H_tokens" in bundle:
                Ht = bundle["H_tokens"].float()  # (N, K, D)
                H = Ht.unsqueeze(1)  # (N, 1, K, D)
            else:
                H = bundle["H"].float().unsqueeze(1).unsqueeze(2)  # (N,1,1,D)
            return H, tuple(H.shape[1:])
        if "H" not in bundle:
            raise KeyError("bundle missing H")
        H = bundle["H"].float()
        if H.ndim != 4:
            raise ValueError(f"structured expects (N,T,K,D), got {tuple(H.shape)}")
        return H, tuple(H.shape[1:])

    if arch in ("flat", "pool_flat", "single"):
        # Prefer pre-flattened (T·D) features when present.
        if "H_flat" in bundle:
            Hf = bundle["H_flat"].float()
        elif "H_pool" in bundle:
            Hp = bundle["H_pool"].float()
            Hf = Hp.reshape(Hp.shape[0], -1) if Hp.ndim == 3 else Hp
        else:
            Hf = bundle["H"].float()
        if Hf.ndim == 4:
            # Windowed full H → mean tokens then flatten time (legacy).
            Hf = Hf.mean(dim=2).reshape(Hf.shape[0], -1)
        elif Hf.ndim == 3:
            Hf = Hf.reshape(Hf.shape[0], -1)
        elif Hf.ndim != 2:
            raise ValueError(f"flat expects rank 2/3/4, got {tuple(Hf.shape)}")
        return Hf, (int(Hf.shape[1]),)

    raise ValueError(f"unknown arch={arch!r}")


def normalize_train_stats(
    feats: torch.Tensor,
    train_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Z-score with train-split stats."""
    raw = feats[train_mask]
    if feats.ndim == 2:
        mean = raw.mean(dim=0, keepdim=True)
        std = raw.std(dim=0, keepdim=True).clamp_min(1e-6)
    elif feats.ndim == 4:
        mean = raw.mean(dim=(0, 1, 2), keepdim=True)
        std = raw.std(dim=(0, 1, 2), keepdim=True).clamp_min(1e-6)
    else:
        raise ValueError(f"unsupported feature rank {feats.ndim}")
    return (feats - mean) / std, mean, std


def apply_feature_norm(
    feats: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
) -> torch.Tensor:
    """Apply previously computed train z-score stats to any feature tensor."""
    return (feats - mean) / std
