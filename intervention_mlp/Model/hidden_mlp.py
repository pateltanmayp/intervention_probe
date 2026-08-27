#!/usr/bin/env python3
"""High-capacity intervention classifiers for VLA hidden-state windows.

See ``ARCHITECTURE.md`` for the design rationale.
"""

from __future__ import annotations

import math

import torch
from torch import nn


class TokenAttentionPool(nn.Module):
    """Softmax attention pool over the token axis (K)."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.score = nn.Linear(d_model, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, T, K, D) -> (B, T, D)
        w = torch.softmax(self.score(x).squeeze(-1), dim=-1)  # (B, T, K)
        return torch.einsum("btk,btkd->btd", w, x)


class WideMLP(nn.Module):
    """BN + GELU + Dropout MLP ending in a single logit."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...] = (4096, 2048, 1024, 256),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.GELU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)
        self.in_dim = in_dim
        self._init_weights()

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class InterventionHiddenNet(nn.Module):
    """Structured high-dim net on ``H``: (B, T, K, D) → intervention logit.

    Pipeline: shared token projection → attention pool over tokens →
    flatten over time → wide MLP trunk.
    """

    def __init__(
        self,
        *,
        d_in: int = 1024,
        d_model: int = 512,
        n_steps: int = 15,
        n_tokens: int = 10,
        hidden_dims: tuple[int, ...] = (4096, 2048, 1024, 256),
        dropout: float = 0.5,
        token_pool: str = "attn",  # "attn" | "mean"
    ) -> None:
        super().__init__()
        self.d_in = d_in
        self.d_model = d_model
        self.n_steps = n_steps
        self.n_tokens = n_tokens
        self.token_pool = token_pool

        self.proj = nn.Sequential(
            nn.Linear(d_in, d_model),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
        )
        self.pool = TokenAttentionPool(d_model) if token_pool == "attn" else None
        self.head = WideMLP(
            in_dim=n_steps * d_model,
            hidden_dims=hidden_dims,
            dropout=dropout,
        )

    @property
    def in_dim(self) -> int:
        """Flattened temporal embedding size (for logging / checkpoints)."""
        return self.n_steps * self.d_model

    def encode(self, h: torch.Tensor) -> torch.Tensor:
        """(B, T, K, D) → (B, T * d_model)."""
        if h.ndim != 4:
            raise ValueError(f"expected H as (B,T,K,D), got {tuple(h.shape)}")
        b, t, k, d = h.shape
        if d != self.d_in:
            raise ValueError(f"d_in mismatch: model {self.d_in} vs input {d}")
        x = self.proj(h.float())  # (B, T, K, d_model)
        if self.pool is not None:
            x = self.pool(x)
        else:
            x = x.mean(dim=2)
        return x.reshape(b, t * self.d_model)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(h))


class InterventionHiddenFlatMLP(nn.Module):
    """Wide MLP on already-flattened pooled hidden states ``H_flat``."""

    def __init__(
        self,
        in_dim: int = 15360,
        hidden_dims: tuple[int, ...] = (4096, 2048, 1024, 256),
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.net = WideMLP(in_dim=in_dim, hidden_dims=hidden_dims, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def build_hidden_model(
    arch: str,
    *,
    h_shape: tuple[int, ...],
    hidden_dims: tuple[int, ...],
    dropout: float,
    d_model: int = 512,
) -> nn.Module:
    """Factory from CLI ``--arch`` and a sample feature tensor shape (no batch)."""
    arch = arch.lower()
    if arch == "structured":
        # h_shape: (T, K, D)
        t, k, d = h_shape
        return InterventionHiddenNet(
            d_in=d,
            d_model=d_model,
            n_steps=t,
            n_tokens=k,
            hidden_dims=hidden_dims,
            dropout=dropout,
            token_pool="attn",
        )
    if arch in ("flat", "pool_flat", "single"):
        in_dim = int(h_shape[0]) if len(h_shape) == 1 else int(math.prod(h_shape))
        return InterventionHiddenFlatMLP(
            in_dim=in_dim, hidden_dims=hidden_dims, dropout=dropout
        )
    raise ValueError(f"unknown arch={arch!r}; expected structured|flat|pool_flat|single")
