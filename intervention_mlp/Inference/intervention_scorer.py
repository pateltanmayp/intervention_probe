#!/usr/bin/env python3
"""Easy inference: policy hidden state in -> scalar intervention score out.

Self-contained — this file plus ``all_task_model.pt`` (kept in the same
folder) are everything inference needs. Copy the folder anywhere; the only
dependencies are ``torch`` and ``numpy``. The model architecture is inlined
below (state_dict-compatible with the repo's ``build_hidden_model("single")``)
so nothing is imported from the wider ``intervention_mlp`` package.

The model: a 1024-D ``hidden_final`` token-mean vector goes in, the
probability that a human should intervene comes out. Feature normalization
(train-split z-score) is applied internally — feed the raw hidden state.

Python:

    from intervention_scorer import InterventionScorer   # standalone folder
    # or, inside the repo:
    # from intervention_mlp.Inference import InterventionScorer

    scorer = InterventionScorer()          # loads all_task_model.pt next to this file
    score = scorer.score(hidden)           # (1024,) -> float in [0, 1]
    fire = scorer.predict(hidden)          # score >= calibrated threshold
    scores = scorer.score(batch)           # (N, 1024) -> np.ndarray (N,)

CLI (accepts .npy / .pt containing one vector or a batch):

    python intervention_scorer.py hidden.npy
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from torch import nn

DEFAULT_MODEL = Path(__file__).resolve().parent / "all_task_model.pt"


# --------------------------------------------------------------------------- #
# Model definition — mirrors intervention_mlp/Model/hidden_mlp.py exactly
# (WideMLP inside InterventionHiddenFlatMLP), so saved state_dicts load 1:1.
# --------------------------------------------------------------------------- #
class _WideMLP(nn.Module):
    """BN + GELU + Dropout MLP ending in a single logit."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...],
        dropout: float,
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
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_uniform_(m.weight, a=math.sqrt(5))
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


class _FlatMLP(nn.Module):
    """Wide MLP on a flattened hidden-state vector (the ``single`` arch)."""

    def __init__(
        self, in_dim: int, hidden_dims: tuple[int, ...], dropout: float
    ) -> None:
        super().__init__()
        self.in_dim = in_dim
        self.net = _WideMLP(in_dim=in_dim, hidden_dims=hidden_dims, dropout=dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


# --------------------------------------------------------------------------- #
class InterventionScorer:
    """Scores policy hidden states with the all-task intervention model.

    Parameters
    ----------
    model_path:
        Path to an artifact saved by ``train_all_task_model.py``. Defaults to
        ``all_task_model.pt`` next to this file.
    device:
        "cuda", "cpu", or None to pick automatically.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL,
        device: str | torch.device | None = None,
    ) -> None:
        self.model_path = Path(model_path)
        art = torch.load(self.model_path, map_location="cpu", weights_only=False)
        self.device = torch.device(
            device if device is not None
            else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        if art.get("arch", "single") != "single":
            raise ValueError(
                f"artifact arch={art.get('arch')!r}; this scorer supports 'single'"
            )
        self.input_dim = int(art["feat_shape"][0])
        self.threshold = float(art["threshold"])
        self.threshold_info = dict(art.get("threshold_info", {}))
        self._mean = art["feature_mean"].float()
        self._std = art["feature_std"].float()
        self.model = _FlatMLP(
            in_dim=self.input_dim,
            hidden_dims=tuple(art["hidden_dims"]),
            dropout=art["dropout"],
        )
        self.model.load_state_dict(art["model_state"])
        self.model.to(self.device).eval()
        self.config = dict(art.get("config", {}))

    # ------------------------------------------------------------------ #
    def _prepare(self, hidden) -> tuple[torch.Tensor, bool]:
        """-> ((N, input_dim) float32 tensor, was_single_vector)."""
        if isinstance(hidden, torch.Tensor):
            x = hidden.detach().float().cpu()
        else:
            x = torch.from_numpy(np.asarray(hidden, dtype=np.float32))
        single = x.ndim == 1
        if single:
            x = x[None, :]
        if x.ndim != 2 or x.shape[1] != self.input_dim:
            raise ValueError(
                f"expected hidden state of shape ({self.input_dim},) or "
                f"(N, {self.input_dim}), got {tuple(hidden.shape)}"
            )
        return (x - self._mean) / self._std, single

    @torch.no_grad()
    def score(self, hidden, batch_size: int = 4096):
        """Intervention probability in [0, 1].

        ``hidden``: raw ``hidden_final`` token-mean vector(s) — numpy array or
        torch tensor of shape ``(1024,)`` or ``(N, 1024)``. Returns a float
        for a single vector, else a float32 numpy array of shape ``(N,)``.
        """
        x, single = self._prepare(hidden)
        outs = []
        for i in range(0, len(x), batch_size):
            xb = x[i : i + batch_size].to(self.device, non_blocking=True)
            outs.append(torch.sigmoid(self.model(xb)).cpu())
        probs = torch.cat(outs).numpy().astype(np.float32)
        return float(probs[0]) if single else probs

    def predict(self, hidden, threshold: float | None = None):
        """True where ``score >= threshold`` (default: calibrated threshold)."""
        thr = self.threshold if threshold is None else float(threshold)
        s = self.score(hidden)
        return s >= thr if isinstance(s, float) else s >= thr

    def __repr__(self) -> str:  # pragma: no cover
        return (
            f"InterventionScorer(model={self.model_path.name}, "
            f"input_dim={self.input_dim}, threshold={self.threshold:g}, "
            f"device={self.device.type})"
        )


def _load_array(path: Path):
    if path.suffix == ".npy":
        return np.load(path)
    if path.suffix in (".pt", ".pth"):
        t = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(t, dict):
            raise SystemExit(
                f"{path} holds a dict; pass a tensor/array of hidden states"
            )
        return t
    raise SystemExit(f"unsupported input format: {path.suffix} (use .npy or .pt)")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("input", type=Path, help=".npy or .pt with (1024,) or (N, 1024)")
    p.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--threshold", type=float, default=None,
                   help="Override the calibrated decision threshold.")
    args = p.parse_args()

    scorer = InterventionScorer(args.model, device=args.device)
    hidden = _load_array(args.input)
    scores = scorer.score(hidden)
    thr = scorer.threshold if args.threshold is None else args.threshold
    print(f"# {scorer!r}")
    if isinstance(scores, float):
        print(f"score={scores:.6f}  intervene={scores >= thr}  (threshold {thr:g})")
    else:
        for i, s in enumerate(scores):
            print(f"[{i}] score={s:.6f}  intervene={s >= thr}")
        print(f"# threshold {thr:g} | {int((scores >= thr).sum())}/{len(scores)} above")


if __name__ == "__main__":
    main()
