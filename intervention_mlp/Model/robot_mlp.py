#!/usr/bin/env python3
"""Train a simple MLP intervention discriminator on the libero10 debounce set.

Input : the .pt bundle produced by ``build_intervention_dataset.py`` (windows of
        robot states, task identity excluded from the features).
Output: a single binary intervention score per window -- 1 = intervene,
        0 = no intervene (via a sigmoid on one logit, threshold 0.5).

Design notes
------------
* Features are the flattened window (samples_per_window * state_dim), z-scored
  with statistics computed on the training split only.
* Architecture: MLP with BatchNorm + ReLU + Dropout, widths [256, 128, 64] by
  default (small, given ~120 input dims and a few thousand samples).
* Loss: BCEWithLogitsLoss with ``pos_weight`` to counter the ~1:4.7 class
  imbalance. Optimizer: AdamW + cosine LR schedule, early stopping on val AUC.
* Split is done by episode so windows from one rollout never straddle
  train/val/test (prevents leakage between overlapping windows).
* Everything runs on GPU when available (``--device`` to override); TF32 is
  enabled for speed on Ampere+.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from intervention_mlp import REPO_ROOT  # noqa: E402
DEFAULT_DATA = (
    REPO_ROOT
    / "datasets"
    / "libero10_debounce_fps3_win5s_15states_stride1s.pt"
)


# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class InterventionMLP(nn.Module):
    """Feed-forward classifier emitting a single intervention logit."""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: tuple[int, ...] = (256, 128, 64),
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
@dataclass
class Split:
    X: torch.Tensor
    y: torch.Tensor
    episodes: list[str]


def episode_split(
    episode_ids: list[str],
    *,
    val_frac: float,
    test_frac: float,
    seed: int,
) -> tuple[set[str], set[str], set[str]]:
    """Partition unique episodes into train/val/test by fraction."""
    uniq = sorted(set(episode_ids))
    rng = np.random.default_rng(seed)
    rng.shuffle(uniq)
    n = len(uniq)
    n_test = int(round(n * test_frac))
    n_val = int(round(n * val_frac))
    test = set(uniq[:n_test])
    val = set(uniq[n_test : n_test + n_val])
    train = set(uniq[n_test + n_val :])
    return train, val, test


def make_split(
    X_flat: torch.Tensor,
    y: torch.Tensor,
    episode_ids: list[str],
    keep: set[str],
) -> Split:
    idx = [i for i, e in enumerate(episode_ids) if e in keep]
    sel = torch.tensor(idx, dtype=torch.long)
    return Split(X=X_flat[sel], y=y[sel].float(), episodes=[episode_ids[i] for i in idx])


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #
def binary_metrics(
    logits: torch.Tensor, targets: torch.Tensor, *, threshold: float = 0.5
) -> dict[str, float]:
    probs = torch.sigmoid(logits)
    preds = (probs >= threshold).long()
    # Soft labels (float in [0,1]) → hard by the same 0.5 cut for discrete metrics.
    if targets.dtype.is_floating_point:
        t = (targets >= 0.5).long()
    else:
        t = targets.long()
    tp = int(((preds == 1) & (t == 1)).sum())
    tn = int(((preds == 0) & (t == 0)).sum())
    fp = int(((preds == 1) & (t == 0)).sum())
    fn = int(((preds == 0) & (t == 1)).sum())
    total = max(tp + tn + fp + fn, 1)
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall)
        else 0.0
    )
    return {
        "accuracy": (tp + tn) / total,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": roc_auc(probs, t),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "threshold": float(threshold),
    }


def best_f1_binary_metrics(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    thr_step: float = 0.02,
) -> dict[str, float]:
    """Sweep score thresholds and return metrics at the F1-maximizing threshold."""
    best: dict[str, float] | None = None
    for thr in np.arange(0.0, 1.0 + 1e-9, thr_step):
        m = binary_metrics(logits, targets, threshold=float(round(thr, 6)))
        if best is None or m["f1"] > best["f1"] + 1e-12:
            best = m
    assert best is not None
    return best


def roc_auc(probs: torch.Tensor, targets: torch.Tensor) -> float:
    """AUC via the rank statistic (no sklearn dependency)."""
    y = targets.detach().cpu().numpy()
    s = probs.detach().cpu().numpy()
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(s) + 1)
    # Average ranks for ties.
    _, inv, counts = np.unique(s, return_inverse=True, return_counts=True)
    cum = np.cumsum(counts)
    start = cum - counts
    avg = (start + cum + 1) / 2.0
    ranks = avg[inv]
    sum_pos = ranks[y == 1].sum()
    return float((sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# --------------------------------------------------------------------------- #
# Train / eval
# --------------------------------------------------------------------------- #
@torch.no_grad()
def evaluate(
    model: nn.Module, X: torch.Tensor, y: torch.Tensor, device: torch.device
) -> tuple[dict[str, float], float]:
    model.eval()
    logits = model(X.to(device)).cpu()
    loss = nn.functional.binary_cross_entropy_with_logits(logits, y).item()
    return binary_metrics(logits, y), loss


def train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = torch.device(
        args.device
        if args.device
        else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device}")

    bundle = torch.load(args.data, weights_only=False)
    X_flat: torch.Tensor = bundle["X_flat"].float()
    y: torch.Tensor = bundle["y"]
    episode_ids: list[str] = list(bundle["meta"]["episode_id"])
    in_dim = X_flat.shape[1]
    print(
        f"Loaded {X_flat.shape[0]} windows, in_dim={in_dim}, "
        f"pos={int(y.sum())}, neg={int((y == 0).sum())}"
    )

    train_eps, val_eps, test_eps = episode_split(
        episode_ids, val_frac=args.val_frac, test_frac=args.test_frac, seed=args.seed
    )
    tr = make_split(X_flat, y, episode_ids, train_eps)
    va = make_split(X_flat, y, episode_ids, val_eps)
    te = make_split(X_flat, y, episode_ids, test_eps)
    print(
        f"Split by episode -> train {len(tr.y)} / val {len(va.y)} / test {len(te.y)} "
        f"windows ({len(train_eps)}/{len(val_eps)}/{len(test_eps)} episodes)"
    )

    # Normalize using train statistics only.
    mean = tr.X.mean(dim=0, keepdim=True)
    std = tr.X.std(dim=0, keepdim=True).clamp_min(1e-6)
    tr.X = (tr.X - mean) / std
    va.X = (va.X - mean) / std
    te.X = (te.X - mean) / std

    # Class imbalance: pos_weight = n_neg / n_pos on the train split.
    n_pos = float(tr.y.sum())
    n_neg = float((tr.y == 0).sum())
    pos_weight = torch.tensor(
        [n_neg / n_pos if n_pos > 0 else 1.0], device=device
    )
    print(f"pos_weight={pos_weight.item():.3f}")

    train_loader = DataLoader(
        TensorDataset(tr.X, tr.y),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=(device.type == "cuda"),
    )

    model = InterventionMLP(
        in_dim=in_dim,
        hidden_dims=tuple(args.hidden),
        dropout=args.dropout,
    ).to(device)
    print(model)

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs
    )
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    epochs_no_improve = 0
    history: list[dict[str, Any]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * xb.size(0)
        scheduler.step()
        train_loss = running / len(tr.y)

        val_metrics, val_loss = evaluate(model, va.X, va.y, device)
        history.append(
            {
                "epoch": epoch,
                "train_loss": train_loss,
                "val_loss": val_loss,
                **{f"val_{k}": v for k, v in val_metrics.items()},
                "lr": optimizer.param_groups[0]["lr"],
            }
        )
        if epoch % args.log_every == 0 or epoch == 1:
            print(
                f"epoch {epoch:3d} | train_loss {train_loss:.4f} "
                f"| val_loss {val_loss:.4f} | val_auc {val_metrics['auc']:.4f} "
                f"| val_f1 {val_metrics['f1']:.4f} "
                f"| val_acc {val_metrics['accuracy']:.4f}"
            )

        if val_metrics["auc"] > best_auc + 1e-5:
            best_auc = val_metrics["auc"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if args.patience and epochs_no_improve >= args.patience:
                print(f"Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    print(f"Best val AUC {best_auc:.4f} at epoch {best_epoch}")

    test_metrics, test_loss = evaluate(model, te.X, te.y, device)
    print(
        "TEST | loss {loss:.4f} | acc {accuracy:.4f} | auc {auc:.4f} "
        "| precision {precision:.4f} | recall {recall:.4f} | f1 {f1:.4f}".format(
            loss=test_loss, **test_metrics
        )
    )
    print(
        f"TEST confusion: TP={test_metrics['tp']} FP={test_metrics['fp']} "
        f"FN={test_metrics['fn']} TN={test_metrics['tn']}"
    )

    out_dir = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = out_dir / "intervention_mlp.pt"
    torch.save(
        {
            "model_state": model.state_dict(),
            "in_dim": in_dim,
            "hidden_dims": list(args.hidden),
            "dropout": args.dropout,
            "feature_mean": mean.squeeze(0),
            "feature_std": std.squeeze(0),
            "threshold": args.threshold,
            "config": vars(args) | {"data": str(args.data)},
            "best_val_auc": best_auc,
            "best_epoch": best_epoch,
            "test_metrics": test_metrics,
        },
        ckpt_path,
    )
    (out_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out_dir / "test_metrics.json").write_text(
        json.dumps({"test_loss": test_loss, **test_metrics}, indent=2), encoding="utf-8"
    )
    print(f"Saved checkpoint -> {ckpt_path}")
    print(f"Saved history    -> {out_dir / 'history.json'}")


def build_argparser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument(
        "--output-dir",
        type=Path,
        default=REPO_ROOT / "output" / "intervention_mlp",
    )
    p.add_argument("--device", type=str, default=None, help="cuda / cpu (auto if unset)")
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    p.add_argument("--val-frac", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.15)
    p.add_argument("--patience", type=int, default=25, help="0 disables early stopping")
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=10)
    return p


def main() -> None:
    args = build_argparser().parse_args()
    train(args)


if __name__ == "__main__":
    main()
