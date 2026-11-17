#!/usr/bin/env python3
"""Train + evaluate the intervention MLP on the sliding-window debounce dataset.

Pipeline
--------
1. 80/20 train/test split **by episode** (stratified by whether the episode has
   a human intervention), so whole episodes -- never individual windows -- land
   in a single split. A small slice of the train episodes is used as validation
   for early stopping only.
2. Train ``InterventionMLP`` with BCEWithLogits (+ pos_weight for imbalance),
   AdamW, cosine LR, GPU/AMP.
3. Window-level evaluation on the test split -> confusion matrix + metrics.
4. Episode-level evaluation: stream each test episode's windows in time order,
   take the first window predicted positive as the model's intervention time
   (window END = start + window_sec), compare to the first GT human
   intervention time within a tolerance k, and sweep k -> F1(k).

Outputs go to ``experiments/MLP`` (checkpoint, JSON metrics, PNG plots).
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path
_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Model.robot_mlp import InterventionMLP, best_f1_binary_metrics, binary_metrics

from intervention_mlp import REPO_ROOT  # noqa: E402
DEFAULT_DATA = (
    REPO_ROOT
    / "datasets"
    / "libero10_debounce_fps3_win5s_15states_slide1s.pt"
)
DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "MLP"


# --------------------------------------------------------------------------- #
# Splitting
# --------------------------------------------------------------------------- #
def stratified_episode_split(
    episode_names: list[str],
    episode_has_intervention: dict[str, bool],
    *,
    test_frac: float,
    val_frac_of_train: float,
    seed: int,
) -> tuple[set[str], set[str], set[str]]:
    """Split episodes into train/val/test, stratified by intervention presence."""
    rng = np.random.default_rng(seed)
    pos = sorted(e for e in episode_names if episode_has_intervention.get(e))
    neg = sorted(e for e in episode_names if not episode_has_intervention.get(e))

    train: set[str] = set()
    val: set[str] = set()
    test: set[str] = set()
    for group in (pos, neg):
        g = list(group)
        rng.shuffle(g)
        n = len(g)
        n_test = int(round(n * test_frac))
        test.update(g[:n_test])
        rest = g[n_test:]
        n_val = int(round(len(rest) * val_frac_of_train))
        val.update(rest[:n_val])
        train.update(rest[n_val:])
    return train, val, test


def mask_for(episode_ids: np.ndarray, keep: set[str]) -> np.ndarray:
    return np.isin(episode_ids, list(keep))


# --------------------------------------------------------------------------- #
# Training
# --------------------------------------------------------------------------- #
@torch.no_grad()
def predict_probs(model: nn.Module, X: torch.Tensor, device: torch.device) -> torch.Tensor:
    model.eval()
    return torch.sigmoid(model(X.to(device)).cpu())


def _sigmoid_mse(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> float:
    model.eval()
    with torch.no_grad():
        probs = torch.sigmoid(model(X.to(device)).cpu())
    return float(((probs - y.float()) ** 2).mean().item())


def _split_metrics(
    model: nn.Module,
    X: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
    *,
    thr_step: float,
    prefix: str,
) -> dict[str, float]:
    """Loss + best-F1-over-threshold-sweep metrics; keys prefixed with ``prefix_``."""
    if len(y) == 0:
        return {}
    model.eval()
    with torch.no_grad():
        logits = model(X.to(device)).cpu()
    loss = float(nn.functional.binary_cross_entropy_with_logits(logits, y.float()).item())
    m = best_f1_binary_metrics(logits, y.float(), thr_step=thr_step)
    out = {f"{prefix}_loss": loss}
    for k, v in m.items():
        out[f"{prefix}_{k}"] = float(v) if isinstance(v, (float, int)) else v
    return out


def train_model(
    model: nn.Module,
    Xtr: torch.Tensor,
    ytr: torch.Tensor,
    Xva: torch.Tensor,
    yva: torch.Tensor,
    *,
    device: torch.device,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    patience: int,
    log_every: int,
    Xte: torch.Tensor | None = None,
    yte: torch.Tensor | None = None,
    thr_step: float = 0.02,
    loss: str = "bce",
) -> list[dict[str, Any]]:
    """``loss="bce"``: weighted BCE, best epoch by val F1.
    ``loss="mse"``: MSE on sigmoid outputs (regression in [0, 1]), best epoch by val MSE.
    """
    if loss == "bce":
        if ytr.dtype.is_floating_point:
            n_pos = float(ytr.sum().item())
            n_neg = float((1.0 - ytr).clamp(min=0).sum().item())
        else:
            n_pos = float((ytr == 1).sum().item())
            n_neg = float((ytr == 0).sum().item())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1e-6)], device=device)
        print(f"pos_weight={pos_weight.item():.3f}  (train pos_mass={n_pos:.1f}, neg_mass={n_neg:.1f})")
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif loss == "mse":
        mse = nn.MSELoss()

        def criterion(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
            return mse(torch.sigmoid(logits), target)
    else:
        raise ValueError(f"unknown loss {loss!r}")
    select_metric = "val_f1" if loss == "bce" else "val_mse"

    loader = DataLoader(
        TensorDataset(Xtr, ytr),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_score = -float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    no_improve = 0
    history: list[dict[str, Any]] = []
    has_val = len(yva) > 0
    has_test = Xte is not None and yte is not None and len(yte) > 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                batch_loss = criterion(model(xb), yb)
            scaler.scale(batch_loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += batch_loss.item() * xb.size(0)
        scheduler.step()
        train_loss_avg = running / len(ytr)

        row: dict[str, Any] = {
            "epoch": epoch,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "train_loss_batch_avg": train_loss_avg,
        }
        row.update(
            _split_metrics(model, Xtr, ytr, device, thr_step=thr_step, prefix="train")
        )
        if has_val:
            row.update(
                _split_metrics(model, Xva, yva, device, thr_step=thr_step, prefix="val")
            )
            if loss == "mse":
                row["val_mse"] = _sigmoid_mse(model, Xva, yva, device)
        if has_test:
            row.update(
                _split_metrics(model, Xte, yte, device, thr_step=thr_step, prefix="test")
            )
        history.append(row)

        if epoch % log_every == 0 or epoch == 1:
            parts = [
                f"epoch {epoch:3d}",
                f"train_loss {row.get('train_loss', train_loss_avg):.4f}",
                f"train_acc {row.get('train_accuracy', float('nan')):.4f}",
                f"train_f1 {row.get('train_f1', float('nan')):.4f}",
                f"train_thr {row.get('train_threshold', float('nan')):.2f}",
            ]
            if has_val:
                parts += [
                    f"val_acc {row.get('val_accuracy', float('nan')):.4f}",
                    f"val_f1 {row.get('val_f1', float('nan')):.4f}",
                    f"val_thr {row.get('val_threshold', float('nan')):.2f}",
                ]
            if has_test:
                parts += [
                    f"test_acc {row.get('test_accuracy', float('nan')):.4f}",
                    f"test_f1 {row.get('test_f1', float('nan')):.4f}",
                    f"test_thr {row.get('test_threshold', float('nan')):.2f}",
                ]
            print(" | ".join(parts))

        if has_val:
            value = float(row.get(select_metric, float("nan")))
            score = value if loss == "bce" else -value
            if score > best_score + 1e-5:
                best_score, best_epoch = score, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(
                        f"Early stopping at epoch {epoch} "
                        f"(best {best_epoch}, {select_metric} {abs(best_score):.4f})."
                    )
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(
            f"Loaded best val model (epoch {best_epoch}, "
            f"{select_metric} {abs(best_score):.4f})."
        )
    return history


# --------------------------------------------------------------------------- #
# Episode-level timed evaluation
# --------------------------------------------------------------------------- #
def first_positive_time(
    probs: np.ndarray,
    starts: np.ndarray,
    *,
    threshold: float,
    window_sec: float,
    consecutive: int = 1,
) -> float | None:
    """Earliest time when ``consecutive`` frames in a row are ≥ threshold.

    Predicted time is the END of the last frame in that run
    (``start + window_sec``). ``consecutive=1`` is the original one-frame rule.
    """
    if consecutive < 1:
        raise ValueError(f"consecutive must be ≥1, got {consecutive}")
    order = np.argsort(starts, kind="mergesort")
    run = 0
    for i in order:
        if probs[i] >= threshold:
            run += 1
            if run >= consecutive:
                return float(starts[i] + window_sec)
        else:
            run = 0
    return None


# Slack for |model - human| <= k: ties on the 3 Hz frame grid must not depend on float rounding.
TIME_EPS = 1e-9


def timed_label(
    *, human_t: float | None, model_t: float | None, k: float
) -> str:
    """Timed confusion label at tolerance k.

    TP: human and model both intervened and |model - human| <= k.
    FP: model intervened AND one of:
          - human did not intervene, or
          - model intervened earlier than human GT (outside k), or
          - model intervened later than human GT (outside k).
    FN: human intervened but model did not.
    TN: neither intervened.
    """
    human = human_t is not None
    model = model_t is not None
    if human and model and abs(model_t - human_t) <= k + TIME_EPS:
        return "TP"
    if not human and not model:
        return "TN"
    if model and (
        not human
        or (model_t < human_t and (human_t - model_t) > k + TIME_EPS)  # earlier, outside k
        or (model_t > human_t and (model_t - human_t) > k + TIME_EPS)  # later, outside k
    ):
        return "FP"
    return "FN"  # human intervened but model did not


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = tp + 0.5 * (fp + fn)
    return float(tp / denom) if denom > 0 else 0.0


def fbeta_from_counts(tp: int, fp: int, fn: int, *, beta: float = 1.0) -> float:
    """F_β from counts. β>1 weights recall more (fewer FN)."""
    if beta <= 0:
        raise ValueError(f"beta must be > 0, got {beta}")
    if beta == 1.0:
        return f1_from_counts(tp, fp, fn)
    b2 = beta * beta
    denom = (1.0 + b2) * tp + b2 * fn + fp
    return float((1.0 + b2) * tp / denom) if denom > 0 else 0.0


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion(
    cm: dict[str, int],
    metrics: dict[str, float],
    path: Path,
    title: str,
    *,
    dpi: int = 150,
) -> None:
    # Axes ordered intervene-first: GT (rows) intervene on top, no-intervention
    # on bottom; model (cols) intervene on left, no-intervention on right.
    mat = np.array([[cm["tp"], cm["fn"]], [cm["fp"], cm["tn"]]], dtype=int)
    fig, ax = plt.subplots(figsize=(5.2, 4.6))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1], ["intervene", "no intervention"])
    ax.set_yticks([0, 1], ["intervene", "no intervention"])
    ax.set_xlabel("Model")
    ax.set_ylabel("GT")
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, f"{mat[i, j]}", ha="center", va="center",
                color="white" if mat[i, j] > mat.max() / 2 else "black",
                fontsize=14, fontweight="bold",
            )
    ax.set_title(
        f"{title}\nacc={metrics['accuracy']:.3f}  P={metrics['precision']:.3f}  "
        f"R={metrics['recall']:.3f}  F1={metrics['f1']:.3f}"
    )
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def plot_f1_vs_k(ks: list[float], f1s: list[float], precisions: list[float], recalls: list[float], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ks, f1s, "-o", color="#d62728", label="F1", linewidth=2, markersize=4)
    ax.plot(ks, precisions, "--", color="#1f77b4", label="precision", linewidth=1.5)
    ax.plot(ks, recalls, "--", color="#2ca02c", label="recall", linewidth=1.5)
    best_i = int(np.argmax(f1s))
    ax.axvline(ks[best_i], color="gray", linestyle=":", linewidth=1)
    ax.annotate(
        f"best F1={f1s[best_i]:.3f} @ k={ks[best_i]:g}s",
        xy=(ks[best_i], f1s[best_i]),
        xytext=(0.55, 0.15), textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color="gray"),
    )
    ax.set_xlabel("Tolerance k (seconds)")
    ax.set_ylabel("Episode-level score")
    ax.set_title("Episode intervention-timing F1 vs tolerance k")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_confusion_fp_split(
    counts: dict[str, int],
    metrics: dict[str, float],
    path: Path,
    title: str,
) -> None:
    """Confusion matrix whose FP cell is split into no-human / early / late.

    Cell layout matches ``plot_confusion`` (GT rows: intervene top,
    no-intervention bottom; Model cols: intervene left, no-intervention right),
    but the FP cell (GT no-intervention, Model intervene) is annotated with the
    three FP sub-types that make up the timed-FP total.
    """
    tp, fn, tn = counts["tp"], counts["fn"], counts["tn"]
    fp_nh, fp_early, fp_late = counts["fp_no_human"], counts["fp_early"], counts["fp_late"]
    fp = fp_nh + fp_early + fp_late
    mat = np.array([[tp, fn], [fp, tn]], dtype=int)

    fig, ax = plt.subplots(figsize=(6.0, 5.2))
    im = ax.imshow(mat, cmap="Blues")
    ax.set_xticks([0, 1], ["intervene", "no intervention"])
    ax.set_yticks([0, 1], ["intervene", "no intervention"])
    ax.set_xlabel("Model")
    ax.set_ylabel("GT")

    cell_text = {
        (0, 0): f"TP\n{tp}",
        (0, 1): f"FN\n{fn}",
        (1, 0): (
            f"FP\n{fp}\nno-human {fp_nh}\nearly {fp_early}\nlate {fp_late}"
        ),
        (1, 1): f"TN\n{tn}",
    }
    for (i, j), text in cell_text.items():
        ax.text(
            j, i, text, ha="center", va="center",
            color="white" if mat[i, j] > mat.max() / 2 else "black",
            fontsize=11, fontweight="bold",
        )
    ax.set_title(
        f"{title}\nacc={metrics['accuracy']:.3f}  P={metrics['precision']:.3f}  "
        f"R={metrics['recall']:.3f}  F1={metrics['f1']:.3f}"
    )
    fig.colorbar(im, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_f1_vs_threshold(
    thresholds: list[float],
    f1s: list[float],
    precisions: list[float],
    recalls: list[float],
    path: Path,
    *,
    k: float,
) -> None:
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(thresholds, f1s, "-o", color="#d62728", label="F1", linewidth=2, markersize=3)
    ax.plot(thresholds, precisions, "--", color="#1f77b4", label="precision", linewidth=1.5)
    ax.plot(thresholds, recalls, "--", color="#2ca02c", label="recall", linewidth=1.5)
    best_i = int(np.argmax(f1s))
    ax.axvline(thresholds[best_i], color="gray", linestyle=":", linewidth=1)
    ax.annotate(
        f"best F1={f1s[best_i]:.3f} @ thr={thresholds[best_i]:g}",
        xy=(thresholds[best_i], f1s[best_i]),
        xytext=(0.55, 0.15), textcoords="axes fraction",
        arrowprops=dict(arrowstyle="->", color="gray"),
    )
    ax.set_xlabel("Score threshold")
    ax.set_ylabel("Episode-level score")
    ax.set_title(f"Episode intervention-timing F1 vs score threshold (k=\u00b1{k:g}s)")
    ax.set_ylim(0, 1.02)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Fixed score threshold for window-level timing (default: "
        "best-F1 threshold on the validation set).",
    )
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--k-max", type=float, default=20.0)
    p.add_argument("--k-step", type=float, default=0.5)
    p.add_argument(
        "--f1-thr-tolerance",
        type=float,
        default=5.0,
        help="Fixed timing tolerance k (sec) for the F1-vs-threshold sweep "
        "(ignored when --episode-cm-ks is set; each k gets its own sweep).",
    )
    p.add_argument("--thr-step", type=float, default=0.02, help="Step for threshold sweep.")
    p.add_argument(
        "--fp-split-threshold",
        type=float,
        default=0.64,
        help="Score threshold for the FP-split confusion matrix "
        "(ignored when --episode-cm-ks is set; uses best-F1 thr per k).",
    )
    p.add_argument(
        "--fp-split-k",
        type=float,
        default=5.0,
        help="Timing tolerance k (sec) for the FP-split confusion matrix "
        "(ignored when --episode-cm-ks is set).",
    )
    p.add_argument(
        "--episode-cm-k",
        type=float,
        default=None,
        help="Tolerance k (sec) for the episode-level confusion matrix "
        "(default: the k that maximizes F1).",
    )
    p.add_argument(
        "--episode-cm-ks",
        type=float,
        nargs="+",
        default=None,
        help="Write episode (+ FP-split) confusion matrices at these "
        "tolerances. For each k, the score threshold is the best-F1 thr "
        "from a threshold sweep at that k.",
    )
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device}")

    bundle = torch.load(args.data, weights_only=False)
    X_flat: torch.Tensor = bundle["X_flat"].float()
    y: torch.Tensor = bundle["y"]
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])

    # GT: first human intervention time per episode (None if none).
    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(source_dir / name / "timestamp_annotations.json", streams=streams)
        human_first[name] = float(min(its)) if its else None
    has_intervention = {name: human_first[name] is not None for name in episode_names}

    train_eps, val_eps, test_eps = stratified_episode_split(
        episode_names, has_intervention,
        test_frac=args.test_frac, val_frac_of_train=args.val_frac_of_train, seed=args.seed,
    )
    tr_mask = mask_for(episode_ids, train_eps)
    va_mask = mask_for(episode_ids, val_eps)
    te_mask = mask_for(episode_ids, test_eps)
    print(
        f"Episodes -> train {len(train_eps)} / val {len(val_eps)} / test {len(test_eps)}  "
        f"(80/20 train/test; val carved from train)"
    )
    print(
        f"Windows  -> train {int(tr_mask.sum())} / val {int(va_mask.sum())} / test {int(te_mask.sum())}"
    )

    # Normalize with train statistics only.
    Xtr_raw = X_flat[torch.from_numpy(tr_mask)]
    mean = Xtr_raw.mean(dim=0, keepdim=True)
    std = Xtr_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
    Xn = (X_flat - mean) / std

    Xtr, ytr = Xn[torch.from_numpy(tr_mask)], y[torch.from_numpy(tr_mask)].float()
    Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)].float()
    Xte, yte = Xn[torch.from_numpy(te_mask)], y[torch.from_numpy(te_mask)].float()

    model = InterventionMLP(in_dim=X_flat.shape[1], hidden_dims=tuple(args.hidden), dropout=args.dropout).to(device)
    history = train_model(
        model, Xtr, ytr, Xva, yva, device=device,
        epochs=args.epochs, batch_size=args.batch_size, lr=args.lr,
        weight_decay=args.weight_decay, patience=args.patience, log_every=args.log_every,
        Xte=Xte, yte=yte, thr_step=args.thr_step,
    )

    # ---------------- Window-level evaluation on test ----------------
    # Operating threshold: CLI override, else best-F1 thr on validation.
    test_probs = predict_probs(model, Xte, device).numpy()
    test_logits = torch.logit(torch.from_numpy(test_probs).clamp(1e-6, 1 - 1e-6))
    if args.threshold is not None:
        threshold = float(args.threshold)
    else:
        val_logits = torch.logit(
            torch.from_numpy(predict_probs(model, Xva, device).numpy()).clamp(1e-6, 1 - 1e-6)
        )
        threshold = float(
            best_f1_binary_metrics(val_logits, yva, thr_step=args.thr_step)["threshold"]
        )
    win_metrics = binary_metrics(test_logits, yte, threshold=threshold)
    cm = {k: win_metrics[k] for k in ("tp", "fp", "fn", "tn")}
    print(
        f"\nWINDOW test @ thr={threshold:g} | acc {win_metrics['accuracy']:.4f} | "
        f"P {win_metrics['precision']:.4f} | R {win_metrics['recall']:.4f} | "
        f"F1 {win_metrics['f1']:.4f} | AUC {win_metrics['auc']:.4f}"
    )
    print(f"WINDOW confusion: TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}")

    # ---------------- Episode-level timed evaluation ----------------
    all_probs = predict_probs(model, Xn, device).numpy()
    per_episode: list[dict[str, Any]] = []
    for name in sorted(test_eps):
        idx = np.where(episode_ids == name)[0]
        model_t = first_positive_time(
            all_probs[idx], window_start[idx],
            threshold=threshold, window_sec=window_sec,
        )
        per_episode.append(
            {
                "episode": name,
                "human_first_sec": human_first[name],
                "model_first_sec": model_t,
                "n_windows": int(len(idx)),
            }
        )

    ks = [round(x, 3) for x in np.arange(0.0, args.k_max + 1e-9, args.k_step)]
    k_rows: list[dict[str, Any]] = []
    f1s: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    for k in ks:
        counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for ep in per_episode:
            counts[timed_label(human_t=ep["human_first_sec"], model_t=ep["model_first_sec"], k=k)] += 1
        tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = f1_from_counts(tp, fp, fn)
        acc = (tp + tn) / max(tp + fp + fn + tn, 1)
        k_rows.append({"k": k, **counts, "precision": precision, "recall": recall, "f1": f1, "accuracy": acc})
        f1s.append(f1)
        precisions.append(precision)
        recalls.append(recall)

    best_i = int(np.argmax(f1s))
    best_k = k_rows[best_i]
    print(
        f"\nEPISODE timing: best F1={best_k['f1']:.3f} @ k={best_k['k']}s "
        f"(TP={best_k['TP']} FP={best_k['FP']} FN={best_k['FN']} TN={best_k['TN']})"
    )

    # Episode-level confusion matrix at a chosen tolerance (default: best-F1 k).
    if args.episode_cm_k is None:
        ep_cm_row = best_k
    else:
        ep_cm_row = min(k_rows, key=lambda r: abs(r["k"] - args.episode_cm_k))
    ep_cm = {"tp": ep_cm_row["TP"], "fp": ep_cm_row["FP"], "fn": ep_cm_row["FN"], "tn": ep_cm_row["TN"]}
    ep_metrics = {
        "accuracy": ep_cm_row["accuracy"],
        "precision": ep_cm_row["precision"],
        "recall": ep_cm_row["recall"],
        "f1": ep_cm_row["f1"],
    }
    print(
        f"EPISODE confusion @ k={ep_cm_row['k']}s: "
        f"TP={ep_cm['tp']} FP={ep_cm['fp']} FN={ep_cm['fn']} TN={ep_cm['tn']}"
    )

    def threshold_sweep_at_k(tol: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for thr in [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]:
            counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
            for name in sorted(test_eps):
                idx = np.where(episode_ids == name)[0]
                model_t = first_positive_time(
                    all_probs[idx], window_start[idx],
                    threshold=thr, window_sec=window_sec,
                )
                counts[timed_label(human_t=human_first[name], model_t=model_t, k=tol)] += 1
            tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = f1_from_counts(tp, fp, fn)
            acc = (tp + tn) / max(tp + fp + fn + tn, 1)
            rows.append(
                {
                    "threshold": thr,
                    **counts,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "accuracy": acc,
                }
            )
        return rows, max(rows, key=lambda r: r["f1"])

    def fp_split_counts(thr: float, tol: float) -> tuple[dict[str, int], dict[str, float], int]:
        counts = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
        for name in sorted(test_eps):
            idx = np.where(episode_ids == name)[0]
            model_t = first_positive_time(
                all_probs[idx], window_start[idx],
                threshold=thr, window_sec=window_sec,
            )
            human_t = human_first[name]
            label = timed_label(human_t=human_t, model_t=model_t, k=tol)
            if label == "FP":
                if human_t is None:
                    counts["fp_no_human"] += 1
                elif model_t is not None and model_t < human_t:
                    counts["fp_early"] += 1
                else:
                    counts["fp_late"] += 1
            elif label == "TP":
                counts["tp"] += 1
            elif label == "FN":
                counts["fn"] += 1
            else:
                counts["tn"] += 1
        fp_total = counts["fp_no_human"] + counts["fp_early"] + counts["fp_late"]
        tp_, fn_, tn_ = counts["tp"], counts["fn"], counts["tn"]
        metrics = {
            "accuracy": (tp_ + tn_) / max(tp_ + fp_total + fn_ + tn_, 1),
            "precision": tp_ / (tp_ + fp_total) if (tp_ + fp_total) else 0.0,
            "recall": tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0,
            "f1": f1_from_counts(tp_, fp_total, fn_),
        }
        return counts, metrics, fp_total

    # ---------------- F1 vs score threshold / multi-k confusion matrices ----------------
    cm_ks = args.episode_cm_ks
    if cm_ks is None:
        thr_k = args.f1_thr_tolerance
        thr_rows, best_thr = threshold_sweep_at_k(thr_k)
        thr_f1s = [r["f1"] for r in thr_rows]
        thr_precisions = [r["precision"] for r in thr_rows]
        thr_recalls = [r["recall"] for r in thr_rows]
        print(
            f"THRESHOLD sweep (k=\u00b1{thr_k:g}s): best F1={best_thr['f1']:.3f} "
            f"@ thr={best_thr['threshold']} "
            f"(TP={best_thr['TP']} FP={best_thr['FP']} FN={best_thr['FN']} TN={best_thr['TN']})"
        )
        fp_thr = args.fp_split_threshold
        fp_k = args.fp_split_k
        fp_counts, fp_metrics, fp_total = fp_split_counts(fp_thr, fp_k)
        print(
            f"FP-split @ thr={fp_thr:g}, k=\u00b1{fp_k:g}s: TP={fp_counts['tp']} "
            f"FN={fp_counts['fn']} TN={fp_counts['tn']} FP={fp_total} "
            f"(no-human={fp_counts['fp_no_human']} early={fp_counts['fp_early']} "
            f"late={fp_counts['fp_late']})"
        )
        multi_cm: list[dict[str, Any]] = []
    else:
        thr_k = cm_ks[0]
        thr_rows, best_thr = threshold_sweep_at_k(thr_k)
        thr_f1s = [r["f1"] for r in thr_rows]
        thr_precisions = [r["precision"] for r in thr_rows]
        thr_recalls = [r["recall"] for r in thr_rows]
        multi_cm = []
        for tol in cm_ks:
            rows_k, best_k_thr = threshold_sweep_at_k(tol)
            thr = float(best_k_thr["threshold"])
            # Episode CM at best-F1 threshold for this k.
            counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
            for name in sorted(test_eps):
                idx = np.where(episode_ids == name)[0]
                model_t = first_positive_time(
                    all_probs[idx], window_start[idx],
                    threshold=thr, window_sec=window_sec,
                )
                counts[timed_label(human_t=human_first[name], model_t=model_t, k=tol)] += 1
            tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
            ep_row = {
                "k": tol,
                "threshold": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) else 0.0,
                "f1": f1_from_counts(tp, fp, fn),
                "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            }
            fp_counts_k, fp_metrics_k, fp_total_k = fp_split_counts(thr, tol)
            multi_cm.append(
                {
                    "episode": ep_row,
                    "fp_split": {
                        "threshold": thr,
                        "tolerance_k_sec": tol,
                        "counts": fp_counts_k,
                        "fp_total": fp_total_k,
                        **fp_metrics_k,
                    },
                    "threshold_sweep": rows_k,
                    "best_threshold": best_k_thr,
                }
            )
            print(
                f"CM @ k=\u00b1{tol:g}s thr={thr:g}: TP={tp} FP={fp} FN={fn} TN={tn} "
                f"F1={ep_row['f1']:.3f} | FP-split no-human={fp_counts_k['fp_no_human']} "
                f"early={fp_counts_k['fp_early']} late={fp_counts_k['fp_late']}"
            )
        # Keep legacy single-point vars pointing at the first requested k.
        fp_thr = float(multi_cm[0]["fp_split"]["threshold"])
        fp_k = float(cm_ks[0])
        fp_counts = multi_cm[0]["fp_split"]["counts"]
        fp_metrics = {
            k: multi_cm[0]["fp_split"][k]
            for k in ("accuracy", "precision", "recall", "f1")
        }
        fp_total = int(multi_cm[0]["fp_split"]["fp_total"])
        # Also overwrite the default episode CM with first multi-k entry.
        ep_cm = {
            "tp": multi_cm[0]["episode"]["tp"],
            "fp": multi_cm[0]["episode"]["fp"],
            "fn": multi_cm[0]["episode"]["fn"],
            "tn": multi_cm[0]["episode"]["tn"],
        }
        ep_metrics = {
            k: multi_cm[0]["episode"][k]
            for k in ("accuracy", "precision", "recall", "f1")
        }
        ep_cm_row = {"k": multi_cm[0]["episode"]["k"]}

    # ---------------- Save ----------------
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    plot_confusion(cm, win_metrics, out / "window_confusion_matrix.png", "Window-level (test)")
    plot_confusion(
        ep_cm, ep_metrics, out / "episode_confusion_matrix.png",
        f"Episode-level (test) @ k={ep_cm_row['k']:g}s",
    )
    plot_f1_vs_k(ks, f1s, precisions, recalls, out / "episode_f1_vs_k.png")
    plot_f1_vs_threshold(
        [r["threshold"] for r in thr_rows], thr_f1s, thr_precisions, thr_recalls,
        out / "episode_f1_vs_threshold.png", k=thr_k,
    )
    plot_confusion_fp_split(
        fp_counts, fp_metrics, out / "episode_confusion_matrix_fp_split.png",
        f"Episode-level (test) @ thr={fp_thr:g}, k=\u00b1{fp_k:g}s",
    )

    for entry in multi_cm:
        tol = float(entry["episode"]["k"])
        thr = float(entry["episode"]["threshold"])
        suffix = f"_k{tol:g}s"
        ep = entry["episode"]
        plot_confusion(
            {k: ep[k] for k in ("tp", "fp", "fn", "tn")},
            {k: ep[k] for k in ("accuracy", "precision", "recall", "f1")},
            out / f"episode_confusion_matrix{suffix}.png",
            f"Episode-level (test) @ thr={thr:g}, k=\u00b1{tol:g}s",
        )
        fps = entry["fp_split"]
        plot_confusion_fp_split(
            fps["counts"],
            {k: fps[k] for k in ("accuracy", "precision", "recall", "f1")},
            out / f"episode_confusion_matrix_fp_split{suffix}.png",
            f"Episode-level (test) @ thr={thr:g}, k=\u00b1{tol:g}s",
        )
        sweep = entry["threshold_sweep"]
        plot_f1_vs_threshold(
            [r["threshold"] for r in sweep],
            [r["f1"] for r in sweep],
            [r["precision"] for r in sweep],
            [r["recall"] for r in sweep],
            out / f"episode_f1_vs_threshold{suffix}.png",
            k=tol,
        )

    torch.save(
        {
            "model_state": model.state_dict(),
            "in_dim": X_flat.shape[1],
            "hidden_dims": list(args.hidden),
            "dropout": args.dropout,
            "feature_mean": mean.squeeze(0),
            "feature_std": std.squeeze(0),
            "threshold": threshold,
            "window_sec": window_sec,
            "config": vars(args) | {"data": str(args.data)},
        },
        out / "intervention_mlp.pt",
    )
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    # Detailed per-epoch train/val/test accuracy & F1 (and related metrics).
    metric_keys = [
        "epoch",
        "lr",
        "train_loss",
        "train_accuracy",
        "train_precision",
        "train_recall",
        "train_f1",
        "train_threshold",
        "train_auc",
        "val_loss",
        "val_accuracy",
        "val_precision",
        "val_recall",
        "val_f1",
        "val_threshold",
        "val_auc",
        "test_loss",
        "test_accuracy",
        "test_precision",
        "test_recall",
        "test_f1",
        "test_threshold",
        "test_auc",
    ]
    csv_path = out / "epoch_metrics.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=metric_keys, extrasaction="ignore")
        writer.writeheader()
        for row in history:
            writer.writerow({k: row.get(k, "") for k in metric_keys})
    (out / "epoch_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")

    # Also drop a copy at the debounceV2 experiment root when running under confusion/.
    if out.name == "confusion" and out.parent.name == "debounceV2":
        for name in ("epoch_metrics.csv", "epoch_metrics.json", "history.json"):
            src = out / name
            if src.exists():
                (out.parent / name).write_bytes(src.read_bytes())

    # Plot accuracy / F1 curves over epochs.
    if history:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        epochs_x = [r["epoch"] for r in history]
        for ax, metric, title in zip(
            axes,
            ("accuracy", "f1"),
            ("Accuracy", "F1"),
        ):
            for split, color in (("train", "#4c78a8"), ("val", "#f58518"), ("test", "#54a24b")):
                key = f"{split}_{metric}"
                if any(key in r for r in history):
                    ax.plot(
                        epochs_x,
                        [r.get(key, float("nan")) for r in history],
                        "-o",
                        color=color,
                        label=split,
                        markersize=3,
                        linewidth=1.5,
                    )
            ax.set_xlabel("Epoch")
            ax.set_ylabel(title)
            ax.set_title(f"Window-level {title} per epoch (best-F1 thr sweep)")
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "epoch_metrics.png", dpi=150)
        plt.close(fig)
        if out.name == "confusion" and out.parent.name == "debounceV2":
            (out.parent / "epoch_metrics.png").write_bytes((out / "epoch_metrics.png").read_bytes())

    (out / "window_metrics.json").write_text(
        json.dumps({"threshold": threshold, **win_metrics}, indent=2), encoding="utf-8"
    )
    (out / "episode_timing.json").write_text(
        json.dumps(
            {
                "predicted_time_convention": "first positive window END (start + window_sec)",
                "timed_label_convention": "TP if |model-human|<=k; FP if model but (no human or outside k); FN if human but no model; TN if neither",
                "best": best_k,
                "confusion_matrix": {"k": ep_cm_row["k"], **ep_cm, **ep_metrics},
                "k_sweep": k_rows,
                "per_episode": per_episode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    splits = {
        "test_frac": args.test_frac,
        "val_frac_of_train": args.val_frac_of_train,
        "train_episodes": sorted(train_eps),
        "val_episodes": sorted(val_eps),
        "test_episodes": sorted(test_eps),
        "n_windows": {"train": int(tr_mask.sum()), "val": int(va_mask.sum()), "test": int(te_mask.sum())},
    }
    (out / "splits.json").write_text(json.dumps(splits, indent=2), encoding="utf-8")
    (out / "episode_f1_vs_threshold.json").write_text(
        json.dumps(
            {
                "tolerance_k_sec": thr_k,
                "best": best_thr,
                "sweep": thr_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "episode_confusion_fp_split.json").write_text(
        json.dumps(
            {
                "threshold": fp_thr,
                "tolerance_k_sec": fp_k,
                "fp_split_convention": "no_human: model fired but GT has no intervention; early: model END before GT beyond k; late: model END after GT beyond k",
                "counts": fp_counts,
                "fp_total": fp_total,
                **fp_metrics,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    if multi_cm:
        (out / "episode_confusion_by_k.json").write_text(
            json.dumps(
                {
                    "features": "robot_state X_flat only (hidden states unused)",
                    "score_threshold_rule": "best F1 from threshold sweep at each k",
                    "by_k": [
                        {
                            "k": e["episode"]["k"],
                            "threshold": e["episode"]["threshold"],
                            "episode": e["episode"],
                            "fp_split": e["fp_split"],
                            "best_threshold": e["best_threshold"],
                        }
                        for e in multi_cm
                    ],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    print(f"\nSaved everything to {out}")
    for f in sorted(p.name for p in out.glob("*") if p.is_file()):
        print(f"  - {f}")


if __name__ == "__main__":
    main()
