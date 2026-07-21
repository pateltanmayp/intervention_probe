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

import argparse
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

from build_intervention_dataset import collect_intervention_times
from train_intervention_mlp import InterventionMLP, binary_metrics

DEFAULT_DATA = (
    Path(__file__).resolve().parent
    / "datasets"
    / "libero10_debounce_fps3_win5s_15states_slide1s.pt"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "experiments" / "MLP"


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
) -> list[dict[str, Any]]:
    n_pos = float(ytr.sum())
    n_neg = float((ytr == 0).sum())
    pos_weight = torch.tensor([n_neg / max(n_pos, 1.0)], device=device)
    print(f"pos_weight={pos_weight.item():.3f}  (train pos={int(n_pos)}, neg={int(n_neg)})")

    loader = DataLoader(
        TensorDataset(Xtr, ytr),
        batch_size=batch_size,
        shuffle=True,
        pin_memory=(device.type == "cuda"),
    )
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_auc = -1.0
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = -1
    no_improve = 0
    history: list[dict[str, Any]] = []
    has_val = len(yva) > 0

    for epoch in range(1, epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                loss = criterion(model(xb), yb)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            running += loss.item() * xb.size(0)
        scheduler.step()
        train_loss = running / len(ytr)

        if has_val:
            probs = predict_probs(model, Xva, device)
            vm = binary_metrics(torch.logit(probs.clamp(1e-6, 1 - 1e-6)), yva)
            history.append({"epoch": epoch, "train_loss": train_loss, **{f"val_{k}": v for k, v in vm.items()}})
            score = vm["auc"]
            if epoch % log_every == 0 or epoch == 1:
                print(
                    f"epoch {epoch:3d} | train_loss {train_loss:.4f} | val_auc "
                    f"{vm['auc']:.4f} | val_f1 {vm['f1']:.4f} | val_acc {vm['accuracy']:.4f}"
                )
            if score > best_auc + 1e-5:
                best_auc, best_epoch = score, epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if patience and no_improve >= patience:
                    print(f"Early stopping at epoch {epoch} (best {best_epoch}, auc {best_auc:.4f}).")
                    break
        else:
            history.append({"epoch": epoch, "train_loss": train_loss})

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"Loaded best val model (epoch {best_epoch}, val_auc {best_auc:.4f}).")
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
) -> float | None:
    """Earliest window (by start) predicted positive -> its END time."""
    order = np.argsort(starts, kind="mergesort")
    for i in order:
        if probs[i] >= threshold:
            return float(starts[i] + window_sec)
    return None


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
    if human and model and abs(model_t - human_t) <= k:
        return "TP"
    if not human and not model:
        return "TN"
    if model and (
        not human
        or (model_t < human_t and (human_t - model_t) > k)  # earlier, outside k
        or (model_t > human_t and (model_t - human_t) > k)  # later, outside k
    ):
        return "FP"
    return "FN"  # human intervened but model did not


def f1_from_counts(tp: int, fp: int, fn: int) -> float:
    denom = tp + 0.5 * (fp + fn)
    return float(tp / denom) if denom > 0 else 0.0


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
def plot_confusion(cm: dict[str, int], metrics: dict[str, float], path: Path, title: str) -> None:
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
    fig.savefig(path, dpi=150)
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
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--threshold", type=float, default=0.5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=20)
    p.add_argument("--k-max", type=float, default=20.0)
    p.add_argument("--k-step", type=float, default=0.5)
    p.add_argument(
        "--f1-thr-tolerance",
        type=float,
        default=5.0,
        help="Fixed timing tolerance k (sec) for the F1-vs-threshold sweep.",
    )
    p.add_argument("--thr-step", type=float, default=0.02, help="Step for threshold sweep.")
    p.add_argument(
        "--fp-split-threshold",
        type=float,
        default=0.64,
        help="Score threshold for the FP-split confusion matrix.",
    )
    p.add_argument(
        "--fp-split-k",
        type=float,
        default=5.0,
        help="Timing tolerance k (sec) for the FP-split confusion matrix.",
    )
    p.add_argument(
        "--episode-cm-k",
        type=float,
        default=None,
        help="Tolerance k (sec) for the episode-level confusion matrix "
        "(default: the k that maximizes F1).",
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
    )

    # ---------------- Window-level evaluation on test ----------------
    test_probs = predict_probs(model, Xte, device).numpy()
    test_logits = torch.logit(torch.from_numpy(test_probs).clamp(1e-6, 1 - 1e-6))
    win_metrics = binary_metrics(test_logits, yte, threshold=args.threshold)
    cm = {k: win_metrics[k] for k in ("tp", "fp", "fn", "tn")}
    print(
        f"\nWINDOW test | acc {win_metrics['accuracy']:.4f} | P {win_metrics['precision']:.4f} "
        f"| R {win_metrics['recall']:.4f} | F1 {win_metrics['f1']:.4f} | AUC {win_metrics['auc']:.4f}"
    )
    print(f"WINDOW confusion: TP={cm['tp']} FP={cm['fp']} FN={cm['fn']} TN={cm['tn']}")

    # ---------------- Episode-level timed evaluation ----------------
    all_probs = predict_probs(model, Xn, device).numpy()
    per_episode: list[dict[str, Any]] = []
    for name in sorted(test_eps):
        idx = np.where(episode_ids == name)[0]
        model_t = first_positive_time(
            all_probs[idx], window_start[idx],
            threshold=args.threshold, window_sec=window_sec,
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

    # ---------------- F1 vs score threshold at fixed tolerance ----------------
    # The threshold changes which window is the earliest predicted-positive one
    # (model_t), so recompute per-episode timing for each threshold at fixed k.
    thr_k = args.f1_thr_tolerance
    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    thr_rows: list[dict[str, Any]] = []
    thr_f1s: list[float] = []
    thr_precisions: list[float] = []
    thr_recalls: list[float] = []
    for thr in thresholds:
        counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for name in sorted(test_eps):
            idx = np.where(episode_ids == name)[0]
            model_t = first_positive_time(
                all_probs[idx], window_start[idx],
                threshold=thr, window_sec=window_sec,
            )
            counts[timed_label(human_t=human_first[name], model_t=model_t, k=thr_k)] += 1
        tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = f1_from_counts(tp, fp, fn)
        acc = (tp + tn) / max(tp + fp + fn + tn, 1)
        thr_rows.append({"threshold": thr, **counts, "precision": precision, "recall": recall, "f1": f1, "accuracy": acc})
        thr_f1s.append(f1)
        thr_precisions.append(precision)
        thr_recalls.append(recall)

    best_thr_i = int(np.argmax(thr_f1s))
    best_thr = thr_rows[best_thr_i]
    print(
        f"THRESHOLD sweep (k=\u00b1{thr_k:g}s): best F1={best_thr['f1']:.3f} @ thr={best_thr['threshold']}"
        f" (TP={best_thr['TP']} FP={best_thr['FP']} FN={best_thr['FN']} TN={best_thr['TN']})"
    )

    # -------- FP-split confusion matrix at a fixed (threshold, k) point --------
    fp_thr = args.fp_split_threshold
    fp_k = args.fp_split_k
    fp_counts = {"tp": 0, "fn": 0, "tn": 0, "fp_no_human": 0, "fp_early": 0, "fp_late": 0}
    for name in sorted(test_eps):
        idx = np.where(episode_ids == name)[0]
        model_t = first_positive_time(
            all_probs[idx], window_start[idx],
            threshold=fp_thr, window_sec=window_sec,
        )
        human_t = human_first[name]
        label = timed_label(human_t=human_t, model_t=model_t, k=fp_k)
        if label == "FP":
            if human_t is None:
                fp_counts["fp_no_human"] += 1
            elif model_t < human_t:
                fp_counts["fp_early"] += 1
            else:
                fp_counts["fp_late"] += 1
        elif label == "TP":
            fp_counts["tp"] += 1
        elif label == "FN":
            fp_counts["fn"] += 1
        else:
            fp_counts["tn"] += 1

    fp_total = fp_counts["fp_no_human"] + fp_counts["fp_early"] + fp_counts["fp_late"]
    tp_, fn_, tn_ = fp_counts["tp"], fp_counts["fn"], fp_counts["tn"]
    fp_precision = tp_ / (tp_ + fp_total) if (tp_ + fp_total) else 0.0
    fp_recall = tp_ / (tp_ + fn_) if (tp_ + fn_) else 0.0
    fp_metrics = {
        "accuracy": (tp_ + tn_) / max(tp_ + fp_total + fn_ + tn_, 1),
        "precision": fp_precision,
        "recall": fp_recall,
        "f1": f1_from_counts(tp_, fp_total, fn_),
    }
    print(
        f"FP-split @ thr={fp_thr:g}, k=\u00b1{fp_k:g}s: TP={tp_} FN={fn_} TN={tn_} "
        f"FP={fp_total} (no-human={fp_counts['fp_no_human']} "
        f"early={fp_counts['fp_early']} late={fp_counts['fp_late']})"
    )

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
        thresholds, thr_f1s, thr_precisions, thr_recalls,
        out / "episode_f1_vs_threshold.png", k=thr_k,
    )
    plot_confusion_fp_split(
        fp_counts, fp_metrics, out / "episode_confusion_matrix_fp_split.png",
        f"Episode-level (test) @ thr={fp_thr:g}, k=\u00b1{fp_k:g}s",
    )

    torch.save(
        {
            "model_state": model.state_dict(),
            "in_dim": X_flat.shape[1],
            "hidden_dims": list(args.hidden),
            "dropout": args.dropout,
            "feature_mean": mean.squeeze(0),
            "feature_std": std.squeeze(0),
            "threshold": args.threshold,
            "window_sec": window_sec,
            "config": vars(args) | {"data": str(args.data)},
        },
        out / "intervention_mlp.pt",
    )
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "window_metrics.json").write_text(
        json.dumps({"threshold": args.threshold, **win_metrics}, indent=2), encoding="utf-8"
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

    print(f"\nSaved everything to {out}")
    for f in ["window_confusion_matrix.png", "episode_confusion_matrix.png",
              "episode_confusion_matrix_fp_split.png",
              "episode_f1_vs_k.png", "episode_f1_vs_threshold.png",
              "window_metrics.json", "episode_timing.json",
              "episode_f1_vs_threshold.json", "episode_confusion_fp_split.json",
              "history.json", "splits.json", "intervention_mlp.pt"]:
        print(f"  - {f}")


if __name__ == "__main__":
    main()
