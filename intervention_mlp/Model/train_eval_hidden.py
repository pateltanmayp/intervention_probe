#!/usr/bin/env python3
"""Train + evaluate the hidden-state intervention net (DebounceV2).

Same evaluation protocol as ``MLP/train_eval_intervention_mlp.py`` (episode
split, window CM, episode timing F1 vs k / threshold, FP-split CMs), but
features come from VLA ``hidden_final`` windows and the model is the wide
``InterventionHiddenNet`` (see ``ARCHITECTURE.md``).

Default outputs: ``experiments/HiddenMLP/debounceV2/confusion``.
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
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT  # noqa: E402
# Local package first for features/models, then MLP wins on colliding script names.

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times  # noqa: E402
from intervention_mlp.Utility.features import load_hidden_features, normalize_train_stats  # noqa: E402
from intervention_mlp.Model.hidden_mlp import build_hidden_model  # noqa: E402
from intervention_mlp.Model.train_eval_robot import (  # noqa: E402
    f1_from_counts,
    first_positive_time,
    mask_for,
    plot_confusion,
    plot_confusion_fp_split,
    plot_f1_vs_k,
    plot_f1_vs_threshold,
    stratified_episode_split,
    timed_label,
    train_model,
)
from intervention_mlp.Model.robot_mlp import best_f1_binary_metrics, binary_metrics  # noqa: E402

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "HiddenMLP" / "debounceV2_1frame_soft" / "confusion"


@torch.no_grad()
def predict_probs_batched(
    model: torch.nn.Module,
    X: torch.Tensor,
    device: torch.device,
    *,
    batch_size: int = 64,
) -> torch.Tensor:
    """Sigmoid probs with explicit batching (full H tensor can OOM)."""
    model.eval()
    outs: list[torch.Tensor] = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True)
        outs.append(torch.sigmoid(model(xb)).cpu())
    return torch.cat(outs, dim=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--arch", choices=("structured", "flat", "pool_flat", "single"), default="single")
    p.add_argument("--d-model", type=int, default=512, help="Token projection width (structured).")
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=5)
    p.add_argument("--k-max", type=float, default=20.0)
    p.add_argument("--k-step", type=float, default=0.5)
    p.add_argument("--f1-thr-tolerance", type=float, default=5.0)
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--fp-split-threshold", type=float, default=0.64)
    p.add_argument("--fp-split-k", type=float, default=5.0)
    p.add_argument("--episode-cm-k", type=float, default=None)
    p.add_argument("--episode-cm-ks", type=float, nargs="+", default=None)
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
    print(f"Device: {device} | arch={args.arch}")

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y: torch.Tensor = bundle["y"]
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {name: human_first[name] is not None for name in episode_names}

    train_eps, val_eps, test_eps = stratified_episode_split(
        episode_names,
        has_intervention,
        test_frac=args.test_frac,
        val_frac_of_train=args.val_frac_of_train,
        seed=args.seed,
    )
    tr_mask = mask_for(episode_ids, train_eps)
    va_mask = mask_for(episode_ids, val_eps)
    te_mask = mask_for(episode_ids, test_eps)
    print(
        f"Episodes -> train {len(train_eps)} / val {len(val_eps)} / test {len(test_eps)}"
    )
    print(
        f"Windows  -> train {int(tr_mask.sum())} / val {int(va_mask.sum())} / "
        f"test {int(te_mask.sum())} | feats {tuple(feats.shape)}"
    )

    tr_t = torch.from_numpy(tr_mask)
    Xn, mean, std = normalize_train_stats(feats, tr_t)
    Xtr = Xn[tr_t]
    ytr = y[tr_t].float()
    Xva = Xn[torch.from_numpy(va_mask)]
    yva = y[torch.from_numpy(va_mask)].float()
    Xte = Xn[torch.from_numpy(te_mask)]
    yte = y[torch.from_numpy(te_mask)].float()

    model = build_hidden_model(
        args.arch,
        h_shape=feat_shape,
        hidden_dims=tuple(args.hidden),
        dropout=args.dropout,
        d_model=args.d_model,
    ).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model params: {n_params / 1e6:.2f}M")

    history = train_model(
        model,
        Xtr,
        ytr,
        Xva,
        yva,
        device=device,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        weight_decay=args.weight_decay,
        patience=args.patience,
        log_every=args.log_every,
        Xte=Xte,
        yte=yte,
        thr_step=args.thr_step,
    )

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)

    test_probs = predict_probs_batched(model, Xte, device, batch_size=args.batch_size).numpy()
    test_logits = torch.logit(torch.from_numpy(test_probs).clamp(1e-6, 1 - 1e-6))
    if args.threshold is not None:
        threshold = float(args.threshold)
    else:
        val_probs = predict_probs_batched(model, Xva, device, batch_size=args.batch_size).numpy()
        val_logits = torch.logit(torch.from_numpy(val_probs).clamp(1e-6, 1 - 1e-6))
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
    plot_confusion(
        cm,
        {k: win_metrics[k] for k in ("accuracy", "precision", "recall", "f1")},
        out / "window_confusion_matrix.png",
        f"Window-level (test) @ thr={threshold:g} [{args.arch}]",
    )

    all_probs = predict_probs_batched(model, Xn, device, batch_size=args.batch_size).numpy()
    per_episode: list[dict[str, Any]] = []
    for name in sorted(test_eps):
        idx = np.where(episode_ids == name)[0]
        model_t = first_positive_time(
            all_probs[idx],
            window_start[idx],
            threshold=threshold,
            window_sec=window_sec,
        )
        per_episode.append(
            {
                "episode": name,
                "human_first_sec": human_first[name],
                "model_first_sec": model_t,
            }
        )

    ks = [round(x, 3) for x in np.arange(0.0, args.k_max + 1e-9, args.k_step)]
    k_rows: list[dict[str, Any]] = []
    f1s: list[float] = []
    precisions: list[float] = []
    recalls: list[float] = []
    for k in ks:
        counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for row in per_episode:
            counts[
                timed_label(
                    human_t=row["human_first_sec"],
                    model_t=row["model_first_sec"],
                    k=k,
                )
            ] += 1
        tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = f1_from_counts(tp, fp, fn)
        k_rows.append(
            {
                "k": k,
                **counts,
                "precision": precision,
                "recall": recall,
                "f1": f1,
                "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            }
        )
        f1s.append(f1)
        precisions.append(precision)
        recalls.append(recall)
    best_i = int(np.argmax(f1s))
    best_k = k_rows[best_i]
    print(
        f"\nEPISODE timing: best F1={best_k['f1']:.3f} @ k={best_k['k']}s "
        f"(TP={best_k['TP']} FP={best_k['FP']} FN={best_k['FN']} TN={best_k['TN']})"
    )
    plot_f1_vs_k(ks, f1s, precisions, recalls, out / "episode_f1_vs_k.png")

    ep_k = args.episode_cm_k if args.episode_cm_k is not None else float(best_k["k"])
    ep_cm_row = next(r for r in k_rows if abs(r["k"] - ep_k) < 1e-9)
    ep_cm = {k.lower(): ep_cm_row[k] for k in ("TP", "FP", "FN", "TN")}
    ep_metrics = {k: ep_cm_row[k] for k in ("accuracy", "precision", "recall", "f1")}
    plot_confusion(
        ep_cm,
        ep_metrics,
        out / "episode_confusion_matrix.png",
        f"Episode-level (test) @ k=\u00b1{ep_k:g}s thr={threshold:g}",
    )

    def threshold_sweep_at_k(tol: float) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
        rows: list[dict[str, Any]] = []
        for thr in thresholds:
            counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
            for name in sorted(test_eps):
                idx = np.where(episode_ids == name)[0]
                model_t = first_positive_time(
                    all_probs[idx],
                    window_start[idx],
                    threshold=thr,
                    window_sec=window_sec,
                )
                counts[
                    timed_label(
                        human_t=human_first[name], model_t=model_t, k=tol
                    )
                ] += 1
            tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
            precision = tp / (tp + fp) if (tp + fp) else 0.0
            recall = tp / (tp + fn) if (tp + fn) else 0.0
            f1 = f1_from_counts(tp, fp, fn)
            rows.append(
                {
                    "threshold": thr,
                    **counts,
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
                }
            )
        return rows, max(rows, key=lambda r: r["f1"])

    def fp_split_counts(thr: float, tol: float) -> dict[str, int]:
        out_c = {
            "tp": 0,
            "fn": 0,
            "tn": 0,
            "fp_no_human": 0,
            "fp_early": 0,
            "fp_late": 0,
        }
        for name in sorted(test_eps):
            idx = np.where(episode_ids == name)[0]
            model_t = first_positive_time(
                all_probs[idx],
                window_start[idx],
                threshold=thr,
                window_sec=window_sec,
            )
            human_t = human_first[name]
            label = timed_label(human_t=human_t, model_t=model_t, k=tol)
            if label == "TP":
                out_c["tp"] += 1
            elif label == "FN":
                out_c["fn"] += 1
            elif label == "TN":
                out_c["tn"] += 1
            elif human_t is None:
                out_c["fp_no_human"] += 1
            elif model_t is not None and model_t < human_t:
                out_c["fp_early"] += 1
            else:
                out_c["fp_late"] += 1
        return out_c

    multi_cm: list[dict[str, Any]] = []
    if args.episode_cm_ks:
        for tol in args.episode_cm_ks:
            thr_rows, best_thr = threshold_sweep_at_k(tol)
            thr = float(best_thr["threshold"])
            counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
            for name in sorted(test_eps):
                idx = np.where(episode_ids == name)[0]
                model_t = first_positive_time(
                    all_probs[idx],
                    window_start[idx],
                    threshold=thr,
                    window_sec=window_sec,
                )
                counts[
                    timed_label(human_t=human_first[name], model_t=model_t, k=tol)
                ] += 1
            tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
            fp_c = fp_split_counts(thr, tol)
            ep_row = {
                "k": tol,
                "threshold": thr,
                "tp": tp,
                "fp": fp,
                "fn": fn,
                "tn": tn,
                "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) else 0.0,
                "f1": f1_from_counts(tp, fp, fn),
            }
            multi_cm.append(
                {
                    "episode": ep_row,
                    "fp_split": {"threshold": thr, "k": tol, **fp_c},
                    "threshold_sweep": thr_rows,
                    "best_threshold": best_thr,
                }
            )
            print(
                f"CM @ k=\u00b1{tol:g}s thr={thr:g}: TP={tp} FP={fp} FN={fn} TN={tn} "
                f"F1={ep_row['f1']:.3f} | FP-split no-human={fp_c['fp_no_human']} "
                f"early={fp_c['fp_early']} late={fp_c['fp_late']}"
            )
            suffix = f"_k{tol:g}s".replace(".", "p") if False else f"_k{tol:g}s"
            plot_confusion(
                {k: ep_row[k] for k in ("tp", "fp", "fn", "tn")},
                {k: ep_row[k] for k in ("accuracy", "precision", "recall", "f1")},
                out / f"episode_confusion_matrix{suffix}.png",
                f"Episode-level (test) @ thr={thr:g}, k=\u00b1{tol:g}s",
            )
            fps = multi_cm[-1]["fp_split"]
            fp_total = fps["fp_no_human"] + fps["fp_early"] + fps["fp_late"]
            plot_confusion_fp_split(
                {
                    "tp": fps["tp"],
                    "fn": fps["fn"],
                    "tn": fps["tn"],
                    "fp_no_human": fps["fp_no_human"],
                    "fp_early": fps["fp_early"],
                    "fp_late": fps["fp_late"],
                },
                {
                    "accuracy": (fps["tp"] + fps["tn"])
                    / max(fps["tp"] + fps["tn"] + fps["fn"] + fp_total, 1),
                    "precision": fps["tp"] / (fps["tp"] + fp_total)
                    if (fps["tp"] + fp_total)
                    else 0.0,
                    "recall": fps["tp"] / (fps["tp"] + fps["fn"])
                    if (fps["tp"] + fps["fn"])
                    else 0.0,
                    "f1": f1_from_counts(fps["tp"], fp_total, fps["fn"]),
                },
                out / f"episode_confusion_matrix_fp_split{suffix}.png",
                f"Episode-level (test) @ thr={thr:g}, k=\u00b1{tol:g}s",
            )
            plot_f1_vs_threshold(
                [r["threshold"] for r in thr_rows],
                [r["f1"] for r in thr_rows],
                [r["precision"] for r in thr_rows],
                [r["recall"] for r in thr_rows],
                out / f"episode_f1_vs_threshold{suffix}.png",
                k=tol,
            )
        thr_rows, best_thr = multi_cm[0]["threshold_sweep"], multi_cm[0]["best_threshold"]
        thr_k = float(args.episode_cm_ks[0])
    else:
        thr_k = args.f1_thr_tolerance
        thr_rows, best_thr = threshold_sweep_at_k(thr_k)
        plot_f1_vs_threshold(
            [r["threshold"] for r in thr_rows],
            [r["f1"] for r in thr_rows],
            [r["precision"] for r in thr_rows],
            [r["recall"] for r in thr_rows],
            out / "episode_f1_vs_threshold.png",
            k=thr_k,
        )
        fp_thr = args.fp_split_threshold
        fp_k = args.fp_split_k
        fps = fp_split_counts(fp_thr, fp_k)
        fp_total = fps["fp_no_human"] + fps["fp_early"] + fps["fp_late"]
        plot_confusion_fp_split(
            fps,
            {
                "accuracy": (fps["tp"] + fps["tn"])
                / max(fps["tp"] + fps["tn"] + fps["fn"] + fp_total, 1),
                "precision": fps["tp"] / (fps["tp"] + fp_total)
                if (fps["tp"] + fp_total)
                else 0.0,
                "recall": fps["tp"] / (fps["tp"] + fps["fn"])
                if (fps["tp"] + fps["fn"])
                else 0.0,
                "f1": f1_from_counts(fps["tp"], fp_total, fps["fn"]),
            },
            out / "episode_confusion_matrix_fp_split.png",
            f"Episode-level (test) @ thr={fp_thr:g}, k=\u00b1{fp_k:g}s",
        )

    torch.save(
        {
            "model_state": model.state_dict(),
            "arch": args.arch,
            "d_model": args.d_model,
            "hidden_dims": list(args.hidden),
            "dropout": args.dropout,
            "feat_shape": list(feat_shape),
            "feature_mean": mean.cpu(),
            "feature_std": std.cpu(),
            "threshold": threshold,
            "window_sec": window_sec,
            "config": {**vars(args), "data": str(args.data)},
        },
        out / "intervention_hidden.pt",
    )
    (out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
    (out / "window_metrics.json").write_text(
        json.dumps({"threshold": threshold, **win_metrics}, indent=2), encoding="utf-8"
    )
    (out / "splits.json").write_text(
        json.dumps(
            {
                "train": sorted(train_eps),
                "val": sorted(val_eps),
                "test": sorted(test_eps),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "episode_timing.json").write_text(
        json.dumps(
            {
                "best": best_k,
                "k_sweep": k_rows,
                "per_episode": per_episode,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    (out / "episode_f1_vs_threshold.json").write_text(
        json.dumps(
            {"tolerance_k_sec": thr_k, "best": best_thr, "sweep": thr_rows},
            indent=2,
        ),
        encoding="utf-8",
    )
    if multi_cm:
        (out / "episode_confusion_by_k.json").write_text(
            json.dumps(multi_cm, indent=2), encoding="utf-8"
        )

    # Epoch curves
    if history:
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharex=True)
        epochs_x = [r["epoch"] for r in history]
        for ax, metric, title in zip(axes, ("accuracy", "f1"), ("Accuracy", "F1")):
            for split, color in (
                ("train", "#4c78a8"),
                ("val", "#f58518"),
                ("test", "#54a24b"),
            ):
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
            ax.set_title(f"Window-level {title} (best-F1 thr, {args.arch})")
            ax.set_ylim(0, 1.02)
            ax.grid(alpha=0.3)
            ax.legend()
        fig.tight_layout()
        fig.savefig(out / "epoch_metrics.png", dpi=150)
        plt.close(fig)

    print(f"\nSaved everything to {out}")


if __name__ == "__main__":
    main()
