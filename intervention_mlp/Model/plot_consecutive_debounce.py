#!/usr/bin/env python3
"""Plot timing F1 / accuracy vs # consecutive frames ≥ threshold (k fixed).

Default detection fires on the **first** frame with score ≥ thr (consecutive=1).
This script retrains leave-one-task-out models (same protocol as val-calibrated),
then for each consecutive count N:

  * calibrates thr on **validation** to max timing F1 at tolerance k
    (using the N-consecutive rule — no test leakage)
  * evaluates pooled held-out F1 / accuracy / precision / recall

Writes under ``<output-dir>/tolerance_<k>s/``.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.train_eval_robot import (
    f1_from_counts,
    first_positive_time,
    stratified_episode_split,
    timed_label,
    train_model,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.features import load_hidden_features, normalize_train_stats

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments" / "HiddenMLP" / "val_calibrated_1frame_soft"
)


@torch.no_grad()
def predict_batched(model, X, device, batch_size=256):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True)
        outs.append(torch.sigmoid(model(xb)).cpu())
    return torch.cat(outs, dim=0)


def episode_rows(
    names: list[str],
    *,
    episode_ids: np.ndarray,
    window_start: np.ndarray,
    probs_all: np.ndarray,
    human_first: dict[str, float | None],
) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        idx = np.where(episode_ids == name)[0]
        rows.append(
            {
                "episode": name,
                "human_first_sec": human_first[name],
                "starts": window_start[idx],
                "probs": probs_all[idx],
            }
        )
    return rows


def eval_at(
    episodes: list[dict[str, Any]],
    *,
    threshold: float,
    window_sec: float,
    k: float,
    consecutive: int,
) -> dict[str, Any]:
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for ep in episodes:
        model_t = first_positive_time(
            ep["probs"],
            ep["starts"],
            threshold=threshold,
            window_sec=window_sec,
            consecutive=consecutive,
        )
        counts[timed_label(human_t=ep["human_first_sec"], model_t=model_t, k=k)] += 1
    tp, fp, fn, tn = counts["TP"], counts["FP"], counts["FN"], counts["TN"]
    return {
        "threshold": threshold,
        "consecutive": consecutive,
        **counts,
        "precision": tp / (tp + fp) if (tp + fp) else 0.0,
        "recall": tp / (tp + fn) if (tp + fn) else 0.0,
        "f1": f1_from_counts(tp, fp, fn),
        "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
    }


def sweep_best_thr(
    episodes: list[dict[str, Any]],
    thresholds: list[float],
    *,
    window_sec: float,
    k: float,
    consecutive: int,
) -> dict[str, Any]:
    best = None
    for thr in thresholds:
        row = eval_at(
            episodes,
            threshold=thr,
            window_sec=window_sec,
            k=k,
            consecutive=consecutive,
        )
        if best is None or row["f1"] > best["f1"] + 1e-12:
            best = row
    return best  # type: ignore[return-value]


def plot_metrics_vs_consecutive(
    ns: list[int],
    rows: list[dict[str, Any]],
    path: _Path,
    *,
    k: float,
) -> None:
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(ns, [r["f1"] for r in rows], "o-", lw=2, ms=6, color="#4c78a8", label="F1")
    ax.plot(
        ns,
        [r["accuracy"] for r in rows],
        "s--",
        lw=1.6,
        ms=5,
        color="#f58518",
        label="accuracy",
    )
    ax.plot(
        ns,
        [r["precision"] for r in rows],
        "^:",
        lw=1.4,
        ms=5,
        color="#54a24b",
        label="precision",
    )
    ax.plot(
        ns,
        [r["recall"] for r in rows],
        "v:",
        lw=1.4,
        ms=5,
        color="#e45756",
        label="recall",
    )
    # Mark current default N=1.
    if 1 in ns:
        i = ns.index(1)
        ax.axvline(1, color="gray", ls=":", lw=1.0, alpha=0.8)
        ax.annotate(
            f"N=1 (current)\nF1={rows[i]['f1']:.2f}",
            xy=(1, rows[i]["f1"]),
            xytext=(1.6, min(rows[i]["f1"] + 0.12, 1.0)),
            fontsize=8,
            arrowprops=dict(arrowstyle="->", color="gray"),
        )
    ax.set_xlabel("# consecutive frames with score ≥ threshold")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1.05)
    ax.set_xticks(ns)
    ax.set_title(
        f"Task-heldout timing metrics vs consecutive-above-thr debounce "
        f"(k=±{k:g}s; thr from val per N)"
    )
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8, ncol=2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=_Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=_Path, default=DEFAULT_OUTPUT)
    p.add_argument("--k", type=float, default=2.0)
    p.add_argument("--consecutive-max", type=int, default=10)
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--arch", choices=("structured", "flat", "pool_flat", "single"), default="single")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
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

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = _Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    episode_task: list[int] = list(meta["episode_task"])
    ep_task = dict(zip(episode_names, episode_task))

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]
    ns = list(range(1, args.consecutive_max + 1))
    k = float(args.k)
    tasks = sorted(set(episode_task))

    print(f"Device: {device} | k=±{k:g}s | consecutive N=1..{args.consecutive_max}")
    print("Note: detection uses score ≥ threshold (above), not below.")

    # fold_rows[n] accumulates heldout episode evals after per-fold val thr
    heldout_by_n: dict[int, list[dict[str, Any]]] = {n: [] for n in ns}
    val_thr_by_n_task: dict[int, dict[int, float]] = {n: {} for n in ns}

    for t in tasks:
        test_eps = [n for n in episode_names if ep_task[n] == t]
        train_eps_all = [n for n in episode_names if ep_task[n] != t]
        if not test_eps or not train_eps_all:
            continue
        tr_set, va_set, _ = stratified_episode_split(
            train_eps_all,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        tr_mask = np.isin(episode_ids, list(tr_set))
        va_mask = np.isin(episode_ids, list(va_set))
        te_mask = sample_task == t
        tr_t = torch.from_numpy(tr_mask)
        Xn, _, _ = normalize_train_stats(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
        Xte, yte = Xn[torch.from_numpy(te_mask)], y[torch.from_numpy(te_mask)]

        model = build_hidden_model(
            args.arch,
            h_shape=feat_shape,
            hidden_dims=tuple(args.hidden),
            dropout=args.dropout,
            d_model=args.d_model,
        ).to(device)
        print(f"\n=== Hold out task {t} ===")
        train_model(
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
            log_every=1,
            Xte=Xte,
            yte=yte,
            thr_step=args.thr_step,
        )
        probs_all = predict_batched(model, Xn, device, batch_size=args.batch_size).numpy()
        val_rows = episode_rows(
            sorted(va_set),
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )
        test_rows = episode_rows(
            test_eps,
            episode_ids=episode_ids,
            window_start=window_start,
            probs_all=probs_all,
            human_first=human_first,
        )
        for n in ns:
            val_best = sweep_best_thr(
                val_rows, thresholds, window_sec=window_sec, k=k, consecutive=n
            )
            thr = float(val_best["threshold"])
            val_thr_by_n_task[n][t] = thr
            held = eval_at(
                test_rows,
                threshold=thr,
                window_sec=window_sec,
                k=k,
                consecutive=n,
            )
            heldout_by_n[n].append(held)
            if n in (1, 3, 5):
                print(
                    f"  N={n} val thr={thr:g} F1={val_best['f1']:.3f} "
                    f"-> heldout F1={held['f1']:.3f}"
                )

        del model, Xn, Xtr, Xva, Xte
        if device.type == "cuda":
            torch.cuda.empty_cache()

    pooled_rows = []
    for n in ns:
        pooled = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
        for r in heldout_by_n[n]:
            for key in pooled:
                pooled[key] += int(r[key])
        tp, fp, fn, tn = pooled["TP"], pooled["FP"], pooled["FN"], pooled["TN"]
        pooled_rows.append(
            {
                "consecutive": n,
                **pooled,
                "precision": tp / (tp + fp) if (tp + fp) else 0.0,
                "recall": tp / (tp + fn) if (tp + fn) else 0.0,
                "f1": f1_from_counts(tp, fp, fn),
                "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
                "mean_val_threshold": float(
                    np.mean(list(val_thr_by_n_task[n].values()))
                ),
                "per_task_val_threshold": {
                    str(t): val_thr_by_n_task[n][t] for t in sorted(val_thr_by_n_task[n])
                },
            }
        )
        print(
            f"POOLED N={n}: F1={pooled_rows[-1]['f1']:.3f} "
            f"acc={pooled_rows[-1]['accuracy']:.3f} "
            f"P/R={pooled_rows[-1]['precision']:.3f}/{pooled_rows[-1]['recall']:.3f} "
            f"(TP={tp} FP={fp} FN={fn} TN={tn})"
        )

    out_k = args.output_dir / f"tolerance_{k:g}s"
    out_k.mkdir(parents=True, exist_ok=True)
    plot_path = out_k / "f1_vs_consecutive_above_thr.png"
    plot_metrics_vs_consecutive(ns, pooled_rows, plot_path, k=k)
    json_path = out_k / "consecutive_above_thr.json"
    json_path.write_text(
        json.dumps(
            {
                "tolerance_k_sec": k,
                "rule": (
                    "predict intervene at first time with N consecutive frames "
                    "having score ≥ thr; thr chosen on validation per N"
                ),
                "note": "Polarity is score ≥ threshold (above), not below.",
                "pooled_by_consecutive": pooled_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote {plot_path}")
    print(f"Wrote {json_path}")


if __name__ == "__main__":
    main()
