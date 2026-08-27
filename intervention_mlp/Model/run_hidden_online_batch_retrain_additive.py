#!/usr/bin/env python3
"""Batch RETRAIN + recalibrate online method for the additive exponential rule.

The simplest online adaptation the streaming protocol allows: as held-out
episodes arrive in batches of ``batch_size`` (default 5), the HiddenMLP score
model is RETRAINED from scratch with the observed episodes' (revealed,
post-intervention-truncated) frames added to its training set, score curves
are regenerated for every episode, and the gate-relative additive exponential
parameters ``(a, b, c)`` are re-searched on the fold's validation episodes
plus all observed test episodes — all scored by the new model.  Episodes are
always scored BEFORE their label is revealed (prequential), with the model
and parameters current at that point.

Because each batch boundary costs a full retrain, this runs at a reduced
number of arrival orders (default 5) — the same seeded orders as the main
online experiment's first N permutations, so per-order comparisons pair.
The result is merged into the main experiment's comparison plots.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_online_gated_exponential_additive import (
    ALL_METHODS,
    METHOD_COLORS,
    METHOD_LABELS,
    PLOT_DPI,
    DEFAULT_OUTPUT as ONLINE_DIR,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    DEFAULT_CURVES,
    DEFAULT_SOURCE,
    build_geometry_map,
    first_crossing,
    search_params,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    EXPECTED_CURVES_HASH,
    build_gated_folds,
)
from intervention_mlp.Model.train_eval_robot import train_model
from intervention_mlp.Utility.build_single_frame_soft_dataset import (
    build_or_load_full_inference_bundle,
)
from intervention_mlp.Utility.features import (
    apply_feature_norm,
    load_hidden_features,
    normalize_train_stats,
)
from intervention_mlp.Utility.gripper_activity import (
    gate_episode_curve,
    run_internal_assertions,
)
from intervention_mlp.Utility.online_calibration import (
    EpisodeCurve,
    counts_to_metrics,
    fp_subtype,
    paired_bootstrap,
)
from intervention_mlp.Utility.reproducibility import hash_score_curves

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--online-dir", type=Path, default=ONLINE_DIR)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--k", type=float, default=1.0)
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--orders", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()
    run_internal_assertions()
    k = float(args.k)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device} | batch_size={args.batch_size} | orders={args.orders}")

    # ---------------- Frozen curves, gates, warm starts ----------------
    cache = torch.load(args.curves, weights_only=False)
    if hash_score_curves(cache["folds"]) != EXPECTED_CURVES_HASH:
        raise ValueError("score curve hash mismatch")
    folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    gated_folds, gates, _ = build_gated_folds(
        folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    geometry = build_geometry_map(gated_folds, gates)
    warm: dict[str, tuple[float, float, float]] = {}
    for label, val, _ in gated_folds:
        best, _rec = search_params(val, geometry, k=k, objective="accuracy")
        warm[label] = tuple(best["params"])
    fold_val_names = {
        label: [ep.name for ep in val] for label, val, _ in gated_folds
    }
    fold_test = {label: test for label, _, test in gated_folds}
    human_first = {
        ep.name: ep.human_first_sec
        for _, val, test in folds
        for ep in (*val, *test)
    }
    ep_task = {
        ep.name: ep.task for _, val, test in folds for ep in (*val, *test)
    }
    all_names = sorted(human_first)

    # ---------------- Training data (frames + labels) ----------------
    bundle = torch.load(args.data, weights_only=False)
    meta = bundle["meta"]
    feats, feat_shape = load_hidden_features(bundle, cache["config"]["arch"])
    y = bundle["y"].float()
    episode_ids = np.asarray(meta["episode_id"])
    inf_cache = Path(str(args.data)).with_name(
        Path(args.data).stem + "_full_inference.pt"
    )
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache, force=False)
    feats_inf, _ = load_hidden_features(inf_bundle, cache["config"]["arch"])
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(
        inf_bundle["meta"]["window_start_sec"], dtype=np.float64
    )
    window_sec = float(cache["window_sec"])
    inf_index = {name: np.where(episode_ids_inf == name)[0] for name in all_names}
    config = cache["config"]

    def retrain_and_score(
        tr_names: set[str], va_names: set[str], seed: int
    ) -> np.ndarray:
        torch.manual_seed(seed)
        tr_mask = torch.from_numpy(np.isin(episode_ids, sorted(tr_names)))
        va_mask = torch.from_numpy(np.isin(episode_ids, sorted(va_names)))
        Xn, mean, std = normalize_train_stats(feats, tr_mask)
        model = build_hidden_model(
            config["arch"],
            h_shape=feat_shape,
            hidden_dims=tuple(config["hidden"]),
            dropout=config["dropout"],
            d_model=512,
        ).to(device)
        train_model(
            model,
            Xn[tr_mask],
            y[tr_mask],
            Xn[va_mask],
            y[va_mask],
            device=device,
            epochs=config["epochs"],
            batch_size=config["batch_size"],
            lr=config["lr"],
            weight_decay=config["weight_decay"],
            patience=25,
            log_every=1000,
            thr_step=0.02,
        )
        model.eval()
        Xinf = apply_feature_norm(feats_inf, mean, std)
        probs: list[torch.Tensor] = []
        with torch.no_grad():
            for i in range(0, len(Xinf), config["batch_size"]):
                xb = Xinf[i : i + config["batch_size"]].to(device, non_blocking=True)
                probs.append(torch.sigmoid(model(xb)).cpu())
        return torch.cat(probs).numpy()

    def gated_curve(name: str, probs_all: np.ndarray) -> EpisodeCurve:
        idx = inf_index[name]
        curve = EpisodeCurve(
            name=name,
            times=window_start_inf[idx],
            scores=probs_all[idx],
            human_first_sec=human_first[name],
            window_sec=window_sec,
            task=ep_task[name],
        )
        return gate_episode_curve(curve, gates[name])

    # ---------------- Prequential streams ----------------
    labels = [label for label, _, _ in gated_folds]
    per_order_counts: list[dict[str, int]] = []
    fold_counts: dict[str, dict[str, int]] = {
        label: {"tp": 0, "fp": 0, "fn": 0, "tn": 0} for label in labels
    }
    pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    ep_correct: dict[str, list[int]] = {}
    retrain_seconds: list[float] = []
    n_retrains = 0
    for r in range(args.orders):
        rng = np.random.default_rng(args.seed + 5000 + r)
        order_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for label in labels:
            test = fold_test[label]
            order = rng.permutation(len(test))
            stream = [test[i] for i in order]
            va_names = set(fold_val_names[label])
            test_names = {ep.name for ep in test}
            tr_names = set(all_names) - va_names - test_names
            current_curves = {ep.name: ep for ep in test}  # frozen-model curves
            current_params = warm[label]
            observed: list[str] = []
            for step, episode in enumerate(stream):
                curve = current_curves[episode.name]
                model_t, _, _, _ = first_crossing(
                    curve, geometry[episode.name], current_params
                )
                sub = fp_subtype(
                    human_t=human_first[episode.name], model_t=model_t, k=k
                )
                cell = "fp" if sub.startswith("fp") else sub
                order_counts[cell] += 1
                fold_counts[label][cell] += 1
                slot = ep_correct.setdefault(episode.name, [0, 0])
                slot[0] += 1 if cell in ("tp", "tn") else 0
                slot[1] += 1
                observed.append(episode.name)
                remaining = len(stream) - step - 1
                if len(observed) % args.batch_size == 0 and remaining > 0:
                    start = time.time()
                    probs_all = retrain_and_score(
                        tr_names | set(observed),
                        va_names,
                        seed=args.seed
                        + 101 * labels.index(label)
                        + 1009 * r
                        + 10007 * len(observed),
                    )
                    calib = [gated_curve(n, probs_all) for n in sorted(va_names)]
                    calib += [gated_curve(n, probs_all) for n in observed]
                    best, _rec = search_params(
                        calib, geometry, k=k, objective="accuracy"
                    )
                    current_params = tuple(best["params"])
                    current_curves = {
                        ep.name: gated_curve(ep.name, probs_all) for ep in stream
                    }
                    retrain_seconds.append(time.time() - start)
                    n_retrains += 1
        per_order_counts.append(dict(order_counts))
        for key in pooled:
            pooled[key] += order_counts[key]
        metrics = counts_to_metrics(order_counts)
        print(
            f"order {r}: acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f} "
            f"({n_retrains} retrains so far, "
            f"mean {np.mean(retrain_seconds):.1f}s each)"
        )

    per_order = [counts_to_metrics(c) for c in per_order_counts]
    accs = np.asarray([m["accuracy"] for m in per_order])
    f1s = np.asarray([m["f1"] for m in per_order])
    per_fold_accuracy = {
        label: counts_to_metrics(fold_counts[label])["accuracy"] for label in labels
    }
    episode_accuracy = {
        name: hits / max(total, 1) for name, (hits, total) in ep_correct.items()
    }

    # Static reference outcomes are order-independent: score every held-out
    # episode once with the frozen model and warm-start parameters.
    static_episode_accuracy: dict[str, float] = {}
    for label in labels:
        for episode in fold_test[label]:
            model_t, _, _, _ = first_crossing(
                episode, geometry[episode.name], warm[label]
            )
            sub = fp_subtype(human_t=human_first[episode.name], model_t=model_t, k=k)
            cell = "fp" if sub.startswith("fp") else sub
            static_episode_accuracy[episode.name] = 1.0 if cell in ("tp", "tn") else 0.0
    significance = paired_bootstrap(
        episode_accuracy, static_episode_accuracy, seed=args.seed
    )

    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "method": "batch_retrain",
        "protocol": {
            "batch_size": args.batch_size,
            "arrival_orders": args.orders,
            "order_seeds": "same seeded permutations as the main online experiment",
            "retrain": (
                "HiddenMLP retrained from scratch with observed episodes' "
                "truncated frames added to the fold's training set; original "
                "early-stop validation episodes kept"
            ),
            "recalibrate": (
                "additive exponential (a,b,c) re-searched on validation plus "
                "observed episodes, all scored by the retrained model"
            ),
            "prequential": "episodes always scored before their label is revealed",
        },
        "accuracy_mean": float(accs.mean()),
        "accuracy_std": float(accs.std(ddof=1)) if len(accs) > 1 else 0.0,
        "f1_mean": float(f1s.mean()),
        "f1_std": float(f1s.std(ddof=1)) if len(f1s) > 1 else 0.0,
        "pooled": counts_to_metrics(pooled),
        "per_order": per_order,
        "per_fold_accuracy": per_fold_accuracy,
        "episode_accuracy": episode_accuracy,
        "significance_vs_static": significance,
        "n_retrains": n_retrains,
        "mean_retrain_seconds": float(np.mean(retrain_seconds)),
    }
    out = args.online_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary_batch_retrain.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )

    # ---------------- Merge into the main comparison plots ----------------
    main_summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    merged: dict[str, dict[str, Any]] = {
        m: main_summary["results"][m]
        for m in ALL_METHODS
        if m in main_summary["results"]
    }
    merged["batch_retrain"] = result
    hindsight = main_summary["hindsight_exponential"]
    methods = list(merged)

    fig, ax = plt.subplots(figsize=(14.5, 5.8))
    x = np.arange(len(methods), dtype=float)
    w = 0.38
    ax.bar(
        x - w / 2,
        [merged[m]["accuracy_mean"] for m in methods],
        w,
        yerr=[merged[m]["accuracy_std"] for m in methods],
        capsize=4,
        color=[METHOD_COLORS[m] for m in methods],
        edgecolor="black",
        linewidth=0.7,
        label="accuracy",
    )
    ax.bar(
        x + w / 2,
        [merged[m]["f1_mean"] for m in methods],
        w,
        yerr=[merged[m]["f1_std"] for m in methods],
        capsize=4,
        color=[METHOD_COLORS[m] for m in methods],
        edgecolor="black",
        linewidth=0.7,
        alpha=0.5,
        hatch="//",
        label="F1",
    )
    for xi, m in zip(x, methods):
        ax.text(
            xi - w / 2,
            merged[m]["accuracy_mean"] + merged[m]["accuracy_std"] + 0.015,
            f"{merged[m]['accuracy_mean']:.3f}",
            ha="center",
            fontsize=8.5,
        )
        ax.text(
            xi + w / 2,
            merged[m]["f1_mean"] + merged[m]["f1_std"] + 0.015,
            f"{merged[m]['f1_mean']:.3f}",
            ha="center",
            fontsize=8.5,
        )
    ax.axhline(
        merged["static"]["accuracy_mean"],
        color="#8c8c8c",
        linestyle="--",
        linewidth=1.2,
        label="static accuracy (frozen additive)",
    )
    ax.axhline(
        hindsight["accuracy"],
        color=METHOD_COLORS["hindsight"],
        linestyle=":",
        linewidth=1.6,
        label=(
            f"best exp params in hindsight = {hindsight['accuracy']:.3f} "
            "(oracle, not achievable online)"
        ),
    )
    tick_labels = [
        METHOD_LABELS[m]
        + (f"\n(n={args.orders} orders)" if m == "batch_retrain" else "")
        for m in methods
    ]
    ax.set_xticks(x, tick_labels, rotation=10, fontsize=8)
    ax.set_ylabel("Episode-level score (prequential)")
    ax.set_ylim(0, 1.05)
    ax.set_title(
        f"Online calibration of the gate-relative exponential threshold "
        f"(k=±{k:g}s)\nerror bars = std over arrival orders; batch_retrain "
        f"retrains the score MLP every {args.batch_size} episodes"
    )
    ax.grid(axis="y", alpha=0.3)
    ax.legend(loc="lower right", fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "method_comparison.png", dpi=PLOT_DPI)
    plt.close(fig)

    per_task_methods = methods + ["hindsight"]
    labels_sorted = sorted(per_fold_accuracy, key=lambda s: (len(s), s))
    x = np.arange(len(labels_sorted) + 1, dtype=float)
    x[-1] += 0.6
    w = 0.8 / len(per_task_methods)
    fig, ax = plt.subplots(figsize=(15, 5.6))
    for mi, m in enumerate(per_task_methods):
        source = (
            hindsight["per_fold_accuracy"]
            if m == "hindsight"
            else merged[m]["per_fold_accuracy"]
        )
        vals = [source[t] for t in labels_sorted]
        vals.append(float(np.mean(vals)))
        off = (mi - (len(per_task_methods) - 1) / 2) * w
        ax.bar(
            x + off, vals, w, color=METHOD_COLORS[m],
            edgecolor="black", linewidth=0.4, label=METHOD_LABELS[m],
        )
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=5.4, rotation=90)
    ax.axvline((x[-2] + x[-1]) / 2, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, labels_sorted + ["MEAN"])
    ax.set_xlabel("Held-out task")
    ax.set_ylabel("Prequential accuracy")
    ax.set_ylim(0, 1.18)
    ax.set_title(
        f"Per-held-out-task accuracy by calibration method (k=±{k:g}s); "
        f"batch_retrain over {args.orders} arrival orders",
        fontsize=10.5,
    )
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(ncol=3, fontsize=7.5)
    fig.tight_layout()
    fig.savefig(out / "per_task_accuracy.png", dpi=PLOT_DPI)
    plt.close(fig)

    print(f"\nbatch_retrain: acc {result['accuracy_mean']:.4f} ± "
          f"{result['accuracy_std']:.4f} | F1 {result['f1_mean']:.4f}")
    print(f"vs static: delta {significance['delta']:+.4f} "
          f"95% CI [{significance['ci_low']:+.4f}, {significance['ci_high']:+.4f}] "
          f"p≈{significance['p_value']:.3f}")
    print(f"{n_retrains} retrains, mean {np.mean(retrain_seconds):.1f}s each")
    print(f"Merged plots + summary_batch_retrain.json -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
