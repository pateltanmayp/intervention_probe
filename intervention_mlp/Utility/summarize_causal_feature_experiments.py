#!/usr/bin/env python3
"""Summarize causal HiddenMLP feature experiments against the 1-frame baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from intervention_mlp import REPO_ROOT
from intervention_mlp.Utility.reproducibility import (
    hash_json_obj,
    sha256_file,
    write_json_stable,
)

ROOT = REPO_ROOT / "experiments/HiddenMLP"
OUTPUT = ROOT / "causal_feature_power_additive_comparison"
EXPERIMENTS = {
    "single_frame": (
        ROOT
        / "val_calibrated_1frame_soft_1024_512_256_"
        "gripper_active_3s_power_additive"
    ),
    "concat2": ROOT / "causal_concat2_1024_512_256_gripper_active_3s_power_additive",
    "concat3": ROOT / "causal_concat3_1024_512_256_gripper_active_3s_power_additive",
    "current_delta": (
        ROOT / "causal_current_delta_1024_512_256_gripper_active_3s_power_additive"
    ),
    "mean_std3": (
        ROOT / "causal_mean_std3_1024_512_256_gripper_active_3s_power_additive"
    ),
}
LABELS = {
    "single_frame": "Current h(t)",
    "concat2": "Concat h(t−1), h(t)",
    "concat3": "Concat h(t−2:t)",
    "current_delta": "h(t) + Δh(t)",
    "mean_std3": "Mean + std, last 3",
}


def task_rows(result: dict[str, Any]) -> dict[int, dict[str, Any]]:
    return {
        int(row["task"]): row
        for row in result["results"]["k1_accuracy"]["per_task"]
    }


def main() -> int:
    bundles = {
        name: json.loads((path / "results.json").read_text(encoding="utf-8"))
        for name, path in EXPERIMENTS.items()
    }
    baseline = bundles["single_frame"]
    baseline_metrics = baseline["headline"]
    baseline_rows = {
        row["episode"]: row
        for row in baseline["per_episode"]["k1_accuracy"]
    }
    methods = []
    for name, bundle in bundles.items():
        headline = bundle["headline"]
        rows = bundle["per_episode"]["k1_accuracy"]
        by_episode = {row["episode"]: row for row in rows}
        if set(by_episode) != set(baseline_rows):
            raise AssertionError(f"{name}: episode set differs from baseline")
        improved = sum(
            bool(by_episode[episode]["correct"])
            and not bool(baseline_rows[episode]["correct"])
            for episode in baseline_rows
        )
        regressed = sum(
            not bool(by_episode[episode]["correct"])
            and bool(baseline_rows[episode]["correct"])
            for episode in baseline_rows
        )
        methods.append(
            {
                "method": name,
                "label": LABELS[name],
                **{
                    key: headline[key]
                    for key in (
                        "TP",
                        "FP",
                        "FN",
                        "TN",
                        "n",
                        "accuracy",
                        "precision",
                        "recall",
                        "f1",
                    )
                },
                "accuracy_delta_vs_single_frame": (
                    float(headline["accuracy"]) - float(baseline_metrics["accuracy"])
                ),
                "f1_delta_vs_single_frame": (
                    float(headline["f1"]) - float(baseline_metrics["f1"])
                ),
                "episodes_improved_vs_single_frame": improved,
                "episodes_regressed_vs_single_frame": regressed,
                "net_correct_delta": improved - regressed,
            }
        )

    summary: dict[str, Any] = {
        "protocol": {
            "headline_tolerance_sec_each_side": 1.0,
            "vla_inferences_per_second": 3.0,
            "model_hidden_dims": [1024, 512, 256],
            "gate": "active-3s, epsilon=0.005, refreshed by continued movement",
            "threshold": "gate-relative additive power",
            "threshold_selection": "per-fold validation accuracy only",
            "online_calibration": False,
            "episodes": 197,
        },
        "inputs": {
            name: {
                "results": str(path / "results.json"),
                "sha256": sha256_file(path / "results.json"),
            }
            for name, path in EXPERIMENTS.items()
        },
        "methods": methods,
        "best_accuracy": max(methods, key=lambda row: (row["accuracy"], row["f1"])),
        "best_f1": max(methods, key=lambda row: (row["f1"], row["accuracy"])),
    }
    summary["_meta"] = {"content_sha256": hash_json_obj(summary)}
    OUTPUT.mkdir(parents=True, exist_ok=True)
    write_json_stable(OUTPUT / "summary.json", summary)

    x = np.arange(len(methods))
    width = 0.36
    fig, ax = plt.subplots(figsize=(11, 5.8))
    accuracy_bars = ax.bar(
        x - width / 2,
        [row["accuracy"] for row in methods],
        width,
        label="Accuracy",
    )
    f1_bars = ax.bar(
        x + width / 2,
        [row["f1"] for row in methods],
        width,
        label="F1",
    )
    ax.bar_label(accuracy_bars, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(f1_bars, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(x, [row["label"] for row in methods], rotation=12)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Pooled held-out episode metric")
    ax.set_title("Causal hidden-feature comparison (k=±1s)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT / "pooled_accuracy_f1.png", dpi=300)
    plt.close(fig)

    tasks = list(range(10))
    fig, axes = plt.subplots(2, 1, figsize=(13, 8), sharex=True)
    for name, bundle in bundles.items():
        rows = task_rows(bundle)
        axes[0].plot(
            tasks,
            [rows[task]["accuracy"] for task in tasks],
            marker="o",
            label=LABELS[name],
        )
        axes[1].plot(
            tasks,
            [rows[task]["f1"] for task in tasks],
            marker="o",
            label=LABELS[name],
        )
    axes[0].set_ylabel("Held-out accuracy")
    axes[0].set_title("Per-task accuracy")
    axes[1].set_ylabel("Held-out F1")
    axes[1].set_title("Per-task F1")
    axes[1].set_xlabel("Held-out task")
    axes[1].set_xticks(tasks)
    for ax in axes:
        ax.set_ylim(0, 1.02)
        ax.grid(alpha=0.25)
    axes[0].legend(ncol=3, fontsize=8)
    fig.suptitle("Causal hidden-feature methods by held-out task (k=±1s)")
    fig.tight_layout()
    fig.savefig(OUTPUT / "per_task_accuracy_f1.png", dpi=300)
    plt.close(fig)
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
