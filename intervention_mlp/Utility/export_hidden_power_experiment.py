#!/usr/bin/env python3
"""Package the 1024→1024→512→256 power policy as a standard experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    plot_per_task_metrics,
    write_per_task,
)
from intervention_mlp.Model.run_hidden_val_calibrated_repro import plot_confusion
from intervention_mlp.Utility.reproducibility import (
    hash_json_obj,
    sha256_file,
    write_json_stable,
)

DEFAULT_INPUTS = {
    "k0.5_accuracy": (
        REPO_ROOT
        / "experiments/HiddenMLP/"
        "val_calibrated_1frame_soft_1024_512_256_"
        "threshold_family_gating_comparison_k0.5"
    ),
    "k1_accuracy": (
        REPO_ROOT
        / "experiments/HiddenMLP/"
        "val_calibrated_1frame_soft_1024_512_256_"
        "threshold_family_gating_comparison"
    ),
    "k2_accuracy": (
        REPO_ROOT
        / "experiments/HiddenMLP/"
        "val_calibrated_1frame_soft_1024_512_256_"
        "threshold_family_gating_comparison_k2"
    ),
}
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_1024_512_256_gripper_active_3s_power_additive"
)
DEFAULT_WIDE_BASELINE = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)


def selected_result(bundle: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    result = bundle["results"]["gated_gate_relative"]["power"]
    episodes = bundle["per_episode"]["gated_gate_relative"]["power"]
    return result, episodes


def plot_power_validation(primary: dict[str, Any], path: Path) -> None:
    fig, (ax_curve, ax_metric) = plt.subplots(2, 1, figsize=(11, 8))
    tau = np.linspace(0.0, 15.0, 500)
    for row in primary["per_task"]:
        params = row["threshold_params"]
        theta = params["c"] + params["a"] * np.power(1.0 + tau, -params["b"])
        ax_curve.plot(tau, theta, label=row["fold"])
    ax_curve.set(
        xlabel="time since gate start (s)",
        ylabel="power threshold",
        ylim=(0, 1.02),
    )
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(ncol=5, fontsize=8)
    labels = [row["fold"] for row in primary["per_task"]]
    x = np.arange(len(labels))
    ax_metric.bar(
        x - 0.2,
        [row["validation_metrics"]["accuracy"] for row in primary["per_task"]],
        0.4,
        label="validation accuracy",
    )
    ax_metric.bar(
        x + 0.2,
        [row["validation_metrics"]["f1"] for row in primary["per_task"]],
        0.4,
        label="validation F1",
    )
    ax_metric.set_xticks(x, labels, rotation=30)
    ax_metric.set_ylim(0, 1)
    ax_metric.set_ylabel("episode metric")
    ax_metric.grid(axis="y", alpha=0.25)
    ax_metric.legend()
    fig.suptitle(
        "Validation-selected gate-relative power thresholds "
        "(k=±1s, accuracy objective)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def plot_family_overview(bundle: dict[str, Any], path: Path) -> None:
    rows = [
        row
        for row in bundle["comparison"]
        if row["mode"] == "gated_gate_relative"
    ]
    labels = [row["family"] for row in rows]
    x = np.arange(len(labels))
    width = 0.36
    fig, ax = plt.subplots(figsize=(9, 5.3))
    bars_a = ax.bar(
        x - width / 2,
        [row["accuracy"] for row in rows],
        width,
        label="accuracy",
    )
    bars_f = ax.bar(
        x + width / 2,
        [row["f1"] for row in rows],
        width,
        label="F1",
    )
    ax.bar_label(bars_a, fmt="%.3f", padding=3, fontsize=8)
    ax.bar_label(bars_f, fmt="%.3f", padding=3, fontsize=8)
    ax.set_xticks(x, labels)
    ax.set_ylim(0, 0.75)
    ax.set_ylabel("pooled held-out metric")
    ax.set_title("Gated gate-relative threshold-family comparison (k=±1s)")
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=300)
    plt.close(fig)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--wide-baseline-dir", type=Path, default=DEFAULT_WIDE_BASELINE)
    args = parser.parse_args()

    results = {}
    per_episode = {}
    sources = {}
    k_by_key = {"k0.5_accuracy": 0.5, "k1_accuracy": 1.0, "k2_accuracy": 2.0}
    bundles = {}
    for key, directory in DEFAULT_INPUTS.items():
        path = directory / "results.json"
        bundle = json.loads(path.read_text(encoding="utf-8"))
        result, episodes = selected_result(bundle)
        results[key] = result
        per_episode[key] = episodes
        sources[key] = {"path": str(path), "sha256": sha256_file(path)}
        bundles[key] = bundle

    primary = results["k1_accuracy"]
    core = {
        "protocol": {
            "architecture": [1024, 1024, 512, 256, 1],
            "dropout": 0.5,
            "weight_decay": 0.001,
            "gate": "active-3s, epsilon=0.005m",
            "threshold": "theta(t)=c+a*(1+t-gate_start)^(-b)",
            "threshold_family": "power",
            "time_origin": "gate_start",
            "selection_objective": "validation accuracy",
            "tolerances_k_sec": list(k_by_key.values()),
            "held_out_used_in_search": False,
        },
        "inputs": {
            "source_comparisons": sources,
            "score_curves": str(
                REPO_ROOT
                / "experiments/HiddenMLP/online_calibrated_1frame_soft_"
                "1024_512_256/score_curves.pt"
            ),
        },
        "headline": {
            "k": 1.0,
            "objective": "accuracy",
            **primary["pooled"],
            "parameters": primary["parameters"],
        },
        "results": results,
        "per_episode": per_episode,
    }
    core["_meta"] = {"content_sha256": hash_json_obj(core)}
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_stable(args.output_dir / "results.json", core)
    write_per_task(args.output_dir, primary)
    wide = json.loads(
        (args.wide_baseline_dir / "results.json").read_text(encoding="utf-8")
    )
    plot_per_task_metrics(
        primary,
        args.output_dir / "per_task_metrics.png",
        baseline_pooled=wide["headline"],
        title=(
            "Per-task 1024→1024→512→256 power-threshold metrics "
            "(k=±1s, accuracy objective)"
        ),
    )
    plot_power_validation(primary, args.output_dir / "val_threshold_sweep.png")
    plot_family_overview(
        bundles["k1_accuracy"], args.output_dir / "threshold_family_comparison.png"
    )
    for key, result in results.items():
        k = k_by_key[key]
        filename = (
            "episode_confusion_matrix.png"
            if k == 1.0
            else f"episode_confusion_matrix_k{k:g}s.png"
        )
        plot_confusion(
            result,
            args.output_dir / filename,
            title=(
                "Power policy: 1024→1024→512→256 "
                f"(k=±{k:g}s)"
            ),
        )
    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Utility.export_hidden_power_experiment"
    )
    (args.output_dir / "README.md").write_text(
        "# HiddenMLP 1024→1024→512→256 gated power experiment\n\n"
        "Validation-calibrated gate-relative power threshold with active-3s "
        "gripper masking. The headline is k=±1s with an accuracy objective.\n\n"
        f"- Accuracy: {primary['pooled']['accuracy']:.6f}\n"
        f"- F1: {primary['pooled']['f1']:.6f}\n\n"
        "Reproduce artifacts:\n\n"
        f"```bash\n{command}\n```\n\n"
        "Render front-view reviews:\n\n"
        "```bash\n"
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Utility.render_gated_hidden_reviews "
        f"--experiment-dir {args.output_dir} "
        "--curves experiments/HiddenMLP/online_calibrated_1frame_soft_"
        "1024_512_256/score_curves.pt --viewpoint frontview\n"
        "```\n",
        encoding="utf-8",
    )
    manifest = {
        "reproduce": command,
        "results_content_sha256": core["_meta"]["content_sha256"],
        "outputs": {
            name: sha256_file(args.output_dir / name)
            for name in (
                "results.json",
                "per_task_accuracy_f1.json",
                "per_task_accuracy_f1.csv",
                "episode_confusion_matrix.png",
                "episode_confusion_matrix_k0.5s.png",
                "episode_confusion_matrix_k2s.png",
                "per_task_metrics.png",
                "val_threshold_sweep.png",
                "threshold_family_comparison.png",
            )
        },
    }
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    write_json_stable(args.output_dir / "repro_manifest.json", manifest)
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
