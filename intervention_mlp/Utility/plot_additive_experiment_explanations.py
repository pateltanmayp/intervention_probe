#!/usr/bin/env python3
"""Create explanatory figures for the additive exponential threshold experiment."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT

DEFAULT_EXPERIMENT = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_FAMILIES = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "val_calibrated_1frame_soft_gripper_active_3s_threshold_families"
)
DEFAULT_CURVES = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "online_fine_tuning"
    / "online_calibrated_1frame_soft"
    / "score_curves.pt"
)
DEFAULT_EPISODE = "Task7_SCS_20260717_190224"

COLORS = {
    "score": "#2563a6",
    "masked": "#d62728",
    "threshold": "#d99a00",
    "human": "#27813c",
    "model": "#7a3e9d",
    "exponential_additive": "#4c78a8",
    "linear": "#f58518",
    "logistic": "#54a24b",
    "power": "#e45756",
}


def _load_episode_curve(path: Path, episode_name: str) -> dict[str, Any]:
    cache = torch.load(path, weights_only=False)
    for fold in cache["folds"]:
        for split in ("val", "test"):
            for episode in fold[split]:
                if episode["name"] == episode_name:
                    return episode
    raise KeyError(f"Episode not found in score curves: {episode_name}")


def _episode_result(results: dict[str, Any], episode_name: str) -> dict[str, Any]:
    return next(
        row
        for row in results["per_episode"]["k1_accuracy"]
        if row["episode"] == episode_name
    )


def _masked_spans(
    start: float, end: float, intervals: list[list[float]]
) -> list[tuple[float, float]]:
    spans: list[tuple[float, float]] = []
    cursor = start
    for gate_start, gate_end in intervals:
        gate_start = max(start, float(gate_start))
        gate_end = min(end, float(gate_end))
        if gate_start > cursor:
            spans.append((cursor, gate_start))
        cursor = max(cursor, gate_end)
    if cursor < end:
        spans.append((cursor, end))
    return spans


def _gate_relative_threshold(
    times: np.ndarray,
    intervals: list[list[float]],
    params: dict[str, float],
) -> np.ndarray:
    theta = np.full(times.shape, np.nan, dtype=np.float64)
    for start, end in intervals:
        inside = (times >= float(start)) & (times <= float(end))
        tau = times[inside] - float(start)
        theta[inside] = params["c"] + params["a"] * np.exp(-params["b"] * tau)
    return theta


def plot_gripper_masking(
    experiment_dir: Path,
    curves_path: Path,
    episode_name: str,
) -> Path:
    results = json.loads((experiment_dir / "results.json").read_text(encoding="utf-8"))
    curve = _load_episode_curve(curves_path, episode_name)
    row = _episode_result(results, episode_name)

    times = np.asarray(curve["times"], dtype=np.float64) + float(
        curve.get("window_sec", 0.0)
    )
    scores = np.asarray(curve["scores"], dtype=np.float64)
    intervals = row["gate_intervals_sec"]
    masked = _masked_spans(float(times[0]), float(times[-1]), intervals)

    fig, ax = plt.subplots(figsize=(12, 5.8))
    for index, (start, end) in enumerate(masked):
        ax.axvspan(
            start,
            end,
            color=COLORS["masked"],
            alpha=0.14,
            linewidth=0,
            label="Masked: gripper inactive / 3 s tail elapsed" if index == 0 else None,
        )

    ax.plot(
        times,
        scores,
        color=COLORS["score"],
        linewidth=1.8,
        marker="o",
        markersize=3,
        label="Raw intervention score",
        zorder=3,
    )

    ax.set(
        xlim=(times[0], times[-1]),
        ylim=(-0.03, 1.04),
        xlabel="Episode time (seconds)",
        ylabel="Intervention score",
    )
    ax.grid(axis="y", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(
        "Gripper-activity masking of intervention scores\n"
        f"{episode_name}",
        fontsize=14,
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=2,
        frameon=False,
    )
    fig.text(
        0.5,
        0.015,
        (
            "Red regions are excluded from calibration and detection. "
            "Each active interval begins with gripper movement and ends 3 seconds "
            "after the latest qualifying change (ε = 0.005 m)."
        ),
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.81))
    output = experiment_dir / "gripper_masking_helpful_episode.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_gripper_masking_with_detections(
    experiment_dir: Path,
    curves_path: Path,
    episode_name: str,
) -> Path:
    """Plot masking together with the selected threshold and detection times."""
    results = json.loads((experiment_dir / "results.json").read_text(encoding="utf-8"))
    curve = _load_episode_curve(curves_path, episode_name)
    row = _episode_result(results, episode_name)

    times = np.asarray(curve["times"], dtype=np.float64) + float(
        curve.get("window_sec", 0.0)
    )
    scores = np.asarray(curve["scores"], dtype=np.float64)
    intervals = row["gate_intervals_sec"]
    masked = _masked_spans(float(times[0]), float(times[-1]), intervals)
    task = episode_name.split("_", maxsplit=1)[0].lower()
    threshold = _gate_relative_threshold(
        times, intervals, results["headline"]["parameters"][task]
    )

    fig, ax = plt.subplots(figsize=(12, 5.8))
    for index, (start, end) in enumerate(masked):
        ax.axvspan(
            start,
            end,
            color=COLORS["masked"],
            alpha=0.14,
            linewidth=0,
            label="Masked: gripper inactive / 3 s tail elapsed" if index == 0 else None,
        )
    ax.plot(
        times,
        scores,
        color=COLORS["score"],
        linewidth=1.8,
        marker="o",
        markersize=3,
        label="Raw intervention score",
        zorder=3,
    )
    ax.plot(
        times,
        threshold,
        color=COLORS["threshold"],
        linewidth=2.0,
        linestyle="--",
        label="Gate-relative threshold",
        zorder=4,
    )
    ax.axvline(
        float(row["model_first_sec"]),
        color=COLORS["model"],
        linewidth=2.0,
        linestyle="-.",
        label=f"Model detection ({float(row['model_first_sec']):.2f} s)",
        zorder=5,
    )
    ax.axvline(
        float(row["human_first_sec"]),
        color=COLORS["human"],
        linewidth=2.0,
        linestyle=":",
        label=f"Human detection ({float(row['human_first_sec']):.2f} s)",
        zorder=5,
    )

    ax.set(
        xlim=(times[0], times[-1]),
        ylim=(-0.03, 1.04),
        xlabel="Episode time (seconds)",
        ylabel="Intervention score",
    )
    ax.grid(axis="y", alpha=0.25)
    handles, labels = ax.get_legend_handles_labels()
    fig.suptitle(
        "Gripper masking, threshold, and intervention detections\n"
        f"{episode_name}",
        fontsize=14,
        y=0.98,
    )
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.90),
        ncol=3,
        frameon=False,
    )
    fig.text(
        0.5,
        0.015,
        (
            "The early high-score peak is ignored while masked; the accepted model "
            "detection and human intervention occur during gripper activity."
        ),
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.06, 1, 0.81))
    output = experiment_dir / "gripper_masking_helpful_episode_with_detections.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def _family_theta(
    family: str, tau: np.ndarray, params: dict[str, float]
) -> np.ndarray:
    a, b, c = params["a"], params["b"], params["c"]
    if family == "exponential_additive":
        kernel = np.exp(-b * tau)
    elif family == "linear":
        kernel = np.maximum(0.0, 1.0 - b * tau)
    elif family == "logistic":
        kernel = 2.0 / (1.0 + np.exp(np.clip(b * tau, 0.0, 60.0)))
    elif family == "power":
        kernel = np.power(1.0 + tau, -b)
    else:
        raise ValueError(f"Unknown threshold family: {family}")
    return c + a * kernel


def plot_threshold_families(experiment_dir: Path, families_dir: Path) -> Path:
    additive = json.loads(
        (experiment_dir / "results.json").read_text(encoding="utf-8")
    )
    families = json.loads(
        (families_dir / "results.json").read_text(encoding="utf-8")
    )
    names = ["exponential_additive", "linear", "logistic", "power"]
    labels = {
        "exponential_additive": "Exponential (selected)",
        "linear": "Linear",
        "logistic": "Logistic",
        "power": "Power",
    }
    parameters = {
        "exponential_additive": additive["headline"]["parameters"]["task6"],
        **{
            name: families["results"][name]["k1_accuracy"]["parameters"]["task6"]
            for name in names[1:]
        },
    }
    comparison = {
        row["family"]: row
        for row in families["family_comparison_table"]
        if row["family"] in names
    }

    tau = np.linspace(0.0, 6.0, 400)
    fig, (ax_curve, ax_metric) = plt.subplots(
        1, 2, figsize=(13.5, 5.7), gridspec_kw={"width_ratios": [1.45, 1]}
    )
    for name in names:
        params = parameters[name]
        ax_curve.plot(
            tau,
            _family_theta(name, tau, params),
            color=COLORS[name],
            linewidth=2.5,
            label=(
                f"{labels[name]}  "
                f"(a={params['a']:.2f}, b={params['b']:.3g}, c={params['c']:.2f})"
            ),
        )
    ax_curve.set(
        xlabel=r"Time since gripper gate opened, $\tau$ (seconds)",
        ylabel=r"Threshold, $\theta(\tau)$",
        ylim=(0.1, 1.02),
        title="Validation-selected threshold shapes\nExample: held-out task 6",
    )
    ax_curve.grid(alpha=0.25)
    ax_curve.legend(frameon=False, fontsize=9)

    x = np.arange(len(names))
    width = 0.34
    accuracy = [100 * comparison[name]["accuracy"] for name in names]
    f1 = [100 * comparison[name]["f1"] for name in names]
    ax_metric.bar(
        x - width / 2,
        accuracy,
        width,
        color=[COLORS[name] for name in names],
        alpha=0.88,
        label="Accuracy",
    )
    ax_metric.bar(
        x + width / 2,
        f1,
        width,
        color=[COLORS[name] for name in names],
        alpha=0.42,
        hatch="//",
        label="F1",
    )
    for index, (acc, f1_value) in enumerate(zip(accuracy, f1, strict=True)):
        ax_metric.text(index - width / 2, acc + 0.35, f"{acc:.1f}", ha="center", fontsize=8)
        ax_metric.text(
            index + width / 2,
            f1_value + 0.35,
            f"{f1_value:.1f}",
            ha="center",
            fontsize=8,
        )
    ax_metric.set(
        xticks=x,
        xticklabels=["Exponential", "Linear", "Logistic", "Power"],
        ylabel="Held-out metric (%)",
        ylim=(55, 71),
        title=(
            "Pooled held-out performance\n"
            "Exponential and logistic tie for best"
        ),
    )
    ax_metric.tick_params(axis="x", rotation=18)
    ax_metric.grid(axis="y", alpha=0.25)
    ax_metric.legend(frameon=False, loc="upper left")

    fig.suptitle(
        "Gate-relative threshold families: shape and empirical performance",
        fontsize=15,
        y=0.99,
    )
    fig.text(
        0.5,
        0.01,
        (
            "All families use the same frozen HiddenMLP scores, active-3s gripper gates, "
            "leave-one-task-out splits, and validation-only parameter calibration."
        ),
        ha="center",
        fontsize=9,
        color="#444444",
    )
    fig.tight_layout(rect=(0, 0.05, 1, 0.95))
    output = experiment_dir / "threshold_family_examples.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def plot_simple_threshold_curves(experiment_dir: Path) -> Path:
    """Plot only the three decay shapes with shared parameters."""
    tau = np.linspace(0.0, 6.0, 400)
    params = {"a": 0.4, "b": 0.5, "c": 0.5}
    families = [
        ("exponential_additive", "Exponential"),
        ("logistic", "Logistic"),
        ("linear", "Linear"),
    ]
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.5), sharex=True, sharey=True)
    for ax, (family, label) in zip(axes, families, strict=True):
        ax.plot(
            tau,
            _family_theta(family, tau, params),
            color=COLORS[family],
            linewidth=3,
        )
        ax.set_title(label, fontsize=14)
        ax.set_xlim(0, 6)
        ax.set_ylim(0.45, 1.02)
        ax.grid(alpha=0.2)
        ax.set_xlabel("Time")
    axes[0].set_ylabel("Threshold")
    fig.tight_layout()
    output = experiment_dir / "threshold_curves_simple.png"
    fig.savefig(output, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--families-dir", type=Path, default=DEFAULT_FAMILIES)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--episode", default=DEFAULT_EPISODE)
    args = parser.parse_args()

    outputs = [
        plot_gripper_masking(args.experiment_dir, args.curves, args.episode),
        plot_gripper_masking_with_detections(
            args.experiment_dir, args.curves, args.episode
        ),
        plot_threshold_families(args.experiment_dir, args.families_dir),
        plot_simple_threshold_curves(args.experiment_dir),
    ]
    for output in outputs:
        print(f"Wrote {output}")


if __name__ == "__main__":
    main()
