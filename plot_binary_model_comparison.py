#!/usr/bin/env python3
"""Compare binary experiment metrics across models on one plot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def _load_results_by_n(summary_path: Path) -> tuple[str, dict[int, dict]]:
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    model = summary.get("model", summary_path.parent.name)
    results_by_n = {
        int(n): entry["metrics"]
        for n, entry in summary.get("results_by_n", {}).items()
    }
    if not results_by_n:
        raise ValueError(f"No results_by_n in {summary_path}")
    return model, results_by_n


def plot_binary_model_comparison(
    experiment_dirs: list[Path],
    output_path: Path,
    *,
    x_label: str = "Consecutive low-confidence batches (n)",
    title: str = "Binary discriminator comparison",
) -> Path:
    """Plot accuracy and F1 vs n for multiple binary experiments."""
    series: list[tuple[str, dict[int, dict]]] = []
    for experiment_dir in experiment_dirs:
        summary_path = experiment_dir / "summary.json"
        if not summary_path.is_file():
            raise FileNotFoundError(f"Missing summary.json in {experiment_dir}")
        model, results_by_n = _load_results_by_n(summary_path)
        series.append((model, results_by_n))

    all_ns = sorted({n for _, results in series for n in results})

    fig, ax = plt.subplots(figsize=(10, 6))
    styles = [
        ("o", "-", "C0"),
        ("s", "--", "C0"),
        ("o", "-", "C1"),
        ("s", "--", "C1"),
        ("o", "-", "C2"),
        ("s", "--", "C2"),
    ]

    for idx, (model, results_by_n) in enumerate(series):
        acc_style, f1_style = styles[idx * 2], styles[idx * 2 + 1]
        ns = [n for n in all_ns if n in results_by_n]
        accuracies = [results_by_n[n]["accuracy"] for n in ns]
        f1_scores = [results_by_n[n]["f1"] for n in ns]
        ax.plot(
            ns,
            accuracies,
            marker=acc_style[0],
            linestyle=acc_style[1],
            color=acc_style[2],
            linewidth=2,
            label=f"{model} accuracy",
        )
        ax.plot(
            ns,
            f1_scores,
            marker=f1_style[0],
            linestyle=f1_style[1],
            color=f1_style[2],
            linewidth=2,
            label=f"{model} F1",
        )

    ax.set_xlabel(x_label)
    ax.set_ylabel("Score")
    ax.set_title(title)
    ax.set_xticks(all_ns)
    ax.set_ylim(0.2, 1.0)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compare binary experiment accuracy/F1 across models."
    )
    parser.add_argument(
        "experiment_dirs",
        nargs="+",
        type=Path,
        help="Experiment directories containing summary.json",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("experiments/binary_comparison.png"),
        help="Output PNG path",
    )
    parser.add_argument("--title", default="Binary discriminator comparison")
    args = parser.parse_args()

    output_path = plot_binary_model_comparison(
        [path.resolve() for path in args.experiment_dirs],
        args.output.resolve(),
        title=args.title,
    )
    print(f"Saved -> {output_path}")


if __name__ == "__main__":
    main()
