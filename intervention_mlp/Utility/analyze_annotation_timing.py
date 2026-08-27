#!/usr/bin/env python3
"""Compare augmented vs raw intervention annotation times by task.

For each episode and each augmented/raw annotation-attempt pair, timestamps are
matched one-to-one to minimize total absolute time difference. Extra unmatched
timestamps are excluded. The signed difference is:

    augmented time - raw time

Negative values therefore mean the augmented annotation occurred earlier.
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
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import linear_sum_assignment

DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10Debounce")
from intervention_mlp import REPO_ROOT  # noqa: E402
DEFAULT_OUTPUT = REPO_ROOT / "experiments" / "MLP" / "annotation_timing"
TASK_RE = re.compile(r"^Task(\d+)")


def timestamps(attempt: dict[str, Any]) -> list[float]:
    return [float(stamp["time_sec"]) for stamp in attempt.get("timestamps") or []]


def match_times(
    augmented: list[float], raw: list[float]
) -> tuple[list[tuple[float, float]], int]:
    """Minimum-cost one-to-one matches and number of unmatched markers."""
    if not augmented or not raw:
        return [], len(augmented) + len(raw)
    cost = np.abs(np.subtract.outer(augmented, raw))
    aug_idx, raw_idx = linear_sum_assignment(cost)
    pairs = [(augmented[i], raw[j]) for i, j in zip(aug_idx, raw_idx)]
    unmatched = len(augmented) + len(raw) - 2 * len(pairs)
    return pairs, unmatched


def collect(source: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    counters = {
        "episodes_scanned": 0,
        "episodes_with_matches": 0,
        "matched_pairs": 0,
        "unmatched_markers": 0,
    }
    for annotation_path in sorted(source.glob("Task*/timestamp_annotations.json")):
        match = TASK_RE.match(annotation_path.parent.name)
        if not match:
            continue
        counters["episodes_scanned"] += 1
        task = int(match.group(1))
        data = json.loads(annotation_path.read_text(encoding="utf-8"))
        attempts = data.get("attempts") or {}
        raw_attempts = attempts.get("raw") or []
        augmented_attempts = attempts.get("augmented") or []
        episode_had_match = False

        for aug_attempt_idx, aug_attempt in enumerate(augmented_attempts):
            aug = timestamps(aug_attempt)
            for raw_attempt_idx, raw_attempt in enumerate(raw_attempts):
                raw = timestamps(raw_attempt)
                pairs, unmatched = match_times(aug, raw)
                counters["unmatched_markers"] += unmatched
                for augmented_time, raw_time in pairs:
                    rows.append(
                        {
                            "task": task,
                            "episode": annotation_path.parent.name,
                            "augmented_attempt": aug_attempt_idx,
                            "raw_attempt": raw_attempt_idx,
                            "augmented_time_sec": augmented_time,
                            "raw_time_sec": raw_time,
                            "difference_sec": augmented_time - raw_time,
                        }
                    )
                    counters["matched_pairs"] += 1
                    episode_had_match = True
        if episode_had_match:
            counters["episodes_with_matches"] += 1
    return rows, counters


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[float]] = defaultdict(list)
    for row in rows:
        grouped[int(row["task"])].append(float(row["difference_sec"]))

    result: list[dict[str, Any]] = []
    for task, values in sorted(grouped.items()):
        x = np.asarray(values, dtype=np.float64)
        result.append(
            {
                "task": task,
                "n": int(len(x)),
                "mean_sec": float(x.mean()),
                "variance_sec2": float(x.var(ddof=1)) if len(x) > 1 else 0.0,
                "std_sec": float(x.std(ddof=1)) if len(x) > 1 else 0.0,
                "median_sec": float(np.median(x)),
                "min_sec": float(x.min()),
                "max_sec": float(x.max()),
            }
        )
    return result


def plot(summary: list[dict[str, Any]], output: Path) -> None:
    tasks = [row["task"] for row in summary]
    means = [row["mean_sec"] for row in summary]
    stds = [row["std_sec"] for row in summary]
    counts = [row["n"] for row in summary]

    fig, ax = plt.subplots(figsize=(10.5, 5.6))
    bars = ax.bar(
        tasks,
        means,
        yerr=stds,
        capsize=5,
        color="#4C78A8",
        edgecolor="black",
        linewidth=0.6,
        error_kw={"elinewidth": 1.2, "capthick": 1.2},
    )
    ax.axhline(0.0, color="black", linewidth=0.9)
    for bar, mean, n in zip(bars, means, counts):
        y = mean + (0.12 if mean >= 0 else -0.3)
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            y,
            f"{mean:+.2f}s\nn={n}",
            ha="center",
            va="bottom" if mean >= 0 else "top",
            fontsize=8,
        )
    ax.set_xticks(tasks, [f"Task {task}" for task in tasks])
    ax.set_xlabel("Task")
    ax.set_ylabel("Augmented annotation time − raw annotation time (seconds)")
    ax.set_title("Annotation timing difference by task (mean ± sample STD)")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    rows, counters = collect(args.source_dir)
    if not rows:
        raise RuntimeError("No raw/augmented annotation pairs found.")
    summary = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    plot_path = args.output_dir / "annotation_time_difference_by_task.png"
    plot(summary, plot_path)

    with (args.output_dir / "matched_annotation_differences.csv").open(
        "w", newline="", encoding="utf-8"
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    all_values = np.asarray([row["difference_sec"] for row in rows], dtype=np.float64)
    report = {
        "difference_definition": "augmented_time_sec - raw_time_sec",
        "matching": (
            "Within each episode and each augmented/raw attempt pair, timestamps "
            "are matched one-to-one by minimum total absolute time difference; "
            "extra unmatched markers are excluded."
        ),
        "variance_convention": "sample variance/std (ddof=1)",
        **counters,
        "overall": {
            "n": int(len(all_values)),
            "mean_sec": float(all_values.mean()),
            "variance_sec2": float(all_values.var(ddof=1)),
            "std_sec": float(all_values.std(ddof=1)),
        },
        "by_task": summary,
    }
    (args.output_dir / "annotation_time_difference_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(f"Wrote {plot_path}")
    print(
        f"Matched {counters['matched_pairs']} pairs from "
        f"{counters['episodes_with_matches']} episodes; "
        f"excluded {counters['unmatched_markers']} unmatched markers."
    )
    for row in summary:
        print(
            f"Task {row['task']}: n={row['n']:2d}, mean={row['mean_sec']:+.3f}s, "
            f"variance={row['variance_sec2']:.3f}s^2, std={row['std_sec']:.3f}s"
        )


if __name__ == "__main__":
    main()
