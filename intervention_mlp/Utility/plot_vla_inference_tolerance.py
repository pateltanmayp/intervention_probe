#!/usr/bin/env python3
"""Plot fixed-policy timing metrics against tolerance in VLA inference runs."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from intervention_mlp import REPO_ROOT

DEFAULT_EXPERIMENT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_"
    "exponential_threshold_additive"
)


def score(rows: list[dict[str, Any]], tolerance_sec: float) -> dict[str, Any]:
    counts = {"TP": 0, "FP": 0, "FN": 0, "TN": 0}
    for row in rows:
        model_t = row["model_first_sec"]
        human_t = row["human_first_sec"]
        if model_t is not None:
            if human_t is not None and abs(float(model_t) - float(human_t)) <= tolerance_sec + 1e-9:
                counts["TP"] += 1
            else:
                counts["FP"] += 1
        elif human_t is not None:
            counts["FN"] += 1
        else:
            counts["TN"] += 1
    n = sum(counts.values())
    precision = counts["TP"] / max(counts["TP"] + counts["FP"], 1)
    recall = counts["TP"] / max(counts["TP"] + counts["FN"], 1)
    f1 = 2.0 * precision * recall / max(precision + recall, 1e-12)
    return {
        **counts,
        "n": n,
        "accuracy": (counts["TP"] + counts["TN"]) / n,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--inferences-per-second", type=float, default=3.0)
    parser.add_argument("--max-tolerance-inferences", type=int, default=12)
    args = parser.parse_args()

    source_path = args.experiment_dir / "results.json"
    source = json.loads(source_path.read_text(encoding="utf-8"))
    rows = source["per_episode"]["k1_accuracy"]
    sweep = []
    for inference_units in range(args.max_tolerance_inferences + 1):
        tolerance_sec = inference_units / args.inferences_per_second
        sweep.append(
            {
                "tolerance_inference_units_each_side": inference_units,
                "tolerance_sec_each_side": tolerance_sec,
                **score(rows, tolerance_sec),
            }
        )

    artifact = {
        "definition": (
            "The original validation-selected k=±1s policy and all model detection "
            "times are frozen. Only the episode-level matching tolerance changes. "
            "An x-value N means |model_time-human_time| <= N VLA inference periods."
        ),
        "vla_inferences_per_second": args.inferences_per_second,
        "seconds_per_vla_inference": 1.0 / args.inferences_per_second,
        "source_results": str(source_path),
        "source_policy_result_key": "k1_accuracy",
        "episodes": len(rows),
        "sweep": sweep,
    }
    json_path = args.experiment_dir / "vla_inference_tolerance_sweep.json"
    json_path.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")

    x = [row["tolerance_inference_units_each_side"] for row in sweep]
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    ax.plot(x, [row["accuracy"] for row in sweep], marker="o", label="Accuracy")
    ax.plot(x, [row["f1"] for row in sweep], marker="s", label="F1")
    ax.axvline(3, color="0.45", linestyle="--", linewidth=1, label="Headline ±1 s")
    ax.set_xlabel("Tolerance half-window (VLA inference runs, ±N)")
    ax.set_ylabel("Pooled episode metric")
    ax.set_title("Fixed original policy: tolerance window vs. accuracy and F1")
    ax.set_xticks(x)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(args.experiment_dir / "vla_inference_tolerance_accuracy_f1.png", dpi=300)
    plt.close(fig)
    print(f"Wrote {json_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
