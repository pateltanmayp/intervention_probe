#!/usr/bin/env python3
"""Per-task validation-swept vs oracle test-swept comparison for the causal
current_delta power-additive experiment.

The validation-swept side is read from the experiment's stored results.json
(the deployed, leakage-free numbers).  The oracle side runs the SAME
deterministic power-family search directly on each fold's held-out test
episodes — a diagnostic upper bound with intentional test leakage, computed
here only for comparison, never written back into the experiment results.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_threshold_family_gating_comparison import (
    relative_geometry,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    build_gated_folds,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_threshold_families import (
    FAMILIES,
    search_params,
)
from intervention_mlp.Utility.reproducibility import (
    PNG_STABLE_METADATA,
    hash_score_curves,
    write_json_stable,
)

DEFAULT_EXPERIMENT = (
    _REPO_ROOT
    / "experiments/HiddenMLP/"
    "causal_current_delta_1024_512_256_10epochs_gripper_active_3s_power_additive"
)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--experiment-dir", type=Path, default=DEFAULT_EXPERIMENT)
    parser.add_argument("--k", type=float, default=1.0)
    args = parser.parse_args()

    results = json.loads(
        (args.experiment_dir / "results.json").read_text(encoding="utf-8")
    )
    expected_hash = results["inputs"]["score_curves_content_sha256"]
    cache = torch.load(args.curves, map_location="cpu", weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    hash_match = curves_hash == expected_hash
    print(f"curves hash matches experiment input: {hash_match} ({curves_hash})")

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
        source_dir=Path("/home/clear/openpi/examples/libero/libero10v2debounce"),
        epsilon=0.005,
        tail_sec=3.0,
        steps_per_sec=3.0,
    )
    geometry = relative_geometry(gated_folds, gates)
    family = FAMILIES["power"]

    key = f"k{args.k:g}_accuracy"
    stored = {row["fold"]: row for row in results["results"][key]["per_task"]}

    oracle: dict[str, dict[str, Any]] = {}
    for label, _val, test in gated_folds:
        best_acc, _ = search_params(
            test, geometry, family, k=args.k, objective="accuracy"
        )
        # F1 swept independently so the oracle F1 reference is not understated.
        best_f1, _ = search_params(test, geometry, family, k=args.k, objective="f1")
        oracle[label] = {
            "accuracy": float(best_acc["accuracy"]),
            "f1": float(best_f1["f1"]),
            "params_accuracy": list(best_acc["params"]),
            "params_f1": list(best_f1["params"]),
        }
        print(
            f"{label}: val acc={stored[label]['accuracy']:.4f} "
            f"oracle acc={best_acc['accuracy']:.4f} | "
            f"val F1={stored[label]['f1']:.4f} oracle F1={best_f1['f1']:.4f}"
        )

    labels = sorted(stored, key=lambda s: (len(s), s))
    val_acc = [stored[f]["accuracy"] for f in labels]
    orc_acc = [oracle[f]["accuracy"] for f in labels]
    val_f1 = [stored[f]["f1"] for f in labels]
    orc_f1 = [oracle[f]["f1"] for f in labels]

    fig, (ax_acc, ax_f1) = plt.subplots(2, 1, figsize=(13, 9), sharex=True)
    x = np.arange(len(labels) + 1, dtype=float)
    x[-1] += 0.6
    for ax, val, orc, metric in (
        (ax_acc, val_acc, orc_acc, "accuracy"),
        (ax_f1, val_f1, orc_f1, "F1"),
    ):
        val_plot = [*val, float(np.mean(val))]
        orc_plot = [*orc, float(np.mean(orc))]
        bars_v = ax.bar(
            x - 0.2, val_plot, 0.4,
            color="#4c78a8", edgecolor="black", linewidth=0.5,
            label="validation-swept (held-out, deployed)",
        )
        bars_o = ax.bar(
            x + 0.2, orc_plot, 0.4,
            color="#b279a2", edgecolor="black", linewidth=0.5, hatch="//",
            label="oracle test-swept (diagnostic upper bound)",
        )
        for bars in (bars_v, bars_o):
            for bar in bars:
                ax.annotate(
                    f"{bar.get_height():.2f}",
                    (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                    textcoords="offset points", xytext=(0, 2),
                    ha="center", fontsize=7,
                )
        ax.axvline((x[-2] + x[-1]) / 2, color="gray", linewidth=0.8, linestyle="--")
        ax.set_ylim(0, 1.12)
        ax.set_ylabel(f"held-out {metric} (k=±{args.k:g}s)")
        ax.grid(axis="y", alpha=0.25)
        ax.set_axisbelow(True)
    ax_acc.legend(fontsize=8.5, loc="lower right")
    ax_acc.set_title(
        "Causal current_delta + gate-relative power threshold: "
        "validation-swept vs oracle test-swept parameters\n"
        "validation side: accuracy-objective search on validation episodes, "
        "frozen; oracle side: accuracy- and F1-objective searches on the test "
        "episodes themselves"
    )
    ax_f1.set_xticks(x, labels + ["MEAN"])
    fig.tight_layout()
    plot_path = args.experiment_dir / "per_task_val_vs_oracle_sweep.png"
    fig.savefig(plot_path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)

    summary = {
        "protocol": {
            "validation_swept": (
                "stored results.json per-task values (power params searched on "
                "validation episodes only, frozen for the held-out task)"
            ),
            "oracle_test_swept": (
                "same deterministic power-family search run on each fold's "
                "held-out test episodes; accuracy and F1 swept independently; "
                "diagnostic only — intentional test leakage"
            ),
            "k": args.k,
        },
        "curves_hash": curves_hash,
        "curves_hash_matches_experiment_input": hash_match,
        "per_task": {
            f: {
                "validation_swept": {
                    "accuracy": stored[f]["accuracy"],
                    "f1": stored[f]["f1"],
                },
                "oracle_test_swept": oracle[f],
            }
            for f in labels
        },
        "mean": {
            "validation_swept": {
                "accuracy": float(np.mean(val_acc)),
                "f1": float(np.mean(val_f1)),
            },
            "oracle_test_swept": {
                "accuracy": float(np.mean(orc_acc)),
                "f1": float(np.mean(orc_f1)),
            },
        },
    }
    write_json_stable(args.experiment_dir / "val_vs_oracle_sweep.json", summary)
    print(f"Wrote {plot_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
