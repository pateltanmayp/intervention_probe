#!/usr/bin/env python3
"""Apply the exact task-2 oracle regional-stalling policy to all held-out tasks.

This is diagnostic and test-leaking: task-2 held-out labels selected the fixed
parameters. It must not be reported as a validation-calibrated result.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_task2_regional_stall_window_sweep import (
    load_deltas,
    window_signal,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    build_geometry_map,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    build_gated_folds,
    plot_confusion,
)
from intervention_mlp.Utility.online_calibration import (
    counts_to_metrics,
    fp_subtype,
)
from intervention_mlp.Utility.reproducibility import (
    hash_json_obj,
    hash_score_curves,
    sha256_file,
    write_json_stable,
)

DEFAULT_CURVES = (
    REPO_ROOT
    / "experiments/HiddenMLP/online_fine_tuning/"
    "online_calibrated_1frame_soft/score_curves.pt"
)
DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
DEFAULT_BASELINE = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "task2_oracle_window23_regional_stall_all_tasks"
)
WINDOW_STATES = 23
STALL_THRESHOLD = 2.812660190708718
A = 0.0
B = 0.0
C = 1.0
K = 1.0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    args = parser.parse_args()

    cache = torch.load(args.curves, weights_only=False)
    raw_folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    gated_folds, gates, log_inputs = build_gated_folds(
        raw_folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=3.0,
        steps_per_sec=args.steps_per_sec,
    )
    geometry = build_geometry_map(gated_folds, gates)
    unique_test = {
        episode.name: episode
        for _, _, test in gated_folds
        for episode in test
    }
    deltas = load_deltas(
        list(unique_test.values()),
        args.source_dir,
        steps_per_sec=args.steps_per_sec,
    )

    pooled_counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pooled_subtypes = {
        "tp": 0,
        "fn": 0,
        "tn": 0,
        "fp_no_human": 0,
        "fp_early": 0,
        "fp_late": 0,
    }
    per_task = []
    episode_rows = []
    for label, _, test in gated_folds:
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        subtypes = {key: 0 for key in pooled_subtypes}
        for episode in test:
            ends, relative_time, inside = geometry[episode.name]
            threshold = C + A * np.exp(-B * relative_time)
            inside_score_hit = inside & (episode.scores >= threshold)
            motion, gripper_moving, valid = window_signal(
                *deltas[episode.name],
                window_states=WINDOW_STATES,
                epsilon=args.epsilon,
            )
            outside_stall_hit = (
                ~inside
                & valid
                & ~gripper_moving
                & (motion < STALL_THRESHOLD)
            )
            hit = np.flatnonzero(inside_score_hit | outside_stall_hit)
            model_time = float(ends[hit[0]]) if len(hit) else None
            subtype = fp_subtype(
                human_t=episode.human_first_sec,
                model_t=model_time,
                k=K,
            )
            cell = "fp" if subtype.startswith("fp") else subtype
            counts[cell] += 1
            subtypes[subtype] += 1
            episode_rows.append(
                {
                    "episode": episode.name,
                    "fold": label,
                    "task": episode.task,
                    "human_first_sec": episode.human_first_sec,
                    "model_first_sec": model_time,
                    "label": cell.upper(),
                    "subtype": subtype,
                    "trigger": (
                        None
                        if not len(hit)
                        else (
                            "inside_score"
                            if inside_score_hit[hit[0]]
                            else "outside_stall"
                        )
                    ),
                }
            )
        for key in pooled_counts:
            pooled_counts[key] += counts[key]
        for key in pooled_subtypes:
            pooled_subtypes[key] += subtypes[key]
        per_task.append(
            {
                "fold": label,
                "task": int(label.removeprefix("task")),
                "fp_split": subtypes,
                **counts_to_metrics(counts),
            }
        )

    pooled = counts_to_metrics(pooled_counts)
    baseline_json = json.loads(
        (args.baseline_dir / "results.json").read_text(encoding="utf-8")
    )
    baseline = baseline_json["results"]["k1_accuracy"]["pooled"]
    core: dict[str, Any] = {
        "warning": (
            "TEST-LEAKING DIAGNOSTIC: task-2 held-out labels selected these "
            "parameters. Metrics are not unbiased held-out performance."
        ),
        "policy": {
            "inside_mask": "score >= c + a*exp(-b*gate_relative_time)",
            "outside_mask": "23-state total EEF-pose motion < d",
            "a": A,
            "b": B,
            "c": C,
            "d": STALL_THRESHOLD,
            "window_states": WINDOW_STATES,
            "window_sec": WINDOW_STATES / args.steps_per_sec,
            "k_sec": K,
            "gripper_epsilon": args.epsilon,
        },
        "headline": pooled,
        "pooled_fp_split": pooled_subtypes,
        "per_task": sorted(per_task, key=lambda row: row["task"]),
        "per_episode": episode_rows,
        "prior_validation_calibrated_additive": baseline,
        "deltas": {
            metric: float(pooled[metric]) - float(baseline[metric])
            for metric in ("accuracy", "precision", "recall", "f1")
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": hash_score_curves(cache["folds"]),
            "score_curves_file_sha256": sha256_file(args.curves),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": hash_json_obj(log_inputs),
        },
    }
    core["_meta"] = {
        "content_sha256": hash_json_obj(core),
        "script": str(Path(__file__).resolve()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_json_stable(args.output_dir / "results.json", core)
    rows = core["per_task"]
    with (args.output_dir / "per_task_accuracy_f1.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        flat_rows = [
            {
                key: row[key]
                for key in ("task", "TP", "FP", "FN", "TN", "accuracy", "f1")
            }
            for row in rows
        ]
        writer = csv.DictWriter(handle, fieldnames=list(flat_rows[0]))
        writer.writeheader()
        writer.writerows(flat_rows)
    plot_confusion(
        {
            "pooled": pooled,
            "pooled_fp_split": pooled_subtypes,
        },
        args.output_dir / "episode_confusion_matrix.png",
        title="Task-2 oracle regional-stalling policy — all held-out tasks",
    )
    (args.output_dir / "README.md").write_text(
        "# Task-2 oracle policy on all tasks\n\n"
        "**Warning:** this is test-leaking diagnostic output. Task-2 held-out "
        "labels selected the fixed parameters.\n\n"
        "```bash\n"
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_all_tasks_task2_oracle_regional_stall\n"
        "```\n",
        encoding="utf-8",
    )
    print(
        f"pooled n={pooled['n']} acc={pooled['accuracy']:.6f} "
        f"f1={pooled['f1']:.6f} TP={pooled['TP']} FP={pooled['FP']} "
        f"FN={pooled['FN']} TN={pooled['TN']}"
    )
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
