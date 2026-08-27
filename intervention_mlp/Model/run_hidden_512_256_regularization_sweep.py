#!/usr/bin/env python3
"""Sweep dropout and weight decay for the 1024→512→256→1 HiddenMLP.

Each configuration retrains the same ten LOTO models, builds frozen score
curves, then runs active-3s constant and episode-absolute exponential
calibration. The recommended configuration is selected by mean per-fold
validation episode accuracy, never by held-out metrics.
"""

from __future__ import annotations

import argparse
import csv
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Utility.reproducibility import (
    hash_json_obj,
    hash_score_curves,
    write_json_stable,
)

DEFAULT_OUTPUT = (
    REPO_ROOT / "experiments/HiddenMLP/regularization_sweep_512_256"
)
DROPOUTS = (0.0, 0.2, 0.3, 0.5)
WEIGHT_DECAYS = (1e-4, 1e-3)


def run(command: list[str]) -> None:
    print("\n$", " ".join(command), flush=True)
    subprocess.run(command, cwd=REPO_ROOT, check=True)


def slug(dropout: float, weight_decay: float) -> str:
    d = f"{dropout:g}".replace(".", "p")
    wd = f"{weight_decay:g}".replace(".", "p").replace("-", "m")
    return f"dropout_{d}_wd_{wd}"


def mean_training_val_f1(log_dir: Path) -> float:
    values = []
    for task in range(10):
        epochs = json.loads(
            (log_dir / f"task{task}" / "epoch_metrics.json").read_text(
                encoding="utf-8"
            )
        )
        values.append(max(float(row["val_f1"]) for row in epochs))
    return sum(values) / len(values)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--retrain", action="store_true")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict[str, Any]] = []
    for dropout in DROPOUTS:
        for weight_decay in WEIGHT_DECAYS:
            name = slug(dropout, weight_decay)
            config_dir = args.output_dir / name
            online_dir = config_dir / "online"
            gated_dir = config_dir / "gated_constant"
            exponential_dir = config_dir / "gated_exponential_absolute"
            curves_path = online_dir / "score_curves.pt"

            # Reuse the already completed identical baseline configuration.
            if dropout == 0.5 and weight_decay == 1e-3 and not args.retrain:
                online_dir = (
                    REPO_ROOT
                    / "experiments/HiddenMLP/online_calibrated_1frame_soft_512_256"
                )
                gated_dir = (
                    REPO_ROOT
                    / "experiments/HiddenMLP/"
                    "val_calibrated_1frame_soft_512_256_gripper_active_3s"
                )
                exponential_dir = (
                    REPO_ROOT
                    / "experiments/HiddenMLP/"
                    "val_calibrated_1frame_soft_512_256_gripper_active_3s_"
                    "exponential_threshold"
                )
                curves_path = online_dir / "score_curves.pt"

            if args.retrain or not curves_path.is_file():
                command = [
                    sys.executable,
                    "-m",
                    "intervention_mlp.Model.run_hidden_online_calibrated",
                    "--output-dir",
                    str(online_dir),
                    "--hidden",
                    "512",
                    "256",
                    "--dropout",
                    str(dropout),
                    "--weight-decay",
                    str(weight_decay),
                    "--skip-random-split",
                    "--retrain",
                ]
                run(command)

            cache = torch.load(curves_path, weights_only=False)
            curves_hash = hash_score_curves(cache["folds"])
            if args.retrain or not (gated_dir / "results.json").is_file():
                run(
                    [
                        sys.executable,
                        "-m",
                        "intervention_mlp.Model."
                        "run_hidden_val_calibrated_gripper_gated_repro",
                        "--curves",
                        str(curves_path),
                        "--output-dir",
                        str(gated_dir),
                        "--expect-curves-sha256",
                        curves_hash,
                    ]
                )
            if args.retrain or not (exponential_dir / "results.json").is_file():
                run(
                    [
                        sys.executable,
                        "-m",
                        "intervention_mlp.Model."
                        "run_hidden_val_calibrated_gripper_gated_exponential",
                        "--curves",
                        str(curves_path),
                        "--baseline-dir",
                        str(gated_dir),
                        "--output-dir",
                        str(exponential_dir),
                        "--expect-curves-sha256",
                        curves_hash,
                    ]
                )

            results = json.loads(
                (exponential_dir / "results.json").read_text(encoding="utf-8")
            )
            primary = results["results"]["k1_accuracy"]
            validation_rows = primary["per_task"]
            mean_val_accuracy = sum(
                float(row["validation_metrics"]["accuracy"])
                for row in validation_rows
            ) / len(validation_rows)
            mean_val_f1 = sum(
                float(row["validation_metrics"]["f1"])
                for row in validation_rows
            ) / len(validation_rows)
            pooled = primary["pooled"]
            rows.append(
                {
                    "dropout": dropout,
                    "weight_decay": weight_decay,
                    "parameter_count": 657921,
                    "mean_training_best_val_f1": mean_training_val_f1(
                        online_dir / "log"
                    ),
                    "mean_calibration_val_accuracy": mean_val_accuracy,
                    "mean_calibration_val_f1": mean_val_f1,
                    "heldout_accuracy": pooled["accuracy"],
                    "heldout_f1": pooled["f1"],
                    "TP": pooled["TP"],
                    "FP": pooled["FP"],
                    "FN": pooled["FN"],
                    "TN": pooled["TN"],
                    "score_curves_content_sha256": curves_hash,
                    "online_dir": str(online_dir),
                    "experiment_dir": str(exponential_dir),
                }
            )
            print(
                f"{name}: val_acc={mean_val_accuracy:.6f} "
                f"heldout_acc={pooled['accuracy']:.6f} "
                f"heldout_f1={pooled['f1']:.6f}"
            )

    selected = max(
        rows,
        key=lambda row: (
            row["mean_calibration_val_accuracy"],
            row["mean_calibration_val_f1"],
            -row["dropout"],
            -row["weight_decay"],
        ),
    )
    diagnostic_best_accuracy = max(
        rows, key=lambda row: (row["heldout_accuracy"], row["heldout_f1"])
    )
    diagnostic_best_f1 = max(
        rows, key=lambda row: (row["heldout_f1"], row["heldout_accuracy"])
    )
    core = {
        "protocol": {
            "architecture": [1024, 512, 256, 1],
            "dropouts": list(DROPOUTS),
            "weight_decays": list(WEIGHT_DECAYS),
            "fixed_training": {
                "epochs": 5,
                "batch_size": 256,
                "learning_rate": 3e-4,
                "optimizer": "AdamW",
                "seed": 42,
            },
            "evaluation": (
                "active-3s gripper gate with validation-calibrated "
                "episode-absolute exponential threshold at k=±1s"
            ),
            "selection": (
                "highest mean per-fold validation episode accuracy; "
                "held-out metrics are diagnostic only"
            ),
        },
        "validation_selected": selected,
        "diagnostic_best_heldout_accuracy_do_not_use_for_selection": (
            diagnostic_best_accuracy
        ),
        "diagnostic_best_heldout_f1_do_not_use_for_selection": diagnostic_best_f1,
        "results": rows,
        "checks": {
            "heldout_used_for_selection": False,
            "same_seed": True,
            "same_data_splits": True,
            "same_threshold_policy": True,
        },
    }
    core["_meta"] = {"content_sha256": hash_json_obj(core)}
    write_json_stable(args.output_dir / "results.json", core)
    with (args.output_dir / "results.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (args.output_dir / "README.md").write_text(
        "# HiddenMLP 512→256 regularization sweep\n\n"
        "Dropout × weight-decay sweep with validation-only configuration "
        "selection and active-3s episode-absolute exponential evaluation.\n\n"
        "```bash\n"
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_512_256_regularization_sweep\n"
        "```\n",
        encoding="utf-8",
    )
    print("\nValidation-selected:", selected)
    print(f"Wrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
