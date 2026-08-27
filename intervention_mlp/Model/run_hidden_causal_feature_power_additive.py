#!/usr/bin/env python3
"""Evaluate causal HiddenMLP features with the active-3s additive power policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_threshold_family_gating_comparison import (
    fix_time_origin,
    relative_geometry,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    plot_per_task_metrics,
    write_per_task,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    build_gated_folds,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_threshold_families import (
    FAMILIES,
    evaluate,
)
from intervention_mlp.Model.run_hidden_val_calibrated_repro import plot_confusion
from intervention_mlp.Utility.export_hidden_power_experiment import plot_power_validation
from intervention_mlp.Utility.reproducibility import (
    env_fingerprint,
    hash_json_obj,
    hash_score_curves,
    sha256_file,
    write_json_stable,
)

DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--expect-curves-sha256", default=None)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--ks", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    args = parser.parse_args()

    cache = torch.load(args.curves, map_location="cpu", weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    if args.expect_curves_sha256 and curves_hash != args.expect_curves_sha256:
        raise ValueError(
            f"score curve hash mismatch: expected {args.expect_curves_sha256}, "
            f"got {curves_hash}"
        )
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
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    geometry = relative_geometry(gated_folds, gates)
    family = FAMILIES["power"]
    results: dict[str, dict[str, Any]] = {}
    per_episode: dict[str, list[dict[str, Any]]] = {}
    searches: dict[str, Any] = {}
    for k in args.ks:
        key = f"k{k:g}_accuracy"
        result, search = evaluate(
            gated_folds,
            gates,
            geometry,
            "power",
            family,
            k=k,
            objective="accuracy",
        )
        fix_time_origin(result, "gate_start", "power")
        results[key] = {name: value for name, value in result.items() if name != "episodes"}
        per_episode[key] = result["episodes"]
        searches[key] = search
        pooled = result["pooled"]
        print(
            f"{key}: accuracy={pooled['accuracy']:.6f} f1={pooled['f1']:.6f} "
            f"TP={pooled['TP']} FP={pooled['FP']} FN={pooled['FN']} TN={pooled['TN']}"
        )

    if "k1_accuracy" not in results:
        raise ValueError("--ks must include 1.0 for the headline result")
    primary = results["k1_accuracy"]
    config = cache.get("config") or {}
    feature_meta = config.get("feature_meta") or {}
    core: dict[str, Any] = {
        "protocol": {
            "method": "frozen validation-selected active-3s gate-relative power threshold",
            "feature_variant": feature_meta.get("feature_variant"),
            "feature_transform": feature_meta.get("feature_transform"),
            "input_dim": feature_meta.get("feature_dim"),
            "model_hidden_dims": config.get("hidden"),
            "dropout": config.get("dropout"),
            "weight_decay": config.get("weight_decay"),
            "gate": {
                "epsilon": args.epsilon,
                "tail_sec": args.tail_sec,
                "refresh_on_motion": True,
            },
            "threshold_rule": "theta(t)=c+a*(1+t-gate_start)^(-b)",
            "threshold_family": "power",
            "time_origin": "gate_start",
            "selection_objective": "validation accuracy",
            "tolerances_k_sec": list(args.ks),
            "held_out_used_in_search": False,
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": sha256_file(args.curves),
            "model_config": config,
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": hash_json_obj(log_inputs),
        },
        "headline": {
            "k": 1.0,
            "objective": "accuracy",
            **primary["pooled"],
            "parameters": primary["parameters"],
        },
        "results": results,
        "per_episode": per_episode,
        "search_records": searches,
        "episode_gates": {
            name: [[start, end] for start, end in intervals]
            for name, intervals in sorted(gates.items())
        },
        "checks": {
            "held_out_used_in_search": False,
            "online_calibration_used": False,
            "same_gates_for_validation_and_test": True,
        },
    }
    core["_meta"] = {"content_sha256": hash_json_obj(core)}

    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    write_json_stable(out / "results.json", core)
    write_per_task(out, primary)
    plot_per_task_metrics(
        primary,
        out / "per_task_metrics.png",
        title=(
            f"{feature_meta.get('feature_variant', 'causal feature')} "
            "active-3s power-threshold metrics (k=±1s)"
        ),
    )
    plot_power_validation(primary, out / "val_threshold_sweep.png")
    for k in args.ks:
        key = f"k{k:g}_accuracy"
        filename = (
            "episode_confusion_matrix.png"
            if np.isclose(k, 1.0)
            else f"episode_confusion_matrix_k{k:g}s.png"
        )
        plot_confusion(
            results[key],
            out / filename,
            title=(
                f"{feature_meta.get('feature_variant', 'causal feature')} "
                f"power policy (k=±{k:g}s)"
            ),
        )

    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_causal_feature_power_additive "
        f"--curves {args.curves} --output-dir {out} "
        f"--expect-curves-sha256 {curves_hash}"
    )
    (out / "README.md").write_text(
        "# Causal HiddenMLP feature + active-3s additive power threshold\n\n"
        f"- Feature: `{feature_meta.get('feature_transform')}`\n"
        f"- Input dimension: {feature_meta.get('feature_dim')}\n"
        f"- Hidden layers: {config.get('hidden')}\n"
        f"- Accuracy: {primary['pooled']['accuracy']:.6f}\n"
        f"- F1: {primary['pooled']['f1']:.6f}\n\n"
        "No online calibration is used. Parameters are selected on validation "
        "episodes and frozen for each held-out task.\n\n"
        f"```bash\n{command}\n```\n",
        encoding="utf-8",
    )
    manifest = {
        "reproduce": command,
        "environment": env_fingerprint(),
        "results_content_sha256": core["_meta"]["content_sha256"],
        "score_curves_content_sha256": curves_hash,
    }
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    write_json_stable(out / "repro_manifest.json", manifest)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
