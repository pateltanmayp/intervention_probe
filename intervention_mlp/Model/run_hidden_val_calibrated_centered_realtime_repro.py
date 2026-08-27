#!/usr/bin/env python3
"""Run the frozen HiddenMLP with a causal centered gripper-activity gate."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_val_calibrated_repro import (
    OBJECTIVES,
    PARITY_K,
    PARITY_OBJECTIVE,
    evaluate_frozen,
    plot_confusion,
    plot_per_task,
    plot_threshold_sweep,
    validation_sweep_table,
)
from intervention_mlp.Utility.causal_centered_gate import (
    CausalCenteredCurve,
    centered_curve_from_episode,
    run_internal_assertions,
)
from intervention_mlp.Utility.gripper_activity import times_in_intervals
from intervention_mlp.Utility.online_calibration import EpisodeCurve
from intervention_mlp.Utility.reproducibility import (
    env_fingerprint,
    hash_json_obj,
    hash_score_curves,
    sha256_file,
    write_json_stable,
)

EXPECTED_CURVES_HASH = "98996630e27db7c2a184c74bccbee61849da3e29ddb707cc2886355b76db794c"
DEFAULT_CURVES = (
    REPO_ROOT
    / "experiments/HiddenMLP/online_fine_tuning/online_calibrated_1frame_soft"
    / "score_curves.pt"
)
DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP"
    / "val_calibrated_1frame_soft_gripper_centered_3s_realtime"
)


def _all_curves(
    folds: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
) -> list[EpisodeCurve]:
    return [curve for _, val, test in folds for curve in (*val, *test)]


def build_centered_folds(
    folds: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    *,
    source_dir: Path,
    epsilon: float,
    pre_sec: float,
    post_sec: float,
    steps_per_sec: float,
) -> tuple[
    list[tuple[str, list[CausalCenteredCurve], list[CausalCenteredCurve]]],
    dict[str, dict[str, Any]],
]:
    """Wrap every fold-specific frozen curve with the same episode movement log."""
    log_inputs: dict[str, dict[str, Any]] = {}

    def wrap(curve: EpisodeCurve) -> CausalCenteredCurve:
        log_path = source_dir / curve.name / "log.json"
        if not log_path.is_file():
            raise FileNotFoundError(f"missing source log: {log_path}")
        wrapped = centered_curve_from_episode(
            curve,
            log_path,
            epsilon=epsilon,
            pre_sec=pre_sec,
            post_sec=post_sec,
            steps_per_sec=steps_per_sec,
        )
        end = float(curve.times[-1] + curve.window_sec)
        prior = log_inputs.get(curve.name)
        record = {
            "path": str(log_path),
            "sha256": sha256_file(log_path),
            "score_timeline_end_sec": end,
        }
        if prior is not None and prior != record:
            raise AssertionError(f"inconsistent source metadata for {curve.name}")
        log_inputs[curve.name] = record
        return wrapped

    centered = [
        (label, [wrap(curve) for curve in val], [wrap(curve) for curve in test])
        for label, val, test in folds
    ]
    return centered, log_inputs


def enrich_episode_rows(
    results: dict[str, dict[str, Any]],
    centered_folds: list[
        tuple[str, list[CausalCenteredCurve], list[CausalCenteredCurve]]
    ],
) -> dict[str, Any]:
    """Attach gate diagnostics and prove effective times are causal outputs."""
    test_curves = {
        curve.name: curve for _, _, curves in centered_folds for curve in curves
    }
    effective_count = raw_count = 0
    raw_differs = 0
    for result in results.values():
        for row in result["episodes"]:
            curve = test_curves[row["episode"]]
            threshold = float(row["threshold"])
            effective = curve.first_positive(threshold)
            raw = curve.raw_gated_first_positive(threshold)
            if row["model_first_sec"] != effective:
                raise AssertionError(f"{curve.name}: evaluator did not use causal time")
            row["effective_model_first_sec"] = effective
            row["raw_gated_first_sec"] = raw
            row["raw_gated_diagnostic_only"] = True
            row["movement_times_sec"] = curve.movement_times_sec
            row["centered_visibility_intervals_sec"] = [
                [start, end] for start, end in curve.centered_intervals_sec
            ]
            # Backward-compatible alias consumed by the shared renderer.
            row["gate_intervals_sec"] = row["centered_visibility_intervals_sec"]
            inside = (
                effective is None
                or bool(
                    times_in_intervals(
                        np.asarray([effective]), curve.centered_intervals_sec
                    )[0]
                )
            )
            row["effective_time_causally_valid"] = inside
            if not inside:
                raise AssertionError(f"{curve.name}: invalid effective time {effective}")
            effective_count += int(effective is not None)
            raw_count += int(raw is not None)
            raw_differs += int(raw != effective)
    return {
        "passed": True,
        "effective_times_checked": effective_count,
        "raw_diagnostic_times_reported": raw_count,
        "raw_effective_differences": raw_differs,
        "raw_times_used_for_labels": False,
    }


def gate_summary(
    folds: list[tuple[str, list[CausalCenteredCurve], list[CausalCenteredCurve]]],
) -> dict[str, Any]:
    unique: dict[str, CausalCenteredCurve] = {}
    for _, val, test in folds:
        for curve in (*val, *test):
            unique.setdefault(curve.name, curve)
    active = total = intervals = empty = movements = 0
    for curve in unique.values():
        score_times = curve.times + curve.window_sec
        active += int(times_in_intervals(score_times, curve.centered_intervals_sec).sum())
        total += len(score_times)
        intervals += len(curve.centered_intervals_sec)
        empty += int(not curve.centered_intervals_sec)
        movements += len(curve.movement_times_sec)
    return {
        "unique_episodes": len(unique),
        "qualifying_movements": movements,
        "episodes_with_no_visibility_interval": empty,
        "merged_centered_interval_count": intervals,
        "visible_score_samples": active,
        "total_score_samples": total,
        "visible_score_sample_fraction": active / max(total, 1),
    }


def write_per_task(out: Path, primary: dict[str, Any]) -> None:
    fields = [
        "task", "n", "threshold", "TP", "FP", "FN", "TN",
        "accuracy", "precision", "recall", "F1",
    ]
    rows = [
        {
            "task": row["task"],
            "n": row["n"],
            "threshold": row["threshold"],
            "TP": row["TP"],
            "FP": row["FP"],
            "FN": row["FN"],
            "TN": row["TN"],
            "accuracy": row["accuracy"],
            "precision": row["precision"],
            "recall": row["recall"],
            "F1": row["f1"],
        }
        for row in primary["per_task"]
    ]
    with (out / "per_task_accuracy_f1.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json_stable(out / "per_task_accuracy_f1.json", rows)


def render_readme(core: dict[str, Any], command: str, output: Path) -> str:
    headline = core["headline"]
    thresholds = "  ".join(
        f"{fold}={value:.2f}" for fold, value in headline["thresholds"].items()
    )
    return f"""# Validation-calibrated HiddenMLP — causal centered 3 s gate

This experiment reuses the exact frozen 1-frame soft-label HiddenMLP score curves;
no model is retrained. Validation calibration and held-out classification both
use the same chronological causal gate simulation.

## Protocol

At 3 FPS, movement qualifies when
`max(abs(delta g6), abs(delta g7)) >= 0.005` m. A movement at `t` exposes the
centered score window `[t-1.5 s, t+1.5 s]` (clamped to the score timeline), but
causal action is simulated online: a lookback crossing becomes actionable at
`t`, while a score crossing during an already-open gate keeps its own timestamp.
Later movements refresh or reopen the gate. Empty/no-crossing gates yield
`model_first_sec=None`. Human timestamps remain full-video labels.

`raw_gated_first_sec` is the non-causal first crossing over the union of centered
windows. It is diagnostic only and is never used for threshold calibration,
labels, categories, or metrics.

## Reproduce

```bash
{command}
```

## Headline result

At k=±1 s with validation accuracy: TP={headline['TP']}, FP={headline['FP']},
FN={headline['FN']}, TN={headline['TN']}, n={headline['n']};
accuracy={headline['accuracy']:.10f}, precision={headline['precision']:.10f},
recall={headline['recall']:.10f}, F1={headline['f1']:.10f}.

Frozen thresholds:

```
{thresholds}
```

## Front-view reviews

```bash
cd {REPO_ROOT} && python -m intervention_mlp.Utility.render_gated_hidden_reviews --experiment-dir {output} --viewpoint frontview
```

The overlays display disabled/zero scores outside centered visibility, causal
`PRED` in red, and `RAW GATED (diagnostic; not used)` in magenta.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--pre-sec", type=float, default=1.5)
    parser.add_argument("--post-sec", type=float, default=1.5)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--thr-step", type=float, default=0.02)
    parser.add_argument(
        "--expect-curves-sha256", default=EXPECTED_CURVES_HASH
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()

    run_internal_assertions()
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)
    cache = torch.load(args.curves, weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    if curves_hash != args.expect_curves_sha256:
        raise AssertionError(
            f"score curve hash {curves_hash} != expected {args.expect_curves_sha256}"
        )
    folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    centered_folds, log_inputs = build_centered_folds(
        folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        pre_sec=args.pre_sec,
        post_sec=args.post_sec,
        steps_per_sec=args.steps_per_sec,
    )
    results: dict[str, dict[str, Any]] = {}
    for k in args.ks:
        for objective in OBJECTIVES:
            result = evaluate_frozen(
                centered_folds, thresholds, k=k, objective=objective
            )
            results[f"k{k:g}_{objective}"] = result
            pooled = result["pooled"]
            print(
                f"k=±{k:g} {objective}: acc={pooled['accuracy']:.4f} "
                f"F1={pooled['f1']:.4f} TP={pooled['TP']} FP={pooled['FP']} "
                f"FN={pooled['FN']} TN={pooled['TN']}"
            )
    causal_check = enrich_episode_rows(results, centered_folds)
    primary = results[f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
    sweeps = {
        f"k{k:g}": validation_sweep_table(centered_folds, thresholds, k=k)
        for k in args.ks
    }
    log_hash = hash_json_obj(log_inputs)
    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_val_calibrated_centered_realtime_repro "
        f"--output-dir {args.output_dir} --epsilon {args.epsilon:g} "
        f"--pre-sec {args.pre_sec:g} --post-sec {args.post_sec:g} "
        f"--expect-curves-sha256 {curves_hash}"
    )
    core: dict[str, Any] = {
        "protocol": {
            "method": "frozen validation-calibrated causal centered gripper gate",
            "threshold_rule": (
                "per fold, choose threshold on validation using effective causal "
                "model times; freeze and apply identically to held-out task"
            ),
            "human_timestamps": "full-video labels",
            "gate": {
                "sampling_fps": args.steps_per_sec,
                "epsilon_m": args.epsilon,
                "pre_sec": args.pre_sec,
                "post_sec": args.post_sec,
                "centered_window_sec": "inclusive [t-pre_sec, t+post_sec], clamped",
                "movement_definition": (
                    "max(abs(delta g6), abs(delta g7)) >= epsilon"
                ),
                "causal_simulation": (
                    "movement reveals/checks lookback through current t and maps "
                    "historical crossings to t; current crossings while open retain "
                    "their timestamp; refresh and later reopen are chronological"
                ),
                "empty_gate_behavior": "model_first_sec=None",
            },
            "raw_gated_diagnostic": {
                "definition": (
                    "first threshold crossing over union of centered visibility intervals"
                ),
                "used_for_calibration": False,
                "used_for_labels_categories_or_metrics": False,
            },
            "threshold_grid": {
                "start": 0.0, "stop": 1.0, "step": args.thr_step, "n": len(thresholds)
            },
            "tolerances_k_sec": list(args.ks),
            "objectives": list(OBJECTIVES),
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": sha256_file(args.curves),
            "model_config": cache.get("config"),
            "window_sec": cache.get("window_sec"),
            "source_log_dir": str(args.source_dir),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": log_hash,
            "num_folds": len(folds),
            "num_heldout_episodes": sum(len(test) for _, _, test in folds),
            "num_validation_episodes": sum(len(val) for _, val, _ in folds),
        },
        "gate_summary": gate_summary(centered_folds),
        "checks": {
            "internal_causal_assertions": "passed",
            "causal_episode_validation": causal_check,
        },
        "headline": {
            "k": PARITY_K,
            "objective": PARITY_OBJECTIVE,
            **primary["pooled"],
            "thresholds": primary["thresholds"],
        },
        "results": {
            key: {field: value for field, value in result.items() if field != "episodes"}
            for key, result in results.items()
        },
        "validation_sweeps": sweeps,
        "per_episode": {key: result["episodes"] for key, result in results.items()},
        "episode_centered_gates": {
            curve.name: {
                "movement_times_sec": curve.movement_times_sec,
                "centered_visibility_intervals_sec": [
                    [start, end] for start, end in curve.centered_intervals_sec
                ],
            }
            for _, _, test in centered_folds
            for curve in test
        },
    }
    core_hash = hash_json_obj(core)
    out = args.output_dir
    if args.verify:
        prior = json.loads((out / "results.json").read_text(encoding="utf-8"))
        prior_hash = hash_json_obj(
            {key: value for key, value in prior.items() if key != "_meta"}
        )
        match = prior_hash == core_hash
        print(f"verify: {'MATCH' if match else 'DIFFER'} ({core_hash})")
        return 0 if match else 3

    out.mkdir(parents=True, exist_ok=True)
    core["_meta"] = {"content_sha256": core_hash}
    results_hash = write_json_stable(out / "results.json", core)
    write_per_task(out, primary)
    manifest: dict[str, Any] = {
        "experiment": "hidden_mlp_val_calibrated_centered_3s_realtime",
        "reproduce": {
            "command": command,
            "verify": f"{command} --verify",
        },
        "protocol": core["protocol"],
        "inputs": {
            **core["inputs"],
            "source_logs": log_inputs,
        },
        "outputs": {
            "results.json": results_hash,
            "results_content_sha256_excluding_meta": core_hash,
            "per_task_accuracy_f1.csv": sha256_file(out / "per_task_accuracy_f1.csv"),
            "per_task_accuracy_f1.json": sha256_file(out / "per_task_accuracy_f1.json"),
        },
        "checks": core["checks"],
        "environment": env_fingerprint(),
        "determinism_notes": [
            "No training and no random numbers are used.",
            "Frozen curves are pinned by content SHA-256.",
            "Raw gated crossings are stored for diagnostics only.",
        ],
    }
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_stable(out / "repro_manifest.json", manifest)
    (out / "README.md").write_text(
        render_readme(core, command, out), encoding="utf-8"
    )
    plot_confusion(
        primary,
        out / "episode_confusion_matrix.png",
        title="Causal centered gate\npooled held-out (k=±1s, objective=accuracy)",
    )
    plot_per_task(primary, out / "per_task_metrics.png", k=PARITY_K)
    plot_threshold_sweep(
        sweeps["k1"], thresholds, primary, out / "val_threshold_sweep.png", k=1.0
    )
    for k in args.ks:
        if k == PARITY_K:
            continue
        plot_confusion(
            results[f"k{k:g}_{PARITY_OBJECTIVE}"],
            out / f"episode_confusion_matrix_k{k:g}s.png",
            title=f"Causal centered gate\npooled held-out (k=±{k:g}s)",
        )
    print(f"Wrote artifacts -> {out}")
    print(f"results content sha256: {core_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
