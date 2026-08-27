#!/usr/bin/env python3
"""Deterministic gripper-gated validation-calibrated HiddenMLP evaluation.

This performs no training. It reads the frozen score curves used by
``run_hidden_val_calibrated_repro``, builds activity gates from each episode's
``log.json``, applies those gates before validation threshold selection, then
evaluates each held-out task with its fold's frozen gated-validation threshold.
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
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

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
from intervention_mlp.Utility.gripper_activity import (
    gate_episode_curve,
    load_episode_gate,
    run_internal_assertions,
    times_in_intervals,
)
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
    / "experiments"
    / "HiddenMLP"
    / "online_fine_tuning"
    / "online_calibrated_1frame_soft"
    / "score_curves.pt"
)
DEFAULT_SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "val_calibrated_1frame_soft_gripper_active_3s"
)


def _all_curves(
    folds: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
) -> list[EpisodeCurve]:
    return [curve for _, val, test in folds for curve in (*val, *test)]


def build_gated_folds(
    folds: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    *,
    source_dir: Path,
    epsilon: float,
    tail_sec: float,
    steps_per_sec: float,
) -> tuple[
    list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    dict[str, list[tuple[float, float]]],
    dict[str, dict[str, Any]],
]:
    """Load one gate per episode and apply it to every fold-specific curve."""
    ends: dict[str, float] = {}
    for curve in _all_curves(folds):
        end = float(curve.times[-1] + curve.window_sec)
        if curve.name in ends and not np.isclose(ends[curve.name], end, atol=1e-9):
            raise ValueError(
                f"inconsistent score timeline end for {curve.name}: "
                f"{ends[curve.name]} vs {end}"
            )
        ends[curve.name] = end

    gates: dict[str, list[tuple[float, float]]] = {}
    log_inputs: dict[str, dict[str, Any]] = {}
    for name in sorted(ends):
        log_path = source_dir / name / "log.json"
        if not log_path.is_file():
            raise FileNotFoundError(f"missing source log for {name}: {log_path}")
        gates[name] = load_episode_gate(
            log_path,
            episode_end_sec=ends[name],
            epsilon=epsilon,
            tail_sec=tail_sec,
            steps_per_sec=steps_per_sec,
        )
        log_inputs[name] = {
            "path": str(log_path),
            "sha256": sha256_file(log_path),
            "score_timeline_end_sec": ends[name],
        }

    gated: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]] = []
    for label, val, test in folds:
        gated.append(
            (
                label,
                [gate_episode_curve(curve, gates[curve.name]) for curve in val],
                [gate_episode_curve(curve, gates[curve.name]) for curve in test],
            )
        )
    return gated, gates, log_inputs


def enrich_and_verify_episode_rows(
    results: dict[str, dict[str, Any]],
    gates: dict[str, list[tuple[float, float]]],
) -> dict[str, int]:
    """Attach intervals and prove every reported model time is gated."""
    reported = 0
    for result in results.values():
        for row in result["episodes"]:
            intervals = gates[row["episode"]]
            row["gate_intervals_sec"] = [[a, b] for a, b in intervals]
            model_t = row["model_first_sec"]
            if model_t is None:
                continue
            reported += 1
            inside = bool(times_in_intervals(np.asarray([model_t]), intervals)[0])
            row["model_time_inside_gate"] = inside
            if not inside:
                raise AssertionError(
                    f"{row['episode']} model time {model_t} lies outside {intervals}"
                )
    return {"reported_model_times": reported, "outside_gate": 0}


def gate_summary(
    folds: list[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    gates: dict[str, list[tuple[float, float]]],
) -> dict[str, Any]:
    """Coverage summary over unique validation and held-out episodes."""
    curves: dict[str, EpisodeCurve] = {}
    for curve in _all_curves(folds):
        curves.setdefault(curve.name, curve)
    active_samples = total_samples = zero_interval = 0
    interval_count = 0
    for name, curve in curves.items():
        intervals = gates[name]
        mask = times_in_intervals(curve.times + curve.window_sec, intervals)
        active_samples += int(mask.sum())
        total_samples += len(mask)
        interval_count += len(intervals)
        zero_interval += int(not intervals)
    return {
        "unique_episodes": len(curves),
        "episodes_with_no_active_interval": zero_interval,
        "merged_interval_count": interval_count,
        "active_score_samples": active_samples,
        "total_score_samples": total_samples,
        "active_score_sample_fraction": active_samples / max(total_samples, 1),
    }


def full_gate_sanity(curves: list[EpisodeCurve], thresholds: np.ndarray) -> dict[str, Any]:
    """Check representative curves against baseline first-crossing behavior."""
    checked = 0
    for curve in curves[:20]:
        full = gate_episode_curve(
            curve,
            [(float(curve.times[0] + curve.window_sec), curve.duration_sec + curve.window_sec)],
        )
        for threshold in thresholds:
            if full.first_positive(float(threshold)) != curve.first_positive(float(threshold)):
                raise AssertionError(f"full-video gate changed crossing for {curve.name}")
            checked += 1
    return {
        "passed": True,
        "representative_curves": min(20, len(curves)),
        "threshold_queries": checked,
    }


def render_readme(core: dict[str, Any], command: str, output_dir: Path) -> str:
    headline = core["headline"]
    tail_sec = float(core["protocol"]["gate"]["tail_sec"])
    thresholds = "  ".join(
        f"{fold}={theta:.2f}" for fold, theta in headline["thresholds"].items()
    )
    return f"""# Validation-calibrated HiddenMLP — gripper-active {tail_sec:g} s gate

Deterministic evaluation of the frozen 1-frame soft-label HiddenMLP curves. No
model is retrained. For each leave-one-task-out fold, the gripper gate is applied
to validation curves before threshold sweeping; the selected threshold is then
frozen and applied to the held-out task through the same gate.

## Exact gate rule

`log.json` robot-state dimensions 6 and 7 are sampled at 3 FPS. Sample `i`
qualifies when `max(abs(g6[i]-g6[i-1]), abs(g7[i]-g7[i-1])) >= 0.005` meters.
The inclusive gate opens at sample `i`'s timestamp and remains open through {tail_sec:g}
seconds after the latest qualifying movement. Movement at the deadline refreshes
the interval; touching/overlapping intervals merge. Ends are clamped to the last
score timestamp available for that episode. Scores outside all intervals are
ignored, with no ungated fallback. Human timestamps remain full-video labels.

## Reproduce

```bash
{command}
```

Inputs are the frozen score curves with content SHA-256
`{core['inputs']['score_curves_content_sha256']}` and episode logs under
`{core['inputs']['source_log_dir']}`.

## Headline result

At k=±1 s with validation accuracy as the threshold objective:
TP={headline['TP']}, FP={headline['FP']}, FN={headline['FN']},
TN={headline['TN']}, n={headline['n']}; accuracy={headline['accuracy']:.10f},
precision={headline['precision']:.10f}, recall={headline['recall']:.10f},
F1={headline['f1']:.10f}.

Frozen per-fold thresholds:

```
{thresholds}
```

See `results.json` for every tolerance/objective, validation sweep, gate interval,
and per-episode detection; `repro_manifest.json` records input hashes and checks.
Headline per-task values copied from `results.json` are also available in
`per_task_accuracy_f1.csv` and matching JSON.

## Gated front-view reviews

```bash
cd {REPO_ROOT} && python -m intervention_mlp.Utility.render_gated_hidden_reviews --experiment-dir {output_dir} --viewpoint frontview
```

The reusable renderer uses the stored `k1_accuracy` classifications, model
times, per-fold thresholds, and episode gates. Out-of-gate scores are displayed
as zero and the HUD explicitly says `GATE = DISABLED`; they cannot trigger.
"""


def write_per_task_accuracy_f1(out: Path, primary: dict[str, Any]) -> None:
    """Export headline per-task metrics without changing evaluation semantics."""
    fields = [
        "task",
        "n",
        "threshold",
        "TP",
        "FP",
        "FN",
        "TN",
        "accuracy",
        "precision",
        "recall",
        "F1",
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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--ks", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    parser.add_argument("--thr-step", type=float, default=0.02)
    parser.add_argument(
        "--expect-curves-sha256", type=str, default=EXPECTED_CURVES_HASH
    )
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Recompute and compare with results.json without writing.",
    )
    args = parser.parse_args()

    run_internal_assertions()
    thresholds = np.round(np.arange(0.0, 1.0 + 1e-9, args.thr_step), 6)
    if not args.curves.is_file():
        print(f"ERROR: score curves not found: {args.curves}", file=sys.stderr)
        return 2
    cache = torch.load(args.curves, weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    curves_file_hash = sha256_file(args.curves)
    if curves_hash != args.expect_curves_sha256:
        print(
            f"ERROR: expected curve content hash {args.expect_curves_sha256}, "
            f"got {curves_hash}",
            file=sys.stderr,
        )
        return 2

    folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    sanity = full_gate_sanity(_all_curves(folds), thresholds)
    gated_folds, gates, log_inputs = build_gated_folds(
        folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    coverage = gate_summary(folds, gates)
    log_set_hash = hash_json_obj(log_inputs)

    results: dict[str, dict[str, Any]] = {}
    for k in args.ks:
        for objective in OBJECTIVES:
            result = evaluate_frozen(
                gated_folds, thresholds, k=k, objective=objective
            )
            results[f"k{k:g}_{objective}"] = result
            pooled = result["pooled"]
            print(
                f"k=±{k:<4g} objective={objective:<8s} "
                f"acc={pooled['accuracy']:.4f} F1={pooled['f1']:.4f} "
                f"(TP={pooled['TP']} FP={pooled['FP']} "
                f"FN={pooled['FN']} TN={pooled['TN']})"
            )

    timing_check = enrich_and_verify_episode_rows(results, gates)
    primary = results[f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
    sweeps = {
        f"k{k:g}": validation_sweep_table(gated_folds, thresholds, k=k)
        for k in args.ks
    }
    n_test = sum(len(test) for _, _, test in folds)
    n_val = sum(len(val) for _, val, _ in folds)
    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro "
        f"--output-dir {args.output_dir} --epsilon {args.epsilon:g} "
        f"--tail-sec {args.tail_sec:g} "
        f"--expect-curves-sha256 {curves_hash}"
    )

    core: dict[str, Any] = {
        "protocol": {
            "method": (
                "frozen validation-calibrated threshold, leave-one-task-out, "
                "gripper-activity gated"
            ),
            "threshold_rule": (
                "per fold, apply the gate to validation score curves, choose θ "
                "maximizing the objective, freeze θ, and apply it to the held-out "
                "task through the same gate"
            ),
            "scoring": (
                "full-video human labels; model scores outside all gate intervals "
                "are ignored and cannot trigger; no ungated fallback"
            ),
            "gate": {
                "source": "each episode's log.json robot_state dimensions 6 and 7",
                "sampling_fps": args.steps_per_sec,
                "epsilon_m": args.epsilon,
                "tail_sec": args.tail_sec,
                "movement_definition": (
                    "at sample i, max(abs(g6[i]-g6[i-1]), "
                    "abs(g7[i]-g7[i-1])) >= epsilon"
                ),
                "interval_semantics": (
                    "inclusive [start, end]; start is qualifying sample i's "
                    f"timestamp; end is {args.tail_sec:g} s after latest "
                    "qualifying movement; "
                    "movement at/touching the deadline refreshes the same interval; "
                    "touching/overlapping intervals merge; first sample cannot qualify"
                ),
                "clamping": (
                    "interval ends are clamped to the episode's last available "
                    "score timestamp; movements after that timestamp are discarded"
                ),
                "empty_gate_behavior": (
                    "model_first_sec=None; intervened episode is FN and "
                    "non-intervened episode is TN"
                ),
            },
            "threshold_grid": {
                "start": 0.0,
                "stop": 1.0,
                "step": args.thr_step,
                "n": len(thresholds),
            },
            "tolerances_k_sec": list(args.ks),
            "objectives": list(OBJECTIVES),
            "ungated_parity": (
                "not enforced because gripper gating intentionally changes "
                "validation thresholds and held-out detections"
            ),
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": curves_file_hash,
            "model_config": cache.get("config"),
            "window_sec": cache.get("window_sec"),
            "source_log_dir": str(args.source_dir),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": log_set_hash,
            "num_folds": len(folds),
            "num_heldout_episodes": n_test,
            "num_validation_episodes": n_val,
        },
        "gate_summary": coverage,
        "checks": {
            "internal_gate_assertions": "passed",
            "full_video_gate_equivalence": sanity,
            "reported_model_times_inside_gate": timing_check,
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
        "episode_gates": {
            name: [[start, end] for start, end in intervals]
            for name, intervals in sorted(gates.items())
        },
    }
    core_hash = hash_json_obj(core)
    out: Path = args.output_dir

    if args.verify:
        prior_path = out / "results.json"
        if not prior_path.is_file():
            print(f"ERROR: nothing to verify: {prior_path}", file=sys.stderr)
            return 2
        prior = json.loads(prior_path.read_text(encoding="utf-8"))
        prior_hash = hash_json_obj(
            {key: value for key, value in prior.items() if key != "_meta"}
        )
        match = prior_hash == core_hash
        print(f"verify: {'MATCH' if match else 'DIFFER'} ({core_hash})")
        return 0 if match else 3

    out.mkdir(parents=True, exist_ok=True)
    core["_meta"] = {"content_sha256": core_hash}
    results_hash = write_json_stable(out / "results.json", core)
    write_per_task_accuracy_f1(out, primary)
    experiment_slug = (
        "hidden_mlp_val_calibrated_gripper_active_"
        f"{args.tail_sec:g}s"
    )
    manifest: dict[str, Any] = {
        "experiment": experiment_slug,
        "reproduce": {
            "command": command,
            "verify": (
                f"cd {REPO_ROOT} && python -m "
                "intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro "
                f"--output-dir {args.output_dir} --epsilon {args.epsilon:g} "
                f"--tail-sec {args.tail_sec:g} "
                f"--expect-curves-sha256 {curves_hash} --verify"
            ),
        },
        "inputs": {
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": curves_file_hash,
            "source_log_dir": str(args.source_dir),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": log_set_hash,
            "source_logs": log_inputs,
        },
        "outputs": {
            "results.json": results_hash,
            "results_content_sha256_excluding_meta": core_hash,
            "per_task_accuracy_f1.csv": sha256_file(
                out / "per_task_accuracy_f1.csv"
            ),
            "per_task_accuracy_f1.json": sha256_file(
                out / "per_task_accuracy_f1.json"
            ),
        },
        "checks": core["checks"],
        "environment": env_fingerprint(),
        "determinism_notes": [
            "No training and no random numbers are used.",
            "The frozen score curves are pinned by content hash.",
            "Every source log is individually hashed and the complete manifest is hashed.",
            "Ungated baseline parity is intentionally not required.",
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
        title=(
            "Gripper-gated validation calibration\n"
            f"pooled held-out (k=±{PARITY_K:g}s, objective={PARITY_OBJECTIVE})"
        ),
    )
    ungated_results = json.loads(
        (
            REPO_ROOT
            / "experiments"
            / "HiddenMLP"
            / "val_calibrated_1frame_soft"
            / "results.json"
        ).read_text(encoding="utf-8")
    )
    ungated_pooled = ungated_results["results"][
        f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"
    ]["pooled"]
    plot_per_task(
        primary,
        out / "per_task_metrics.png",
        k=PARITY_K,
        baseline_pooled=ungated_pooled,
    )
    plot_threshold_sweep(
        sweeps[f"k{PARITY_K:g}"],
        thresholds,
        primary,
        out / "val_threshold_sweep.png",
        k=PARITY_K,
    )
    for k in args.ks:
        if k == PARITY_K:
            continue
        plot_confusion(
            results[f"k{k:g}_{PARITY_OBJECTIVE}"],
            out / f"episode_confusion_matrix_k{k:g}s.png",
            title=(
                "Gripper-gated validation calibration\n"
                f"pooled held-out (k=±{k:g}s, objective={PARITY_OBJECTIVE})"
            ),
        )

    print(f"Wrote artifacts -> {out}")
    print(f"results content sha256: {core_hash}")
    print(f"source log manifest sha256: {log_set_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
