#!/usr/bin/env python3
"""Oracle (test-swept) gate-relative exponential-threshold HiddenMLP evaluation.

DIAGNOSTIC UPPER BOUND — NOT AN HONEST RESULT.  The deterministic search from
the gate-relative (additive) exponential experiment is run directly on each
fold's HELD-OUT TEST episodes, and the selected parameters are evaluated on
those same episodes.  This intentionally leaks the test labels into parameter
selection: the pooled metrics are the theoretical maximum this threshold
family (per-task ``theta(t) = c + a*exp(-b*(t - gate_start))`` through the
active-3s gripper gates) can reach under the deterministic search grid.
Everything else — curves, gates, detection rule, search procedure — is
identical to the honest validation-calibrated additive experiment.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.run_hidden_online_calibrated import curves_from_json
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential import (
    BROAD_A_STEP,
    BROAD_B,
    BROAD_C_STEP,
    CONSTANT_STEP,
    LOCAL_AC_STEPS,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    DEFAULT_CURVES,
    DEFAULT_SOURCE,
    THRESHOLD_TYPE,
    build_geometry_map,
    first_crossing,
    internal_assertions,
    params_record,
    plot_per_task_metrics,
    search_params,
    theta_at,
    write_per_task,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_repro import (
    EXPECTED_CURVES_HASH,
    build_gated_folds,
    full_gate_sanity,
    gate_summary,
)
from intervention_mlp.Model.run_hidden_val_calibrated_repro import (
    OBJECTIVES,
    PARITY_K,
    PARITY_OBJECTIVE,
    plot_confusion,
)
from intervention_mlp.Utility.gripper_activity import (
    run_internal_assertions,
    times_in_intervals,
)
from intervention_mlp.Utility.online_calibration import (
    EpisodeCurve,
    counts_to_metrics,
    fp_subtype,
)
from intervention_mlp.Utility.reproducibility import (
    PNG_STABLE_METADATA,
    env_fingerprint,
    hash_json_obj,
    hash_score_curves,
    sha256_file,
    write_json_stable,
)

DEFAULT_HONEST = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "oracle_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)

GateGeometry = tuple[np.ndarray, np.ndarray, np.ndarray]


def evaluate_oracle(
    folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    gates: dict[str, list[tuple[float, float]]],
    geometry: dict[str, GateGeometry],
    *,
    k: float,
    objective: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Search each fold's parameters ON its held-out test episodes (oracle)."""
    pooled = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
    pooled_fp = {
        "tp": 0,
        "fn": 0,
        "tn": 0,
        "fp_no_human": 0,
        "fp_early": 0,
        "fp_late": 0,
    }
    per_task: list[dict[str, Any]] = []
    episodes: list[dict[str, Any]] = []
    search_records: dict[str, Any] = {}
    for label, _validation, test in folds:
        test_names = {ep.name for ep in test}
        best, search = search_params(test, geometry, k=k, objective=objective)
        params = tuple(best["params"])
        search["search_episode_count"] = len(test)
        search["search_episode_names_sha256"] = hash_json_obj(sorted(test_names))
        search["held_out_used_in_search"] = True
        search["oracle"] = True
        search_records[label] = search
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        subtypes = {key: 0 for key in pooled_fp}
        for episode in test:
            ep_geometry = geometry[episode.name]
            model_t, theta_detection, score_detection, hit_index = first_crossing(
                episode, ep_geometry, params
            )
            subtype = fp_subtype(
                human_t=episode.human_first_sec, model_t=model_t, k=k
            )
            cell = "fp" if subtype.startswith("fp") else subtype
            counts[cell] += 1
            subtypes[subtype] += 1
            intervals = gates[episode.name]
            if model_t is not None:
                assert bool(times_in_intervals(np.asarray([model_t]), intervals)[0])
                _, rel, enabled = ep_geometry
                assert hit_index is not None and enabled[hit_index]
                thresholds = theta_at(rel, params)
                assert episode.scores[hit_index] >= thresholds[hit_index]
                assert not np.any(
                    enabled[:hit_index]
                    & (episode.scores[:hit_index] >= thresholds[:hit_index])
                )
            episodes.append(
                {
                    "episode": episode.name,
                    "fold": label,
                    "task": episode.task,
                    "threshold_type": THRESHOLD_TYPE,
                    "threshold_params": params_record(params),
                    "threshold": theta_detection,
                    "theta_at_detection": theta_detection,
                    "score_at_detection": score_detection,
                    "detection_sample_index": hit_index,
                    "human_first_sec": episode.human_first_sec,
                    "model_first_sec": model_t,
                    "gate_intervals_sec": [[a, b] for a, b in intervals],
                    "model_time_inside_gate": model_t is None or True,
                    "earliest_in_gate_crossing_verified": True,
                    "label": cell.upper(),
                    "subtype": subtype,
                    "correct": cell in ("tp", "tn"),
                }
            )
        # The search maximized this objective on these very episodes, so the
        # realized counts must reproduce the search's selected row exactly.
        realized = counts_to_metrics(counts)
        assert realized[objective] == best[objective], (
            f"{label}: realized {objective} {realized[objective]} != "
            f"search {best[objective]}"
        )
        for key in pooled:
            pooled[key] += counts[key]
        for key in pooled_fp:
            pooled_fp[key] += subtypes[key]
        per_task.append(
            {
                "fold": label,
                "task": int(label.removeprefix("task")),
                "num_episodes": len(test),
                "threshold_type": THRESHOLD_TYPE,
                "threshold_params": params_record(params),
                "mean_fit_theta": best["mean_theta"],
                "oracle_fit_score": best[objective],
                "fit_metrics": {
                    "accuracy": best["accuracy"],
                    "f1": best["f1"],
                },
                "fp_split": subtypes,
                **realized,
            }
        )
    result = {
        "objective": objective,
        "k": k,
        "pooled": counts_to_metrics(pooled),
        "pooled_fp_split": pooled_fp,
        "per_task": per_task,
        "parameters": {
            row["fold"]: row["threshold_params"] for row in per_task
        },
        "episodes": episodes,
    }
    return result, search_records


def plot_theta_curves(primary: dict[str, Any], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    t = np.linspace(0, 15, 500)
    for row in primary["per_task"]:
        p = row["threshold_params"]
        ax.plot(t, theta_at(t, (p["a"], p["b"], p["c"])), label=row["fold"])
    ax.set(xlabel="time since gate start (s)", ylabel="theta(t)", ylim=(0, 1.02))
    ax.grid(alpha=0.25)
    ax.legend(ncol=5, fontsize=8)
    ax.set_title(
        "Oracle test-swept gate-relative exponential thresholds (k=±1s, accuracy)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def render_readme(core: dict[str, Any], command: str) -> str:
    headline = core["headline"]
    comparison = core["honest_additive_comparison"]
    params = "\n".join(
        f"- {fold}: a={p['a']:.4g}, b={p['b']:.4g}, c={p['c']:.4g}"
        for fold, p in headline["parameters"].items()
    )
    per_fold = "\n".join(
        f"- {row['fold']}: honest={row['honest_accuracy']:.4f} "
        f"oracle={row['oracle_accuracy']:.4f} (delta={row['delta']:+.4f})"
        for row in comparison["per_fold_accuracy"]
    )
    return f"""# HiddenMLP active-3s additive exponential threshold — TEST ORACLE

**Diagnostic upper bound, not an honest result.** The deterministic search of
the gate-relative (additive) exponential experiment is run directly on each
fold's held-out test episodes, and evaluated on those same episodes. Test
labels intentionally leak into parameter selection; the pooled metrics are the
theoretical maximum this threshold family can reach on this data under the
deterministic search grid (a finer/continuous search could only nudge them
higher). Curves, active-3s gripper gates, the detection rule
`theta(t) = c + a*exp(-b*(t - gate_start))`, and the search procedure are
identical to the honest experiment.

## Reproduce

```bash
{command}
```

## Deterministic search (same as honest experiment)

Broad grid: a,c steps 0.1 subject to a+c<=1; b={list(BROAD_B)}. Exact constant
thresholds 0..1 step 0.02 are included as (a=0,b=0,c=threshold). Two local
refinement rounds use a/c steps 0.02 then 0.01 and deterministic neighboring
decay rates. Per fold the search set is the HELD-OUT TEST episodes (oracle).

## Oracle headline (k=±1s, accuracy objective)

TP={headline['TP']}, FP={headline['FP']}, FN={headline['FN']}, TN={headline['TN']},
accuracy={headline['accuracy']:.10f}, F1={headline['f1']:.10f}.

Honest validation-calibrated additive result
(`{comparison['honest_dir']}`):
accuracy={comparison['honest']['accuracy']:.10f}, F1={comparison['honest']['f1']:.10f}.
Oracle-vs-honest gap: accuracy {comparison['deltas']['accuracy']:+.10f},
F1 {comparison['deltas']['f1']:+.10f}.

## Per-fold accuracy (k=±1s)

{per_fold}

## Oracle-selected fold parameters

{params}

`results.json` contains all k=.5/1/2 accuracy/F1 objectives, search records,
and per-episode diagnostics. `repro_manifest.json` records hashes and checks.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--honest-dir", type=Path, default=DEFAULT_HONEST)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--epsilon", type=float, default=0.005)
    parser.add_argument("--tail-sec", type=float, default=3.0)
    parser.add_argument("--steps-per-sec", type=float, default=3.0)
    parser.add_argument("--ks", nargs="+", type=float, default=[0.5, 1.0, 2.0])
    parser.add_argument("--expect-curves-sha256", default=EXPECTED_CURVES_HASH)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.epsilon != 0.005 or args.tail_sec != 3.0:
        raise ValueError("this experiment requires epsilon=0.005 and tail-sec=3.0")
    run_internal_assertions()
    cache = torch.load(args.curves, weights_only=False)
    curves_hash = hash_score_curves(cache["folds"])
    if curves_hash != args.expect_curves_sha256:
        raise ValueError(f"score curve hash mismatch: {curves_hash}")
    folds = [
        (
            f"task{fold['held_out_task']}",
            curves_from_json(fold["val"]),
            curves_from_json(fold["test"]),
        )
        for fold in cache["folds"]
    ]
    gated_folds, gates, log_inputs = build_gated_folds(
        folds,
        source_dir=args.source_dir,
        epsilon=args.epsilon,
        tail_sec=args.tail_sec,
        steps_per_sec=args.steps_per_sec,
    )
    geometry = build_geometry_map(gated_folds, gates)
    assertions = internal_assertions(gated_folds, geometry)
    results: dict[str, Any] = {}
    searches: dict[str, Any] = {}
    for k in args.ks:
        for objective in OBJECTIVES:
            key = f"k{k:g}_{objective}"
            results[key], searches[key] = evaluate_oracle(
                gated_folds, gates, geometry, k=k, objective=objective
            )
            pooled = results[key]["pooled"]
            print(
                f"{key}: acc={pooled['accuracy']:.6f} f1={pooled['f1']:.6f} "
                f"TP={pooled['TP']} FP={pooled['FP']} FN={pooled['FN']} TN={pooled['TN']}"
            )
    primary = results[f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
    honest_path = args.honest_dir / "results.json"
    honest = json.loads(honest_path.read_text(encoding="utf-8"))
    honest_headline = honest["headline"]
    honest_per_task = {
        row["fold"]: row
        for row in honest["results"][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]["per_task"]
    }
    comparison = {
        "protocol": (
            "same frozen curves, active_3s gates, gate-relative additive rule, "
            "k=±1s, accuracy objective; oracle searches the held-out test "
            "episodes it is evaluated on"
        ),
        "honest_dir": str(args.honest_dir),
        "honest_results_sha256": sha256_file(honest_path),
        "honest": {
            key: value for key, value in honest_headline.items() if key != "parameters"
        },
        "oracle": primary["pooled"],
        "deltas": {
            metric: float(primary["pooled"][metric]) - float(honest_headline[metric])
            for metric in ("accuracy", "precision", "recall", "f1")
        },
        "count_deltas": {
            field: int(primary["pooled"][field]) - int(honest_headline[field])
            for field in ("TP", "FP", "FN", "TN")
        },
        "per_fold_accuracy": [
            {
                "fold": row["fold"],
                "honest_accuracy": float(honest_per_task[row["fold"]]["accuracy"]),
                "oracle_accuracy": float(row["accuracy"]),
                "delta": float(row["accuracy"])
                - float(honest_per_task[row["fold"]]["accuracy"]),
            }
            for row in primary["per_task"]
        ],
    }
    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_oracle_gripper_gated_exponential_additive "
        f"--output-dir {args.output_dir}"
    )
    core = {
        "protocol": {
            "method": (
                "ORACLE: test-swept gate-relative (additive) exponential threshold; "
                "diagnostic upper bound with intentional test-label leakage"
            ),
            "threshold_rule": (
                "theta(t)=c+a*exp(-b*(t-gate_start)); gate_start is the start of the "
                "gripper movement interval containing t; the exponential restarts at "
                "every gate opening"
            ),
            "oracle_note": (
                "per fold, parameters are searched on the held-out test episodes "
                "and evaluated on those same episodes; NOT comparable to honest "
                "validation-calibrated results except as an upper bound"
            ),
            "constraints": {"a": ">=0", "b": ">=0", "c": ">=0", "a_plus_c": "<=1"},
            "detection": "earliest in-gate score timestamp t with score(t)>=theta(t)",
            "human_timestamps": "full-video",
            "gate": {
                "epsilon_m": args.epsilon,
                "tail_sec": args.tail_sec,
                "sampling_fps": args.steps_per_sec,
                "interval_semantics": "opens at qualifying movement and refreshes through 3 seconds after latest change; inclusive",
                "out_of_gate": "scores set to -infinity and cannot trigger",
                "gate_relative_time": (
                    "within an interval [s, e], the threshold argument is t-s; a "
                    "refreshed (merged) interval keeps its original start s"
                ),
            },
            "search": {
                "type": "deterministic broad grid plus two local refinements",
                "search_set": "held-out test episodes (oracle)",
                "broad_a": {"start": 0, "stop": 1, "step": BROAD_A_STEP},
                "broad_c": {"start": 0, "stop": 1, "step": BROAD_C_STEP},
                "broad_b": list(BROAD_B),
                "constant_grid": {"start": 0, "stop": 1, "step": CONSTANT_STEP},
                "local_a_c_steps": list(LOCAL_AC_STEPS),
                "local_b_rule": "at b=0: [0,.005,.01,.02,.04]; otherwise [.5,.75,1,1.5,2] multipliers, clipped at 2",
                "tie_break": "objective, other metric, higher mean in-gate theta, ascending (a,b,c)",
                "optimizer": "direct non-smooth episode accuracy/F1; no randomness",
            },
            "tolerances_k_sec": list(args.ks),
            "objectives": list(OBJECTIVES),
        },
        "inputs": {
            "honest_additive_dir": str(args.honest_dir),
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": sha256_file(args.curves),
            "model_config": cache.get("config"),
            "window_sec": cache.get("window_sec"),
            "source_log_dir": str(args.source_dir),
            "source_logs_count": len(log_inputs),
            "source_logs_manifest_sha256": hash_json_obj(log_inputs),
            "num_folds": len(folds),
            "num_heldout_episodes": sum(len(test) for _, _, test in folds),
            "num_validation_episodes": sum(len(val) for _, val, _ in folds),
        },
        "gate_summary": gate_summary(folds, gates),
        "checks": {
            "internal_gate_assertions": "passed",
            "exponential_assertions": assertions,
            "full_video_gate_equivalence": full_gate_sanity(
                [ep for _, val, test in folds for ep in (*val, *test)],
                np.arange(0.0, 1.0 + 1e-9, CONSTANT_STEP),
            ),
            "held_out_used_in_search": True,
            "oracle_leakage_intentional": True,
            "realized_metrics_match_search_selection": True,
            "all_detections_inside_gate": True,
            "all_detections_satisfy_threshold": True,
            "no_earlier_in_gate_crossing": True,
        },
        "headline": {
            "k": PARITY_K,
            "objective": PARITY_OBJECTIVE,
            "oracle": True,
            **primary["pooled"],
            "parameters": primary["parameters"],
        },
        "honest_additive_comparison": comparison,
        "results": {
            key: {field: value for field, value in result.items() if field != "episodes"}
            for key, result in results.items()
        },
        "search_records": searches,
        "per_episode": {key: result["episodes"] for key, result in results.items()},
        "episode_gates": {
            name: [[a, b] for a, b in intervals] for name, intervals in sorted(gates.items())
        },
    }
    core_hash = hash_json_obj(core)
    out: Path = args.output_dir
    if args.verify:
        prior = json.loads((out / "results.json").read_text(encoding="utf-8"))
        prior_hash = hash_json_obj({k: v for k, v in prior.items() if k != "_meta"})
        print(f"verify: {'MATCH' if prior_hash == core_hash else 'DIFFER'} ({core_hash})")
        return 0 if prior_hash == core_hash else 3
    out.mkdir(parents=True, exist_ok=True)
    core["_meta"] = {"content_sha256": core_hash}
    results_hash = write_json_stable(out / "results.json", core)
    write_per_task(out, primary)
    manifest = {
        "experiment": "hidden_mlp_active_3s_exponential_threshold_additive_test_oracle",
        "reproduce": {
            "command": command,
            "verify": f"{command} --verify",
        },
        "inputs": core["inputs"],
        "outputs": {
            "results.json": results_hash,
            "results_content_sha256_excluding_meta": core_hash,
            "per_task_accuracy_f1.csv": sha256_file(out / "per_task_accuracy_f1.csv"),
            "per_task_accuracy_f1.json": sha256_file(out / "per_task_accuracy_f1.json"),
        },
        "checks": core["checks"],
        "environment": env_fingerprint(),
        "determinism_notes": [
            "No training and no random optimizer are used.",
            "Candidate generation, tie-breaking, and local refinement are ordered deterministically.",
            "The score curves, honest results, and every source log are content-hashed.",
            "Oracle leakage of test labels into the search is intentional and documented.",
        ],
    }
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_stable(out / "repro_manifest.json", manifest)
    (out / "README.md").write_text(render_readme(core, command), encoding="utf-8")
    plot_theta_curves(primary, out / "oracle_threshold_curves.png")
    plot_per_task_metrics(
        primary,
        out / "per_task_metrics.png",
        title=(
            "ORACLE (test-swept) per-task gate-relative exponential-threshold "
            "metrics (k=±1s, accuracy objective)"
        ),
    )
    for k in args.ks:
        result = results[f"k{k:g}_{PARITY_OBJECTIVE}"]
        filename = (
            "episode_confusion_matrix.png"
            if k == PARITY_K
            else f"episode_confusion_matrix_k{k:g}s.png"
        )
        plot_confusion(
            result,
            out / filename,
            title=(
                "ORACLE test-swept gate-relative exponential threshold "
                f"(k=±{k:g}s, objective=accuracy)"
            ),
        )
    print(f"Wrote artifacts -> {out}")
    print(f"results content sha256: {core_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
