#!/usr/bin/env python3
"""Hybrid motion + final-frame success VLM evaluation.

Pipeline:
  1) Start from a joint-motion timed best_sweep result.
  2) For each task, pick one non-intervened TN video as a ground-truth success
     reference; extract its final frame; exclude that video from evaluation.
  3) For remaining videos where motion did NOT intervene (FN + TN), run
     ``success_discriminator`` comparing the query final frame to that task's
     GT success frame.
  4) If VLM success=0, set model intervention time to the final-frame time.
  5) Recompute the timed confusion matrix (±tolerance) on the remaining set.

Default: plain best_sweep from ``experiments/motion/motion_discriminator_all``.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from experiment_libero10 import ConfusionCounts, _metrics_from_counts, plot_confusion_matrix
from run_joint_motion_param_sweep import (
    FP_SUBTYPE_DEFINITIONS,
    TIMED_DEFINITIONS,
    fp_subtype,
    timed_confusion_label,
)
from success_discriminator import extract_final_frame, score_video_final_frame


def _task_key(row: dict[str, Any]) -> str:
    """Stable task grouping key."""
    task = str(row.get("task") or "").strip()
    if task:
        return task
    return str(row.get("source_run") or "unknown")


def _task_instruction_for_row(row: dict[str, Any]) -> str:
    """Prefer TaskText.json instruction; fall back to row task string."""
    log_path = row.get("log_path")
    if log_path:
        task_text = Path(log_path).parent / "TaskText.json"
        if task_text.exists():
            data = json.loads(task_text.read_text(encoding="utf-8"))
            instr = str(data.get("task_instruction") or "").strip()
            if instr:
                return instr
    return str(row.get("task") or "").strip()


def _relabel_row(
    row: dict[str, Any],
    *,
    model_time_sec: float | None,
    tolerance_sec: float,
) -> dict[str, Any]:
    human_t = row.get("human_intervention_time_sec")
    label = timed_confusion_label(
        human_time_sec=human_t,
        model_time_sec=model_time_sec,
        tolerance_sec=tolerance_sec,
    )
    abs_err = (
        None
        if human_t is None or model_time_sec is None
        else abs(float(model_time_sec) - float(human_t))
    )
    out = dict(row)
    out["intervened"] = model_time_sec is not None
    out["intervention_time_sec"] = model_time_sec
    out["abs_error_sec"] = abs_err
    out["within_tolerance"] = None if abs_err is None else abs_err <= tolerance_sec
    out["timed_label"] = label
    out["fp_subtype"] = (
        fp_subtype(human_time_sec=human_t, model_time_sec=model_time_sec)
        if label == "FP"
        else None
    )
    return out


def select_gt_success_references(
    per_video: list[dict[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Pick one motion-TN (non-intervened success) per task as GT reference.

    Preference: timed_label == TN (motion did not intervene, human did not).
    Within a task, choose the lexicographically first source_run for stability.
    """
    by_task: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in per_video:
        if row.get("intervened"):
            continue
        if row.get("timed_label") != "TN":
            continue
        by_task[_task_key(row)].append(row)

    refs: dict[str, dict[str, Any]] = {}
    for task, candidates in by_task.items():
        chosen = sorted(candidates, key=lambda r: str(r.get("source_run") or ""))[0]
        refs[task] = chosen
    return refs


def run_hybrid(
    *,
    motion_best_json: Path,
    output_dir: Path,
    model: str = "GPT-4-1",
    tolerance_sec: float | None = None,
    force_rerun: bool = False,
) -> dict[str, Any]:
    motion_best_json = motion_best_json.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = output_dir / "final_frames"
    gt_dir = output_dir / "gt_success_frames"
    vlm_dir = output_dir / "vlm_scores"
    frames_dir.mkdir(parents=True, exist_ok=True)
    gt_dir.mkdir(parents=True, exist_ok=True)
    vlm_dir.mkdir(parents=True, exist_ok=True)

    motion = json.loads(motion_best_json.read_text(encoding="utf-8"))
    params = dict(motion.get("parameters") or {})
    tol = float(
        tolerance_sec
        if tolerance_sec is not None
        else params.get("tolerance_sec", 5.0)
    )
    per_video = list(motion.get("per_video") or [])
    if not per_video:
        raise ValueError(f"No per_video entries in {motion_best_json}")

    gt_refs = select_gt_success_references(per_video)
    excluded_runs = {r["source_run"] for r in gt_refs.values()}
    if not gt_refs:
        raise ValueError(
            "No motion-TN videos available to use as per-task GT success references."
        )

    # Extract GT success frames once.
    gt_manifest: dict[str, Any] = {}
    print(f"\n=== Extracting per-task GT success frames ({len(gt_refs)} tasks) ===")
    for task, row in sorted(gt_refs.items(), key=lambda kv: kv[0]):
        run = row["source_run"]
        gt_path = gt_dir / f"{run}_gt_success.jpg"
        if not gt_path.exists() or force_rerun:
            extract_final_frame(Path(row["path"]), gt_path)
        gt_manifest[task] = {
            "task": task,
            "source_run": run,
            "video_path": row["path"],
            "frame_path": str(gt_path.resolve()),
            "timed_label": row.get("timed_label"),
            "excluded_from_eval": True,
        }
        print(f"  [{run}] {task[:70]}")
    (output_dir / "gt_success_references.json").write_text(
        json.dumps(
            {
                "selection_rule": (
                    "One motion-TN (no motion intervention, no human intervention) "
                    "per task; first source_run lexicographically. Excluded from eval."
                ),
                "num_tasks": len(gt_manifest),
                "references": gt_manifest,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    # Evaluation set excludes GT reference videos.
    eval_rows = [r for r in per_video if r["source_run"] not in excluded_runs]
    no_motion = [r for r in eval_rows if not r.get("intervened")]

    tn_rows = sorted(
        [r for r in no_motion if r.get("timed_label") == "TN"],
        key=lambda r: str(r.get("source_run") or ""),
    )
    fn_rows = sorted(
        [r for r in no_motion if r.get("timed_label") == "FN"],
        key=lambda r: str(r.get("source_run") or ""),
    )
    other_rows = sorted(
        [
            r
            for r in no_motion
            if r.get("timed_label") not in {"TN", "FN"}
        ],
        key=lambda r: str(r.get("source_run") or ""),
    )
    # Interleave TN / FN: TN, FN, TN, FN, ... then any leftover from the longer list.
    no_motion = []
    for i in range(max(len(tn_rows), len(fn_rows))):
        if i < len(tn_rows):
            no_motion.append(tn_rows[i])
        if i < len(fn_rows):
            no_motion.append(fn_rows[i])
    no_motion.extend(other_rows)

    n_fn = len(fn_rows)
    n_tn = len(tn_rows)
    missing_ref = [
        r["source_run"] for r in no_motion if _task_key(r) not in gt_refs
    ]
    if missing_ref:
        raise ValueError(
            f"{len(missing_ref)} no-motion videos lack a per-task GT reference, "
            f"e.g. {missing_ref[:3]}"
        )

    print(
        f"\nMotion best: {motion_best_json}\n"
        f"motion CM={motion.get('confusion_matrix')}\n"
        f"excluded GT refs={len(excluded_runs)}  eval_videos={len(eval_rows)}\n"
        f"no-intervention to score={len(no_motion)} "
        f"(TN={n_tn}, FN={n_fn})\n"
        f"Running success VLM ({model}) with GT-frame comparison "
        f"(interleaved TN/FN) -> {output_dir}"
    )

    vlm_results: dict[str, Any] = {}
    for i, row in enumerate(no_motion, start=1):
        run = row["source_run"]
        group = str(row.get("timed_label") or "other")
        score_path = vlm_dir / f"{run}.json"
        task = _task_key(row)
        ref = gt_refs[task]
        ref_frame = Path(gt_manifest[task]["frame_path"])
        if score_path.exists() and not force_rerun:
            result = json.loads(score_path.read_text(encoding="utf-8"))
            print(
                f"[{i}/{len(no_motion)}] [{group}] {run} "
                f"resume success={result['success']} "
                f"(gt={ref['source_run']})"
            )
        else:
            task_instr = _task_instruction_for_row(row)
            video_path = Path(row["path"])
            print(
                f"[{i}/{len(no_motion)}] [{group}] {run} "
                f"scoring vs gt={ref['source_run']} ..."
            )
            scored = score_video_final_frame(
                video_path=video_path,
                task_instruction=task_instr,
                frames_dir=frames_dir,
                model=model,
                stem=run,
                reference_frame_path=ref_frame,
            )
            result = scored.to_dict()
            result["source_run"] = run
            result["motion_timed_label"] = row.get("timed_label")
            result["human_intervention_time_sec"] = row.get(
                "human_intervention_time_sec"
            )
            result["gt_reference_run"] = ref["source_run"]
            result["gt_reference_frame_path"] = str(ref_frame)
            score_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(
                f"  [{group}] success={result['success']} "
                f"t_final={result['frame_time_sec']:.2f}s "
                f"obs={result.get('observation', '')[:120]}"
            )
        vlm_results[run] = result

    hybrid_rows: list[dict[str, Any]] = []
    counts = ConfusionCounts()
    fp_breakdown = {"no_human": 0, "earlier": 0, "later": 0}
    transition_counts = {
        "FN_to_TP": 0,
        "FN_to_FP": 0,
        "FN_unchanged": 0,
        "TN_to_FP": 0,
        "TN_unchanged": 0,
        "motion_kept": 0,
        "gt_reference_excluded": len(excluded_runs),
    }

    for row in eval_rows:
        motion_label = row.get("timed_label")
        if row.get("intervened"):
            hybrid = _relabel_row(
                row,
                model_time_sec=row.get("intervention_time_sec"),
                tolerance_sec=tol,
            )
            hybrid["decision_source"] = "motion"
            hybrid["vlm_success"] = None
            hybrid["motion_timed_label"] = motion_label
            transition_counts["motion_kept"] += 1
        else:
            vlm = vlm_results[row["source_run"]]
            if int(vlm["success"]) == 0:
                model_t = float(vlm["frame_time_sec"])
                source = "vlm_final_frame_failure"
            else:
                model_t = None
                source = "vlm_final_frame_success"
            hybrid = _relabel_row(row, model_time_sec=model_t, tolerance_sec=tol)
            hybrid["decision_source"] = source
            hybrid["vlm_success"] = int(vlm["success"])
            hybrid["vlm_observation"] = vlm.get("observation")
            hybrid["vlm_reasoning"] = vlm.get("reasoning")
            hybrid["vlm_objects"] = vlm.get("objects")
            hybrid["vlm_alignment"] = vlm.get("alignment")
            hybrid["vlm_frame_path"] = vlm.get("frame_path")
            hybrid["gt_reference_run"] = vlm.get("gt_reference_run")
            hybrid["gt_reference_frame_path"] = vlm.get("gt_reference_frame_path")
            hybrid["motion_timed_label"] = motion_label

            new_label = hybrid["timed_label"]
            if motion_label == "FN" and new_label == "TP":
                transition_counts["FN_to_TP"] += 1
            elif motion_label == "FN" and new_label == "FP":
                transition_counts["FN_to_FP"] += 1
            elif motion_label == "FN" and new_label == "FN":
                transition_counts["FN_unchanged"] += 1
            elif motion_label == "TN" and new_label == "FP":
                transition_counts["TN_to_FP"] += 1
            elif motion_label == "TN" and new_label == "TN":
                transition_counts["TN_unchanged"] += 1

        label = hybrid["timed_label"]
        if label == "TP":
            counts.TP += 1
        elif label == "FP":
            counts.FP += 1
            sub = hybrid.get("fp_subtype")
            if sub in fp_breakdown:
                fp_breakdown[sub] += 1
        elif label == "FN":
            counts.FN += 1
        else:
            counts.TN += 1
        hybrid_rows.append(hybrid)

    metrics = _metrics_from_counts(counts)
    overall = {
        "TP": counts.TP,
        "FP": counts.FP,
        "FN": counts.FN,
        "TN": counts.TN,
    }

    summary = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "motion_best_json": str(motion_best_json),
        "motion_parameters": params,
        "motion_confusion_matrix": motion.get("confusion_matrix"),
        "gt_success_references": gt_manifest,
        "excluded_gt_reference_runs": sorted(excluded_runs),
        "hybrid_parameters": {
            **params,
            "success_model": model,
            "success_rule": (
                "Per task, reserve one motion-TN final frame as GT success. "
                "Exclude that video. For remaining motion no-interventions, "
                "CoT-compare query final frame vs GT success frame: "
                "success=1 if aligned/undetermined; success=0 if clearly "
                "incorrect vs GT → intervene at final-frame time."
            ),
            "tolerance_sec": tol,
        },
        "num_videos_eval": len(hybrid_rows),
        "num_videos_excluded_gt": len(excluded_runs),
        "num_vlm_scored": len(no_motion),
        "vlm_success_counts": {
            "success_1": sum(1 for v in vlm_results.values() if int(v["success"]) == 1),
            "success_0": sum(1 for v in vlm_results.values() if int(v["success"]) == 0),
        },
        "transition_counts": transition_counts,
        "confusion_matrix": overall,
        "fp_breakdown": fp_breakdown,
        "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
        "metrics": metrics,
        "definitions": TIMED_DEFINITIONS,
        "per_video": hybrid_rows,
    }

    (output_dir / "hybrid_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    (output_dir / "confusion_matrix.json").write_text(
        json.dumps(
            {
                "overall": overall,
                "fp_breakdown": fp_breakdown,
                "metrics": metrics,
                "definitions": TIMED_DEFINITIONS,
                "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
                "per_video": hybrid_rows,
                "motion_confusion_matrix": motion.get("confusion_matrix"),
                "transition_counts": transition_counts,
                "excluded_gt_reference_runs": sorted(excluded_runs),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    plot_confusion_matrix(
        counts,
        output_dir / "confusion_matrix.png",
        title=(
            f"Hybrid motion + GT-frame VLM\n"
            f"acc={metrics['accuracy']:.3f}  "
            f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}\n"
            f"VLM on {len(no_motion)} no-motion videos "
            f"(excl. {len(excluded_runs)} GT refs)"
        ),
    )

    print(
        f"\nMotion CM: {motion.get('confusion_matrix')}\n"
        f"Excluded GT refs: {len(excluded_runs)}\n"
        f"Hybrid CM (eval set): {overall}  acc={metrics['accuracy']:.3f}\n"
        f"Transitions: {transition_counts}\n"
        f"VLM success counts: {summary['vlm_success_counts']}\n"
        f"Wrote {output_dir}"
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid joint-motion + GT-frame success VLM evaluation."
    )
    parser.add_argument(
        "--motion-best-json",
        type=Path,
        default=Path(
            "experiments/motion/motion_discriminator_all"
            "/plain/best_sweep/best.json"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    parser.add_argument("--model", default="GPT-4-1")
    parser.add_argument("--tolerance-sec", type=float, default=None)
    parser.add_argument(
        "--force-rerun",
        action="store_true",
        help="Re-score VLM even if per-video JSON exists",
    )
    args = parser.parse_args()

    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("experiments/hybrid")
    )
    run_hybrid(
        motion_best_json=args.motion_best_json,
        output_dir=output_dir,
        model=args.model,
        tolerance_sec=args.tolerance_sec,
        force_rerun=args.force_rerun,
    )


if __name__ == "__main__":
    main()
