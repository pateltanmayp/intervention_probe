#!/usr/bin/env python3
"""Sweep consecutive low joint-motion decisions on the curated dataset.

Uses ``source_run_path/log.json`` proprio (first 7 dims → relative pose) with the
same consecutive-n policy as the pixel motion sweep.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from experiment_libero10 import ConfusionCounts, _metrics_from_counts, plot_confusion_matrix
from joint_motion_intervention import JointMotionConfig, run_joint_motion_intervention
from run_motion_consecutive_sweep import apply_consecutive_low_motion_policy, load_curated_entries


def score_all_logs(
    entries: list[dict[str, Any]],
    config: JointMotionConfig,
) -> list[dict[str, Any]]:
    scored: list[dict[str, Any]] = []
    for i, entry in enumerate(entries, start=1):
        log_path = Path(entry["source_run_path"]) / "log.json"
        print(f"[{i}/{len(entries)}] {entry['source_run']}  {entry['outcome']}")
        result = run_joint_motion_intervention(log_path, config)
        scored.append(
            {
                "video": entry["video"],
                "source_run": entry["source_run"],
                "log_path": str(log_path),
                "task_slug": entry["task_slug"],
                "task": entry["task"],
                "outcome": entry["outcome"],
                "ground_truth_failed": entry["outcome"] == "failure",
                "samples": result["samples"],
                "motion_stats": result["motion_stats"],
            }
        )
    return scored


def sweep_consecutive_ns(
    scored_videos: list[dict[str, Any]],
    consecutive_ns: list[int],
) -> dict[str, Any]:
    results_by_n: dict[str, Any] = {}
    for n in consecutive_ns:
        counts = ConfusionCounts()
        per_video: list[dict[str, Any]] = []
        for video in scored_videos:
            policy = apply_consecutive_low_motion_policy(video["samples"], n)
            counts.update(
                ground_truth_failed=video["ground_truth_failed"],
                intervened=policy["intervened"],
            )
            per_video.append(
                {
                    "video": video["video"],
                    "source_run": video["source_run"],
                    "task": video["task"],
                    "outcome": video["outcome"],
                    "ground_truth_failed": video["ground_truth_failed"],
                    "intervened": policy["intervened"],
                    "intervention_time_sec": policy["intervention_time_sec"],
                    "timed_label": (
                        "TP"
                        if video["ground_truth_failed"] and policy["intervened"]
                        else "FP"
                        if (not video["ground_truth_failed"]) and policy["intervened"]
                        else "FN"
                        if video["ground_truth_failed"] and not policy["intervened"]
                        else "TN"
                    ),
                }
            )
        metrics = _metrics_from_counts(counts)
        results_by_n[str(n)] = {
            "overall": {
                "TP": counts.TP,
                "FP": counts.FP,
                "FN": counts.FN,
                "TN": counts.TN,
            },
            "metrics": metrics,
            "per_video": per_video,
        }
    return results_by_n


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Consecutive-n sweep for joint-relative-pose low motion."
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path(
            "/home/clear/openpi/data/libero/libero_10_debounce_augmented_curated_2/manifest.json"
        ),
    )
    parser.add_argument("--window-sec", type=float, default=3.0)
    parser.add_argument("--samples-per-sec", type=float, default=3.0)
    parser.add_argument("--threshold", type=float, default=0.02)
    parser.add_argument(
        "--consecutive-ns",
        type=int,
        nargs="+",
        default=list(range(1, 11)),
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    args = parser.parse_args()

    config = JointMotionConfig(
        window_sec=args.window_sec,
        samples_per_sec=args.samples_per_sec,
        threshold=args.threshold,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("experiments")
        / f"joint_motion_consecutive_sweep_curated2_thr{args.threshold:g}_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = load_curated_entries(args.manifest.resolve())
    scored = score_all_logs(entries, config)
    results_by_n = sweep_consecutive_ns(scored, args.consecutive_ns)

    type_summary: dict[str, Any] = {
        "signal": "joint_relative_pose_from_log_robot_state[:7]",
        "config": {
            "window_sec": config.window_sec,
            "samples_per_sec": config.samples_per_sec,
            "threshold": config.threshold,
            "window_frames": config.window_frames,
        },
        "num_videos": len(scored),
        "results_by_n": {},
    }

    ns: list[int] = []
    accs: list[float] = []
    for n in args.consecutive_ns:
        entry = results_by_n[str(n)]
        n_dir = output_dir / f"n_{n}"
        n_dir.mkdir(parents=True, exist_ok=True)
        counts = ConfusionCounts(**entry["overall"])
        confusion = {
            "consecutive_n": n,
            "policy": (
                "intervene after consecutive_n low joint-motion windows "
                f"(avg abs relative-pose diff < {config.threshold:g})"
            ),
            "config": type_summary["config"],
            "overall": entry["overall"],
            "overall_metrics": entry["metrics"],
            "per_video": entry["per_video"],
        }
        json_path = n_dir / "confusion_matrix.json"
        png_path = n_dir / "confusion_matrix.png"
        json_path.write_text(json.dumps(confusion, indent=2), encoding="utf-8")
        m = entry["metrics"]
        plot_confusion_matrix(
            counts,
            png_path,
            title=(
                f"Joint motion consecutive n={n} (thr={config.threshold:g})\n"
                f"acc={m['accuracy']:.3f}  "
                f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}"
            ),
        )
        type_summary["results_by_n"][str(n)] = {
            "overall": entry["overall"],
            "metrics": entry["metrics"],
            "per_video": entry["per_video"],
            "confusion_matrix_json": str(json_path),
            "confusion_matrix_png": str(png_path),
        }
        ns.append(n)
        accs.append(float(m["accuracy"]))
        print(
            f"n={n}: acc={m['accuracy']:.3f} "
            f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}"
        )

    (output_dir / "summary.json").write_text(
        json.dumps(
            {
                **type_summary,
                "manifest": str(args.manifest.resolve()),
                "videos": [
                    {
                        "video": v["video"],
                        "source_run": v["source_run"],
                        "outcome": v["outcome"],
                        "motion_stats": v["motion_stats"],
                    }
                    for v in scored
                ],
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(ns, accs, marker="o")
    ax.set_xlabel("consecutive_n")
    ax.set_ylabel("accuracy")
    ax.set_title(
        f"Joint relative-pose low-motion (thr={config.threshold:g}, "
        f"window={config.window_sec:g}s)"
    )
    ax.set_xticks(ns)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()
    plot_path = output_dir / "accuracy_vs_consecutive_n.png"
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)
    print(f"Wrote {output_dir}")


if __name__ == "__main__":
    main()
