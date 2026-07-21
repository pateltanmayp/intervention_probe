#!/usr/bin/env python3
"""Sweep consecutive low-motion decisions on the full curated dataset.

For each video, compute sliding-window mean absolute pixel difference scores.
A single timestep is a positive ("low-motion") decision when avg motion < threshold.
The policy intervenes at the first time there are ``consecutive_n`` positive
decisions in a row.

Plots accuracy vs consecutive_n for augmented and plain curated videos.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

from experiment_libero10 import ConfusionCounts, _metrics_from_counts, plot_confusion_matrix
from motion_intervention import MotionInterventionConfig, run_motion_intervention


def apply_consecutive_low_motion_policy(
    samples: list[dict[str, Any]],
    consecutive_n: int,
) -> dict[str, Any]:
    """Intervene after consecutive_n timesteps with intervene=True (low motion)."""
    if consecutive_n < 1:
        raise ValueError("consecutive_n must be >= 1")
    streak = 0
    intervention_time_sec: float | None = None
    for sample in samples:
        # warming-up samples have avg_motion None / intervene False
        if sample.get("avg_motion") is None:
            streak = 0
            continue
        if sample.get("intervene"):
            streak += 1
            if streak >= consecutive_n and intervention_time_sec is None:
                intervention_time_sec = float(sample["time_sec"])
        else:
            streak = 0
    return {
        "consecutive_n": consecutive_n,
        "intervened": intervention_time_sec is not None,
        "intervention_time_sec": intervention_time_sec,
    }


def load_curated_entries(manifest_path: Path) -> list[dict[str, Any]]:
    man = json.loads(manifest_path.read_text(encoding="utf-8"))
    return list(man["entries"])


def score_all_videos(
    entries: list[dict[str, Any]],
    *,
    video_type: str,
    config: MotionInterventionConfig,
) -> list[dict[str, Any]]:
    path_key = "path" if video_type == "augmented" else "path_plain"
    scored: list[dict[str, Any]] = []
    for i, entry in enumerate(entries, start=1):
        video_path = Path(entry[path_key])
        print(f"[{video_type} {i}/{len(entries)}] {video_path.name}")
        result = run_motion_intervention(video_path, config)
        scored.append(
            {
                "video": entry["video"],
                "video_type": video_type,
                "video_path": str(video_path),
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
                    "task_slug": video["task_slug"],
                    "outcome": video["outcome"],
                    "ground_truth_failed": video["ground_truth_failed"],
                    "intervened": policy["intervened"],
                    "intervention_time_sec": policy["intervention_time_sec"],
                }
            )
        metrics = _metrics_from_counts(counts)
        results_by_n[str(n)] = {
            "consecutive_n": n,
            "overall": counts.to_dict(),
            "metrics": metrics,
            "per_video": per_video,
        }
        print(
            f"  n={n}: acc={metrics['accuracy']:.3f} "
            f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}"
        )
    return results_by_n


def plot_accuracy_vs_n(
    results_by_video_type: dict[str, dict[str, Any]],
    output_path: Path,
    *,
    config: MotionInterventionConfig,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    for video_type, results_by_n in results_by_video_type.items():
        ns = sorted(int(k) for k in results_by_n)
        accs = [results_by_n[str(n)]["metrics"]["accuracy"] for n in ns]
        ax.plot(ns, accs, marker="o", linewidth=2, label=video_type)
        for n, acc in zip(ns, accs):
            ax.annotate(
                f"{acc:.2f}",
                (n, acc),
                textcoords="offset points",
                xytext=(0, 7),
                ha="center",
                fontsize=8,
            )
    ax.set_xlabel("Consecutive low-motion decisions (n)")
    ax.set_ylabel("Accuracy")
    ax.set_title(
        "Motion-intervention accuracy vs consecutive n\n"
        f"(window={config.window_sec:g}s @ {config.samples_per_sec:g} Hz, "
        f"low-motion if avg abs-diff < {config.threshold:g})"
    )
    ax.set_xticks(sorted({int(n) for r in results_by_video_type.values() for n in r}))
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(title="Video type")
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Full-curated consecutive low-motion accuracy sweep."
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
    parser.add_argument("--threshold", type=float, default=2.5)
    parser.add_argument(
        "--consecutive-ns",
        type=int,
        nargs="+",
        default=list(range(1, 11)),
    )
    parser.add_argument(
        "--video-types",
        nargs="+",
        default=["augmented", "plain"],
        choices=["augmented", "plain"],
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
    )
    args = parser.parse_args()

    config = MotionInterventionConfig(
        window_sec=args.window_sec,
        samples_per_sec=args.samples_per_sec,
        threshold=args.threshold,
    )
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.resolve()
        if args.output_dir
        else Path("experiments")
        / f"motion_consecutive_sweep_curated2_fps{int(config.samples_per_sec)}_{stamp}"
    )
    output_dir.mkdir(parents=True, exist_ok=True)

    entries = load_curated_entries(args.manifest.resolve())
    results_by_video_type: dict[str, dict[str, Any]] = {}
    scored_by_type: dict[str, list[dict[str, Any]]] = {}

    for video_type in args.video_types:
        print(f"\n=== Scoring {video_type} ({len(entries)} videos) ===")
        scored = score_all_videos(entries, video_type=video_type, config=config)
        # Drop heavy nothing - samples stay for policy
        scored_by_type[video_type] = scored
        print(f"=== Consecutive-n sweep ({video_type}) ===")
        results_by_n = sweep_consecutive_ns(scored, args.consecutive_ns)
        results_by_video_type[video_type] = results_by_n

        # Persist per-type summary (without full sample streams to keep file smaller)
        light_videos = []
        for v in scored:
            light_videos.append(
                {
                    "video": v["video"],
                    "video_path": v["video_path"],
                    "task_slug": v["task_slug"],
                    "outcome": v["outcome"],
                    "ground_truth_failed": v["ground_truth_failed"],
                    "motion_stats": v["motion_stats"],
                    "num_samples": len(v["samples"]),
                    "num_low_motion": sum(
                        1
                        for s in v["samples"]
                        if s.get("avg_motion") is not None and s.get("intervene")
                    ),
                }
            )
        type_summary = {
            "video_type": video_type,
            "config": {
                "window_sec": config.window_sec,
                "samples_per_sec": config.samples_per_sec,
                "threshold": config.threshold,
                "window_frames": config.window_frames,
            },
            "num_videos": len(scored),
            "results_by_n": {
                str(n): {
                    "overall": results_by_n[str(n)]["overall"],
                    "metrics": results_by_n[str(n)]["metrics"],
                    "per_video": results_by_n[str(n)]["per_video"],
                }
                for n in args.consecutive_ns
            },
            "videos": light_videos,
        }
        (output_dir / f"summary_{video_type}.json").write_text(
            json.dumps(type_summary, indent=2),
            encoding="utf-8",
        )

        # Confusion matrices per consecutive-n
        type_root = output_dir / video_type
        type_root.mkdir(parents=True, exist_ok=True)
        for n in args.consecutive_ns:
            n_dir = type_root / f"n_{n}"
            n_dir.mkdir(parents=True, exist_ok=True)
            entry = results_by_n[str(n)]
            counts = ConfusionCounts(**entry["overall"])
            confusion = {
                "video_type": video_type,
                "consecutive_n": n,
                "policy": (
                    "intervene after consecutive_n low-motion windows "
                    f"(avg abs-diff < {config.threshold:g})"
                ),
                "config": type_summary["config"],
                "overall": entry["overall"],
                "overall_metrics": entry["metrics"],
                "per_video": entry["per_video"],
                "definitions": {
                    "TP": "failed rollout (human intervened), model intervened",
                    "FP": "successful rollout (no human), model intervened",
                    "FN": "failed rollout, model did not intervene",
                    "TN": "successful rollout, model did not intervene",
                },
            }
            json_path = n_dir / "confusion_matrix.json"
            png_path = n_dir / "confusion_matrix.png"
            json_path.write_text(json.dumps(confusion, indent=2), encoding="utf-8")
            metrics = entry["metrics"]
            plot_confusion_matrix(
                counts,
                png_path,
                title=(
                    f"Motion consecutive n={n} ({video_type})\n"
                    f"acc={metrics['accuracy']:.3f}  "
                    f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN}"
                ),
            )
            type_summary["results_by_n"][str(n)]["confusion_matrix_json"] = str(json_path)
            type_summary["results_by_n"][str(n)]["confusion_matrix_png"] = str(png_path)
        (output_dir / f"summary_{video_type}.json").write_text(
            json.dumps(type_summary, indent=2),
            encoding="utf-8",
        )

        # Also cache sample-level scores for resume/debug
        samples_path = output_dir / f"samples_{video_type}.json"
        samples_path.write_text(
            json.dumps(
                [
                    {
                        "video": v["video"],
                        "outcome": v["outcome"],
                        "ground_truth_failed": v["ground_truth_failed"],
                        "samples": v["samples"],
                        "motion_stats": v["motion_stats"],
                    }
                    for v in scored
                ],
                indent=2,
            ),
            encoding="utf-8",
        )

    plot_path = output_dir / "accuracy_vs_consecutive_n.png"
    plot_accuracy_vs_n(results_by_video_type, plot_path, config=config)

    combined = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "manifest": str(args.manifest.resolve()),
        "config": {
            "window_sec": config.window_sec,
            "samples_per_sec": config.samples_per_sec,
            "threshold": config.threshold,
            "window_frames": config.window_frames,
        },
        "consecutive_ns": args.consecutive_ns,
        "policy": (
            "Intervene at the first timestep where the previous consecutive_n "
            "windows (inclusive) all have avg abs pixel-diff < threshold."
        ),
        "ground_truth": "curated outcome==failure means human intervened",
        "results_by_video_type": {
            vt: {
                str(n): {
                    "overall": results_by_video_type[vt][str(n)]["overall"],
                    "metrics": results_by_video_type[vt][str(n)]["metrics"],
                }
                for n in args.consecutive_ns
            }
            for vt in args.video_types
        },
        "plot": str(plot_path.resolve()),
    }
    (output_dir / "summary.json").write_text(json.dumps(combined, indent=2), encoding="utf-8")
    print(f"\nWrote {plot_path}")
    print(f"Wrote {output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
