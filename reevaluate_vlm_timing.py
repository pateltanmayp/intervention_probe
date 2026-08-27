#!/usr/bin/env python3
"""Post-hoc timing evaluation for a finished VLM experiment.

Uses the same timed confusion rule as HiddenMLP:

  TP: human and model both intervene and |t_model - t_human| <= k
  FP: model intervenes and (no human mark, or outside ±k)  — wrong-time counts as FP
  FN: human intervenes but model does not
  TN: neither intervenes

Human t* = earliest marker in timestamp_annotations.json (raw + augmented).
Model t* = first consecutive-n low-confidence trigger from cached VLM scores.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from experiment_libero10 import (
    ACCURACY_COLOR,
    F1_COLOR,
    ConfusionCounts,
    _annotate_metric_point,
    _load_cached_video_score,
    _metric_for_plot,
    _metrics_from_counts,
    apply_intervention_policy,
    plot_confusion_matrix,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times


def timed_label(*, human_t: float | None, model_t: float | None, k: float) -> str:
    """Match HiddenMLP / user definition (wrong-time model fire = FP)."""
    human = human_t is not None
    model = model_t is not None
    if human and model and abs(model_t - human_t) <= k:
        return "TP"
    if not human and not model:
        return "TN"
    if model and (
        not human
        or (model_t < human_t and (human_t - model_t) > k)
        or (model_t > human_t and (model_t - human_t) > k)
    ):
        return "FP"
    return "FN"


def fp_subtype(*, human_t: float | None, model_t: float | None, k: float) -> str | None:
    if model_t is None:
        return None
    if human_t is None:
        return "no_human"
    if model_t < human_t and (human_t - model_t) > k:
        return "early"
    if model_t > human_t and (model_t - human_t) > k:
        return "late"
    return None


def _human_first(run_dir: Path) -> float | None:
    ann = run_dir / "timestamp_annotations.json"
    if not ann.is_file():
        return None
    its = collect_intervention_times(ann, streams=("raw", "augmented"))
    return float(min(its)) if its else None


def _counts_from_labels(labels: list[str]) -> ConfusionCounts:
    c = ConfusionCounts()
    for lab in labels:
        if lab == "TP":
            c.TP += 1
        elif lab == "FP":
            c.FP += 1
        elif lab == "FN":
            c.FN += 1
        elif lab == "TN":
            c.TN += 1
        else:
            raise ValueError(lab)
    return c


def plot_timing_metrics_vs_n(summary: dict[str, Any], output_path: Path, *, k: float) -> None:
    results_by_n = summary.get("results_by_n", {})
    if not results_by_n:
        return
    ns = sorted(int(n) for n in results_by_n)
    acc_raw = [results_by_n[str(n)]["metrics"]["accuracy"] for n in ns]
    f1_raw = [results_by_n[str(n)]["metrics"]["f1"] for n in ns]
    acc = [_metric_for_plot(v) for v in acc_raw]
    f1 = [_metric_for_plot(v) for v in f1_raw]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(ns, acc, marker="o", linewidth=2, label="Accuracy", color=ACCURACY_COLOR)
    ax.plot(ns, f1, marker="s", linewidth=2, label="F1", color=F1_COLOR)
    for n, a, f in zip(ns, acc_raw, f1_raw):
        _annotate_metric_point(ax, n, a, color=ACCURACY_COLOR, y_offset=8)
        _annotate_metric_point(ax, n, f, color=F1_COLOR, y_offset=-12)
    ax.set_xlabel("Consecutive low-confidence batches (n)")
    ax.set_ylabel("Score")
    ax.set_title(
        f"Timing metrics vs n ({summary.get('model')}, ±{k:g}s)\n"
        "TP = both intervene within window; wrong-time model fire = FP"
    )
    ax.set_xticks(ns)
    ax.set_ylim(0, 1.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def evaluate_experiment(
    *,
    experiment_dir: Path,
    manifest_path: Path,
    tolerances: list[float],
    consecutive_ns: list[int] | None,
) -> None:
    experiment_dir = experiment_dir.resolve()
    cfg = json.loads((experiment_dir / "experiment_config.json").read_text(encoding="utf-8"))
    controlled = cfg.get("controlled", {})
    model = controlled.get("model", "GPT-4-1")
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = float(controlled.get("confidence_threshold") or 0.5)
    if consecutive_ns is None:
        consecutive_ns = [int(n) for n in cfg.get("consecutive_ns", [1, 2, 3, 4, 5, 6, 7, 8, 9, 10])]

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    entries = manifest.get("entries") or manifest.get("videos") or []
    scores_dir = experiment_dir / "vlm_scores"

    episodes: list[dict[str, Any]] = []
    skipped_no_score = 0
    for entry in entries:
        stem = entry.get("source_run") or Path(entry["path"]).stem
        score_path = scores_dir / f"{stem}.json"
        video = _load_cached_video_score(score_path)
        if video is None:
            skipped_no_score += 1
            continue
        run_dir = Path(entry.get("source_run_path") or Path(entry["path"]).parents[2])
        human_t = _human_first(run_dir)
        episodes.append(
            {
                "stem": stem,
                "task_slug": entry["task_slug"],
                "task": entry["task"],
                "outcome": entry["outcome"],
                "human_first_sec": human_t,
                "video": video,
            }
        )

    print(
        f"Episodes with scores: {len(episodes)}  "
        f"(skipped missing score: {skipped_no_score})  "
        f"with human t*: {sum(1 for e in episodes if e['human_first_sec'] is not None)}"
    )

    for k in tolerances:
        out_root = experiment_dir / "timing_eval" / f"tolerance_{k:g}s"
        out_root.mkdir(parents=True, exist_ok=True)

        summary: dict[str, Any] = {
            "experiment_name": cfg.get("experiment_name", experiment_dir.name),
            "model": model,
            "scoring_mode": scoring_mode,
            "confidence_threshold": confidence_threshold,
            "timing_tolerance_sec": k,
            "definitions": {
                "TP": "human and model intervene and |t_model - t_human| <= k",
                "FP": (
                    "model intervenes and (no human mark OR |t_model - t_human| > k); "
                    "wrong-time fires count as FP"
                ),
                "FN": "human intervenes but model does not",
                "TN": "neither intervenes",
                "human_t": "min(time_sec) over raw+augmented annotation attempts",
                "model_t": "first consecutive-n low-confidence batch center time",
            },
            "num_videos": len(episodes),
            "results_by_n": {},
        }

        for n in consecutive_ns:
            n_dir = out_root / f"n_{n}"
            n_dir.mkdir(parents=True, exist_ok=True)
            labels: list[str] = []
            fp_split = {"no_human": 0, "early": 0, "late": 0}
            per_video: list[dict[str, Any]] = []

            for ep in episodes:
                policy = apply_intervention_policy(
                    ep["video"].batches,
                    n,
                    scoring_mode=scoring_mode,
                    confidence_threshold=confidence_threshold,
                )
                model_t = policy["intervention_time_sec"]
                human_t = ep["human_first_sec"]
                lab = timed_label(human_t=human_t, model_t=model_t, k=k)
                labels.append(lab)
                if lab == "FP":
                    sub = fp_subtype(human_t=human_t, model_t=model_t, k=k)
                    if sub:
                        fp_split[sub] += 1
                delta = None
                if human_t is not None and model_t is not None:
                    delta = float(model_t - human_t)
                per_video.append(
                    {
                        "video": ep["stem"],
                        "task_slug": ep["task_slug"],
                        "task": ep["task"],
                        "outcome_folder": ep["outcome"],
                        "human_first_sec": human_t,
                        "model_intervention_time_sec": model_t,
                        "delta_model_minus_human_sec": delta,
                        "label": lab,
                        "fp_subtype": fp_subtype(human_t=human_t, model_t=model_t, k=k)
                        if lab == "FP"
                        else None,
                    }
                )

            counts = _counts_from_labels(labels)
            metrics = _metrics_from_counts(counts)
            confusion = {
                "consecutive_n": n,
                "tolerance_sec": k,
                "overall": counts.to_dict(),
                "overall_metrics": metrics,
                "fp_split": fp_split,
                "per_video": per_video,
                "definitions": summary["definitions"],
            }
            (n_dir / "confusion_matrix.json").write_text(
                json.dumps(confusion, indent=2), encoding="utf-8"
            )
            plot_confusion_matrix(
                counts,
                n_dir / "confusion_matrix.png",
                title=f"Timing CM (n={n}, ±{k:g}s, {model})",
            )
            summary["results_by_n"][str(n)] = {
                "overall": counts.to_dict(),
                "metrics": metrics,
                "fp_split": fp_split,
                "confusion_matrix_json": str(n_dir / "confusion_matrix.json"),
                "confusion_matrix_png": str(n_dir / "confusion_matrix.png"),
            }
            print(
                f"k=±{k:g}s n={n}: "
                f"TP={counts.TP} FP={counts.FP} FN={counts.FN} TN={counts.TN} "
                f"acc={metrics['accuracy']} f1={metrics['f1']} "
                f"fp_split={fp_split}"
            )

        plot_path = out_root / "metrics_vs_n.png"
        plot_timing_metrics_vs_n(summary, plot_path, k=k)
        summary["metrics_vs_n_png"] = str(plot_path)
        (out_root / "summary_timing.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )
        print(f"Wrote {out_root / 'summary_timing.json'}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--experiment-dir",
        type=Path,
        default=Path(
            "experiments/VLM/experiment_01_binary_gpt41_v2debounce_uncurated_20260722_172709"
        ),
    )
    p.add_argument(
        "--manifest",
        type=Path,
        default=Path("/home/clear/openpi/data/libero/libero_10_v2debounce_uncurated/manifest.json"),
    )
    p.add_argument(
        "--tolerances",
        type=float,
        nargs="+",
        default=[0.5, 1.0, 2.0],
        help="Timing windows ±k seconds (default: 0.5 1 2)",
    )
    p.add_argument(
        "--consecutive-ns",
        type=int,
        nargs="+",
        default=None,
        help="Override n sweep (default: from experiment_config.json)",
    )
    args = p.parse_args()
    evaluate_experiment(
        experiment_dir=args.experiment_dir,
        manifest_path=args.manifest,
        tolerances=args.tolerances,
        consecutive_ns=args.consecutive_ns,
    )


if __name__ == "__main__":
    main()
