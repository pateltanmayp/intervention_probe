#!/usr/bin/env python3
"""Hybrid: joint-motion best sweep + VLM consecutive-n sweep (OR or AND).

OR: intervene if either fires; hybrid time = earlier of the two.
AND: intervene only if both fire; hybrid time = later of the two
     (when the AND condition becomes true).

Keep motion's best parameters fixed and sweep VLM consecutive_n.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Literal

import matplotlib.pyplot as plt

from experiment_libero10 import ConfusionCounts, _metrics_from_counts, plot_confusion_matrix
from run_joint_motion_param_sweep import (
    FP_SUBTYPE_DEFINITIONS,
    TIMED_DEFINITIONS,
    fp_subtype,
    timed_confusion_label,
)

Gate = Literal["or", "and"]


def _video_key(row: dict[str, Any]) -> str:
    return Path(str(row.get("video") or "")).name


def _combine_intervention_time(
    motion_t: float | None,
    vlm_t: float | None,
    *,
    gate: Gate,
) -> tuple[float | None, str]:
    """Return (hybrid_time, decision_source)."""
    has_m = motion_t is not None
    has_v = vlm_t is not None
    if gate == "and":
        if has_m and has_v:
            mt, vt = float(motion_t), float(vlm_t)
            # AND fires at the later timestamp (when both have intervened).
            if mt >= vt:
                return mt, "both_later_motion"
            return vt, "both_later_vlm"
        if has_m:
            return None, "motion_only_blocked"
        if has_v:
            return None, "vlm_only_blocked"
        return None, "neither"
    # OR
    if has_m and has_v:
        mt, vt = float(motion_t), float(vlm_t)
        if mt <= vt:
            return mt, "both_earlier_motion"
        return vt, "both_earlier_vlm"
    if has_m:
        return float(motion_t), "motion"
    if has_v:
        return float(vlm_t), "vlm"
    return None, "neither"


def _relabel(
    *,
    human_t: float | None,
    model_t: float | None,
    tolerance_sec: float,
) -> dict[str, Any]:
    label = timed_confusion_label(
        human_time_sec=human_t,
        model_time_sec=model_t,
        tolerance_sec=tolerance_sec,
    )
    abs_err = (
        None
        if human_t is None or model_t is None
        else abs(float(model_t) - float(human_t))
    )
    return {
        "intervened": model_t is not None,
        "intervention_time_sec": model_t,
        "abs_error_sec": abs_err,
        "within_tolerance": None if abs_err is None else abs_err <= tolerance_sec,
        "timed_label": label,
        "fp_subtype": (
            fp_subtype(human_time_sec=human_t, model_time_sec=model_t)
            if label == "FP"
            else None
        ),
    }


def _load_vlm_per_n(vlm_frames_dir: Path) -> dict[int, list[dict[str, Any]]]:
    out: dict[int, list[dict[str, Any]]] = {}
    for n_dir in sorted(vlm_frames_dir.glob("n_*")):
        if not n_dir.is_dir():
            continue
        try:
            n = int(n_dir.name.split("_", 1)[1])
        except ValueError:
            continue
        cm_path = n_dir / "confusion_matrix_tol5.json"
        if not cm_path.exists():
            cm_path = n_dir / "confusion_matrix.json"
        if not cm_path.exists():
            raise FileNotFoundError(f"Missing VLM confusion matrix under {n_dir}")
        data = json.loads(cm_path.read_text(encoding="utf-8"))
        out[n] = list(data.get("per_video") or [])
    if not out:
        raise FileNotFoundError(f"No n_* folders under {vlm_frames_dir}")
    return out


def _policy_text(gate: Gate) -> str:
    if gate == "and":
        return (
            "AND-gate: intervene only if motion AND VLM intervene; "
            "hybrid time = later of the two intervention times"
        )
    return (
        "OR-gate: intervene if motion OR VLM intervenes; "
        "hybrid time = earlier of the two intervention times"
    )


def evaluate_hybrid(
    *,
    motion_best: dict[str, Any],
    vlm_per_video: list[dict[str, Any]],
    consecutive_n: int,
    tolerance_sec: float,
    gate: Gate,
) -> dict[str, Any]:
    motion_rows = list(motion_best.get("per_video") or [])
    vlm_by = {_video_key(r): r for r in vlm_per_video}
    missing = [_video_key(r) for r in motion_rows if _video_key(r) not in vlm_by]
    if missing:
        raise KeyError(f"VLM missing {len(missing)} videos vs motion, e.g. {missing[:3]}")

    hybrid_rows: list[dict[str, Any]] = []
    counts = ConfusionCounts()
    fp_breakdown = {"no_human": 0, "earlier": 0, "later": 0}
    source_counts: dict[str, int] = {}

    for mrow in motion_rows:
        key = _video_key(mrow)
        vrow = vlm_by[key]
        motion_t = mrow.get("intervention_time_sec")
        vlm_t = vrow.get("intervention_time_sec")
        human_t = mrow.get("human_intervention_time_sec")
        hybrid_t, source = _combine_intervention_time(motion_t, vlm_t, gate=gate)
        source_counts[source] = source_counts.get(source, 0) + 1
        labeled = _relabel(
            human_t=human_t,
            model_t=hybrid_t,
            tolerance_sec=tolerance_sec,
        )
        row = {
            "video": key,
            "path": mrow.get("path"),
            "source_run": mrow.get("source_run"),
            "task": mrow.get("task"),
            "outcome": mrow.get("outcome") or vrow.get("ground_truth_outcome"),
            "ground_truth_failed": mrow.get("ground_truth_failed"),
            "human_intervention_time_sec": human_t,
            "motion_intervened": motion_t is not None,
            "motion_intervention_time_sec": motion_t,
            "motion_timed_label": mrow.get("timed_label"),
            "vlm_intervened": vlm_t is not None,
            "vlm_intervention_time_sec": vlm_t,
            "vlm_timed_label": vrow.get("timed_label"),
            "decision_source": source,
            **labeled,
        }
        label = labeled["timed_label"]
        if label == "TP":
            counts.TP += 1
        elif label == "FP":
            counts.FP += 1
        elif label == "FN":
            counts.FN += 1
        else:
            counts.TN += 1
        if label == "FP" and labeled["fp_subtype"] in fp_breakdown:
            fp_breakdown[labeled["fp_subtype"]] += 1
        hybrid_rows.append(row)

    metrics = _metrics_from_counts(counts)
    overall = {"TP": counts.TP, "FP": counts.FP, "FN": counts.FN, "TN": counts.TN}
    return {
        "gate": gate,
        "consecutive_n": consecutive_n,
        "tolerance_sec": tolerance_sec,
        "policy": _policy_text(gate),
        "confusion_matrix": overall,
        "metrics": metrics,
        "fp_breakdown": fp_breakdown,
        "decision_source_counts": source_counts,
        "definitions": TIMED_DEFINITIONS,
        "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
        "num_videos": len(hybrid_rows),
        "per_video": hybrid_rows,
    }


def plot_metrics_vs_vlm_n(
    results_by_n: dict[int, dict[str, Any]],
    output_path: Path,
    *,
    gate: Gate,
    motion_params: dict[str, Any],
    motion_metrics: dict[str, Any] | None = None,
) -> None:
    gate_label = gate.upper()
    ns = sorted(results_by_n)
    metrics_names = ["accuracy", "precision", "recall", "f1"]
    fig, axes = plt.subplots(2, 2, figsize=(11, 8), sharex=True)
    axes = axes.ravel()
    for ax, metric in zip(axes, metrics_names):
        ys = [results_by_n[n]["metrics"][metric] for n in ns]
        ax.plot(
            ns, ys, marker="o", linewidth=2, color="#1f77b4", label=f"hybrid {gate_label}"
        )
        for n, y in zip(ns, ys):
            if y is None:
                continue
            ax.annotate(
                f"{y:.2f}",
                (n, y),
                textcoords="offset points",
                xytext=(0, 6),
                ha="center",
                fontsize=7,
            )
        if motion_metrics and motion_metrics.get(metric) is not None:
            ax.axhline(
                float(motion_metrics[metric]),
                color="#d62728",
                linestyle="--",
                linewidth=1.5,
                label=f"motion best ({motion_metrics[metric]:.2f})",
            )
        ax.set_ylabel(metric.capitalize())
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="best")
    for ax in axes[2:]:
        ax.set_xlabel("VLM consecutive n")
    thr = motion_params.get("threshold")
    ctx = motion_params.get("context_frames")
    mn = motion_params.get("consecutive_n")
    fig.suptitle(
        f"Hybrid {gate_label} (motion best + VLM) vs VLM consecutive n\n"
        f"motion fixed: ctx={ctx}, thr={thr}, n={mn}; tol={motion_params.get('tolerance_sec')}s"
    )
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_cm_counts_vs_n(
    results_by_n: dict[int, dict[str, Any]],
    output_path: Path,
    *,
    gate: Gate,
) -> None:
    ns = sorted(results_by_n)
    labels = ["TP", "FP", "FN", "TN"]
    colors = {"TP": "#2ca02c", "FP": "#d62728", "FN": "#ff7f0e", "TN": "#1f77b4"}
    fig, ax = plt.subplots(figsize=(10, 5))
    for lab in labels:
        ys = [results_by_n[n]["confusion_matrix"][lab] for n in ns]
        ax.plot(ns, ys, marker="o", linewidth=2, label=lab, color=colors[lab])
    ax.set_xlabel("VLM consecutive n")
    ax.set_ylabel("Count")
    ax.set_title(f"Hybrid {gate.upper()} confusion counts vs VLM consecutive n")
    ax.set_xticks(ns)
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def run(
    *,
    motion_best_json: Path,
    vlm_experiment_dir: Path,
    output_dir: Path,
    gate: Gate = "or",
    tolerance_sec: float | None = None,
) -> dict[str, Any]:
    motion_best_json = motion_best_json.resolve()
    vlm_experiment_dir = vlm_experiment_dir.resolve()
    output_dir = output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    gate_label = gate.upper()

    motion_best = json.loads(motion_best_json.read_text(encoding="utf-8"))
    motion_params = dict(motion_best.get("parameters") or {})
    tol = float(
        tolerance_sec
        if tolerance_sec is not None
        else motion_params.get("tolerance_sec", 5.0)
    )

    frames_dir = vlm_experiment_dir / "frames_5"
    if not frames_dir.is_dir():
        # allow passing frames_5 directly
        frames_dir = vlm_experiment_dir
    vlm_by_n = _load_vlm_per_n(frames_dir)

    results_by_n: dict[int, dict[str, Any]] = {}
    for n in sorted(vlm_by_n):
        result = evaluate_hybrid(
            motion_best=motion_best,
            vlm_per_video=vlm_by_n[n],
            consecutive_n=n,
            tolerance_sec=tol,
            gate=gate,
        )
        results_by_n[n] = result
        n_dir = output_dir / f"n_{n}"
        n_dir.mkdir(parents=True, exist_ok=True)
        (n_dir / "confusion_matrix.json").write_text(
            json.dumps(
                {
                    "gate": gate,
                    "consecutive_n": n,
                    "tolerance_sec": tol,
                    "policy": result["policy"],
                    "confusion_matrix": result["confusion_matrix"],
                    "metrics": result["metrics"],
                    "fp_breakdown": result["fp_breakdown"],
                    "decision_source_counts": result["decision_source_counts"],
                    "definitions": TIMED_DEFINITIONS,
                    "fp_subtype_definitions": FP_SUBTYPE_DEFINITIONS,
                    "per_video": result["per_video"],
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
        plot_confusion_matrix(
            ConfusionCounts(**result["confusion_matrix"]),
            n_dir / "confusion_matrix.png",
            title=(
                f"Hybrid {gate_label} motion+VLM  n={n}  tol=±{tol:g}s\n"
                f"acc={result['metrics']['accuracy']:.3f}  "
                f"f1={result['metrics']['f1']:.3f}"
            ),
        )
        print(
            f"n={n:2d}  CM={result['confusion_matrix']}  "
            f"acc={result['metrics']['accuracy']:.3f}  "
            f"f1={result['metrics']['f1']:.3f}"
        )

    best_n = max(
        results_by_n,
        key=lambda n: (
            results_by_n[n]["metrics"]["accuracy"] or 0.0,
            results_by_n[n]["metrics"]["f1"] or 0.0,
        ),
    )
    metrics_plot = output_dir / "metrics_vs_vlm_consecutive_n.png"
    counts_plot = output_dir / "confusion_counts_vs_vlm_consecutive_n.png"
    plot_metrics_vs_vlm_n(
        results_by_n,
        metrics_plot,
        gate=gate,
        motion_params={**motion_params, "tolerance_sec": tol},
        motion_metrics=motion_best.get("metrics"),
    )
    plot_cm_counts_vs_n(results_by_n, counts_plot, gate=gate)

    summary = {
        "gate": gate,
        "policy": _policy_text(gate),
        "tolerance_sec": tol,
        "motion_best_json": str(motion_best_json),
        "motion_parameters": motion_params,
        "motion_confusion_matrix": motion_best.get("confusion_matrix"),
        "motion_metrics": motion_best.get("metrics"),
        "vlm_experiment_dir": str(vlm_experiment_dir),
        "vlm_context_size": 5,
        "human_times": "from motion best_sweep (annotation_stream=augmented)",
        "best_vlm_consecutive_n": best_n,
        "best": {
            "vlm_consecutive_n": best_n,
            "confusion_matrix": results_by_n[best_n]["confusion_matrix"],
            "metrics": results_by_n[best_n]["metrics"],
            "fp_breakdown": results_by_n[best_n]["fp_breakdown"],
            "decision_source_counts": results_by_n[best_n]["decision_source_counts"],
        },
        "results_by_n": {
            str(n): {
                "confusion_matrix": results_by_n[n]["confusion_matrix"],
                "metrics": results_by_n[n]["metrics"],
                "fp_breakdown": results_by_n[n]["fp_breakdown"],
                "decision_source_counts": results_by_n[n]["decision_source_counts"],
                "confusion_matrix_json": str(output_dir / f"n_{n}" / "confusion_matrix.json"),
                "confusion_matrix_png": str(output_dir / f"n_{n}" / "confusion_matrix.png"),
            }
            for n in sorted(results_by_n)
        },
        "plots": {
            "metrics_vs_vlm_consecutive_n_png": str(metrics_plot),
            "confusion_counts_vs_vlm_consecutive_n_png": str(counts_plot),
        },
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\nBest VLM n={best_n}: {summary['best']}")
    print(f"Wrote {output_dir}")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Hybrid of motion best + VLM consecutive-n sweep (OR or AND)."
    )
    parser.add_argument(
        "--motion-best-json",
        type=Path,
        default=Path(
            "experiments/motion/joint_motion_param_sweep_curated2_tol5/"
            "augmented/best_sweep/best.json"
        ),
    )
    parser.add_argument(
        "--vlm-experiment-dir",
        type=Path,
        default=Path(
            "experiments/VLM/experiment_frames_sweep_gpt41_debounce_augmented_2_20260713_151950"
        ),
    )
    parser.add_argument(
        "--gate",
        choices=["or", "and"],
        default="or",
        help="Combine policy: or=either intervenes; and=both must intervene",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Defaults to hybrid/ for OR and hybrid_and/ for AND under the motion sweep.",
    )
    parser.add_argument("--tolerance-sec", type=float, default=None)
    args = parser.parse_args()
    output_dir = args.output_dir
    if output_dir is None:
        base = Path("experiments/motion/joint_motion_param_sweep_curated2_tol5")
        output_dir = base / ("hybrid_and" if args.gate == "and" else "hybrid")
    run(
        motion_best_json=args.motion_best_json,
        vlm_experiment_dir=args.vlm_experiment_dir,
        output_dir=output_dir,
        gate=args.gate,
        tolerance_sec=args.tolerance_sec,
    )


if __name__ == "__main__":
    main()
