#!/usr/bin/env python3
"""Plot human vs model intervention times for failure videos in an experiment."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import matplotlib.pyplot as plt

from experiment_libero10 import (
    apply_intervention_policy,
    export_failure_human_model_overlays,
    load_scored_videos,
)

# Human-labelled intervention times (seconds) for libero_10_augmented_curated failures.
HUMAN_INTERVENTION_TIMES_SEC: dict[str, float] = {
    "pick_up_the_book_and_place_it_in_the_back_compartment_of_the_caddy_failure_ep1": 7.0,
    "put_both_moka_pots_on_the_stove_failure_ep1": 43.0,
    "put_both_the_alphabet_soup_and_the_cream_cheese_box_in_the_basket_failure_ep1": 21.0,
    "put_both_the_alphabet_soup_and_the_tomato_sauce_in_the_basket_failure_ep1": 24.0,
    "put_both_the_cream_cheese_box_and_the_butter_in_the_basket_failure_ep1": 9.0,
    "put_the_black_bowl_in_the_bottom_drawer_of_the_cabinet_and_close_it_failure_ep1": 9.0,
    "put_the_white_mug_on_the_left_plate_and_put_the_yellow_and_white_mug_on_the_right_plate_failure_ep1": 12.0,
    "put_the_white_mug_on_the_plate_and_put_the_chocolate_pudding_to_the_right_of_the_plate_failure_ep1": 6.0,
    "put_the_yellow_and_white_mug_in_the_microwave_and_close_it_failure_ep1": 18.0,
    "turn_on_the_stove_and_put_the_moka_pot_on_it_failure_ep1": 20.0,
}


def _failure_stems() -> list[str]:
    return sorted(HUMAN_INTERVENTION_TIMES_SEC.keys())


def _model_intervention_times_by_n(
    batches,
    consecutive_ns: list[int],
    *,
    scoring_mode: str,
    confidence_threshold: float,
) -> dict[int, float | None]:
    out: dict[int, float | None] = {}
    for n in consecutive_ns:
        policy = apply_intervention_policy(
            batches,
            n,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
        )
        out[n] = policy["intervention_time_sec"]
    return out


WINDOW_AFTER_INTERVENTION_SEC = 20.0


def _confidence_series(batches, scoring_mode: str) -> tuple[list[float], list[float], str]:
    times = [b.center_time_sec for b in batches]
    if scoring_mode == "continuous":
        confidences = [b.confidence_score for b in batches]
        ylabel = "Confidence score"
    else:
        confidences = [float(b.confidence) for b in batches]
        ylabel = "Confidence (0=low, 1=high)"
    return times, confidences, ylabel


def _max_intervention_time(
    human_time_sec: float,
    model_time_sec: float | None,
) -> float:
    if model_time_sec is None:
        return human_time_sec
    return max(human_time_sec, model_time_sec)


def _max_intervention_time_all_n(
    human_time_sec: float,
    model_by_n: dict[int, float | None],
) -> float:
    model_times = [t for t in model_by_n.values() if t is not None]
    if not model_times:
        return human_time_sec
    return max(human_time_sec, max(model_times))


def _plot_x_window(human_time_sec: float, max_intervention_sec: float) -> tuple[float, float]:
    return 0.0, WINDOW_AFTER_INTERVENTION_SEC + max_intervention_sec


def plot_confidence_vs_time_all_n(
    *,
    stem: str,
    batches,
    human_time_sec: float,
    model_by_n: dict[int, float | None],
    consecutive_ns: list[int],
    output_path: Path,
    scoring_mode: str,
) -> None:
    times, confidences, ylabel = _confidence_series(batches, scoring_mode)
    max_intervention = _max_intervention_time_all_n(human_time_sec, model_by_n)

    fig, ax = plt.subplots(figsize=(11, 5))
    ax.step(times, confidences, where="post", color="#1f77b4", linewidth=2, label="Model confidence")
    ax.scatter(times, confidences, color="#1f77b4", s=28, zorder=3)

    ax.axvline(
        human_time_sec,
        color="gray",
        linestyle=":",
        linewidth=2.5,
        label=f"Human intervention ({human_time_sec:.0f}s)",
        zorder=2,
    )
    for n in consecutive_ns:
        model_t = model_by_n.get(n)
        if model_t is not None:
            ax.axvline(
                model_t,
                color="red",
                linestyle=":",
                linewidth=1.5,
                alpha=0.55,
                label=f"Model n={n} ({model_t:.0f}s)",
                zorder=1,
            )

    ax.set_xlim(*_plot_x_window(human_time_sec, max_intervention))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(stem.replace("_", " "))
    ax.set_ylim(-0.05, 1.05 if scoring_mode == "binary" else max(confidences) + 0.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=7, ncol=2)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_confidence_vs_time_for_failure(
    *,
    stem: str,
    batches,
    human_time_sec: float,
    model_time_sec: float | None,
    consecutive_n: int,
    output_path: Path,
    scoring_mode: str,
) -> None:
    times, confidences, ylabel = _confidence_series(batches, scoring_mode)
    max_intervention = _max_intervention_time(human_time_sec, model_time_sec)

    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.step(times, confidences, where="post", color="#1f77b4", linewidth=2, label="Model confidence")
    ax.scatter(times, confidences, color="#1f77b4", s=28, zorder=3)

    ax.axvline(
        human_time_sec,
        color="gray",
        linestyle=":",
        linewidth=2,
        label=f"Human intervention ({human_time_sec:.0f}s)",
    )
    if model_time_sec is not None:
        ax.axvline(
            model_time_sec,
            color="red",
            linestyle=":",
            linewidth=2,
            label=f"Model intervention n={consecutive_n} ({model_time_sec:.0f}s)",
        )
    else:
        ax.axvline(
            times[-1] if times else 0.0,
            color="red",
            linestyle=":",
            linewidth=1.5,
            alpha=0.4,
            label=f"Model: no intervention (n={consecutive_n})",
        )

    ax.set_xlim(*_plot_x_window(human_time_sec, max_intervention))
    ax.set_xlabel("Time (s)")
    ax.set_ylabel(ylabel)
    ax.set_title(stem.replace("_", " "))
    ax.set_ylim(-0.05, 1.05 if scoring_mode == "binary" else max(confidences) + 0.05)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_intervention_time_error_vs_n(
    *,
    consecutive_ns: list[int],
    errors_by_stem: dict[str, list[float | None]],
    output_path: Path,
) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))

    mean_errors: list[float | None] = []
    median_errors: list[float | None] = []
    for idx in range(len(consecutive_ns)):
        vals = [errors[idx] for errors in errors_by_stem.values() if errors[idx] is not None]
        mean_errors.append(sum(vals) / len(vals) if vals else None)
        median_errors.append(statistics.median(vals) if vals else None)

    ax.plot(
        consecutive_ns,
        mean_errors,
        color="black",
        linewidth=2.5,
        marker="o",
        label="Mean |error| (10 failure videos)",
    )
    ax.plot(
        consecutive_ns,
        median_errors,
        color="#1f77b4",
        linewidth=2.5,
        marker="s",
        label="Median |error| (10 failure videos)",
    )

    for n, err in zip(consecutive_ns, mean_errors):
        if err is not None:
            ax.annotate(
                f"{err:.1f}",
                (n, err),
                textcoords="offset points",
                xytext=(0, 8),
                ha="center",
                fontsize=8,
            )
    for n, err in zip(consecutive_ns, median_errors):
        if err is not None:
            ax.annotate(
                f"{err:.1f}",
                (n, err),
                textcoords="offset points",
                xytext=(0, -12),
                ha="center",
                fontsize=8,
                color="#1f77b4",
            )

    ax.set_xlabel("Consecutive low-confidence batches (n)")
    ax.set_ylabel("|Model intervention time − human time| (s)")
    ax.set_title("Mean and median intervention timing error vs n (failure videos)")
    ax.set_xticks(consecutive_ns)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def run_human_intervention_analysis(
    experiment_dir: Path,
    *,
    output_dir: Path | None = None,
    human_times: dict[str, float] | None = None,
    overlay_n: int | None = 5,
) -> dict:
    experiment_dir = experiment_dir.resolve()
    output_dir = (output_dir or experiment_dir / "human_intervention_analysis").resolve()
    confidence_dir = output_dir / "confidence_vs_time"
    human_times = human_times or HUMAN_INTERVENTION_TIMES_SEC

    config = json.loads((experiment_dir / "experiment_config.json").read_text(encoding="utf-8"))
    controlled = config.get("controlled", {})
    scoring_mode = controlled.get("scoring_mode", "binary")
    confidence_threshold = controlled.get("confidence_threshold") or 0.5
    consecutive_ns = sorted(int(n) for n in config.get("consecutive_ns", []))

    scored_by_stem = {Path(v.video_name).stem: v for v in load_scored_videos(experiment_dir)}

    errors_by_stem: dict[str, list[float | None]] = {}
    records: list[dict] = []

    for stem in _failure_stems():
        if stem not in human_times:
            continue
        video = scored_by_stem.get(stem)
        if video is None:
            raise FileNotFoundError(f"Missing VLM scores for {stem}")

        human_t = human_times[stem]
        model_by_n = _model_intervention_times_by_n(
            video.batches,
            consecutive_ns,
            scoring_mode=scoring_mode,
            confidence_threshold=confidence_threshold,
        )

        stem_errors: list[float | None] = []
        for n in consecutive_ns:
            model_t = model_by_n[n]
            if model_t is None:
                stem_errors.append(None)
            else:
                stem_errors.append(abs(model_t - human_t))

            plot_confidence_vs_time_for_failure(
                stem=stem,
                batches=video.batches,
                human_time_sec=human_t,
                model_time_sec=model_t,
                consecutive_n=n,
                output_path=confidence_dir / f"n_{n}" / f"{stem}.png",
                scoring_mode=scoring_mode,
            )
            records.append(
                {
                    "stem": stem,
                    "consecutive_n": n,
                    "human_intervention_time_sec": human_t,
                    "model_intervention_time_sec": model_t,
                    "absolute_error_sec": (
                        None if model_t is None else abs(model_t - human_t)
                    ),
                }
            )
        errors_by_stem[stem] = stem_errors

        plot_confidence_vs_time_all_n(
            stem=stem,
            batches=video.batches,
            human_time_sec=human_t,
            model_by_n=model_by_n,
            consecutive_ns=consecutive_ns,
            output_path=confidence_dir / f"{stem}.png",
            scoring_mode=scoring_mode,
        )

    error_plot_path = output_dir / "intervention_time_error_vs_n.png"
    plot_intervention_time_error_vs_n(
        consecutive_ns=consecutive_ns,
        errors_by_stem=errors_by_stem,
        output_path=error_plot_path,
    )

    overlay_manifest: dict | None = None
    if overlay_n is not None:
        overlay_manifest = export_failure_human_model_overlays(
            experiment_dir,
            overlay_n,
            human_times,
            output_dir=output_dir / f"n_{overlay_n}_failure_overlays",
        )

    summary = {
        "experiment_dir": str(experiment_dir),
        "output_dir": str(output_dir),
        "scoring_mode": scoring_mode,
        "consecutive_ns": consecutive_ns,
        "human_intervention_times_sec": human_times,
        "records": records,
        "plots": {
            "confidence_vs_time_dir": str(confidence_dir),
            "intervention_time_error_vs_n_png": str(error_plot_path),
        },
    }
    if overlay_manifest is not None:
        summary["plots"]["failure_overlays_dir"] = str(
            output_dir / f"n_{overlay_n}_failure_overlays"
        )
        summary["failure_overlays"] = overlay_manifest
    (output_dir / "human_intervention_analysis.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Plot human vs model intervention timing for failure videos."
    )
    parser.add_argument("--experiment-dir", type=Path, required=True)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Default: <experiment-dir>/human_intervention_analysis/",
    )
    parser.add_argument(
        "--overlay-n",
        type=int,
        default=5,
        help="Write human+model intervention overlay videos at this n (default: 5; use 0 to skip)",
    )
    args = parser.parse_args()

    summary = run_human_intervention_analysis(
        args.experiment_dir,
        output_dir=args.output_dir,
        overlay_n=args.overlay_n if args.overlay_n > 0 else None,
    )
    print(f"Wrote analysis -> {summary['output_dir']}")
    print(f"  Per-video confidence plots -> {summary['plots']['confidence_vs_time_dir']}/n_<N>/")
    print(f"  Error vs n -> {summary['plots']['intervention_time_error_vs_n_png']}")
    if "failure_overlays_dir" in summary.get("plots", {}):
        print(f"  Failure overlays (n={args.overlay_n}) -> {summary['plots']['failure_overlays_dir']}/")


if __name__ == "__main__":
    main()
