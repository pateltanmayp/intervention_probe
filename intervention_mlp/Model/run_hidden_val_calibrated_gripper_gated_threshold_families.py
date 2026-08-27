#!/usr/bin/env python3
"""Alternative gate-relative threshold parameterizations vs the additive baseline.

No model is trained.  The frozen score curves and exact 3-second gripper gates
of the gate-relative (additive) exponential experiment are reused.  Three
alternative decay shapes are searched with the SAME protocol — per
leave-one-task-out fold, gated validation episodes select the parameters,
which are then frozen for the held-out task:

* ``linear``    theta(t) = c + a * max(0, 1 - b*(t - gate_start))
* ``logistic``  theta(t) = c + 2a * sigmoid(-b*(t - gate_start))
* ``power``     theta(t) = c + a * (1 + t - gate_start)**(-b)

Every family shares the additive baseline's anchors — theta = c + a at each
gate opening, decaying toward the floor c, with a,b,c >= 0 and a + c <= 1 —
and nests the exact constant grid at b = 0, so differences are purely about
the decay shape.  The stored additive exponential experiment is the untouched
baseline for comparison.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Sequence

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
    canonical,
    select_row,
    valid_params,
)
from intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_exponential_additive import (
    DEFAULT_CURVES,
    DEFAULT_SOURCE,
    GateGeometry,
    build_geometry_map,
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
    gate_episode_curve,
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

DEFAULT_BASELINE = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_exponential_threshold_additive"
)
DEFAULT_OUTPUT = (
    REPO_ROOT
    / "experiments/HiddenMLP/"
    "val_calibrated_1frame_soft_gripper_active_3s_threshold_families"
)

Kernel = Callable[[np.ndarray, np.ndarray], np.ndarray]


def linear_kernel(b: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, 1.0 - b * tau)


def logistic_kernel(b: np.ndarray, tau: np.ndarray) -> np.ndarray:
    z = np.clip(b * tau, 0.0, 60.0)
    return 2.0 / (1.0 + np.exp(z))


def power_kernel(b: np.ndarray, tau: np.ndarray) -> np.ndarray:
    return np.power(1.0 + tau, -b)


FAMILIES: dict[str, dict[str, Any]] = {
    "linear": {
        "kernel": linear_kernel,
        "rule": "theta(t)=c+a*max(0,1-b*(t-gate_start))",
        "broad_b": BROAD_B,
        "b_zero_ladder": (0.0, 0.005, 0.01, 0.02, 0.04),
        "b_max": 2.0,
    },
    "logistic": {
        "kernel": logistic_kernel,
        "rule": "theta(t)=c+2a*sigmoid(-b*(t-gate_start))",
        "broad_b": BROAD_B,
        "b_zero_ladder": (0.0, 0.005, 0.01, 0.02, 0.04),
        "b_max": 2.0,
    },
    "power": {
        "kernel": power_kernel,
        "rule": "theta(t)=c+a*(1+t-gate_start)**(-b)",
        "broad_b": (0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0),
        "b_zero_ladder": (0.0, 0.025, 0.05, 0.1, 0.2),
        "b_max": 16.0,
    },
}
FAMILY_COLORS = {
    "constant": "#8c8c8c",
    "exponential_absolute": "#9ecae1",
    "exponential_additive": "#4c78a8",
    "linear": "#f58518",
    "logistic": "#54a24b",
    "power": "#e45756",
}


def theta_at(
    tau: np.ndarray | float, params: Sequence[float], kernel: Kernel
) -> np.ndarray:
    a, b, c = (float(v) for v in params)
    tau = np.asarray(tau, dtype=np.float64)
    return c + a * kernel(np.asarray(b), tau)


def broad_candidates_family(broad_b: Sequence[float]) -> list[tuple[float, float, float]]:
    candidates: set[tuple[float, float, float]] = set()
    for c in np.arange(0.0, 1.0 + 1e-9, BROAD_C_STEP):
        for a in np.arange(0.0, 1.0 - c + 1e-9, BROAD_A_STEP):
            for b in broad_b:
                params = canonical((a, b, c))
                if valid_params(params):
                    candidates.add(params)
    for threshold in np.arange(0.0, 1.0 + 1e-9, CONSTANT_STEP):
        candidates.add(canonical((0.0, 0.0, threshold)))
    return sorted(candidates)


def local_candidates_family(
    center: Sequence[float],
    step: float,
    *,
    b_zero_ladder: Sequence[float],
    b_max: float,
) -> list[tuple[float, float, float]]:
    a0, b0, c0 = center
    ac_offsets = (-2 * step, -step, 0.0, step, 2 * step)
    if b0 == 0.0:
        b_values = tuple(b_zero_ladder)
    else:
        b_values = tuple(min(b_max, b0 * factor) for factor in (0.5, 0.75, 1, 1.5, 2))
    candidates = {
        canonical((a0 + da, b, c0 + dc))
        for da in ac_offsets
        for dc in ac_offsets
        for b in b_values
        if valid_params((a0 + da, b, c0 + dc))
    }
    candidates.add(canonical(center))
    return sorted(candidates)


def model_times_grid(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    candidates: Sequence[tuple[float, float, float]],
    kernel: Kernel,
) -> tuple[np.ndarray, np.ndarray]:
    params = np.asarray(candidates, dtype=np.float64)
    model_times = np.full((len(episodes), len(candidates)), np.nan)
    theta_sum = np.zeros(len(candidates), dtype=np.float64)
    theta_n = 0
    for ep_index, episode in enumerate(episodes):
        ends, rel, enabled = geometry[episode.name]
        threshold = params[:, 2, None] + params[:, 0, None] * kernel(
            params[:, 1, None], rel[None, :]
        )
        crossed = episode.scores[None, :] >= threshold
        any_crossed = crossed.any(axis=1)
        first = crossed.argmax(axis=1)
        model_times[ep_index, any_crossed] = ends[first[any_crossed]]
        if enabled.any():
            theta_sum += threshold[:, enabled].sum(axis=1)
            theta_n += int(enabled.sum())
    return model_times, theta_sum / max(theta_n, 1)


def candidate_metrics(
    episodes: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    candidates: Sequence[tuple[float, float, float]],
    kernel: Kernel,
    *,
    k: float,
) -> list[dict[str, Any]]:
    times, mean_theta = model_times_grid(episodes, geometry, candidates, kernel)
    human = np.asarray(
        [np.nan if ep.human_first_sec is None else ep.human_first_sec for ep in episodes]
    )
    has_model = ~np.isnan(times)
    has_human = ~np.isnan(human)[:, None]
    within = np.abs(times - human[:, None]) <= k
    tp = (has_model & has_human & within).sum(axis=0)
    tn = (~has_model & ~has_human).sum(axis=0)
    fp = (has_model & (~has_human | ~within)).sum(axis=0)
    fn = (~has_model & has_human).sum(axis=0)
    rows: list[dict[str, Any]] = []
    for index, params in enumerate(candidates):
        rows.append(
            {
                "params": list(params),
                "mean_theta": float(mean_theta[index]),
                **counts_to_metrics(
                    {
                        "tp": int(tp[index]),
                        "fp": int(fp[index]),
                        "fn": int(fn[index]),
                        "tn": int(tn[index]),
                    }
                ),
            }
        )
    return rows


def search_params(
    validation: Sequence[EpisodeCurve],
    geometry: dict[str, GateGeometry],
    family: dict[str, Any],
    *,
    k: float,
    objective: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    kernel = family["kernel"]
    broad = broad_candidates_family(family["broad_b"])
    broad_rows = candidate_metrics(validation, geometry, broad, kernel, k=k)
    best = select_row(broad_rows, objective)
    stages = [{"name": "broad", "candidate_count": len(broad), "selected": best}]
    seen = set(broad)
    for round_index, step in enumerate(LOCAL_AC_STEPS, start=1):
        local = [
            p
            for p in local_candidates_family(
                best["params"],
                step,
                b_zero_ladder=family["b_zero_ladder"],
                b_max=family["b_max"],
            )
            if p not in seen
        ]
        seen.update(local)
        rows = candidate_metrics(validation, geometry, local, kernel, k=k) if local else []
        best = select_row([best, *rows], objective)
        stages.append(
            {
                "name": f"local_{round_index}",
                "a_c_step": step,
                "new_candidate_count": len(local),
                "selected": best,
            }
        )
    return best, {"total_unique_candidates": len(seen), "stages": stages}


def first_crossing(
    episode: EpisodeCurve,
    geometry: GateGeometry,
    params: Sequence[float],
    kernel: Kernel,
) -> tuple[float | None, float | None, float | None, int | None]:
    ends, rel, enabled = geometry
    thresholds = theta_at(rel, params, kernel)
    hits = np.flatnonzero(enabled & (episode.scores >= thresholds))
    if not len(hits):
        return None, None, None, None
    index = int(hits[0])
    return (
        float(ends[index]),
        float(thresholds[index]),
        float(episode.scores[index]),
        index,
    )


def evaluate(
    folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    gates: dict[str, list[tuple[float, float]]],
    geometry: dict[str, GateGeometry],
    family_name: str,
    family: dict[str, Any],
    *,
    k: float,
    objective: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    kernel = family["kernel"]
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
    for label, validation, test in folds:
        val_names = {ep.name for ep in validation}
        assert val_names.isdisjoint({ep.name for ep in test})
        best, search = search_params(
            validation, geometry, family, k=k, objective=objective
        )
        params = tuple(best["params"])
        search["validation_episode_count"] = len(validation)
        search["held_out_used_in_search"] = False
        search_records[label] = search
        counts = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        subtypes = {key: 0 for key in pooled_fp}
        for episode in test:
            ep_geometry = geometry[episode.name]
            model_t, theta_detection, score_detection, hit_index = first_crossing(
                episode, ep_geometry, params, kernel
            )
            subtype = fp_subtype(human_t=episode.human_first_sec, model_t=model_t, k=k)
            cell = "fp" if subtype.startswith("fp") else subtype
            counts[cell] += 1
            subtypes[subtype] += 1
            intervals = gates[episode.name]
            if model_t is not None:
                assert bool(times_in_intervals(np.asarray([model_t]), intervals)[0])
                _, rel, enabled = ep_geometry
                assert hit_index is not None and enabled[hit_index]
                thresholds = theta_at(rel, params, kernel)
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
                    "threshold_type": f"gate_relative_{family_name}",
                    "threshold_params": {
                        "a": params[0],
                        "b": params[1],
                        "c": params[2],
                        "kernel": family_name,
                        "time_origin": "gate_start",
                    },
                    "threshold": theta_detection,
                    "score_at_detection": score_detection,
                    "human_first_sec": episode.human_first_sec,
                    "model_first_sec": model_t,
                    "gate_intervals_sec": [[a, b] for a, b in intervals],
                    "label": cell.upper(),
                    "subtype": subtype,
                    "correct": cell in ("tp", "tn"),
                }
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
                "threshold_params": {
                    "a": params[0],
                    "b": params[1],
                    "c": params[2],
                    "kernel": family_name,
                    "time_origin": "gate_start",
                },
                "mean_validation_theta": best["mean_theta"],
                "validation_metrics": {
                    "accuracy": best["accuracy"],
                    "f1": best["f1"],
                },
                "fp_split": subtypes,
                **counts_to_metrics(counts),
            }
        )
    result = {
        "objective": objective,
        "k": k,
        "pooled": counts_to_metrics(pooled),
        "pooled_fp_split": pooled_fp,
        "per_task": per_task,
        "parameters": {row["fold"]: row["threshold_params"] for row in per_task},
        "episodes": episodes,
    }
    return result, search_records


def internal_assertions(
    gated_folds: Sequence[tuple[str, list[EpisodeCurve], list[EpisodeCurve]]],
    geometry: dict[str, GateGeometry],
) -> dict[str, Any]:
    tau = np.linspace(0.0, 100.0, 1001)
    checked = 0
    for name, family in FAMILIES.items():
        kernel = family["kernel"]
        for params in ((0, 0, 0), (0.3, 0, 0.4), (0.8, 0.2, 0.2), (0, 1.6, 1)):
            values = theta_at(tau, params, kernel)
            assert np.all(np.diff(values) <= 1e-12), name
            assert np.all((values >= -1e-12) & (values <= 1 + 1e-12)), name
            checked += 1
        # theta returns to exactly c + a at every gate start.
        assert abs(float(theta_at(0.0, (0.25, 0.7, 0.5), kernel)) - 0.75) < 1e-12
        checked += 1

    # Shape sanity at (a=0.4, b, c=0.5), tau=2s: linear hits its floor at
    # tau=1/b, logistic halves near 1.1/b, power keeps a heavy tail.
    assert float(theta_at(2.0, (0.4, 0.5, 0.5), linear_kernel)) == 0.5
    assert 0.5 < float(theta_at(2.0, (0.4, 0.5, 0.5), power_kernel)) < 0.9
    logi = float(theta_at(2.0, (0.4, 0.5, 0.5), logistic_kernel))
    assert 0.5 < logi < 0.9
    checked += 3

    # b=0 must reproduce the exact scalar threshold a+c on real gated curves.
    sample = [ep for _, val, test in gated_folds for ep in (*val, *test)][:40]
    for episode in sample:
        ep_geometry = geometry[episode.name]
        for name, family in FAMILIES.items():
            for threshold in (0.0, 0.5, 0.9, 0.92, 1.0):
                t_kernel = first_crossing(
                    episode, ep_geometry, (0.0, 0.0, threshold), family["kernel"]
                )[0]
                assert t_kernel == episode.first_positive(float(threshold)), name
                checked += 1
            assert (
                first_crossing(episode, ep_geometry, (0.3, 0.0, 0.4), family["kernel"])[0]
                == episode.first_positive(0.7)
            ), name
            checked += 1
    return {
        "passed": True,
        "b0_constant_equivalence": True,
        "threshold_non_increasing_and_bounded": True,
        "gate_start_reset_verified": True,
        "queries": checked,
    }


def plot_threshold_curves(
    family_results: dict[str, dict[str, Any]],
    baseline_params: dict[str, dict[str, float]],
    path: Path,
) -> None:
    tau = np.linspace(0, 15, 500)
    names = ["exponential_additive (baseline)", *FAMILIES]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.2), sharey=True)
    for ax, name in zip(np.atleast_1d(axes), names):
        if name.startswith("exponential"):
            for fold, p in baseline_params.items():
                ax.plot(
                    tau, p["c"] + p["a"] * np.exp(-p["b"] * tau), label=fold, linewidth=1.2
                )
        else:
            kernel = FAMILIES[name]["kernel"]
            primary = family_results[name][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
            for row in primary["per_task"]:
                p = row["threshold_params"]
                ax.plot(
                    tau,
                    theta_at(tau, (p["a"], p["b"], p["c"]), kernel),
                    label=row["fold"],
                    linewidth=1.2,
                )
        ax.set_title(name, fontsize=11)
        ax.set_xlabel("time since gate start (s)")
        ax.set_ylim(0.4, 1.02)
        ax.grid(alpha=0.25)
    np.atleast_1d(axes)[0].set_ylabel("theta")
    np.atleast_1d(axes)[0].legend(ncol=2, fontsize=6.5)
    fig.suptitle(
        "Validation-selected gate-relative thresholds by family (k=±1s, accuracy)"
    )
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def plot_family_comparison(rows: list[dict[str, Any]], path: Path) -> None:
    labels = [row["family"] for row in rows]
    acc = [row["accuracy"] for row in rows]
    f1 = [row["f1"] for row in rows]
    x = np.arange(len(labels), dtype=float)
    fig, ax = plt.subplots(figsize=(12, 5.5))
    bars_a = ax.bar(
        x - 0.2, acc, 0.4, label="accuracy",
        color=[FAMILY_COLORS[row["family"]] for row in rows],
        edgecolor="black", linewidth=0.6,
    )
    bars_f = ax.bar(
        x + 0.2, f1, 0.4, label="F1",
        color=[FAMILY_COLORS[row["family"]] for row in rows],
        edgecolor="black", linewidth=0.6, alpha=0.55, hatch="//",
    )
    for bars in (bars_a, bars_f):
        for bar in bars:
            ax.annotate(
                f"{bar.get_height():.4f}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                textcoords="offset points", xytext=(0, 3),
                ha="center", fontsize=8,
            )
    baseline = next(row for row in rows if row["family"] == "exponential_additive")
    ax.axhline(
        baseline["accuracy"], color="#4c78a8", linestyle="--", linewidth=1.1,
        label=f"additive exponential baseline accuracy = {baseline['accuracy']:.4f}",
    )
    ax.set_xticks(x, labels, rotation=12, fontsize=9)
    ax.set_ylim(0.5, 0.75)
    ax.set_ylabel("pooled held-out metric (k=±1s, accuracy objective)")
    ax.set_title(
        "Gate-relative threshold parameterizations — same gates, search, and protocol"
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def plot_per_task_families(
    family_results: dict[str, dict[str, Any]],
    baseline_per_task: dict[str, float],
    path: Path,
) -> None:
    names = ["exponential_additive", *FAMILIES]
    folds = sorted(baseline_per_task, key=lambda s: (len(s), s))
    x = np.arange(len(folds) + 1, dtype=float)
    x[-1] += 0.6
    w = 0.8 / len(names)
    fig, ax = plt.subplots(figsize=(13.5, 5.5))
    for mi, name in enumerate(names):
        if name == "exponential_additive":
            vals = [baseline_per_task[f] for f in folds]
        else:
            primary = family_results[name][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
            by_fold = {row["fold"]: row["accuracy"] for row in primary["per_task"]}
            vals = [by_fold[f] for f in folds]
        vals.append(float(np.mean(vals)))
        off = (mi - (len(names) - 1) / 2) * w
        ax.bar(
            x + off, vals, w, color=FAMILY_COLORS[name],
            edgecolor="black", linewidth=0.4, label=name,
        )
        for xi, v in zip(x + off, vals):
            ax.text(xi, v + 0.012, f"{v:.2f}", ha="center", fontsize=6, rotation=90)
    ax.axvline((x[-2] + x[-1]) / 2, color="gray", linewidth=0.8, linestyle="--")
    ax.set_xticks(x, folds + ["MEAN"])
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("held-out accuracy (k=±1s)")
    ax.set_title("Per-task accuracy by threshold family (validation-calibrated)")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)
    ax.legend(ncol=len(names), fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150, metadata=PNG_STABLE_METADATA)
    plt.close(fig)


def render_readme(core: dict[str, Any], command: str) -> str:
    table = "\n".join(
        f"| {row['family']} | {row['accuracy']:.4f} | {row['f1']:.4f} "
        f"| {row['accuracy'] - core['baseline_headline']['accuracy']:+.4f} |"
        for row in core["family_comparison_table"]
    )
    params_blocks = []
    for name in FAMILIES:
        primary = core["results"][name][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
        lines = "\n".join(
            f"- {fold}: a={p['a']:.4g}, b={p['b']:.4g}, c={p['c']:.4g}"
            for fold, p in primary["parameters"].items()
        )
        params_blocks.append(f"### {name}\n\n{FAMILIES[name]['rule']}\n\n{lines}")
    return f"""# Gate-relative threshold parameterizations (active-3s gates)

Deterministic post-processing of the exact frozen active_3s score curves; no
retraining. Same gates, gate-relative time origin, deterministic search
(broad grid + two local refinements), constraints (a,b,c >= 0, a+c <= 1), and
constant-threshold nesting at b=0 as the additive exponential baseline
(`{core['inputs']['baseline_dir']}`), which is left untouched. Only the decay
shape changes.

## Reproduce

```bash
{command}
```

## Headline comparison (k=±1s, validation accuracy objective)

| family | accuracy | F1 | acc vs additive exp |
|---|---|---|---|
{table}

## Selected fold parameters

{params_blocks[0]}

{params_blocks[1]}

{params_blocks[2]}

`results.json` has all k=.5/1/2 accuracy/F1 objectives, search records, and
per-episode diagnostics per family; `repro_manifest.json` records hashes and
checks.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--curves", type=Path, default=DEFAULT_CURVES)
    parser.add_argument("--source-dir", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--baseline-dir", type=Path, default=DEFAULT_BASELINE)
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

    family_results: dict[str, dict[str, Any]] = {}
    family_searches: dict[str, dict[str, Any]] = {}
    for name, family in FAMILIES.items():
        results: dict[str, Any] = {}
        searches: dict[str, Any] = {}
        for k in args.ks:
            for objective in OBJECTIVES:
                key = f"k{k:g}_{objective}"
                results[key], searches[key] = evaluate(
                    gated_folds, gates, geometry, name, family, k=k, objective=objective
                )
                pooled = results[key]["pooled"]
                print(
                    f"{name:9s} {key}: acc={pooled['accuracy']:.6f} "
                    f"f1={pooled['f1']:.6f} TP={pooled['TP']} FP={pooled['FP']} "
                    f"FN={pooled['FN']} TN={pooled['TN']}"
                )
        family_results[name] = results
        family_searches[name] = searches

    baseline_path = args.baseline_dir / "results.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    baseline_headline = baseline["headline"]
    baseline_primary = baseline["results"][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
    baseline_per_task = {
        row["fold"]: row["accuracy"] for row in baseline_primary["per_task"]
    }
    constant_ref = baseline["constant_active_3s_reference"]["constant"]
    absolute_ref = baseline["exponential_baseline_comparison"][
        "episode_absolute_exponential"
    ]

    comparison_table = [
        {
            "family": "constant",
            "accuracy": float(constant_ref["accuracy"]),
            "f1": float(constant_ref["f1"]),
        },
        {
            "family": "exponential_absolute",
            "accuracy": float(absolute_ref["accuracy"]),
            "f1": float(absolute_ref["f1"]),
        },
        {
            "family": "exponential_additive",
            "accuracy": float(baseline_headline["accuracy"]),
            "f1": float(baseline_headline["f1"]),
        },
    ]
    comparisons: dict[str, Any] = {}
    for name in FAMILIES:
        pooled = family_results[name][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]["pooled"]
        comparison_table.append(
            {"family": name, "accuracy": pooled["accuracy"], "f1": pooled["f1"]}
        )
        comparisons[name] = {
            "deltas_vs_additive_exponential": {
                metric: float(pooled[metric]) - float(baseline_headline[metric])
                for metric in ("accuracy", "precision", "recall", "f1")
            },
            "count_deltas": {
                field: int(pooled[field]) - int(baseline_headline[field])
                for field in ("TP", "FP", "FN", "TN")
            },
        }
    command = (
        f"cd {REPO_ROOT} && python -m "
        "intervention_mlp.Model.run_hidden_val_calibrated_gripper_gated_threshold_families "
        f"--output-dir {args.output_dir}"
    )
    core = {
        "protocol": {
            "method": (
                "frozen validation-selected gate-relative thresholds; three decay "
                "shapes sharing the additive baseline's anchors and search"
            ),
            "families": {name: family["rule"] for name, family in FAMILIES.items()},
            "shared_semantics": (
                "theta = c + a at every gate opening, decaying toward floor c "
                "with gate-relative time; b=0 nests the exact constant grid"
            ),
            "constraints": {"a": ">=0", "b": ">=0", "c": ">=0", "a_plus_c": "<=1"},
            "search": {
                "type": "deterministic broad grid plus two local refinements",
                "broad_a": {"start": 0, "stop": 1, "step": BROAD_A_STEP},
                "broad_c": {"start": 0, "stop": 1, "step": BROAD_C_STEP},
                "broad_b": {
                    name: list(family["broad_b"]) for name, family in FAMILIES.items()
                },
                "constant_grid": {"start": 0, "stop": 1, "step": CONSTANT_STEP},
                "local_a_c_steps": list(LOCAL_AC_STEPS),
                "tie_break": (
                    "objective, other metric, higher mean in-gate theta, "
                    "ascending (a,b,c)"
                ),
            },
            "gate": {
                "epsilon_m": args.epsilon,
                "tail_sec": args.tail_sec,
                "sampling_fps": args.steps_per_sec,
                "out_of_gate": "scores set to -infinity and cannot trigger",
            },
            "tolerances_k_sec": list(args.ks),
            "objectives": list(OBJECTIVES),
        },
        "inputs": {
            "baseline_dir": str(args.baseline_dir),
            "baseline_results_sha256": sha256_file(baseline_path),
            "score_curves": str(args.curves),
            "score_curves_content_sha256": curves_hash,
            "score_curves_file_sha256": sha256_file(args.curves),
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
            "family_assertions": assertions,
            "full_video_gate_equivalence": full_gate_sanity(
                [ep for _, val, test in folds for ep in (*val, *test)],
                np.arange(0.0, 1.0 + 1e-9, CONSTANT_STEP),
            ),
            "held_out_used_in_search": False,
        },
        "baseline_headline": {
            key: value for key, value in baseline_headline.items() if key != "parameters"
        },
        "family_comparison_table": comparison_table,
        "comparisons_vs_baseline": comparisons,
        "results": {
            name: {
                key: {f: v for f, v in result.items() if f != "episodes"}
                for key, result in results.items()
            }
            for name, results in family_results.items()
        },
        "search_records": family_searches,
        "per_episode": {
            name: family_results[name][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]["episodes"]
            for name in FAMILIES
        },
        "episode_gates": {
            name: [[a, b] for a, b in intervals]
            for name, intervals in sorted(gates.items())
        },
    }
    core_hash = hash_json_obj(core)
    out: Path = args.output_dir
    if args.verify:
        prior = json.loads((out / "results.json").read_text(encoding="utf-8"))
        prior_hash = hash_json_obj({k2: v for k2, v in prior.items() if k2 != "_meta"})
        print(f"verify: {'MATCH' if prior_hash == core_hash else 'DIFFER'} ({core_hash})")
        return 0 if prior_hash == core_hash else 3
    out.mkdir(parents=True, exist_ok=True)
    core["_meta"] = {"content_sha256": core_hash}
    results_hash = write_json_stable(out / "results.json", core)

    rows = []
    for name in FAMILIES:
        primary = family_results[name][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"]
        for source in primary["per_task"]:
            p = source["threshold_params"]
            rows.append(
                {
                    "family": name,
                    "task": source["task"],
                    "n": source["n"],
                    "a": p["a"],
                    "b": p["b"],
                    "c": p["c"],
                    "TP": source["TP"],
                    "FP": source["FP"],
                    "FN": source["FN"],
                    "TN": source["TN"],
                    "accuracy": source["accuracy"],
                    "precision": source["precision"],
                    "recall": source["recall"],
                    "F1": source["f1"],
                }
            )
    write_json_stable(out / "per_task_accuracy_f1.json", rows)
    with (out / "per_task_accuracy_f1.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    manifest = {
        "experiment": "hidden_mlp_active_3s_threshold_family_comparison",
        "reproduce": {"command": command, "verify": f"{command} --verify"},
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
            "The score curves, baseline results, and every source log are content-hashed.",
            "The additive exponential baseline directory is read-only input.",
        ],
    }
    manifest["stable_content_sha256"] = hash_json_obj(manifest)
    manifest["generated_utc"] = datetime.now(timezone.utc).isoformat()
    write_json_stable(out / "repro_manifest.json", manifest)
    (out / "README.md").write_text(render_readme(core, command), encoding="utf-8")

    plot_threshold_curves(
        family_results,
        {
            fold: {"a": p["a"], "b": p["b"], "c": p["c"]}
            for fold, p in baseline_primary["parameters"].items()
        },
        out / "threshold_curves.png",
    )
    plot_family_comparison(comparison_table, out / "family_comparison.png")
    plot_per_task_families(
        family_results, baseline_per_task, out / "per_task_family_accuracy.png"
    )
    for name in FAMILIES:
        plot_confusion(
            family_results[name][f"k{PARITY_K:g}_{PARITY_OBJECTIVE}"],
            out / f"episode_confusion_matrix_{name}.png",
            title=f"Gate-relative {name} threshold (k=±1s, objective=accuracy)",
        )
    print(f"Wrote artifacts -> {out}")
    print(f"results content sha256: {core_hash}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
