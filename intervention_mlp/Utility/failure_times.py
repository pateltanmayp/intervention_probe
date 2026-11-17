#!/usr/bin/env python3
"""Failure times from counterfactual rollouts (``failure_rollouts.py``).

``p(t)`` is the fraction of policy rollouts from the replayed state at frame
``t`` that succeed before the episode's deadline (the task's replan budget,
counted from the episode start). A non-increasing fit of ``p`` (weighted by
rollout count) gives the failure time: the first checkpoint where the fit is at
most ``--lost``, after which the episode (almost) never succeeds in time.
``irrecoverable_sec`` is the same with a fresh full budget from each state, i.e.
when the state itself is lost rather than the episode merely too slow.

Usage::

    python -m intervention_mlp.Utility.failure_times experiments/failure_times \\
        [--refine experiments/failure_times/refine.txt]

Writes ``<dir>/failure_times.csv`` and ``<dir>/human_vs_failure.png``. With
``--refine``, writes ``<run> <frames...>`` lines for every frame between each
failure time and the checkpoint before it, for a finer second pass.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times

FPS = 3.0
SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")


def nonincreasing_fit(y: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Weighted pool-adjacent-violators for a non-increasing sequence."""
    blocks: list[list[float]] = []  # [value, weight, length]
    for yi, wi in zip(y, w):
        blocks.append([yi, wi, 1])
        while len(blocks) > 1 and blocks[-2][0] < blocks[-1][0]:
            v2, w2, n2 = blocks.pop()
            v1, w1, n1 = blocks.pop()
            blocks.append([(v1 * w1 + v2 * w2) / (w1 + w2), w1 + w2, n1 + n2])
    return np.concatenate([[v] * n for v, _, n in blocks])


def success_curve(res: dict, deadline: bool = True):
    frames = np.array(sorted(int(f) for f in res["outcomes"]))
    outcomes = [res["outcomes"][str(f)] for f in frames]
    n = np.array([len(o) for o in outcomes], dtype=float)
    limit = [res["budget"] - f if deadline else res["budget"] for f in frames]
    p = np.array([sum(x is not None and x <= m for x in o) for o, m in zip(outcomes, limit)]) / n
    return frames, p, n, nonincreasing_fit(p, n)


def failure_frame(frames, fit, lost: float) -> int | None:
    idx = np.flatnonzero(fit <= lost)
    return int(frames[idx[0]]) if idx.size else None


def label(res: dict, lost: float, tol: float) -> dict:
    frames, p, n, fit = success_curve(res)
    f = failure_frame(frames, fit, lost)
    its = collect_intervention_times(SOURCE / res["run"] / "timestamp_annotations.json", streams=("augmented", "raw"))
    prev = frames[frames < f].max() if f is not None and (frames < f).any() else None
    full_frames, _, _, full_fit = success_curve(res, deadline=False)
    lost_state = failure_frame(full_frames, full_fit, lost)
    return {
        "run": res["run"],
        "task": int(res["run"][4]),
        "p_start": round(float(p[0]), 3) if frames[0] == 0 else None,
        "failure_sec": None if f is None else round(f / FPS, 3),
        # The failure lies in (previous checkpoint, failure frame].
        "failure_after_sec": None if prev is None else round(prev / FPS, 3),
        "irrecoverable_sec": None if lost_state is None else round(lost_state / FPS, 3),
        "human_sec": round(min(its), 3) if its else None,
        "replay_exact_at_failure": None if f is None else res["state_err"][str(f)] <= tol,
        "checkpoints": len(frames),
        "rollouts": int(n.sum()),
    }


def plot(rows: list[dict], path: Path) -> None:
    both = [r for r in rows if r["failure_sec"] is not None and r["human_sec"] is not None]
    fig, (a, b) = plt.subplots(1, 2, figsize=(11, 4.6))
    cmap = plt.get_cmap("tab10")
    for t in range(10):
        pts = [(r["failure_sec"], r["human_sec"]) for r in both if r["task"] == t]
        if pts:
            a.scatter(*zip(*pts), s=22, color=cmap(t), label=f"task {t}")
    lim = max([max(r["failure_sec"], r["human_sec"]) for r in both] + [1]) + 2
    a.plot([0, lim], [0, lim], "k--", lw=0.8)
    a.set(xlim=(0, lim), ylim=(0, lim), xlabel="failure time from rollouts (s)", ylabel="first human intervention (s)")
    a.legend(fontsize=7, ncol=2)
    a.set_title(f"{len(both)} failed episodes with both times")
    gap = np.array([r["human_sec"] - r["failure_sec"] for r in both])
    if gap.size:
        b.hist(gap, bins=np.arange(np.floor(gap.min()) - 1, np.ceil(gap.max()) + 2, 1.0), color="gray")
        b.axvline(0, color="k", lw=0.8)
        b.set_title(f"human − failure: median {np.median(gap):+.1f} s, human earlier in {np.mean(gap < 0):.0%}")
    b.set(xlabel="human intervention − failure time (s)", ylabel="episodes")
    fig.tight_layout()
    fig.savefig(path, dpi=130)


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out_dir", type=Path)
    p.add_argument("--lost", type=float, default=0.2, help="Success rate at or below which a state counts as lost.")
    p.add_argument("--tol", type=float, default=1e-3, help="Robot-state replay error counted as exact.")
    p.add_argument("--refine", type=Path)
    args = p.parse_args()
    results = [json.loads(f.read_text()) for f in sorted((args.out_dir / "rollouts").glob("Task*.json"))]
    rows = [label(r, args.lost, args.tol) for r in results]
    with open(args.out_dir / "failure_times.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    plot(rows, args.out_dir / "human_vs_failure.png")
    if args.refine:
        lines = []
        for r in rows:
            if r["failure_sec"] is not None:
                hi = round(r["failure_sec"] * FPS)
                lo = hi if r["failure_after_sec"] is None else round(r["failure_after_sec"] * FPS)
                lines.append(f"{SOURCE / r['run']} " + " ".join(str(f) for f in range(lo, hi + 1)))
        args.refine.write_text("\n".join(lines) + "\n")
    found = [r for r in rows if r["failure_sec"] is not None]
    print(f"{len(rows)} episodes, failure time found for {len(found)}; wrote {args.out_dir / 'failure_times.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
