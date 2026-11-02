#!/usr/bin/env python3
"""Compare evaluated runs from their ``results.json`` files.

Usage::

    python -m intervention_mlp.Utility.compare_runs NAME=path/to/results.json ...

Prints pooled accuracy/F1 per tolerance, the k=1s per-episode breakdown
(on time / late / early / missed / clean correct / clean false alarm), and
per-task accuracy.  Breakdown counts are checked against the pooled confusion.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

TOLERANCES = ("k0.5_accuracy", "k1_accuracy", "k2_accuracy")


def load(spec: str) -> tuple[str, dict]:
    name, sep, path = spec.partition("=")
    if not sep:
        raise ValueError(f"expected NAME=PATH, got {spec!r}")
    return name, json.loads(Path(path).read_text(encoding="utf-8"))


def breakdown(result: dict, key: str = "k1_accuracy") -> dict[str, float]:
    episodes = result["per_episode"][key]
    pooled = result["results"][key]["pooled"]
    sub = Counter(e["subtype"] for e in episodes)
    false_pos = sub["fp_late"] + sub["fp_early"] + sub["fp_no_human"]
    if (sub["tp"], false_pos, sub["fn"], sub["tn"]) != (
        pooled["TP"], pooled["FP"], pooled["FN"], pooled["TN"]
    ):
        raise AssertionError(f"{key}: per-episode subtypes disagree with pooled confusion")
    offsets = [
        e["model_first_sec"] - e["human_first_sec"]
        for e in episodes
        if e["human_first_sec"] is not None and e["model_first_sec"] is not None
    ]
    return {
        "on_time": sub["tp"],
        "late": sub["fp_late"],
        "early": sub["fp_early"],
        "missed": sub["fn"],
        "clean_correct": sub["tn"],
        "clean_false_alarm": sub["fp_no_human"],
        "median_offset_sec": float(np.median(offsets)) if offsets else float("nan"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", help="NAME=path/to/results.json")
    parser.add_argument(
        "--thresholds",
        action="store_true",
        help=(
            "Also print each run's validation-chosen k=1s threshold (a, b, c) per task, "
            "in seconds of predicted time-to-go for time-to-intervention runs."
        ),
    )
    args = parser.parse_args()
    runs = [load(spec) for spec in args.runs]
    width = max(len(name) for name, _ in runs)

    print("Pooled accuracy / F1")
    print(f"{'run':{width}}  " + "  ".join(f"{k.split('_')[0]:>13}" for k in TOLERANCES))
    for name, r in runs:
        cells = [
            f"{r['results'][k]['pooled']['accuracy']:.3f} / {r['results'][k]['pooled']['f1']:.3f}"
            for k in TOLERANCES
        ]
        print(f"{name:{width}}  " + "  ".join(f"{c:>13}" for c in cells))

    print("\nk=1s breakdown")
    cols = ("on_time", "late", "early", "missed", "clean_correct", "clean_false_alarm")
    print(f"{'run':{width}}  " + "  ".join(cols) + "  median_offset_sec")
    for name, r in runs:
        b = breakdown(r)
        cells = "  ".join(f"{b[c]:>{len(c)}d}" for c in cols)
        print(f"{name:{width}}  {cells}  {b['median_offset_sec']:+.2f}")

    print("\nk=1s per-task accuracy")
    tasks = sorted(int(row["task"]) for row in runs[0][1]["results"]["k1_accuracy"]["per_task"])
    print(f"{'run':{width}}  " + " ".join(f"{t:>5}" for t in tasks))
    for name, r in runs:
        acc = {int(row["task"]): row["accuracy"] for row in r["results"]["k1_accuracy"]["per_task"]}
        print(f"{name:{width}}  " + " ".join(f"{acc[t]:5.2f}" for t in tasks))

    if args.thresholds:
        print("\nk=1s thresholds theta(tau) = c + a*(1+tau)^(-b), chosen on validation")
        for name, r in runs:
            # Score is 1 - time_to_go / H (tti) or gamma^(time_to_go * fps) (hj).
            cfg = r["inputs"].get("model_config") or {}
            horizon, gamma = cfg.get("tti_horizon_sec"), cfg.get("hj_gamma")
            print(name)
            for task, p in sorted(
                r["headline"]["parameters"].items(), key=lambda kv: int(kv[0][4:])
            ):
                a, b, c = p["a"], p["b"], p["c"]
                line = f"  {task:6s} a={a:.3f} b={b:.3f} c={c:.3f}"
                start = floor = None
                if horizon is not None:
                    start, floor = horizon * (1 - a - c), horizon * (1 - c)
                elif gamma is not None:
                    start, floor = (
                        np.log(th) / (cfg["fps"] * np.log(gamma)) + 0.0 if th > 0 else np.inf
                        for th in (a + c, c)
                    )
                if start is not None:
                    line += (
                        f"  -> fire when predicted time-to-go <= {start:.2f}s at gate open,"
                        f" relaxing toward {floor:.2f}s"
                    )
                print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
