#!/usr/bin/env python3
"""Discriminator that predicts "failure within h seconds", trained on per-episode failure times.

Failure times come from the rollout ``failure_times.csv`` (``Utility/failure_times.py``,
the default) or, with ``--labels``, the manual ``labels.csv``
(``Utility/manual_failure_labels.py``; the labelled time of each failed episode). A frame at
time ``t`` is positive for horizon ``h`` if its episode fails at ``f`` with
``f - t <= h``. Successful episodes are negative throughout, failed episodes are
trained on frames up to ``f`` (as the original model is trained up to the human
click), and failed episodes without a failure time (drifted replay) are left
out (manual near-miss labels on successes are not used unless ``--near-misses``). The
fraction of the episode's time budget elapsed is appended as a feature unless ``--no-elapsed``.

With ``--sigma S`` the model instead predicts the failure time itself, labelled
as the paper model labels human clicks: ``exp(-(t - f)^2 / 2S^2)``, with failed
episodes trained on frames up to ``f + 3S``. Its outputs are named as horizon 0
(``h0``: the ground-truth alarm is ``f`` itself).

Leave-one-task-out folds use the same split rule and model as
``run_hidden_online_calibrated.py``. For each horizon and for each of two
episode sets ("all", "no_lost_at_start": without episodes already lost at
frame 0) this writes score curves whose ground-truth time is the ideal alarm
``max(f - h, 0)`` (``None`` for successes), so the paper's evaluator
``run_hidden_causal_feature_power_additive.py`` scores them unchanged, plus
``static_<name>.json``: one validation-chosen constant threshold per fold.
``retarget`` does the same for an existing ``score_curves.pt`` (e.g. the paper
model), and also writes it against the human clicks on the same episode sets.

    python -m intervention_mlp.Model.run_failure_horizon train --output-dir DIR
    python -m intervention_mlp.Model.run_failure_horizon retarget --curves CURVES --output-dir DIR
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.run_hidden_online_calibrated import (
    build_curves,
    curves_from_json,
    curves_to_json,
)
from intervention_mlp.Model.train_eval_robot import stratified_episode_split, train_model
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.features import load_hidden_features, normalize_train_stats
from intervention_mlp.Utility.online_calibration import counts_to_metrics, sweep_static_threshold, timed_label

FPS = 3.0
HORIZONS = (1.0, 2.0, 3.0, 5.0, 10.0)
KS = (0.5, 1.0, 2.0)
FAILURES = REPO_ROOT / "experiments" / "failure_times"
DEFAULT_INFERENCE = REPO_ROOT / "DebounceV2Data_resample_robot" / "current_delta_resample_robot_h2076_full_inference.pt"


def load_failures(labels: Path, names, near_misses: bool = False) -> dict[str, float | None]:
    """Failure time per episode (``None`` for successes, or their near-miss time with
    ``near_misses``); unlabelled failures are absent."""
    times = {}
    for r in csv.DictReader(open(labels)):
        if "failure_sec" in r:
            times[r["run"]] = r["failure_sec"]
        elif r["sec"] and ("_FLR_" in r["run"] or (near_misses and r["kind"] == "near_miss")):
            times[r["run"]] = r["sec"]
    out = {}
    for name in names:
        if "_SCS_" in name:
            out[name] = float(times[name]) if near_misses and times.get(name) else None
        elif times.get(name):
            out[name] = float(times[name])
    return out


def task_budgets(failure_dir: Path) -> dict[int, int]:
    """Replan budget per task, i.e. episode length in frames at 3 Hz."""
    budgets = {}
    for path in (failure_dir / "rollouts").glob("Task*.json"):
        budgets[int(path.name[4])] = json.loads(path.read_text())["budget"]
    return budgets


def retarget(cache: dict, failures: dict, horizon: float | None, lost_at_start: bool) -> dict:
    """Curves scored against ``max(f - horizon, 0)``, or the human click when ``horizon`` is None."""

    def retimed(row):
        if horizon is None:
            return row
        # Failure times and curve times lie on the frame grid; snap both so ties at k are exact.
        f = failures[row["name"]]
        target = None if f is None else max(round(f * FPS) - round(horizon * FPS), 0) / FPS
        return {**row, "times": np.rint(np.asarray(row["times"], dtype=np.float64) * FPS) / FPS, "human_first_sec": target}

    def rows(curves):
        keep = [r for r in curves if r["name"] in failures and (lost_at_start or failures[r["name"]] != 0.0)]
        return [retimed(r) for r in keep]

    folds = [{**fold, "val": rows(fold["val"]), "test": rows(fold["test"])} for fold in cache["folds"]]
    return {**cache, "folds": folds, "random_split": None}


def static_eval(cache: dict) -> dict:
    """One constant threshold per fold, chosen for accuracy on its validation episodes."""
    grid = np.round(np.arange(0.0, 1.0 + 1e-9, 0.01), 6)
    out = {}
    for k in KS:
        counts, thresholds = Counter(), {}
        for fold in cache["folds"]:
            theta = sweep_static_threshold(curves_from_json(fold["val"]), grid, k=k, objective="accuracy")["threshold"]
            thresholds[f"task{fold['held_out_task']}"] = theta
            for c in curves_from_json(fold["test"]):
                counts[timed_label(human_t=c.human_first_sec, model_t=c.first_positive(theta), k=k).lower()] += 1
        out[f"k{k:g}_accuracy"] = {"pooled": counts_to_metrics(dict(counts)), "thresholds": thresholds}
    return out


def write_variants(cache: dict, failures: dict, horizons, out: Path) -> None:
    (out / "curves").mkdir(parents=True, exist_ok=True)
    for horizon in horizons:
        for lost_at_start in (True, False):
            name = ("human" if horizon is None else f"h{horizon:g}") + ("_all" if lost_at_start else "_no_lost_at_start")
            variant = retarget(cache, failures, horizon, lost_at_start)
            torch.save(variant, out / "curves" / f"{name}.pt")
            (out / "curves" / f"static_{name}.json").write_text(json.dumps(static_eval(variant), indent=2))


def train(args: argparse.Namespace) -> None:
    bundle = torch.load(args.inference_data, weights_only=False)
    feats, _ = load_hidden_features(bundle, "single")
    meta = bundle["meta"]
    ids = np.asarray(meta["episode_id"])
    t = np.asarray(meta["window_start_sec"], dtype=np.float64)
    names = list(meta["episode_names"])
    ep_task = dict(zip(names, (int(x) for x in meta["episode_task"])))
    failures = load_failures(args.labels, names, args.near_misses)
    if args.elapsed:
        budget = task_budgets(args.failure_dir)
        elapsed = t * FPS / np.array([budget[ep_task[n]] for n in ids])
        feats = torch.cat([feats, torch.from_numpy(elapsed).float()[:, None]], dim=1)

    # Compare in whole 3 Hz frames: stored times are float32 or rounded to ms.
    frame = np.rint(t * FPS)
    f = np.rint(np.array([np.inf if failures.get(n) is None else failures[n] for n in ids]) * FPS)
    labelled = np.isin(ids, list(failures))
    human_first = {}
    for name in names:
        its = collect_intervention_times(Path(meta["source_dir"]) / name / "timestamp_annotations.json", streams=tuple(meta["annotation_streams"]))
        human_first[name] = float(min(its)) if its else None
    device = torch.device(args.device)
    columns = {"run": ids, "task": [ep_task[n] for n in ids], "t_sec": t,
               "human_sec": [human_first[n] for n in ids], "failure_sec": [failures.get(n, "unlabelled") for n in ids]}

    for horizon in [0.0] if args.sigma else args.horizons:
        if args.sigma:
            target = np.exp(-(((frame - f) / FPS) ** 2) / (2 * args.sigma**2))
            trainable = labelled & (frame <= f + round(3 * args.sigma * FPS))
        else:
            target = (f - frame <= round(horizon * FPS)).astype(float)
            trainable = labelled & (frame <= f)
        columns["train_row"] = trainable
        y = torch.from_numpy(target.astype(np.float32))
        scores = np.full(len(ids), np.nan)
        folds = []
        torch.manual_seed(args.seed)
        for task in sorted(set(ep_task.values())):
            test_names = [n for n in names if ep_task[n] == task]
            pool = [n for n in names if ep_task[n] != task and n in failures]
            tr, va, _ = stratified_episode_split(
                pool, {n: failures[n] is not None for n in pool}, test_frac=0.0, val_frac_of_train=0.15, seed=args.seed
            )
            tr_mask = torch.from_numpy(np.isin(ids, list(tr)) & trainable)
            va_mask = torch.from_numpy(np.isin(ids, list(va)) & trainable)
            X, _, _ = normalize_train_stats(feats, tr_mask)
            model = build_hidden_model("single", h_shape=(X.shape[1],), hidden_dims=tuple(args.hidden), dropout=0.5).to(device)
            print(f"\n=== h={horizon:g}s task{task} === train {int(tr_mask.sum())} val {int(va_mask.sum())} frames")
            train_model(model, X[tr_mask], y[tr_mask], X[va_mask], y[va_mask], device=device, epochs=args.epochs,
                        batch_size=256, lr=3e-4, weight_decay=1e-3, patience=25, log_every=1)
            model.eval()
            with torch.no_grad():
                probs = torch.sigmoid(model(X.to(device))).cpu().numpy()
            test_rows = np.isin(ids, test_names)
            scores[test_rows] = probs[test_rows]
            kw = dict(episode_ids=ids, window_start=t, probs_all=probs, human_first=human_first, window_sec=0.0, ep_task=ep_task)
            folds.append({"held_out_task": task, "val": curves_to_json(build_curves(sorted(va), **kw)),
                          "test": curves_to_json(build_curves(test_names, **kw))})
        columns[f"label_h{horizon:g}"] = np.where(labelled, target.round(5) if args.sigma else target.astype(int), -1)
        columns[f"score_h{horizon:g}"] = scores.round(5)
        cache = {"folds": folds, "random_split": None, "window_sec": 0.0,
                 "config": {"inference_data": str(args.inference_data), "labels": str(args.labels), "near_misses": args.near_misses,
                            "sigma_sec": args.sigma, "elapsed_feature": args.elapsed,
                            "horizon_sec": horizon, "hidden": list(args.hidden), "dropout": 0.5,
                            "weight_decay": 1e-3, "epochs": args.epochs, "seed": args.seed,
                            "feature_meta": {"feature_variant": f"{meta.get('feature_variant')} -> "
                                             + (f"failure time, sigma {args.sigma:g}s" if args.sigma else f"failure within {horizon:g}s"),
                                             "feature_transform": meta.get("feature_transform"),
                                             "feature_dim": int(feats.shape[1])}}}
        torch.save(cache, args.output_dir / f"score_curves_h{horizon:g}.pt")
        write_variants(cache, failures, [horizon], args.output_dir)

    with open(args.output_dir / "per_frame.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(list(columns))
        w.writerows(zip(*columns.values()))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="mode", required=True)
    tr = sub.add_parser("train")
    tr.add_argument("--inference-data", type=Path, default=DEFAULT_INFERENCE)
    tr.add_argument("--no-elapsed", dest="elapsed", action="store_false")
    tr.add_argument("--horizons", type=float, nargs="+", default=list(HORIZONS))
    tr.add_argument("--sigma", type=float, help="predict the failure time itself (Gaussian label, seconds)")
    tr.add_argument("--hidden", type=int, nargs="+", default=[1024, 512, 256])
    tr.add_argument("--epochs", type=int, default=10)
    tr.add_argument("--seed", type=int, default=42)
    tr.add_argument("--device", default="cpu")
    rt = sub.add_parser("retarget")
    rt.add_argument("--curves", type=Path, required=True)
    rt.add_argument("--horizons", type=float, nargs="*", default=[3.0])
    for s in (tr, rt):
        s.add_argument("--output-dir", type=Path, required=True)
        s.add_argument("--failure-dir", type=Path, default=FAILURES, help="rollouts/ here give the task budgets")
        s.add_argument("--labels", type=Path, default=FAILURES / "failure_times.csv")
        s.add_argument("--near-misses", action="store_true", help="use manual near-miss times on successes as events")
    args = p.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.mode == "train":
        train(args)
    else:
        cache = torch.load(args.curves, weights_only=False)
        names = {r["name"] for fold in cache["folds"] for r in fold["test"]}
        write_variants(cache, load_failures(args.labels, names, args.near_misses), [None, *args.horizons], args.output_dir)


if __name__ == "__main__":
    main()
