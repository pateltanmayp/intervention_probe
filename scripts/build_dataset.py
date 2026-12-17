"""Detector dataset from RoboLab collections: one row per policy call (3 Hz) of every collected episode.

Scans <collect>/<task>_s<seed>/<task>/, labels each episode with label_events.py (after the visual-review
--corrections) and writes one .npz with:

    X              (N, 4246) float32  per-row features, names in feature_names
    episode        (N,) int           row -> index into episodes
    step           (N,) int           15 Hz control step of the row
    episodes       JSON               task, folder, run, outcome (success / failure / no_event / excluded),
                                      failure_step, failure_kind, near_miss_steps, steps, max_steps,
                                      intervention_step, intervention_rule (from --interventions)

Features per row (h = the action expert's hidden state for the executed sample, mean over tokens):
    h (1024), h - h_prev (1024), act_std_0..7 (log std over the sampled chunks per action dim), act_pos_pairdist,
    act_grip_disagree, act_exec_dev, hid_std, hid_pair_cos (sample spread), x_0..7 and dx_0..7 (joints + gripper and
    their change), elapsed (step / step limit), chunk_* (executed chunk: 15 joint deltas from x and 15 gripper
    commands) and prefix_* (PaliGemma prefix mean, 2048).

    third_party/RoboLab/.venv/bin/python scripts/build_dataset.py --collect third_party/RoboLab/output/collect \
        --interventions labels/interventions_4task.json --out data/dataset_4task.npz
"""
import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from label_events import FPS, load, label_episode, target_and_container

EPS = 1e-6


def mean_pairwise(x, dist):
    """Mean of dist(x[:, i], x[:, j]) over sample pairs i < j; x is (T, S, ...)."""
    pairs = list(combinations(range(x.shape[1]), 2))
    return np.mean([dist(x[:, i], x[:, j]) for i, j in pairs], axis=0)


def features(f, max_steps):
    """(T, 4246) features of one episode from its policy-call record f (hidden_mean, chunks, state, step,
    prefix_mean)."""
    h_all = f["hidden_mean"].astype(np.float32)       # (T, S, 1024); sample 0 is executed
    chunks = f["chunks"].astype(np.float64)           # (T, S, H, 8)
    state = f["state"].astype(np.float32)             # (T, 8)
    h = h_all[:, 0]
    dh = h - np.concatenate([h[:1], h[:-1]])
    T, S = chunks.shape[:2]
    act_std = np.log(chunks.std(axis=1).mean(axis=1) + EPS)
    pos = chunks[..., :7].reshape(T, S, -1)
    pos_pairdist = np.log(mean_pairwise(pos, lambda a, b: np.linalg.norm(a - b, axis=-1)) + EPS)
    grip_closed = (chunks[..., 7].mean(axis=2) > 0.5).sum(axis=1)
    grip_disagree = np.minimum(grip_closed, S - grip_closed) / S
    exec_dev = np.log(np.linalg.norm((chunks[:, 0] - chunks[:, 1:].mean(axis=1)).reshape(T, -1), axis=1) + EPS)
    res = h_all[:, 1:]
    hid_std = np.log(res.std(axis=1).mean(axis=1) + EPS)
    unit = res / np.linalg.norm(res, axis=-1, keepdims=True)
    hid_cos = mean_pairwise(unit, lambda a, b: 1.0 - (a * b).sum(axis=-1))
    dstate = state - np.concatenate([state[:1], state[:-1]])
    elapsed = f["step"] / max_steps
    base = np.concatenate([h, dh, act_std, pos_pairdist[:, None], grip_disagree[:, None], exec_dev[:, None],
                           hid_std[:, None], hid_cos[:, None], state, dstate, elapsed[:, None]], axis=1).astype(np.float32)
    c = f["chunks"][:, 0].astype(np.float32)          # executed chunk (T, H, 8)
    chunk = [(c[..., :7] - state[:, None, :7]).reshape(len(c), -1), c[..., 7]]
    return np.concatenate([base, *chunk, f["prefix_mean"].astype(np.float32)], axis=1)


def feature_names(horizon=15, prefix_dim=2048):
    return ([f"h_{i}" for i in range(1024)] + [f"dh_{i}" for i in range(1024)] + [f"act_std_{i}" for i in range(8)]
            + ["act_pos_pairdist", "act_grip_disagree", "act_exec_dev", "hid_std", "hid_pair_cos"]
            + [f"x_{i}" for i in range(8)] + [f"dx_{i}" for i in range(8)] + ["elapsed"]
            + [f"chunk_dq{t}_{j}" for t in range(horizon) for j in range(7)] + [f"chunk_grip{t}" for t in range(horizon)]
            + [f"prefix_{i}" for i in range(prefix_dim)])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", type=Path, default=Path("third_party/RoboLab/output/collect"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--window", type=float, default=10.0, help="W for the labeller (s)")
    p.add_argument("--corrections", type=Path, default=Path("labels/review_corrections.json"),
                   help="visual-review fixes: shift a failure time and/or set its kind, or exclude the episode")
    p.add_argument("--interventions", type=Path, required=True, help="intervention times from intervention_labels.py")
    args = p.parse_args()
    interventions = {(c["folder"], c["run"]): c for c in json.load(open(args.interventions))}
    fixes = {(c["folder"], c["run"]): c for c in json.load(open(args.corrections))}

    X, ep_idx, steps, episodes = [], [], [], []
    for results in sorted(args.collect.glob("*_s*/episode_results.jsonl")):
        folder = results.parent
        for line in open(results):
            r = json.loads(line)
            task_dir = folder / r["task_name"]
            cfg = json.load(open(task_dir / "env_cfg.json"))
            target, container = target_and_container(cfg["subtasks"])
            max_steps = round(cfg["episode_length_s"] * 15)
            lab = label_episode(load(task_dir / f"run_{r['run']}.hdf5"), target, container, r["success"], args.window)
            f = np.load(task_dir / f"features_{r['run']}.npz")
            fail, outcome, kind = lab["failure_t"], lab["outcome"], lab["failure_kind"]
            fix = fixes.get((folder.name, r["run"]))
            if fix and outcome == "failure":
                if abs(fix["label_t"] - fail) > 1e-6:
                    raise ValueError(f"{folder.name} run {r['run']}: correction is for a label at {fix['label_t']} s, "
                                     f"labeller now says {fail} s")
                if fix["action"] == "exclude":
                    outcome = "excluded"
                else:
                    fail, kind = fix.get("failure_t", fail), fix.get("failure_kind", kind)
            iv = interventions.get((folder.name, r["run"])) if outcome == "failure" else None
            if outcome == "failure" and (iv is None or abs(iv["failure_t"] - fail) > 1e-6):
                raise ValueError(f"{folder.name} run {r['run']}: no intervention label for the failure at {fail} s")
            episodes.append({
                "task": r["task_name"], "folder": folder.name, "run": r["run"], "outcome": outcome,
                "failure_step": None if fail is None else round(fail * 15), "failure_kind": kind,
                "near_miss_steps": [e["step"] for e in lab["events"] if e["near_miss"]],
                "steps": lab["steps"], "max_steps": max_steps,
                "intervention_step": None if iv is None else min(round(iv["intervention_t"] * FPS), round(fail * FPS)),
                "intervention_rule": None if iv is None else iv["rule"],
            })
            X.append(features(f, max_steps))
            ep_idx.append(np.full(len(f["step"]), len(episodes) - 1))
            steps.append(f["step"])
        print(f"{folder.name}: {len(episodes)} episodes so far")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=np.concatenate(X), episode=np.concatenate(ep_idx), step=np.concatenate(steps),
             episodes=json.dumps(episodes), feature_names=np.array(feature_names()), window=args.window)
    print(f"wrote {args.out}: {sum(len(x) for x in X)} rows x {X[0].shape[1]} features, {len(episodes)} episodes")


if __name__ == "__main__":
    main()
