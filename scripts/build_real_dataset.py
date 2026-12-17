"""Detector dataset (build_dataset.py format, same 4246 features) from the real-robot episodes and their labels.

One row per policy call. x (joints + gripper) is the last command sent before the call (action OPEN_LOOP - 1 of the
previous call's executed chunk; the first call's own first action), not the measured state; dx and chunk_* use it
too. elapsed = step / (60 s * 15). `task` is the episode's folder, so --split episodes in train_detector.py
stratifies the folds by folder and outcome. Only success and wrong_plate (failure) episodes are kept.

    third_party/RoboLab/.venv/bin/python scripts/build_real_dataset.py data/real \
        labels/cup_in_plate_plates_farther_apart_full_nonear.json --out data/real_cup3_nonear.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np

from build_dataset import feature_names, features
from real_labels import OPEN_LOOP

FPS, MAX_STEPS = 15, 60 * 15


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text())
    X, ep_idx, steps, episodes = [], [], [], []
    for e, lab in labels.items():
        if lab["kind"] not in ("success", "wrong_plate"):
            continue
        z = np.load(args.root / lab["folder"] / e / f"episode_{e}_policy_features.npz")
        chunks = z["chunks"]
        state = np.concatenate([chunks[:1, 0, 0], chunks[:-1, 0, OPEN_LOOP - 1]])
        step = np.round(z["episode_time_ns"] / 1e9 * FPS).astype(int)
        f = {"hidden_mean": z["hidden_mean"], "chunks": chunks, "state": state, "step": step, "prefix_mean": z["prefix_mean"]}
        fail = lab["kind"] != "success"
        episodes.append({"task": lab["folder"], "folder": lab["folder"], "run": e,
                         "outcome": "failure" if fail else "success",
                         "failure_step": round(lab["failure_t"] * FPS) if fail else None,
                         "failure_kind": lab["kind"] if fail else None,
                         "intervention_step": round(lab["intervention_t"] * FPS) if fail else None,
                         "near_miss_steps": [], "steps": int(step[-1]), "max_steps": MAX_STEPS})
        X.append(features(f, MAX_STEPS))
        ep_idx.append(np.full(len(step), len(episodes) - 1))
        steps.append(step)
    np.savez(args.out, X=np.concatenate(X), episode=np.concatenate(ep_idx), step=np.concatenate(steps),
             episodes=json.dumps(episodes), feature_names=np.array(feature_names()))
    print(f"wrote {args.out}: {sum(map(len, X))} rows x {X[0].shape[1]} features, {len(episodes)} episodes")
    for t in sorted({ep["task"] for ep in episodes}):
        es = [ep for ep in episodes if ep["task"] == t]
        print(f"  {t}: {sum(ep['outcome'] == 'success' for ep in es)} success, {sum(ep['outcome'] == 'failure' for ep in es)} failure")


if __name__ == "__main__":
    main()
