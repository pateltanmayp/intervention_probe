"""Detector dataset (build_dataset.py format) from the real-robot episodes and real_labels.py's labels.

One row per policy call. Same features as build_dataset.py (h, dh, sample spread, x, dx, elapsed, and --extra
chunk / prefix / proprio), with two differences:
  - x (joints + gripper) is, as on the first (truncated) copy, the last command sent before the call (action OPEN_LOOP - 1 of the previous call's
    executed chunk; the first call's own first action), not the measured state. dx and chunk_* use it too.
  - no images. pp_* robot signals (--extra proprio) come from the .mcap's /franka/trajectory samples (~13 Hz,
    uneven), held onto a 15 Hz grid (each grid step takes the last sample at or before it) and summarised by
    build_dataset.proprio() exactly as in sim. The gripper is the measured finger width as closedness
    (1 - width / GRIP_OPEN_W) and its velocity; the joint command is action_joint_position.
elapsed = step / (60 s * 15). `task` is the episode's folder, so --split loto in train_detector.py holds out a
folder and --split episodes stratifies the 5 folds by folder and outcome. Episodes whose npz does not load and
kind `none` (no release over a target) are left out.

    third_party/RoboLab/.venv/bin/python scripts/build_real_dataset.py data/real/dataset_uncorrupted labels/real_grape.json \
        --out data/real_grape.npz
    with the robot signals: add --extra chunk prefix proprio (writes 108 more pp_* columns).
"""
import argparse
import json
from pathlib import Path

import numpy as np

from build_dataset import FEATURE_NAMES, GRIP_MAX, extra_features, features
from real_labels import OPEN_LOOP
from real_mcap import read_topic

FPS, MAX_STEPS = 15, 60 * 15
GRIP_OPEN_W = 0.085     # m, Franka hand fully open (the recordings read 0.084)


def trajectory(mcap, n_steps):
    """The /franka/trajectory samples on the 15 Hz grid, as the recording dict build_dataset.proprio() reads."""
    m = [x for _, x in read_topic(mcap, "/franka/trajectory")]
    t = np.array([x.episode_time_ns for x in m]) / 1e9
    idx = np.clip(np.searchsorted(t, np.arange(n_steps) / FPS, side="right") - 1, 0, None)
    q = np.array([x.joints.position_rad for x in m])
    grip = 1 - np.array([x.gripper.width_m for x in m]) / GRIP_OPEN_W
    grip_vel = np.gradient(grip, t)
    cmd = np.array([[*x.action_joint_position, x.action_gripper] for x in m])
    lin = np.array([[x.measured_twist.linear_m_s.x, x.measured_twist.linear_m_s.y, x.measured_twist.linear_m_s.z] for x in m])
    ang = np.array([[x.measured_twist.angular_rad_s.x, x.measured_twist.angular_rad_s.y, x.measured_twist.angular_rad_s.z] for x in m])
    d = {"states/articulation/robot/joint_position": np.c_[q, grip * GRIP_MAX],
         "states/articulation/robot/joint_velocity": np.c_[[x.joints.velocity_rad_s for x in m], grip_vel],
         "actions": cmd, "ee_pose/linear_velocity": lin, "ee_pose/angular_velocity": ang}
    return {k: v[idx] for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--extra", nargs="*", default=["chunk", "prefix"], choices=["chunk", "prefix", "proprio"])
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    labels = json.loads(args.labels.read_text())
    X, ep_idx, steps, grip, episodes = [], [], [], [], []
    for e, lab in labels.items():
        if lab["kind"] not in ("success", "wrong_plate", "bowl"):
            continue
        z = np.load(args.root / lab["folder"] / e / f"episode_{e}_policy_features.npz")
        chunks = z["chunks"]
        state = np.concatenate([chunks[:1, 0, 0], chunks[:-1, 0, OPEN_LOOP - 1]])
        step = np.round(z["episode_time_ns"] / 1e9 * FPS).astype(int)
        d = trajectory(args.root / lab["folder"] / e / f"episode_{e}.mcap", step[-1] + 1) if "proprio" in args.extra else None
        f = {"hidden_mean": z["hidden_mean"], "chunks": chunks, "state": state, "step": step,
             "prefix_mean": z["prefix_mean"]}
        fail = lab["kind"] != "success"
        episodes.append({"task": lab["folder"], "folder": lab["folder"], "run": e,
                         "outcome": "failure" if fail else "success",
                         "failure_step": round(lab["failure_t"] * FPS) if fail else None,
                         "failure_kind": lab["kind"] if fail else None,
                         "intervention_step": round(lab["intervention_t"] * FPS) if fail else None,
                         "near_miss_steps": [], "steps": int(step[-1]), "max_steps": MAX_STEPS})
        extra, extra_names = extra_features(f, args.extra, d)
        X.append(np.concatenate([features(f, MAX_STEPS), *extra], axis=1))
        ep_idx.append(np.full(len(step), len(episodes) - 1))
        steps.append(step)
        grip.append(state[:, 7])
    np.savez(args.out, X=np.concatenate(X), episode=np.concatenate(ep_idx), step=np.concatenate(steps),
             gripper=np.concatenate(grip).astype(np.float32), episodes=json.dumps(episodes),
             feature_names=np.array(FEATURE_NAMES + extra_names))
    print(f"wrote {args.out}: {sum(map(len, X))} rows x {X[0].shape[1]} features, {len(episodes)} episodes")
    for t in sorted({ep["task"] for ep in episodes}):
        es = [ep for ep in episodes if ep["task"] == t]
        print(f"  {t}: {sum(ep['outcome'] == 'success' for ep in es)} success, {sum(ep['outcome'] == 'failure' for ep in es)} failure")


if __name__ == "__main__":
    main()
