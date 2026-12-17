"""Failure and intervention times for the real-robot grape episodes (put the purple grape in the LEFT plate).

Everything comes from the executed policy actions in each episode's _policy_features.npz: chunk sample 0, first
OPEN_LOOP actions of every call, absolute joint targets + gripper command. The hand position is the Panda
fingertip centre from forward kinematics of those joint targets.

  release   the gripper command falls below OPEN after at least 1 s above CLOSED. Its place is the hand's xy then.
  target    the release is over a target when within RADIUS of its centre. The centres are where the
            releases cluster (left/white plate, right/pink plate, yellow bowl); every one of them is within 5 cm.
  t_fail    the first release over a wrong target (pink plate, or the bowl).
  t_int     the start of the last stretch of the carry (after the last open gripper command before t_fail) in
            which the hand heads for that wrong target: from each step, the hand's xy displacement over the next
            HEAD_S seconds, when its speed is at least MIN_SPEED, points closer (in angle) to the wrong target than
            to any other target in the scene. Slower steps, and steps within NEAR of the wrong target, keep the
            previous step's verdict. Successful carries also head briefly for a wrong target (21 of 54, up to
            ~1 s in all); the failures' last stretches last 1.8-5.4 s.

Writes a JSON dict episode -> {folder, operator_success, kind, failure_t, intervention_t, release_xyz, releases}.
kind is success (first target release is the left plate), wrong_plate, bowl, none (no release over a target), or
unreadable (the npz does not load).
Times are seconds on the episode clock (npz episode_time_ns). The videos start with it: the first third-person frame
is at -0.03..0 s on the 62 episodes whose .mcap still holds the first camera messages.

    third_party/RoboLab/.venv/bin/python scripts/real_labels.py data/real/dataset --out labels/real_grape.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

OPEN, CLOSED = 0.2, 0.5
OPEN_LOOP, CONTROL_DT, EXEC_DELAY = 4, 0.08, 0.03     # actions per call, 12.5 Hz, logged call -> first action
CENTRES = {"left_plate": (0.852, 0.104), "pink_plate": (0.843, -0.197), "bowl": (0.763, 0.209)}
RADIUS, NEAR = 0.08, 0.06
HEAD_S, MIN_SPEED = 0.5, 0.05

# Panda modified-DH parameters; the last row is flange (0.107) + gripper to fingertip centre (0.1034)
DH_A = [0, 0, 0, 0.0825, -0.0825, 0, 0.088, 0]
DH_D = [0.333, 0, 0.316, 0, 0.384, 0, 0, 0.2104]
DH_ALPHA = [0, -np.pi / 2, np.pi / 2, np.pi / 2, -np.pi / 2, np.pi / 2, np.pi / 2, 0]


def fingertips(q):
    """(N, 7) joint angles -> (N, 3) fingertip-centre positions in the robot base frame."""
    out = []
    for qi in q:
        T = np.eye(4)
        for a, d, al, th in zip(DH_A, DH_D, DH_ALPHA, [*qi, 0.0]):
            ca, sa, ct, st = np.cos(al), np.sin(al), np.cos(th), np.sin(th)
            T = T @ [[ct, -st, 0, a], [st * ca, ct * ca, -sa, -sa * d], [st * sa, ct * sa, ca, ca * d], [0, 0, 0, 1]]
        out.append(T[:3, 3])
    return np.array(out)


def executed(npz):
    """Times, fingertip positions and gripper commands of the executed actions."""
    a = npz["chunks"][:, 0, :OPEN_LOOP].reshape(-1, 8)
    t = (npz["episode_time_ns"][:, None] / 1e9 + EXEC_DELAY + CONTROL_DT * np.arange(OPEN_LOOP)).ravel()
    return t, fingertips(a[:, :7]), a[:, 7]


def releases(t, g):
    out, held = [], 0.0
    for i in range(1, len(g)):
        if g[i] > CLOSED:
            held += t[i] - t[i - 1]
        if g[i] < OPEN:
            if g[i - 1] >= OPEN and held > 1.0:
                out.append(i)
            held = 0.0
    return out


def heading_target(t, p, i, targets):
    """Which target the hand heads for from step i, or None when it moves too slowly."""
    j = np.searchsorted(t, t[i] + HEAD_S)
    if j >= len(t):
        return None
    v = p[j, :2] - p[i, :2]
    if np.linalg.norm(v) / (t[j] - t[i]) < MIN_SPEED:
        return None
    heading = np.arctan2(v[1], v[0])
    diff = {k: abs(np.angle(np.exp(1j * (np.arctan2(*(c - p[i, :2])[::-1]) - heading)))) for k, c in targets.items()}
    return min(diff, key=diff.get)


def commit_time(t, p, g, i_fail, wrong, targets):
    """Start of the last run of steps of the carry (from the last open gripper command before i_fail) whose heading verdict
    is `wrong`."""
    i_close = max(i for i in range(i_fail) if g[i] < OPEN) + 1
    verdict, start = None, None
    for i in range(i_close, i_fail):
        v = None if np.linalg.norm(p[i, :2] - targets[wrong]) < NEAR else heading_target(t, p, i, targets)
        if v is not None and v != verdict:
            verdict, start = v, i
    return t[start] if verdict == wrong else None


def label(ep_dir):
    e = ep_dir.name
    meta = json.loads((ep_dir / "metadata.json").read_text())
    out = {"folder": ep_dir.parent.name, "operator_success": meta["outcome"]["success"]}
    try:
        npz = np.load(ep_dir / f"episode_{e}_policy_features.npz")
    except Exception as err:      # truncated copy
        return {**out, "kind": "unreadable", "error": str(err)}
    t, p, g = executed(npz)
    targets = {k: np.array(c) for k, c in CENTRES.items() if k != "bowl" or "_bowl" in ep_dir.parent.name}
    rel = []
    for i in releases(t, g):
        dist = {k: np.linalg.norm(p[i, :2] - c) for k, c in targets.items()}
        near = min(dist, key=dist.get)
        rel.append({"i": i, "t": round(float(t[i]), 2), "xyz": p[i].round(3).tolist(),
                    "target": near if dist[near] < RADIUS else None, "dist": round(float(dist[near]), 3)})
    out["releases"] = [{k: v for k, v in r.items() if k != "i"} for r in rel]
    first = next((r for r in rel if r["target"]), None)
    if first is None:
        return {**out, "kind": "none"}
    if first["target"] == "left_plate":
        return {**out, "kind": "success"}
    t_int = commit_time(t, p, g, first.pop("i"), first["target"], targets)
    return {**out, "kind": "bowl" if first["target"] == "bowl" else "wrong_plate", "failure_t": first["t"],
            "intervention_t": None if t_int is None else round(float(t_int), 2), "release_xyz": first["xyz"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    labels = {}
    for d in sorted(args.root.glob("*/2026*")):
        labels[d.name] = label(d)
    args.out.write_text(json.dumps(labels, indent=1))
    from collections import Counter
    print(Counter((v["kind"], v["operator_success"]) for v in labels.values()))
    for e, v in labels.items():
        if "failure_t" in v:
            lead = None if v["intervention_t"] is None else round(v["failure_t"] - v["intervention_t"], 2)
            print(f"{v['folder']:20s} {e} {v['kind']:12s} t_int {v['intervention_t']}  t_fail {v['failure_t']}  lead {lead}")


if __name__ == "__main__":
    main()
