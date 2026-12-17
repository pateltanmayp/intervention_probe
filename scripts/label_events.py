"""Failure events from RoboLab per-step logs (run_*.hdf5).

    release       gripper opens on the carried target and the task does not succeed right after
    slip          gripper stays closed but the carried target separates from the hand
    knock         the target (not held) or the container moves and ends displaced or tipped
    wrong_object  the robot picks up an object other than the target (timed at the close command)
    off_table     another object ends off the table (logged, never the failure)

Each event is timed at its onset; motion in the first second (the scene settling) is
ignored. An event is a near miss if the robot grasps the target or succeeds within W
seconds after it; the episode's failure time is the first event that is not. Failed
episodes without such an event are `no_event`.

    .venv/bin/python scripts/label_events.py third_party/RoboLab/output/survey [--window 10]
"""

import argparse
import json
from pathlib import Path

import h5py
import numpy as np

FPS = 15
START = 1.0         # s of scene settling to ignore
LIFT = 0.01         # m above rest height that counts as lifted
REACH = 0.3         # m, max hand-to-object distance while held
SEPARATE = 0.015    # m change in hand-to-target distance that marks a slip
MOVING = 0.05       # m/s, an unheld object faster than this is moving
DISPLACED = 0.03    # m, net move that makes a knock
TIPPED = 30.0       # degrees of tilt that makes a knock
OFF_TABLE = 0.05    # m below its start height
SETTLE = 1.5        # s: a release followed by success within this is the placement
NEAR_GRASP = 1.0    # s: target motion this close to a held stretch is the grasp or drop itself


def runs_of(mask):
    """(start, end) index pairs of True runs, end exclusive."""
    edges = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def tilt_deg(q0, q):
    """Angle between the object's z axis now and at q0 (wxyz quaternions)."""
    def z_axis(q):
        w, x, y, z = q.T
        return np.stack([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)], -1)
    return np.degrees(np.arccos(np.clip((z_axis(q0) * z_axis(q)).sum(-1), -1, 1)))


def load(path):
    """Flat {"a/b/c": array} dict of one episode's per-step data."""
    out = {}
    with h5py.File(path) as f:
        f["data/demo_0"].visititems(lambda k, v: out.__setitem__(k, v[:]) if isinstance(v, h5py.Dataset) else None)
    return out


def objects(d):
    return sorted({k.split("/")[2] for k in d if k.startswith("states/rigid_object/")} - {"table"})


def held_mask(d, obj):
    """Object carried: gripper commanded closed and partly closed, object lifted and near the hand.
    Gaps and blips shorter than 0.2 s are smoothed out."""
    grip = d["states/articulation/robot/joint_position"][:, 7]
    close = d["actions"][:, 7] > 0.5
    c = d[f"states/rigid_object/{obj}/root_pose"][:, :3]
    rest = c[round(START * FPS), 2]
    near = np.linalg.norm(c - d["ee_pose/position"][:], axis=1) < REACH
    held = close & (grip > 0.1) & (c[:, 2] > rest + LIFT) & near
    k = round(0.2 * FPS)
    for value in (False, True):  # fill short gaps, then drop short blips
        for s, e in runs_of(held == value):
            if e - s < k and s > 0 and e < len(held):
                held[s:e] = not value
    return held


def label_episode(d, target, container, success, window):
    T = len(d["actions"])
    t0 = round(START * FPS)
    close = d["actions"][:, 7] > 0.5
    ee = d["ee_pose/position"][:]
    pose = {n: d[f"states/rigid_object/{n}/root_pose"] for n in objects(d)}
    held = held_mask(d, target)
    events = []

    for s, e in runs_of(held):
        if e >= T:
            continue
        if not close[e]:  # gripper opened while carrying; a placement ends the episode in success
            if not (success and T - e <= SETTLE * FPS):
                events.append({"kind": "release", "step": int(e), "object": target})
        else:  # still closed: find where the target starts to leave the hand
            dist = np.linalg.norm(pose[target][:, :3] - ee, axis=1)
            ref = np.median(dist[s:e])
            off = np.flatnonzero(np.abs(dist[s:e + 1] - ref) > SEPARATE)
            events.append({"kind": "slip", "step": int(s + off[0]) if len(off) else int(e), "object": target})

    for name, p in pose.items():
        if name in (target, container):
            moving = np.linalg.norm(d[f"states/rigid_object/{name}/root_velocity"][:, :3], axis=1) > MOVING
            moving[:t0] = False
            if name == target:
                k = round(NEAR_GRASP * FPS)
                moving &= ~(np.convolve(held, np.ones(2 * k + 1), "same") > 0)
            for s, e in runs_of(moving):
                end = min(e + round(0.5 * FPS), T - 1)
                moved = np.linalg.norm(p[end, :3] - p[s, :3])
                tilt = tilt_deg(p[s, 3:], p[end, 3:])
                if moved > DISPLACED or tilt > TIPPED:
                    events.append({"kind": "knock", "step": int(s), "object": name,
                                   "moved_m": round(float(moved), 3), "tilt_deg": round(float(tilt), 1)})
        else:
            for s, _ in runs_of(held_mask(d, name)):
                c = s
                while c > 0 and close[c - 1]:
                    c -= 1  # onset: the close command that grabbed it
                events.append({"kind": "wrong_object", "step": int(c), "object": name})
            low = np.flatnonzero(p[t0:, 2] < p[t0, 2] - OFF_TABLE)
            if len(low) and p[-1, 2] < p[t0, 2] - OFF_TABLE:
                events.append({"kind": "off_table", "step": int(t0 + low[0]), "object": name})

    events.sort(key=lambda ev: ev["step"])
    grasps = [s for s, _ in runs_of(held)]
    failure = None
    for ev in events:
        later = [s for s in grasps if s > ev["step"]] + ([T - 1] if success else [])
        ev["t"] = round(ev["step"] / FPS, 2)
        ev["recovered_after_s"] = round(float(min(later) - ev["step"]) / FPS, 2) if later else None
        ev["near_miss"] = bool(later) and ev["recovered_after_s"] <= window
        if not ev["near_miss"] and failure is None and ev["kind"] != "off_table":
            failure = ev
    outcome = "success" if success else ("failure" if failure else "no_event")
    return {"steps": T, "success": success, "outcome": outcome,
            "failure_t": failure["t"] if failure and not success else None,
            "failure_kind": failure["kind"] if failure and not success else None, "events": events}


def target_and_container(subtasks):
    """From a task's subtask config (as dumped to env_cfg.json): the object to place and where."""
    cond = subtasks[0]["conditions"]
    target = next(iter(cond))
    return target, str(cond[target][-1][0]).split("container='")[1].split("'")[0]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path, help="RoboLab output folder (has episode_results.jsonl)")
    p.add_argument("--window", type=float, default=10.0, help="W: seconds to wait for a recovery")
    args = p.parse_args()
    out = []
    for line in open(args.folder / "episode_results.jsonl"):
        r = json.loads(line)
        target, container = target_and_container(json.load(open(args.folder / r["task_name"] / "env_cfg.json"))["subtasks"])
        d = load(args.folder / r["task_name"] / f"run_{r['run']}.hdf5")
        lab = label_episode(d, target, container, r["success"], args.window)
        out.append({"task": r["task_name"], "run": r["run"], **lab})
        evs = ", ".join(f"{e['kind']}:{e['object']}@{e['t']}s{'(nm)' if e['near_miss'] else ''}" for e in lab["events"])
        print(f"{r['task_name']:22s} run {r['run']} {lab['outcome']:8s} fail_t={lab['failure_t']}  {evs}")
    with open(args.folder / "events.jsonl", "w") as f:
        f.writelines(json.dumps(o) + "\n" for o in out)


if __name__ == "__main__":
    main()

