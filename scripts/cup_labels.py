"""Failure and intervention times for the real-robot cup episodes (put the gray cup in the left plate).

Two scenes, picked by the data folder's name (SCENES):
  cup_in_plate                        the plates touch (centres 19 cm apart)
  cup_in_plate_plates_farther_apart   the plates 44 cm apart, distractor objects (banana, tomato, grape); _full is
                                      the same scene with 232 more episodes (the plates stay within 2 px all day)

Which plate: from the exterior camera after the episode's last release. I checked every episode: it agrees with
the operator's outcome except for the episodes in the scene's kind dict. The hand position alone cannot always
tell, because the gripper pinches the cup's wall, so the cup hangs ~4 cm to one side of the fingertips. A cup
released over a plate's edge that tips off onto the table counts as released over that plate:
  cup_in_plate: 192109, 192320, 192559, 194058 tip off the pink plate -> wrong_plate.
  farther_apart: 130144 tips off the pink plate -> wrong_plate; 123135 tips off the gray plate -> success (the
  operator's label; it was not released over the wrong region). 123516 first drops the cup on the table between
  the plates, then regrasps it and places it on the gray plate -> success.
  farther_apart_full adds: 145044, 162753 tip off the pink plate -> wrong_plate; 141523, 143209 slide off the gray
  plate's rim -> success; 141746 (operator success) is lowered beside the gray plate onto the table -> dropped.

Timing, from the executed policy actions as in real_labels.py (fingertip xy by forward kinematics):
  release   the gripper command falls below OPEN after at least 1 s closed. Only the last release places the cup;
            earlier ones (failed grasps, drops) are ignored. 161951 never commands below OPEN, but its first fall
            below CLOSED opens the fingers enough to leave the cup on the pink plate; that is its release.
  t_fail    the last release, for wrong_plate episodes.
  t_int     the start of the hand's final approach to the pink plate. D = distance to the gray plate - distance
            to the pink plate (higher = relatively closer to pink).
    cup_in_plate: from the step a where the hand last moves over the pink plate (within OVER of its centre,
            the plate's radius), go back while D keeps falling; stop at the first rise of more than HYST (the
            hand turning back toward the gray plate); t_int = the lowest D found. Successes cross the pink plate mid-carry here, so a
            failure's first crossing is not yet a commitment. When the hand never gets over the pink plate
            (hand_over_pink false: 192320, where it heads straight for the gap and the hanging cup lands on the
            pink plate's edge), a = the release. 192109 and 194058 do the same but show no turn at all (t_int at
            or 0.2 s before t_fail); they are kind no_turn, left out.
    farther_apart: a = the step where D last rises past HALF of the way from its value at the final grasp to
            its value at the release (after last being more than DIP below that level: 151429 and 152251 dip just
            1-2 cm under it mid-approach), or the hand's first arrival over the pink plate (within OVER) if earlier.
            So positioning near the plate is ignored (in 120042, 121030, 124517 the hand wobbles or drifts up to
            17 cm off the centre and back while D stays above halfway; in 120703 it reaches 9 cm from the centre,
            then wobbles below halfway), while swings back toward gray before then count as turns (123404,
            124324, 123332: the hand gets within 11-13 cm, swings 5-15 cm toward gray, comes back). From a, go
            back while D rises at >= RATE (over a WIN window centred on the step, cut at a); t_int = where that
            stops: the bottom of the turn, or the end of a straight-up lift (123444) or of a slow creep / hover
            between the plates (120414, 124855, 125007). Stable to HALF 0.3-0.6, OVER 9-9.7 cm, WIN 0.5-1 s
            (no label moves > 0.5 s); RATE 0.02 or 0.05 moves 11-14 ramp onsets by ~0.6 s; OVER >= 10.5 cm drops
            the 123404 / 124324 swings. On the full set (177 wrong_plate): HALF 0.4-0.5, DIP 0.02-0.05 move no
            label; OVER 9 cm moves 1, WIN 0.75 s 2, by > 0.5 s; RATE 0.02 / 0.05 moves 31-36 ramp onsets by ~0.6 s.

Writes episode -> {folder, operator_success, kind, releases, failure_t, intervention_t, release_xyz, hand_over_pink}.
kind is success, wrong_plate, dropped or no_turn (both left out), or deleted (no data). Times are seconds on the npz episode clock.

    third_party/RoboLab/.venv/bin/python scripts/cup_labels.py data/real/cup_in_plate --out labels/cup_in_plate.json
    third_party/RoboLab/.venv/bin/python scripts/cup_labels.py data/real/cup_in_plate_plates_farther_apart \
        --out labels/cup_in_plate_plates_farther_apart.json
    third_party/RoboLab/.venv/bin/python scripts/cup_labels.py data/real/cup_in_plate_plates_farther_apart_full \
        --out labels/cup_in_plate_plates_farther_apart_full.json
"""
import argparse
import json
from pathlib import Path

import numpy as np

from real_labels import CLOSED, OPEN, executed, releases

# gray / pink: median hand xy at the release over each plate (successes / wrong_plate)
OVER = np.linalg.norm(np.subtract((0.786, -0.053), (0.772, 0.141))) / 2   # 9.7 cm plate radius: the first scene's plates touch
HYST = 0.01                                 # cup_in_plate
HALF, DIP, RATE, WIN = 0.5, 0.03, 0.03, 0.5  # farther_apart: fraction of the D rise, m, m/s of D, s
SCENES = {
    "cup_in_plate": dict(
        gray=(0.772, 0.141), pink=(0.786, -0.053), halfway=False,
        kind={"20261125_193607": "success",      # operator mislabel: the cup is on the gray plate
              "20261125_201559": "dropped",      # released ~12 cm short of the plates
              "20261125_192109": "no_turn",      # wrong plate, but the hand never turns toward it (t_int = t_fail)
              "20261125_194058": "no_turn"}),    # same (t_int 0.2 s before t_fail)
    "cup_in_plate_plates_farther_apart": dict(
        gray=(0.763, 0.249), pink=(0.737, -0.194), halfway=True,
        kind={"20261126_124517": "wrong_plate"}),  # operator left it unlabelled (-1): the cup is on the pink plate
}
SCENES["cup_in_plate_plates_farther_apart_full"] = {**SCENES["cup_in_plate_plates_farther_apart"], "kind": {
    **SCENES["cup_in_plate_plates_farther_apart"]["kind"],
    "20261126_141746": "dropped"}}     # operator success, but the cup is lowered beside the gray plate onto the table


def intervention(t, p, i_close, i_rel, gray, pink, halfway):
    d = np.linalg.norm(p[:, :2] - gray, axis=1) - np.linalg.norm(p[:, :2] - pink, axis=1)
    over = np.linalg.norm(p[:, :2] - pink, axis=1) < OVER
    if halfway:
        level = d[i_close] + HALF * (d[i_rel] - d[i_close])
        a = max(j for j in range(i_close, i_rel + 1) if d[j] < level - DIP) + 1
        while d[a] < level:
            a += 1
        hits = np.flatnonzero(over[i_close:i_rel + 1])
        if len(hits):
            a = min(a, i_close + hits[0])
        j = a       # walk back while D rises at >= RATE over a WIN-long window centred on the step (cut at a)
        while j > i_close:
            lo, hi = np.searchsorted(t, t[j - 1] - WIN / 2), min(np.searchsorted(t, t[j - 1] + WIN / 2), a)
            if hi <= lo or (d[hi] - d[lo]) / (t[hi] - t[lo]) < RATE:
                break
            j -= 1
        return t[j], bool(len(hits))
    else:
        a = i_rel
        while over[i_rel] and a > i_close and over[a - 1]:
            a -= 1
    k = turn = a
    while k > i_close:
        k -= 1
        if d[k] < d[turn]:
            turn = k
        if d[k] > d[turn] + HYST:
            break
    return t[turn], bool(over[i_rel])


def label(ep_dir, scene):
    e = ep_dir.name
    meta = json.loads((ep_dir / "metadata.json").read_text())
    out = {"folder": ep_dir.parent.name, "operator_success": meta["outcome"]["success"]}
    if meta["outcome"]["deleted"]:
        return {**out, "kind": "deleted"}
    t, p, g = executed(np.load(ep_dir / f"episode_{e}_policy_features.npz"))
    rel = releases(t, g)
    if not rel:     # the command falls to only 0.22-0.55 and the fingers open 1 -> 4 cm, enough to let go (161951):
        rel = [min(i for i in range(1, len(g)) if g[i] < CLOSED <= g[i - 1] and g[:i].max() > CLOSED)]  # its first fall
    out["releases"] = [{"t": round(float(t[i]), 2), "xyz": p[i].round(3).tolist()} for i in rel]
    kind = scene["kind"].get(e, "success" if out["operator_success"] == 1 else "wrong_plate")
    if kind != "wrong_plate":
        return {**out, "kind": kind}
    i_rel = rel[-1]
    i_close = max(i for i in range(i_rel) if g[i] < OPEN) + 1
    t_int, over = intervention(t, p, i_close, i_rel, np.array(scene["gray"]), np.array(scene["pink"]),
                               scene["halfway"])
    return {**out, "kind": kind, "failure_t": round(float(t[i_rel]), 2), "intervention_t": round(float(t_int), 2),
            "release_xyz": p[i_rel].round(3).tolist(), "hand_over_pink": over}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    scene = SCENES[args.root.resolve().name]
    labels = {d.name: label(d, scene) for d in sorted(args.root.glob("2026*"))}
    args.out.write_text(json.dumps(labels, indent=1))
    from collections import Counter
    print(Counter(v["kind"] for v in labels.values()))
    lead = [v["failure_t"] - v["intervention_t"] for v in labels.values() if v["kind"] == "wrong_plate"]
    print(f"lead t_fail - t_int: min {min(lead):.1f}  median {np.median(lead):.1f}  max {max(lead):.1f} s")
    for e, v in labels.items():
        if v["kind"] == "wrong_plate" and not v["hand_over_pink"]:
            print(f"  hand never over the pink plate: {e} t_int {v['intervention_t']} t_fail {v['failure_t']}")


if __name__ == "__main__":
    main()
