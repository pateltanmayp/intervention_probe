"""Intervention times (t_int) for the failed episodes of RoboLab output folders.

t_fail is the labeller's failure onset (label_events.py), or the reviewed one with --corrections. t_int is when the failure's cause first shows in the
robot's behaviour, so a human taking over then could have prevented it; t_int <= t_fail, and t_int = t_fail when
nothing shows earlier.

  region_t    the start of the last stretch before t_fail in which the hand is outside the region successful
              episodes' hands pass through (t_fail if it is inside at t_fail). The region is the set of hand
              positions of the same task's successful episodes in the given folders, relative to the target before it is
              grasped, and relative to the container while the target is carried (the carry that ended in the
              placement); the hand is outside when it is more than `radius` from every such position. `radius`
              is the OUT_PCT percentile, over successful episodes, of the farthest each one gets from the others'
              positions (leave one out), so at most that share of successes would ever be outside.
  approach_t  the farthest point of the hand's final approach to where it is at t_fail (the last stretch in which
              its distance to that point never rises more than TOL above its running minimum).
  nearer_t    the start of the last stretch before t_fail in which the hand is nearer (horizontally) to the wrong
              object than to the target.

  wrong_object: region_t if the hand leaves the success region before t_fail, else nearer_t (a wrong object next to
      the target, e.g. the top of a tall bottle on the successful path down to the target).
  knock, release: the later of approach_t and region_t.
  release: the earlier of that and plan_t: the executed policy call whose chunk issued the open command, or the first
      of the run of calls during the carry just before it whose planned chunk (sample 0) also opens the gripper.
  slip: t_fail (blind reviewers put the intervention at the slip itself).

Writes a JSON list (folder, run, kind, failure_t, intervention_t, rule, details) of every labelled failure.

    third_party/RoboLab/.venv/bin/python scripts/intervention_labels.py third_party/RoboLab/output/collect_cfd \
        --corrections labels/review_corrections_cfd.json --out labels/interventions_cfd.json
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from label_events import FPS, START, held_mask, label_episode, load, runs_of, target_and_container

TOL = 0.02         # m a final approach may back off (approach_t)
OUT_PCT = 95       # percentile of successful episodes' own farthest excursion that sets the region radius


def close_onset(close, s):
    while s > 0 and close[s - 1]:
        s -= 1
    return s


def pos(d, obj):
    return d[f"states/rigid_object/{obj}/root_pose"][:, :3]


def episode(folder, r):
    """Labels plus, per step, the hand relative to the target (rel_t) and to the container (rel_c)."""
    td = folder / r["task_name"]
    target, container = target_and_container(json.load(open(td / "env_cfg.json"))["subtasks"])
    d = load(td / f"run_{r['run']}.hdf5")
    lab = label_episode(d, target, container, r["success"], 10.0)
    held = held_mask(d, target)
    ee = d["ee_pose/position"]
    z = np.load(td / f"features_{r['run']}.npz")
    e = {"folder": folder.name, "run": r["run"], "task": r["task_name"], "target": target, "lab": lab, "held": held, "ee": ee,
         "close": d["actions"][:, 7] > 0.5, "holds": runs_of(held), "rel_t": ee - pos(d, target), "rel_c": ee - pos(d, container),
         "plan": (z["step"], z["chunks"][:, 0, :, 7].min(1) < 0.5, z["executed"])}   # policy calls; chunk plans to open; executed
    if lab["success"] and e["holds"]:     # the carry that ended in the placement
        s, end = e["holds"][-1]
        e["region"] = {"pre": e["rel_t"][round(START * FPS):close_onset(e["close"], s)], "carry": e["rel_c"][s:end]}
    if lab["outcome"] == "failure" and lab["failure_kind"] == "wrong_object":
        f = round(lab["failure_t"] * FPS)
        obj = next(ev["object"] for ev in lab["events"] if ev["step"] == f and ev["kind"] == "wrong_object")
        e["nearer"] = (np.linalg.norm(ee[:, :2] - pos(d, obj)[:, :2], axis=1)
                       < np.linalg.norm(ee[:, :2] - pos(d, target)[:, :2], axis=1))
    return e


def references(eps):
    """Per task: the success region (KD-trees per phase) and its radius."""
    ref = {}
    for t in {e["task"] for e in eps}:
        succ = [e for e in eps if e["task"] == t and "region" in e]
        far = []
        for i, e in enumerate(succ):       # leave-one-out: how far each success gets from the others
            others = [o for j, o in enumerate(succ) if j != i]
            far.append(max(cKDTree(np.concatenate([o["region"][ph] for o in others])).query(e["region"][ph])[0].max()
                           for ph in ("pre", "carry") if len(e["region"][ph])))
        ref[t] = {"n": len(succ), "radius": float(np.percentile(far, OUT_PCT)),
                  "tree": {ph: cKDTree(np.concatenate([e["region"][ph] for e in succ])) for ph in ("pre", "carry")}}
    return ref


def intervention(e, R):
    lab = e["lab"]
    f = round(lab["failure_t"] * FPS)
    if lab["failure_kind"] == "slip":
        return f, "none", {}
    lo = round(START * FPS)
    held = e["held"][lo:f + 1]
    out = np.where(held, R["tree"]["carry"].query(e["rel_c"][lo:f + 1])[0],
                   R["tree"]["pre"].query(e["rel_t"][lo:f + 1])[0]) > R["radius"]
    region = lo + last_run_start(out)
    ee = e["ee"]
    approach = approach_start(np.linalg.norm(ee - ee[f], axis=1), f, lo)
    info = {"region_t": round(region / FPS, 2), "approach_t": round(approach / FPS, 2)}
    if lab["failure_kind"] == "wrong_object":
        if region < f:
            return region, "off_path", info
        nearer = lo + last_run_start(e["nearer"][lo:f + 1])
        info["nearer_t"] = round(nearer / FPS, 2)
        return nearer, ("nearer_object" if nearer < f else "none"), info
    t = max(region, approach)
    starts = [s for s, _ in e["holds"] if s <= f]
    if lab["failure_kind"] == "release" and starts:   # plan_t needs the carry (a review relabel may leave none)
        s = max(starts)
        st, plans, executed = e["plan"]
        rows = np.flatnonzero((st >= s) & (st <= f))
        rows = rows[:np.flatnonzero(executed[rows])[-1] + 1] if executed[rows].any() else rows[:0]   # up to the call that issued the open
        plan = st[rows[last_run_start(plans[rows])]] if len(rows) and plans[rows[-1]] else f
        info["plan_t"] = round(plan / FPS, 2)
        if plan < t:
            return plan, "planned_open", info
    return t, ("off_path_approach" if t < f else "none"), info


def last_run_start(mask):
    """Index where the run of True ending at the last element starts (len - 1 if the last element is False)."""
    t = len(mask) - 1
    while t > 0 and mask[t - 1] and mask[t]:
        t -= 1
    return t


def approach_start(dist, f, lo):
    """Farthest point of the last stretch [t, f] (t >= lo) in which dist never rises more than TOL above its running minimum."""
    t = f
    while t > lo:
        w = dist[t - 1:f + 1]
        if np.any(w - np.minimum.accumulate(w) > TOL):
            break
        t -= 1
    return t + int(np.argmax(dist[t:f + 1]))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+", type=Path, help="RoboLab output folders, or parents of <task>_s<seed> folders")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--corrections", type=Path, help="visual-review fixes (as for build_dataset.py): shifted failure times "
                   "and set kinds are used, excluded episodes skipped")
    args = p.parse_args()
    fixes = {(c["folder"], c["run"]): c for c in json.load(open(args.corrections))} if args.corrections else {}
    folders = [f for r in args.roots for f in
               ([r] if (r / "episode_results.jsonl").exists() else sorted(x.parent for x in r.glob("*/episode_results.jsonl")))]
    eps = [episode(f, json.loads(line)) for f in folders for line in open(f / "episode_results.jsonl")]
    ref = references(eps)
    for t, R in ref.items():
        print(f"{t}: {R['n']} successful episodes; region radius {R['radius']:.3f} m")
    out = []
    for e in eps:
        lab = e["lab"]
        if lab["outcome"] != "failure":
            continue
        fix = fixes.get((e["folder"], e["run"]))
        if fix:
            assert abs(fix["label_t"] - lab["failure_t"]) < 1e-6, (e["folder"], e["run"], fix["label_t"], lab["failure_t"])
            if fix["action"] == "exclude":
                continue
            lab["failure_t"] = fix.get("failure_t", lab["failure_t"])
            lab["failure_kind"] = fix.get("failure_kind", lab["failure_kind"])
        step, rule, info = intervention(e, ref[e["task"]])
        out.append({"folder": e["folder"], "run": e["run"], "kind": lab["failure_kind"], "failure_t": lab["failure_t"],
                    "intervention_t": round(step / FPS, 2), "rule": rule, **info})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(args.out, "w"), indent=1)
    print(f"wrote {args.out}: {len(out)} failures of {len(eps)} episodes")
    for k in sorted({o["kind"] for o in out}):
        lead = np.array([o["failure_t"] - o["intervention_t"] for o in out if o["kind"] == k])
        rules = Counter(o["rule"] for o in out if o["kind"] == k)
        print(f"  {k:12s} n={len(lead):3d}  lead (s) median {np.median(lead):.2f}, p25 {np.percentile(lead, 25):.2f}, "
              f"p75 {np.percentile(lead, 75):.2f}, max {lead.max():.2f}; rules {dict(rules)}")


if __name__ == "__main__":
    main()
