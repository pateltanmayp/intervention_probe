"""Build the detector dataset: one row per policy call (3 Hz) of every collected episode.

Scans <collect>/<task>_s<seed>/<task>/ for any task, relabels each episode with
label_events.py, and writes one .npz with:

    X         (N, D) float32  per-row features (names in `feature_names`)
    episode   (N,)   int      row -> index into `episodes` (JSON list)
    step      (N,)   int      15 Hz control step of the row
    gripper   (N,)   float    gripper position in [0, 1] (for the evaluator's gate)
    episodes  JSON            task, folder, run, outcome (success / failure / no_event / excluded), failure_step, failure_kind,
                              near_miss_steps (labeller), steps, max_steps, intervention_step and intervention_rule
                              (failures, with --interventions; see intervention_labels.py), and the event labels after both visual
                              reviews (labels/review_corrections.json for failures, labels/nearmiss_review.json for
                              near misses):
                                event_steps     the failure (unless excluded) and the near misses kept by review, at
                                                the reviewed onset; events < 1 s after a kept one are merged into it
                                mask_steps      near misses reviewed as unclear, unreviewed events (off_table near
                                                misses, unrecovered events other than the failure) and excluded
                                                failure labels
                                nonevent_steps  near misses the review found were not events (ordinary negatives)

Features per row (h = action-expert hidden state of the executed sample, token mean):
    h (1024), h - h_prev (1024),
    act_std_0..7   log std over the N sampled chunks per action dim, averaged over the horizon
    act_pos_pairdist, act_grip_disagree, act_exec_dev, hid_std, hid_pair_cos
    x_0..7, dx_0..7  joint positions + gripper, and their change since the previous row
    elapsed        step / episode step limit
  optional (--extra): chunk_* (executed action chunk), prefix_* (PaliGemma prefix mean), pp_* (15 Hz robot
  signals over the last second: last / min / max / change of joint tracking error, gripper position, command
  error and velocity, joint velocities, end-effector velocities), img_* / dimg_* (DINOv2-S CLS and mean patch
  token of the exterior and wrist images the policy saw, from scripts/image_features.py, and their change
  since the previous row)

    third_party/RoboLab/.venv/bin/python scripts/build_dataset.py --out data/dataset.npz
"""

import argparse
import json
from itertools import combinations
from pathlib import Path

import numpy as np

from label_events import FPS, load, label_episode, target_and_container

EPS = 1e-6
MERGE = 1.0  # s: a kept event this soon after another kept event is the same incident


def reviewed_events(folder, run, lab, outcome, fail, review):
    """(event_steps, mask_steps, nonevent_steps) of one episode; see the module docstring."""
    pos, mask, nonevent = [], [], []
    if outcome == "failure":
        pos.append(round(fail * FPS))
    elif outcome == "excluded":
        mask.append(round(lab["failure_t"] * FPS))
    for j, e in enumerate(lab["events"]):
        if not e["near_miss"]:
            if e["t"] != lab["failure_t"]:
                mask.append(e["step"])
            continue
        r = review.get((folder, run, j))
        if r is None:
            mask.append(e["step"])
            continue
        if abs(r["label_t"] - e["t"]) > 1e-6:
            raise ValueError(f"{folder} run {run} event {j}: review is for {r['label_t']} s, labeller says {e['t']} s")
        if r["action"] == "keep":
            pos.append(round(r["event_t"] * FPS))
        elif r["verdict"] == "unclear":
            mask.append(e["step"])
        else:
            nonevent.append(e["step"])
    merged = []
    for s in sorted(pos):
        if not merged or s - merged[-1] >= MERGE * FPS:
            merged.append(s)
    return merged, sorted(mask), sorted(nonevent)


def mean_pairwise(x, dist):
    """Mean of dist(x[:, i], x[:, j]) over sample pairs i < j; x is (T, S, ...)."""
    pairs = list(combinations(range(x.shape[1]), 2))
    return np.mean([dist(x[:, i], x[:, j]) for i, j in pairs], axis=0)


def features(f, max_steps):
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
    cols = [h, dh, act_std, pos_pairdist[:, None], grip_disagree[:, None], exec_dev[:, None],
            hid_std[:, None], hid_cos[:, None], state, dstate, elapsed[:, None]]
    return np.concatenate(cols, axis=1).astype(np.float32)


GRIP_MAX = 0.785   # rad, Robotiq finger joint fully closed (= gripper state 1)
PROPRIO_WIN = 15   # recorded steps (1 s) summarised per row


def proprio(d, steps):
    """15 Hz robot signals over the last second before each row. The policy's observation at
    step s is recorded step s - 1, so the window is steps s - 15 .. s - 1 (causal)."""
    q, v, a = d["states/articulation/robot/joint_position"], d["states/articulation/robot/joint_velocity"], d["actions"]
    lin, ang = d["ee_pose/linear_velocity"], d["ee_pose/angular_velocity"]
    err = np.concatenate([np.zeros((1, 7)), a[:-1, :7] - q[1:, :7]])            # command at k-1 vs position at k
    grip = q[:, 7] / GRIP_MAX
    grip_err = np.concatenate([[0.0], a[:-1, 7] - grip[1:]])                    # gripper command vs position
    sig = {**{f"err{j}": err[:, j] for j in range(7)}, "err_norm": np.linalg.norm(err, axis=1),
           "grip": grip, "grip_err": grip_err, "grip_vel": v[:, 7],
           **{f"vel{j}": v[:, j] for j in range(7)}, "vel_norm": np.linalg.norm(v[:, :7], axis=1),
           **{f"ee_lin{j}": lin[:, j] for j in range(3)}, "ee_lin_norm": np.linalg.norm(lin, axis=1),
           **{f"ee_ang{j}": ang[:, j] for j in range(3)}, "ee_ang_norm": np.linalg.norm(ang, axis=1)}
    end = np.maximum(steps, 1)                                                  # window is [end - 15, end)
    idx = np.clip(end[:, None] - PROPRIO_WIN + np.arange(PROPRIO_WIN), 0, None)  # (T, 15), repeats step 0 early on
    cols, names = [], []
    for k, x in sig.items():
        w = x[idx]
        cols += [w[:, -1], w.min(1), w.max(1), w[:, -1] - w[:, 0]]
        names += [f"pp_{k}_{s}" for s in ("last", "min", "max", "change")]
    return np.stack(cols, axis=1).astype(np.float32), names


def extra_features(f, which, d=None, img=None):
    """Optional extra columns: the executed action chunk relative to the current state
    (15 steps x 7 joint deltas + 15 gripper commands), the PaliGemma prefix mean (2048),
    15 Hz robot signals (proprio(); needs the episode's recording d) and/or image embeddings
    (img: image_features_<run>.npz's emb, (T, 2 views, 2 tokens, 384)) with their change since the last row."""
    cols, names = [], []
    if "chunk" in which:
        c, st = f["chunks"][:, 0].astype(np.float32), f["state"].astype(np.float32)   # (T, H, 8), (T, 8)
        H = c.shape[1]
        cols += [(c[..., :7] - st[:, None, :7]).reshape(len(c), -1), c[..., 7]]
        names += [f"chunk_dq{t}_{j}" for t in range(H) for j in range(7)] + [f"chunk_grip{t}" for t in range(H)]
    if "prefix" in which:
        cols.append(f["prefix_mean"].astype(np.float32))
        names += [f"prefix_{i}" for i in range(f["prefix_mean"].shape[1])]
    if "proprio" in which:
        c, n = proprio(d, f["step"])
        cols.append(c)
        names += n
    if "image" in which:
        e = img.astype(np.float32).reshape(len(img), -1)
        assert len(e) == len(f["step"])
        cols += [e, e - np.concatenate([e[:1], e[:-1]])]
        n = [f"{v}_{t}_{i}" for v in ("ext", "wrist") for t in ("cls", "mean") for i in range(img.shape[-1])]
        names += [f"img_{x}" for x in n] + [f"dimg_{x}" for x in n]
    return cols, names


FEATURE_NAMES = ([f"h_{i}" for i in range(1024)] + [f"dh_{i}" for i in range(1024)]
                 + [f"act_std_{i}" for i in range(8)]
                 + ["act_pos_pairdist", "act_grip_disagree", "act_exec_dev", "hid_std", "hid_pair_cos"]
                 + [f"x_{i}" for i in range(8)] + [f"dx_{i}" for i in range(8)] + ["elapsed"])


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--collect", type=Path, default=Path("third_party/RoboLab/output/collect"))
    p.add_argument("--out", type=Path, default=Path("data/dataset.npz"))
    p.add_argument("--window", type=float, default=10.0, help="W for the labeller (s)")
    p.add_argument("--extra", nargs="*", default=[], choices=["chunk", "prefix", "proprio", "image"],
                   help="also add the planned action chunk, the PaliGemma prefix, 15 Hz robot-signal features and/or "
                        "image embeddings (run scripts/image_features.py first)")
    p.add_argument("--corrections", type=Path, default=Path("labels/review_corrections.json"),
                   help="manual label fixes from visual review: shift a failure time and/or set its kind, or exclude the episode")
    p.add_argument("--nearmiss-review", type=Path, default=Path("labels/nearmiss_review.json"),
                   help="visual review of every near miss: keep (possibly at a moved onset) or drop")
    p.add_argument("--interventions", type=Path, help="intervention times from intervention_labels.py; adds "
                   "intervention_step and intervention_rule to each failed episode")
    args = p.parse_args()
    interventions = {(c["folder"], c["run"]): c for c in json.load(open(args.interventions))} if args.interventions else {}
    fixes = {(c["folder"], c["run"]): c for c in json.load(open(args.corrections))} if args.corrections.exists() else {}
    review = ({(c["folder"], c["run"], c["event_index"]): c for c in json.load(open(args.nearmiss_review))}
              if args.nearmiss_review.exists() else {})

    X, ep_idx, steps, grip, episodes = [], [], [], [], []
    for results in sorted(args.collect.glob("*_s*/episode_results.jsonl")):
        folder = results.parent
        for line in open(results):
            r = json.loads(line)
            task_dir = folder / r["task_name"]
            cfg = json.load(open(task_dir / "env_cfg.json"))
            target, container = target_and_container(cfg["subtasks"])
            max_steps = round(cfg["episode_length_s"] * 15)
            d = load(task_dir / f"run_{r['run']}.hdf5")
            lab = label_episode(d, target, container, r["success"], args.window)
            f = np.load(task_dir / f"features_{r['run']}.npz")
            fail, outcome, kind = lab["failure_t"], lab["outcome"], lab["failure_kind"]
            fix = fixes.get((folder.name, r["run"]))
            if fix and outcome == "failure":
                if abs(fix["label_t"] - fail) > 1e-6:
                    raise ValueError(f"{folder.name} run {r['run']}: correction is for a label at {fix['label_t']} s, "
                                     f"labeller now says {fail} s")
                if fix["action"] == "exclude":
                    outcome = "excluded"  # no failure time; only its reviewed near misses are events
                else:  # shift and/or relabel
                    fail, kind = fix.get("failure_t", fail), fix.get("failure_kind", kind)
            event_steps, mask_steps, nonevent_steps = reviewed_events(folder.name, r["run"], lab, outcome, fail, review)
            iv = interventions.get((folder.name, r["run"])) if outcome == "failure" else None
            if iv and abs(iv["failure_t"] - fail) > 1e-6:
                raise ValueError(f"{folder.name} run {r['run']}: intervention label is for a failure at {iv['failure_t']} s, "
                                 f"labeller and corrections say {fail} s")
            if interventions and outcome == "failure" and iv is None:
                raise ValueError(f"{folder.name} run {r['run']}: failed episode has no intervention label")
            episodes.append({
                "task": r["task_name"], "folder": folder.name, "run": r["run"], "outcome": outcome,
                "failure_step": None if fail is None else round(fail * 15), "failure_kind": kind,
                "near_miss_steps": [e["step"] for e in lab["events"] if e["near_miss"]],
                "steps": lab["steps"], "max_steps": max_steps, "corrected": fix["action"] if fix else None,
                "event_steps": event_steps, "mask_steps": mask_steps, "nonevent_steps": nonevent_steps,
                "intervention_step": None if iv is None else min(round(iv["intervention_t"] * FPS), round(fail * FPS)),
                "intervention_rule": None if iv is None else iv["rule"],
            })
            img = np.load(task_dir / f"image_features_{r['run']}.npz")["emb"] if "image" in args.extra else None
            extra, extra_names = extra_features(f, args.extra, d, img)
            X.append(np.concatenate([features(f, max_steps), *extra], axis=1))
            ep_idx.append(np.full(len(f["step"]), len(episodes) - 1))
            steps.append(f["step"])
            grip.append(f["state"][:, 7])
        print(f"{folder.name}: {len(episodes)} episodes so far")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, X=np.concatenate(X), episode=np.concatenate(ep_idx), step=np.concatenate(steps),
             gripper=np.concatenate(grip).astype(np.float32), episodes=json.dumps(episodes),
             feature_names=np.array(FEATURE_NAMES + extra_names), window=args.window)
    n = sum(len(x) for x in X)
    print(f"wrote {args.out}: {n} rows x {X[0].shape[1]} features, {len(episodes)} episodes")
    for t in sorted({e["task"] for e in episodes}):
        es = [e for e in episodes if e["task"] == t]
        print(f"  {t}: " + ", ".join(f"{k} {sum(len(e[k]) for e in es)}" for k in ("event_steps", "mask_steps", "nonevent_steps"))
              + f", episodes with an event {sum(bool(e['event_steps']) for e in es)} of {len(es)}")


if __name__ == "__main__":
    main()
