"""Offline image/state swap test: what makes pi05_droid_jointpos carry the grape to the wrong (pink) plate?

The decision forms after the final grasp: in the recorded chunks the share of samples heading for the pink plate
rises from ~0 at the gripper close to ~0.6 1.8 s later in turnedleft failures, and stays ~0.1 in successes. So for
each episode, take the policy calls OFFSETS seconds after the final carry's gripper close, rebuild each call's
observation from the .mcap (exterior + wrist JPEG frames and the measured joints / gripper width at the call's
trajectory sequence; images resized with pad to 224 as pi_study.build_observation does, zoom 1), and sample N
action chunks. A chunk heads for the pink or the left (white) plate by the fingertip's xy displacement over the
chunk (forward kinematics; the target closest in angle), or neither when it moves less than MIN_MOVE.

  replay    each episode's own observations: P(pink) should follow the recorded outcome. prefix_cos compares
            the replayed prefix_mean with the recorded one, to check the observation was rebuilt faithfully.
  swap      at SWAP_OFFSET, for each (recipient = turnedleft failure, donor = success) pair, every mix of exterior
            image, wrist image and robot state from the recipient (r) or donor (d), e.g. "ext=d wrist=r state=r";
            also the recipient with its wrist image blanked, and with it mirrored left-right.

    third_party/openpi/.venv/bin/python scripts/real_counterfactual.py --out output/counterfactual/grape.json
"""
import argparse
import io
import itertools
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from real_labels import CENTRES, OPEN, executed, fingertips, releases
from real_mcap import read_topic

ROOT = Path("data/real/dataset_uncorrupted")
PROMPT = "put the purple grape in the LEFT plate"
GRIP_MAX_W, MIN_MOVE = 0.085, 0.02
TARGETS = {k: np.array(CENTRES[k]) for k in ("left_plate", "pink_plate")}
OFFSETS, SWAP_OFFSET = (0.6, 1.2, 1.8, 2.4, 3.0), 1.8
BGR_JPEG = True


def calls_after_grasp(lab, e, offsets):
    """Policy call indices `offsets` s after the gripper close that starts the carry to the first target release."""
    z = np.load(ROOT / lab["folder"] / e / f"episode_{e}_policy_features.npz")
    t, p, g = executed(z)
    first = next(r for r in lab["releases"] if r["target"])
    i_rel = next(i for i in releases(t, g) if abs(t[i] - first["t"]) < 0.01)
    i_close = max(i for i in range(i_rel) if g[i] < OPEN) + 1
    return {o: int(np.searchsorted(t, t[i_close] + o)) // 4 for o in offsets}


class Episode:
    def __init__(self, lab, e):
        from openpi_client import image_tools
        d = ROOT / lab["folder"] / e
        mcap = d / f"episode_{e}.mcap"
        self.z = np.load(d / f"episode_{e}_policy_features.npz")
        self.traj = {m.sequence: m for _, m in read_topic(mcap, "/franka/trajectory")}
        self.imgs = {c: [m for _, m in read_topic(mcap, f"/camera/{c}/image")] for c in ("exterior", "wrist")}
        # the recorder JPEG-encodes the RGB frames with cv2 (which assumes BGR), so decoding gives BGR
        rgb = lambda b: np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))[..., ::-1] if BGR_JPEG else \
            np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
        self.resize = lambda b: image_tools.resize_with_pad(np.ascontiguousarray(rgb(b)), 224, 224)

    def observation(self, call):
        """What the policy saw at `call`: the latest frames and the trajectory sample at its sequence."""
        seq = int(self.z["sequence"][call])
        tr = self.traj[seq]
        img = {c: self.resize([m for m in ms if m.sequence <= seq][-1].data) for c, ms in self.imgs.items()}
        return {"ext": img["exterior"], "wrist": img["wrist"], "q": np.array(tr.joints.position_rad),
                "grip": float(np.clip(1 - tr.gripper.width_m / GRIP_MAX_W, 0, 1))}


def heading(chunks, q):
    """Share of sampled chunks heading for the pink / left plate, and the median xy move over the chunk."""
    p0 = fingertips(q[None])[0, :2]
    end = fingertips(chunks[:, -1, :7])[:, :2] - p0
    n = {"pink_plate": 0, "left_plate": 0}
    for v in end:
        if np.linalg.norm(v) >= MIN_MOVE:
            ang = {k: abs(np.angle(np.exp(1j * (np.arctan2(*(c - p0)[::-1]) - np.arctan2(v[1], v[0])))))
                   for k, c in TARGETS.items()}
            n[min(ang, key=ang.get)] += 1
    return {"p_pink": n["pink_plate"] / len(end), "p_left": n["left_plate"] / len(end),
            "move_xy": np.median(end, 0).round(3).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", type=Path, default=Path("labels/real_grape.json"))
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--donors-right", type=int, default=5, help="turnedright successes used as donors")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    sys.path.insert(0, "real_robot")
    from openpi.policies import droid_policy, policy_config
    from openpi.training import config as _config
    from policy_features import FeaturePolicy
    policy = policy_config.create_trained_policy(_config.get_config("pi05_droid_jointpos"),
                                                 "gs://openpi-assets/checkpoints/pi05_droid_jointpos")
    policy = FeaturePolicy(policy, args.samples, droid_policy.make_droid_example())

    def run(o):
        r = policy.infer({"observation/exterior_image_1_left": o["ext"], "observation/wrist_image_left": o["wrist"],
                          "observation/joint_position": o["q"], "observation/gripper_position": np.array([o["grip"]]),
                          "prompt": PROMPT})
        return r, heading(r["chunks"], o["q"])

    L = json.loads(args.labels.read_text())
    pick = lambda folder, kind: [e for e, v in L.items() if v["folder"] == folder and v["kind"] == kind]
    recipients = pick("turnedleft_nobowl", "wrong_plate")
    donors = pick("turnedleft_nobowl", "success") + pick("turnedright_nobowl", "success")[:args.donors_right]
    others = pick("turnedright_nobowl", "success")[args.donors_right:] + pick("noturn_nobowl", "success") \
        + pick("noturn_nobowl", "wrong_plate") + pick("turnedup_nobowl", "wrong_plate") + pick("turnedup_nobowl", "success")
    # fidelity gate: the rebuilt observation must reproduce the recorded prefix (images + prompt + state)
    global BGR_JPEG
    e = recipients[0]
    call = calls_after_grasp(L[e], e, [SWAP_OFFSET])[SWAP_OFFSET]
    cos = {}
    for BGR_JPEG in (True, False):
        p = run(Episode(L[e], e).observation(call))[0]["prefix_mean"].astype(np.float32)
        q = np.load(ROOT / L[e]["folder"] / e / f"episode_{e}_policy_features.npz")["prefix_mean"][call].astype(np.float32)
        cos[BGR_JPEG] = float(p @ q / np.linalg.norm(p) / np.linalg.norm(q))
    BGR_JPEG = max(cos, key=cos.get)
    print(f"prefix cosine with the recorded one: JPEG as BGR {cos[True]:.4f}, as RGB {cos[False]:.4f}", flush=True)
    assert cos[BGR_JPEG] > 0.99, "the rebuilt observation does not match what the policy saw"
    swap_obs, out = {}, {"replay": {}, "swap": [], "bgr_jpeg": BGR_JPEG, "prefix_cos_gate": cos}
    for e in recipients + donors + others:
        ep, calls = Episode(L[e], e), calls_after_grasp(L[e], e, OFFSETS)
        rows = {}
        for off, call in calls.items():
            if call >= len(ep.z["sequence"]):
                continue
            o = ep.observation(call)
            r, h = run(o)
            p, q = r["prefix_mean"].astype(np.float32), ep.z["prefix_mean"][call].astype(np.float32)
            rec = heading(ep.z["chunks"][call], o["q"])["p_pink"]
            rows[off] = {"call": call, "prefix_cos": round(float(p @ q / np.linalg.norm(p) / np.linalg.norm(q)), 4),
                         "recorded_p_pink": rec, **h}
            if off == SWAP_OFFSET:
                swap_obs[e] = o
        out["replay"][e] = {"folder": L[e]["folder"], "kind": L[e]["kind"], "offsets": rows}
        print(f"replay {L[e]['folder']:20s} {e} {L[e]['kind']:12s} " + "  ".join(
            f"{o}s {v['p_pink']:.2f}(rec {v['recorded_p_pink']:.2f}, cos {v['prefix_cos']:.3f})" for o, v in rows.items()), flush=True)
    for rec, don in itertools.product(recipients, donors):
        if rec not in swap_obs or don not in swap_obs:
            continue
        src = {"r": swap_obs[rec], "d": swap_obs[don]}
        row = {"recipient": rec, "donor": don, "donor_folder": L[don]["folder"]}
        for ext, wrist, state in itertools.product("rd", repeat=3):
            o = {"ext": src[ext]["ext"], "wrist": src[wrist]["wrist"], "q": src[state]["q"], "grip": src[state]["grip"]}
            row[f"ext={ext} wrist={wrist} state={state}"] = run(o)[1]["p_pink"]
        out["swap"].append(row)
        print("swap", rec, don, {k: v for k, v in row.items() if k.startswith("ext")}, flush=True)
    for rec in recipients:
        if rec in swap_obs:
            o = swap_obs[rec]
            out.setdefault("wrist_edit", {})[rec] = {
                "original": run(o)[1]["p_pink"],
                "blank": run({**o, "wrist": np.zeros_like(o["wrist"])})[1]["p_pink"],
                "mirrored": run({**o, "wrist": o["wrist"][:, ::-1].copy()})[1]["p_pink"]}
            print("wrist edit", rec, out["wrist_edit"][rec], flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
