"""Figure of the real-robot cup labels for a random subset of episodes (one row each).

Per row: D = distance to the gray (goal) plate - distance to the pink plate, from the final grasp to the release
(higher = closer to pink), with the intervention time t_int (blue) and failure time t_fail = release over the pink
plate (red); the top-down fingertip path over the plates (gray = goal, pink = wrong) with t_int and t_fail
marked; and the exterior camera at t_int and t_fail. Successes show the release (green) instead.

    third_party/RoboLab/.venv/bin/python scripts/plot_real_labels.py data/real/cup_in_plate_plates_farther_apart_full \
        labels/cup_in_plate_plates_farther_apart_full_nonear.json --failures 8 --successes 2 --out output/figures/real_labels.png
"""
import argparse
import json
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from cup_labels import OVER, SCENES
from real_labels import OPEN, executed, releases
from real_mcap import read_topic

CROP = (slice(250, 640), slice(400, 1000))   # exterior camera rows / columns showing both plates


def frame(mcap, t):
    """Exterior camera frame at episode time t (the recorder stores RGB, so cv2's decode gives RGB)."""
    ims = [m for _, m in read_topic(mcap, "/camera/exterior/image")]
    ts = np.array([m.episode_time_ns for m in ims]) / 1e9
    return cv2.imdecode(np.frombuffer(ims[min(np.searchsorted(ts, t), len(ims) - 1)].data, np.uint8), 1)[CROP]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--failures", type=int, default=8)
    ap.add_argument("--successes", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    L = json.loads(args.labels.read_text())
    sc = SCENES[args.root.resolve().name]
    gray, pink = np.array(sc["gray"]), np.array(sc["pink"])
    rng = np.random.default_rng(args.seed)
    pick = lambda kind, n: sorted(rng.choice([e for e, v in L.items() if v["kind"] == kind], n, replace=False))
    eps = pick("wrong_plate", args.failures) + pick("success", args.successes)

    fig, axs = plt.subplots(len(eps), 4, figsize=(15, 2.6 * len(eps)), gridspec_kw={"width_ratios": [1.3, 0.9, 1, 1]})
    for row, e in zip(np.atleast_2d(axs), eps):
        v, d = L[e], args.root / e
        t, p, g = executed(np.load(d / f"episode_{e}_policy_features.npz"))
        fail = v["kind"] == "wrong_plate"
        i_rel = int(np.argmin(abs(t - v["failure_t"]))) if fail else releases(t, g)[-1]
        i_close = max(i for i in range(i_rel) if g[i] < OPEN) + 1
        D = np.linalg.norm(p[:, :2] - gray, axis=1) - np.linalg.norm(p[:, :2] - pink, axis=1)
        s = slice(i_close, i_rel + 1)
        ax = row[0]
        ax.plot(t[s] - t[i_rel], D[s], "k")
        ax.axvline(0, color="r" if fail else "g", label="t_fail (release over pink)" if fail else "release over gray")
        if fail:
            ax.axvline(v["intervention_t"] - t[i_rel], color="b", lw=2, label="t_int")
        ax.set_ylabel("D (m)")
        ax.set_title(f"{e}  {'wrong plate' if fail else 'success'}" +
                     (f", lead {v['failure_t'] - v['intervention_t']:.1f} s" if fail else ""), fontsize=9, loc="left")
        ax.legend(fontsize=7, loc="upper left")
        ax = row[1]   # top-down, robot y to the left, x up (as the exterior camera sees it)
        ax.plot(p[s, 1], p[s, 0], "k", lw=1)
        for c, col in ((gray, "0.5"), (pink, "m")):
            ax.add_patch(plt.Circle(c[::-1], OVER, fill=False, color=col, lw=2))
        ax.plot(p[i_rel, 1], p[i_rel, 0], "rx" if fail else "gx", ms=8, mew=2)
        if fail:
            ii = int(np.argmin(abs(t - v["intervention_t"])))
            ax.plot(p[ii, 1], p[ii, 0], "bo")
        ax.set_xlim(0.4, -0.35)
        ax.set_ylim(0.4, 0.95)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        mcap = d / f"episode_{e}.mcap"
        for ax, (name, tt) in zip(row[2:], (("t_int", v["intervention_t"]), ("t_fail", v["failure_t"])) if fail
                                  else (("release - 2 s", t[i_rel] - 2), ("release", t[i_rel]))):
            ax.imshow(frame(mcap, tt))
            ax.set_title(f"{name} = {tt:.1f} s", fontsize=8)
            ax.axis("off")
    for ax in np.atleast_2d(axs)[-1, :1]:
        ax.set_xlabel("time relative to the release (s)")
    plt.tight_layout()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(args.out, dpi=110)
    print("wrote", args.out, "episodes:", " ".join(eps))


if __name__ == "__main__":
    main()
