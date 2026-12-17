"""Paper figures for the real-robot cup task: (a) top-down final-carry paths, (b) label examples.

(a) paper_carry_paths_v2.pdf: the fingertip path from the final grasp to the release of every success (green) and
    wrong_plate failure (red) in the labels file (near_miss / dropped episodes are left out), over the goal (gray)
    and wrong (pink) plates (radius OVER = 9.7 cm), with each failure's intervention point t_int (black dot). The
    example episodes of (b) are drawn thicker and numbered at their release.
(b) paper_label_examples_v2.pdf: per example failure, the exterior camera at t_int and t_fail, cropped to the plates,
    cup and clutter.
Both pages, and the white margins around what is drawn, keep the sizes of the v1 figures the paper crops; the text
sizes are set for the size each figure is printed at.

    third_party/RoboLab/.venv/bin/python scripts/plot_real_paper_paths.py data/real/cup_in_plate_plates_farther_apart_full \
        labels/cup_in_plate_plates_farther_apart_full_nonear.json --out output/figures/real_cup3_nonear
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
from paper_layout import fit, rect
from real_labels import OPEN, executed, releases
from real_mcap import read_topic

EXAMPLES = ["20261126_120838", "20261126_120244", "20261126_162733"]
INT_C, FAIL_C, SUCC_C = "black", "tab:red", "tab:green"
PAGE_PT = {"carry": (233.26, 205.392), "examples": (213.111, 210.993)}   # v1 pages (w, h)
INK_PT = {"carry": (7.08, 7.80, 6.84, 8.52), "examples": (7.68, 6.60, 6.48, 6.72)}   # v1 white margins: l, r, t, b
CAM_X, CAM_BOTTOM = (85, 560), 388   # (b): columns and bottom row of the camera crop (the height follows the panels)


CROP = (slice(250, 640), slice(400, 1000))   # exterior camera rows / columns showing both plates


def frame(mcap, t):
    """Exterior camera frame at episode time t (the recorder stores RGB, so cv2's decode gives RGB)."""
    ims = [m for _, m in read_topic(mcap, "/camera/exterior/image")]
    ts = np.array([m.episode_time_ns for m in ims]) / 1e9
    return cv2.imdecode(np.frombuffer(ims[min(np.searchsorted(ts, t), len(ims) - 1)].data, np.uint8), 1)[CROP]


def carry(root, e, v):
    """Times, fingertip xyz, and the final grasp / release indices of an episode."""
    t, p, g = executed(np.load(root / e / f"episode_{e}_policy_features.npz"))
    i_rel = int(np.argmin(abs(t - v["failure_t"]))) if v["kind"] == "wrong_plate" else releases(t, g)[-1]
    return t, p, max(i for i in range(i_rel) if g[i] < OPEN) + 1, i_rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", type=Path)
    ap.add_argument("labels", type=Path)
    ap.add_argument("--examples", nargs="+", default=EXAMPLES, help="wrong_plate episodes for (b)")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 9.7, "axes.titlesize": 9.7, "legend.fontsize": 8.3, "font.family": "serif",
                         "font.serif": ["Times New Roman", "Liberation Serif"],   # Liberation Serif: Times New Roman metrics
                         "mathtext.fontset": "stix", "pdf.fonttype": 42})   # Times-style math; embed TrueType, not Type 3
    L = json.loads(args.labels.read_text())
    sc = SCENES[args.root.resolve().name]
    gray, pink = np.array(sc["gray"]), np.array(sc["pink"])

    # (a) final-carry paths; robot y to the left and x up, as the exterior camera sees the table
    page = PAGE_PT["carry"]
    fig = plt.figure(figsize=(page[0] / 72, page[1] / 72))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.add_patch(plt.Circle(gray[::-1], OVER, color="0.75", alpha=0.5, lw=0))
    ax.add_patch(plt.Circle(pink[::-1], OVER, color="hotpink", alpha=0.3, lw=0))
    n = {"success": 0, "wrong_plate": 0}
    ints = []
    for e, v in L.items():
        if v["kind"] not in n:
            continue
        t, p, ic, ir = carry(args.root, e, v)
        fail = v["kind"] == "wrong_plate"
        ax.plot(p[ic:ir + 1, 1], p[ic:ir + 1, 0], color=FAIL_C if fail else SUCC_C, alpha=0.25, lw=0.6)
        if fail:
            ints.append(p[int(np.argmin(abs(t - v["intervention_t"])))])
        n[v["kind"]] += 1
    ints = np.array(ints)
    ax.plot(ints[:, 1], ints[:, 0], "o", color=INT_C, ms=1.5, alpha=0.6, zorder=3)
    for j, e in enumerate(args.examples, 1):
        t, p, ic, ir = carry(args.root, e, L[e])
        ax.plot(p[ic:ir + 1, 1], p[ic:ir + 1, 0], color="darkred", lw=1.0, zorder=4)
        ax.plot(*p[int(np.argmin(abs(t - L[e]["intervention_t"])))][[1, 0]], "o", color=INT_C, ms=3.5, zorder=5)
        ax.annotate(str(j), p[ic][[1, 0]], xytext=(0, -9), textcoords="offset points", ha="center", fontsize=9.7,
                    weight="bold", zorder=5)   # numbered at the grasp, where the example paths start apart
    ax.text(*gray[::-1] + [0, 0.055], "Goal\nplate", ha="center", va="center", fontsize=8.3)
    ax.text(*pink[::-1] + [0, 0.06], "Wrong\nplate", ha="center", va="center", fontsize=8.3)
    ax.plot([], [], color=SUCC_C, label=f"Success ({n['success']})")
    ax.plot([], [], color=FAIL_C, label=f"Failure ({n['wrong_plate']})")
    ax.plot([], [], "o", color=INT_C, ms=3, label="Intervention point")
    ax.legend(loc="upper center", frameon=False, handlelength=1.2, bbox_to_anchor=(0.5, 1.0))
    ax.set_xlim(0.37, -0.32)
    ax.set_xticks(np.round(np.arange(0.3, -0.31, -0.1), 1))   # every 0.1 m, as in v1
    ax.set_ylim(0.36, 0.98)
    ax.set_aspect("equal", adjustable="datalim")   # the limits stretch a little to fill the fixed box
    ax.set_xlabel("$y$ (m)")
    ax.set_ylabel("$x$ (m)")
    fit(fig, lambda *e: ax.set_position(rect(page, *e)), page, INK_PT["carry"])
    for ext in ("pdf", "png"):
        plt.savefig(args.out / f"paper_carry_paths_v2.{ext}", dpi=300)
    plt.close()

    # (b) label examples: the exterior camera at t_int and t_fail of each example failure
    k, page = len(args.examples), PAGE_PT["examples"]
    fig = plt.figure(figsize=(page[0] / 72, page[1] / 72))
    axs = np.array([[fig.add_axes([0, 0, 1, 1]) for _ in range(2)] for _ in range(k)])
    gap_w, gap_h = 2.4, 5.04   # pt between panels, as in v1

    def place(left, right, top, bottom):
        w, h = (right - left - gap_w) / 2, (bottom - top - (k - 1) * gap_h) / k
        for i, j in np.ndindex(k, 2):
            x, y = left + j * (w + gap_w), top + i * (h + gap_h)
            axs[i, j].set_position(rect(page, x, x + w, y, y + h))

    for j, (row, e) in enumerate(zip(axs, args.examples), 1):
        for ax, name, col in ((row[0], r"$t^{\ast}$", INT_C), (row[1], r"$t_{\mathrm{fail}}$", FAIL_C)):
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(col)
                sp.set_linewidth(1.2)
            if j == 1:
                ax.set_title(f"Camera at {name}", fontsize=11)
        row[0].set_ylabel(str(j), rotation=0, fontsize=9.8, weight="bold", labelpad=6, va="center")
    fit(fig, place, page, INK_PT["examples"])
    bb = axs[0, 0].get_position()
    rows = round((CAM_X[1] - CAM_X[0]) * bb.height * page[1] / (bb.width * page[0]))   # crop to the panels' shape
    for row, e in zip(axs, args.examples):
        for ax, tt in zip(row, (L[e]["intervention_t"], L[e]["failure_t"])):
            im = frame(args.root / e / f"episode_{e}.mcap", tt)
            ax.imshow(im[CAM_BOTTOM - rows:CAM_BOTTOM, CAM_X[0]:CAM_X[1]], aspect="auto")
    for ext in ("pdf", "png"):
        plt.savefig(args.out / f"paper_label_examples_v2.{ext}", dpi=300)
    plt.close()
    print(f"wrote {args.out}: {n['success']} successes, {n['wrong_plate']} failures; examples {' '.join(args.examples)}")


if __name__ == "__main__":
    main()
