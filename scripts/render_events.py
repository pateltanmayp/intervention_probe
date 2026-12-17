"""Review videos: RoboLab's camera and viewport videos side by side, with labels from events.jsonl
after the visual-review corrections (labels/review_corrections.json).

Draws the episode outcome, the gripper state, a banner at each event and a timeline
with event ticks. Also writes a strip of stills around the failure time.

    .venv/bin/python scripts/render_events.py third_party/RoboLab/output/survey \
        --episodes BananaInBowlTask:0 RubiksCubeTask:3 --out output/review
"""

import argparse
import json
import re
import subprocess
from pathlib import Path

import cv2
import h5py
import numpy as np

FPS = 15
H = 360
RED, ORANGE, GREEN, WHITE, GREY = (40, 40, 230), (0, 150, 255), (60, 180, 60), (255, 255, 255), (90, 90, 90)


def frames(path):
    cap = cv2.VideoCapture(str(path))
    while True:
        ok, f = cap.read()
        if not ok:
            return
        yield cv2.resize(f, (round(f.shape[1] * H / f.shape[0]), H))


def text(img, s, xy, color=WHITE, scale=0.8):
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, s, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 2, cv2.LINE_AA)


def render(folder, task, run, lab, instruction, out, fix=None):
    """fix: this episode's entry in the review corrections (shift the failure time and/or set its kind, or exclude)."""
    stem = re.sub(r"[^\w\s]", "", instruction).replace(" ", "_") + f"_{run}"
    d = h5py.File(folder / task / f"run_{run}.hdf5")["data/demo_0"]
    grip = d["states/articulation/robot/joint_position"][:, 7]
    close = d["actions"][:, 7] > 0.5
    T = lab["steps"]
    orig_t = lab["failure_t"]       # the labeller's failure time
    fail_t = orig_t                 # the final one, after review
    kind = (fix or {}).get("failure_kind", lab["failure_kind"])  # the final kind, after review
    if fix and lab["outcome"] == "failure" and fix["action"] == "exclude":
        fail_t = None
        title, tcolor = f"EXCLUDED after review (labeller: {lab['failure_kind']} at {orig_t:.2f} s)", GREY
    elif lab["outcome"] == "failure":
        fail_t = fix.get("failure_t", orig_t) if fix else orig_t
        note = f"; review moved it from {orig_t:.2f} s" if fail_t != orig_t else ""
        title, tcolor = f"FAILURE at {fail_t:.2f} s ({kind}{note})", RED
    else:
        title, tcolor = lab["outcome"].upper(), GREEN if lab["success"] else GREY

    out.mkdir(parents=True, exist_ok=True)
    name = f"{folder.name}_run{run}"
    W = None
    stills = {}
    want = {} if fail_t is None else {round((fail_t + dt) * FPS): dt for dt in (-1, 0, 1, 2)}
    for i, (a, b) in enumerate(zip(frames(folder / task / f"{stem}.mp4"), frames(folder / task / f"{stem}_viewport.mp4"))):
        img = np.hstack([a, b])
        if W is None:
            W = img.shape[1]
            enc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                    "-s", f"{W}x{H + 110}", "-r", str(FPS), "-i", "-", "-c:v", "libx264",
                                    "-pix_fmt", "yuv420p", "-crf", "23", str(out / f"{name}.mp4")], stdin=subprocess.PIPE)
        t = i / FPS
        head = np.zeros((70, W, 3), np.uint8)
        text(head, f"{task} run {run}: \"{instruction}\"", (10, 28), WHITE, 0.7)
        text(head, title, (10, 60), tcolor, 0.8)
        state = "open" if not close[i] else ("holding" if grip[i] < 0.75 and grip[i] > 0.1 else "closed")
        text(head, f"t = {t:5.2f} s   gripper: {state} ({grip[i]:.2f})", (W - 520, 60), WHITE, 0.7)
        for ev in lab["events"]:
            if ev["t"] <= t < ev["t"] + 1.5:
                labelled = orig_t == ev["t"] and not lab["success"]
                fail = labelled and fail_t == orig_t
                tag = ("FAILURE" if fail else "labeller's time, moved by review" if labelled and fail_t is not None
                       else "excluded by review" if labelled else "near miss" if ev["near_miss"] else "not recovered")
                text(img, f"{ev['kind'].upper()} of {ev['object']} ({tag})", (20, 50), RED if fail else ORANGE, 1.1)
        if fail_t is not None and fail_t != orig_t and fail_t <= t < fail_t + 1.5:
            text(img, f"{kind.upper()} (FAILURE, time set by review)", (20, 95), RED, 1.1)
        bar = np.full((40, W, 3), 30, np.uint8)
        x = lambda s: int(10 + (W - 20) * s / max(T - 1, 1))
        cv2.line(bar, (x(0), 20), (x(T - 1), 20), GREY, 2)
        for ev in lab["events"]:
            fail = fail_t == ev["t"] and not lab["success"]
            cv2.line(bar, (x(ev["step"]), 6), (x(ev["step"]), 34), RED if fail else ORANGE, 3)
        if fail_t is not None and fail_t != orig_t:
            cv2.line(bar, (x(round(fail_t * FPS)), 6), (x(round(fail_t * FPS)), 34), RED, 3)
        cv2.circle(bar, (x(i), 20), 7, WHITE, -1)
        frame = np.vstack([head, img, bar])
        enc.stdin.write(frame.tobytes())
        if i in want:
            stills[want[i]] = frame
    enc.stdin.close()
    enc.wait()
    if stills:
        strip = [cv2.resize(stills[k], (W // 2, (H + 110) // 2)) for k in sorted(stills)]
        for k, s in zip(sorted(stills), strip):
            text(s, f"failure {k:+d} s", (10, s.shape[0] - 30), RED, 0.8)
        cv2.imwrite(str(out / f"{name}_stills.jpg"), np.vstack(strip))
    return out / f"{name}.mp4"


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("folder", type=Path)
    p.add_argument("--episodes", nargs="+", required=True, help="TASK:RUN")
    p.add_argument("--out", type=Path, default=Path("output/review"))
    p.add_argument("--corrections", type=Path, default=Path("labels/review_corrections.json"))
    args = p.parse_args()
    labels = {(e["task"], e["run"]): e for e in map(json.loads, open(args.folder / "events.jsonl"))}
    instr = {(r["task_name"], r["run"]): r["instruction"] for r in map(json.loads, open(args.folder / "episode_results.jsonl"))}
    fixes = {(c["folder"], c["run"]): c for c in json.load(open(args.corrections))} if args.corrections.exists() else {}
    for ep in args.episodes:
        task, run = ep.split(":")
        key = (task, int(run))
        print(render(args.folder, task, int(run), labels[key], instr[key], args.out, fixes.get((args.folder.name, int(run)))))


if __name__ == "__main__":
    main()
