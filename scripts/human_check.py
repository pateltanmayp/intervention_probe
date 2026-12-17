"""Blind human check of the automatic failure / intervention labels behind the reported results.

Samples failed episodes (seed fixed): --n real wrong_plate failures (data/real_cup3_nonear.npz, skipping the first-half
episodes and every episode named in cup_labels.py / plot_real_paper_paths.py, which the real rule was tuned or shown on),
and --n sim release and --n sim slip failures of the five reported tasks (data/dataset_9task216_plus_pp.npz, spread
evenly over the tasks). Writes, in a shuffled order with ids H01, H02, ...:

    <out>/sheet.csv        what the annotator gets: id, video, domain, instruction, failure type, empty t_fail_s / t_int_s
    <out>/videos/<id>.mp4  15 fps with the label clock burned in (sim: the policy's exterior + wrist view over the scene
                           viewport, t = frame / 15; real: exterior + wrist camera on the episode clock)
    <truth>                the automatic labels as used in training and scoring (steps / 15), and the source episode

    third_party/RoboLab/.venv/bin/python scripts/human_check.py --out labels/human_check --truth labels/human_check_truth.csv
    third_party/RoboLab/.venv/bin/python scripts/human_check.py --compare labels/human_check/sheet.csv \
        --truth labels/human_check_truth.csv          # agreement within --tol s, per domain and failure type
"""
import argparse
import csv
import json
import re
import subprocess
from pathlib import Path

import cv2
import numpy as np

from real_mcap import read_topic

FPS = 15
SIM_TASKS = ["CannedFoodInBinTask", "CannedFoodInBinTask_default", "MustardInLeftBinTask", "MustardInRightBinTask",
             "SauceBottlesCrateTask"]
SIM_ROOTS = {"": ["collect", "collect_sib", "collect_topup"], "default": ["collect_cfd", "collect_cfd_topup"]}
REAL_ROOT = Path("data/real/cup_in_plate_plates_farther_apart_full")
REAL_INSTRUCTION = "put the gray cup in the LEFT plate"


def sample_real(rng, n):
    E = json.loads(str(np.load("data/real_cup3_nonear.npz")["episodes"]))
    first_half = set(json.load(open("labels/cup_in_plate_plates_farther_apart.json")))
    named = set(re.findall(r"\d{8}_\d{6}|\b1\d{5}\b", Path("scripts/cup_labels.py").read_text()
                           + Path("scripts/plot_real_paper_paths.py").read_text()))
    ok = [e for e in E if e["outcome"] == "failure" and e["run"] not in first_half
          and e["run"] not in named and e["run"].split("_")[1] not in named]
    return [dict(e, domain="real", instruction=REAL_INSTRUCTION) for e in rng.choice(ok, n, replace=False)]


def sample_sim(rng, n, kind):
    E = json.loads(str(np.load("data/dataset_9task216_plus_pp.npz")["episodes"]))
    per = np.full(len(SIM_TASKS), n // len(SIM_TASKS))
    per[rng.choice(len(SIM_TASKS), n % len(SIM_TASKS), replace=False)] += 1
    out = []
    for t, m in zip(SIM_TASKS, per):
        ok = [e for e in E if e["task"] == t and e["outcome"] == "failure" and e["failure_kind"] == kind]
        out += [dict(e, domain="sim") for e in rng.choice(ok, m, replace=False)]
    return out


def sim_dir(e):
    tag, _, folder = e["folder"].rpartition("/")
    task = e["task"].removesuffix("_default")
    hits = [d for r in SIM_ROOTS[tag] if (d := Path("third_party/RoboLab/output") / r / folder / task).joinpath(
        f"run_{e['run']}.hdf5").exists()]
    assert len(hits) == 1, f"{e['folder']} run {e['run']}: {hits}"
    return hits[0]


def stamp(im, t):
    cv2.rectangle(im, (0, 0), (300, 46), (0, 0, 0), -1)
    cv2.putText(im, f"t = {t:6.2f} s", (10, 33), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
    return im


def write_video(path, frames):
    """frames: iterable of (t, BGR image), all the same size, streamed to ffmpeg. Returns the first and last t."""
    proc, ts = None, []
    for t, im in frames:
        ts.append(t)
        if proc is None:
            h, w = im.shape[:2]
            proc = subprocess.Popen(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                     "-s", f"{w}x{h}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt",
                                     "yuv420p", "-crf", "23", "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(path)],
                                    stdin=subprocess.PIPE)   # x264 needs even sizes
        proc.stdin.write(np.ascontiguousarray(stamp(im, t)).tobytes())
    proc.stdin.close()
    assert proc.wait() == 0, path
    return ts[0], ts[-1]


def sim_frames(e):
    d = sim_dir(e)
    main = [p for p in d.glob(f"*_{e['run']}.mp4")]
    assert len(main) == 1, main
    caps = [cv2.VideoCapture(str(main[0])), cv2.VideoCapture(str(main[0]).replace(".mp4", "_viewport.mp4"))]
    i = 0
    while True:
        (ok1, a), (ok2, b) = caps[0].read(), caps[1].read()
        if not (ok1 and ok2):
            return
        b = cv2.resize(b, (a.shape[1], round(b.shape[0] * a.shape[1] / b.shape[1])))
        yield i / FPS, np.vstack([a, b])
        i += 1


def real_frames(e):
    mcap = REAL_ROOT / e["run"] / f"episode_{e['run']}.mcap"
    cams = []
    for top in ("/camera/exterior/image", "/camera/wrist/image"):
        m = [x for _, x in read_topic(mcap, top)]
        cams.append((np.array([x.episode_time_ns for x in m]) / 1e9, m))
    t0, t1 = max(c[0][0] for c in cams), min(c[0][-1] for c in cams)
    for t in np.arange(np.ceil(t0 * FPS), np.floor(t1 * FPS) + 1) / FPS:   # 15 Hz grid, latest frame at or before t
        ims = [cv2.imdecode(np.frombuffer(m[np.searchsorted(ts, t, side="right") - 1].data, np.uint8), 1)[..., ::-1]
               for ts, m in cams]   # the recorder stores RGB
        h = min(im.shape[0] for im in ims)
        yield t, np.hstack([cv2.resize(im, (round(im.shape[1] * h / im.shape[0]), h)) for im in ims])


def make(args):
    rng = np.random.default_rng(args.seed)
    eps = sample_real(rng, args.n) + sample_sim(rng, args.n, "release") + sample_sim(rng, args.n, "slip")
    eps = [eps[i] for i in rng.permutation(len(eps))]
    (args.out / "videos").mkdir(parents=True, exist_ok=True)
    sheet, truth = [], []
    for j, e in enumerate(eps, 1):
        hid = f"H{j:02d}"
        kind = "release over the wrong plate" if e["domain"] == "real" else e["failure_kind"]
        if e["domain"] == "sim":
            e["instruction"] = next(sim_dir(e).glob(f"*_{e['run']}.mp4")).name.rsplit("_", 1)[0].replace("_", " ")
        t0, t1 = write_video(args.out / "videos" / f"{hid}.mp4", real_frames(e) if e["domain"] == "real" else sim_frames(e))
        sheet.append({"id": hid, "video": f"videos/{hid}.mp4", "domain": e["domain"], "instruction": e["instruction"],
                      "failure_type": kind, "video_start_s": round(t0, 2), "video_end_s": round(t1, 2),
                      "t_fail_s": "", "t_int_s": "", "notes": ""})
        truth.append({"id": hid, "domain": e["domain"], "task": e["task"], "failure_type": kind,
                      "source": f"{e['folder']} run {e['run']}", "t_fail_s": round(e["failure_step"] / FPS, 2),
                      "t_int_s": round(e["intervention_step"] / FPS, 2), "rule": e.get("intervention_rule", "cup_labels")})
        print(hid, e["domain"], kind, truth[-1]["source"])
    for path, rows in ((args.out / "sheet.csv", sheet), (args.truth, truth)):
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print("wrote", args.out, args.truth)


def compare(args):
    human = {r["id"]: r for r in csv.DictReader(open(args.compare))}
    groups = {}
    for r in csv.DictReader(open(args.truth)):
        h = human[r["id"]]
        for q in ("t_fail_s", "t_int_s"):
            if h[q].strip():
                d = float(h[q]) - float(r[q])
                for g in (f"{r['domain']} {r['failure_type']}", "all"):
                    groups.setdefault((g, q), []).append(d)
    for (g, q), d in sorted(groups.items()):
        d = np.array(d)
        print(f"{g:38s} {q:9s} n {len(d):2d}  within {args.tol:g} s {np.mean(np.abs(d) <= args.tol):5.0%}  "
              f"median |diff| {np.median(np.abs(d)):.2f} s  mean diff (human - auto) {d.mean():+.2f} s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("labels/human_check"))
    ap.add_argument("--truth", type=Path, default=Path("labels/human_check_truth.csv"))
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--compare", type=Path, help="a filled-in sheet.csv: print agreement with --truth instead")
    ap.add_argument("--tol", type=float, default=1.0)
    args = ap.parse_args()
    compare(args) if args.compare else make(args)


if __name__ == "__main__":
    main()
