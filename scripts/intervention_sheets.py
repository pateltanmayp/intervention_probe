"""Blind intervention-time review sheets for failure episodes.

Each episode gets images A, B, ... (at most 16 frames each, in order) of wrist + front camera frames every 5 steps
(0.33 s), from --before s before the reviewed failure to a random 0.5-2 s after it (--pad). Frames are labelled with the
episode clock only; neither the failure time nor its kind is shown.

    intervention_sheets.py OUT_DIR N_OR_ALL [--dataset data/dataset.npz] [--collect DIR] [--before 6] [--pad 8 30]
                            [--episodes FOLDER:RUN ...]
    (writes OUT_DIR/<id>_A.jpg, <id>_B.jpg, ..., key.json)
"""
import argparse, json, math, re
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import cv2, numpy as np

ROOT = Path("/home/tanmayp/discriminator_isaac")
H = 180
PILOT = {("YogurtInBowlTask", "release"): 8, ("SauceBottlesCrateTask", "slip"): 6, ("CannedFoodInBinTask", "wrong_object"): 5,
         ("CannedFoodInBinTask", "release"): 4, ("CannedFoodInBinTask", "knock"): 3, ("CannedFoodInBinTask", "slip"): 3,
         ("YogurtInBowlTask", "slip"): 3, ("SauceBottlesCrateTask", "release"): 2, ("YogurtInBowlTask", "knock"): 2,
         ("YogurtInBowlTask", "wrong_object"): 2, ("SauceBottlesCrateTask", "knock"): 2}


def select(n, dataset):
    eps = json.loads(str(np.load(dataset)["episodes"]))
    fails = [e for e in eps if e["outcome"] == "failure"]
    if n == "all":
        return fails
    rng, groups, out = np.random.default_rng(0), defaultdict(list), []
    for e in fails:
        groups[(e["task"], e["failure_kind"])].append(e)
    for k, m in PILOT.items():
        g = groups[k]
        out += [g[i] for i in rng.choice(len(g), m, replace=False)]
    return out


def render(job):
    sid, e, end_pad, out, collect, before = job
    folder = collect / e["folder"]
    instr = {json.loads(l)["run"]: json.loads(l)["instruction"] for l in open(folder / "episode_results.jsonl")}[e["run"]]
    stem = folder / e["task"] / (re.sub(r"[^\w\s]", "", instr).replace(" ", "_") + f"_{e['run']}")
    caps = [cv2.VideoCapture(f"{stem}{s}.mp4") for s in ("", "_viewport")]
    n, f = int(caps[0].get(7)), e["failure_step"]
    steps = list(range(max(0, (f - round(before * 15)) // 5 * 5), min(n - 1, f + end_pad) + 1, 5))
    tiles = []
    for s in steps:
        views = []
        for j, cap in enumerate(caps):
            cap.set(1, s); ok, x = cap.read()
            if not ok:
                x = np.zeros((360, 640 if j == 0 else 864, 3), np.uint8)
            if j == 0:
                x = x[:, x.shape[1] // 2:]                              # wrist camera (right half)
            views.append(cv2.resize(x, (round(x.shape[1] * H / x.shape[0]), H)))
        tile = np.vstack([np.zeros((24, sum(v.shape[1] for v in views), 3), np.uint8), np.hstack(views)])
        cv2.putText(tile, f"t = {s / 15:.2f} s", (6, 18), 0, 0.6, (0, 255, 255), 2)
        tiles.append(tile)
    size = math.ceil(len(tiles) / math.ceil(len(tiles) / 16))
    starts = range(0, len(tiles), size)
    assert len(starts) <= 12, "too many sheets"
    for part, i0 in zip("ABCDEFGHIJKL", starts):
        ts = tiles[i0:i0 + size]
        ts = ts + [np.zeros_like(tiles[0])] * (len(ts) % 2)
        grid = np.vstack([np.hstack(ts[i:i + 2]) for i in range(0, len(ts), 2)])
        head = np.zeros((40, grid.shape[1], 3), np.uint8)
        cv2.putText(head, f'{sid}{part}  "{instr}"  (wrist | front camera, read left to right)', (6, 27), 0, 0.6, (255, 255, 255), 1)
        cv2.imwrite(str(out / f"{sid}_{part}.jpg"), np.vstack([head, grid]), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"id": sid, "task": e["task"], "folder": e["folder"], "run": e["run"], "failure_step": f,
            "failure_t": f / 15, "failure_kind": e["failure_kind"], "first_t": steps[0] / 15, "last_t": steps[-1] / 15,
            "sheets": len(starts)}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("out", type=Path)
    p.add_argument("n", help="number of pilot episodes, or all")
    p.add_argument("--dataset", type=Path, default=ROOT / "data/dataset.npz")
    p.add_argument("--collect", type=Path, default=ROOT / "third_party/RoboLab/output/collect")
    p.add_argument("--before", type=float, default=6.0, help="s of frames before the failure")
    p.add_argument("--pad", type=int, nargs=2, default=[8, 30], help="random range of 15 Hz steps shown after the failure")
    p.add_argument("--episodes", nargs="*", help="only these folder:run")
    args = p.parse_args()
    out = args.out; out.mkdir(parents=True, exist_ok=True)
    eps = select(args.n if args.n == "all" else int(args.n), args.dataset)
    if args.episodes is not None:
        eps = [e for e in eps if f"{e['folder']}:{e['run']}" in args.episodes]
        assert len(eps) == len(args.episodes), "some --episodes are not failures in --dataset"
    rng = np.random.default_rng(1)
    order = rng.permutation(len(eps))   # shuffle so ids do not reveal task or kind
    jobs = [(f"E{i + 1:03d}", eps[j], int(rng.integers(args.pad[0], args.pad[1] + 1)), out, args.collect.resolve(), args.before)
            for i, j in enumerate(order)]
    with ProcessPoolExecutor(6) as pool:
        key = list(pool.map(render, jobs))
    json.dump(key, open(out / "key.json", "w"), indent=1)
    print(len(key), "episodes")
