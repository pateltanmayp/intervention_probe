#!/usr/bin/env python3
"""Max pairwise frame difference between each episode and its task's
no-intervention reference video.

For every annotated episode E of task t (excluding the reference episodes
themselves), compare EVERY frame of E's raw agentview video against EVERY
frame of the task-t reference video (all combinations) and record the
LARGEST difference. Difference = Euclidean (L2) norm between the two RGB
frames (pixels scaled to [0,1]); ``max_rms`` is the same value normalized
by sqrt(n_pixels) so it reads as a per-pixel RMS in [0,1].

Output: datasets/max_frame_diff_agentview.json
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import json
from pathlib import Path

import cv2
import numpy as np

from intervention_mlp import REPO_ROOT

SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
REFS_JSON = REPO_ROOT / "datasets" / "no_intervention_refs.json"
OUT_JSON = REPO_ROOT / "datasets" / "max_frame_diff_agentview.json"
VIDEO_REL = "videos/plainVideo/plainVideo_agentview.mp4"


def load_frames(episode: str) -> np.ndarray:
    """(T, H*W*3) float32 frames in [0, 1]."""
    path = SOURCE / episode / VIDEO_REL
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame.astype(np.float32).reshape(-1) / 255.0)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)


def max_pair_l2(ref: np.ndarray, tgt: np.ndarray) -> tuple[float, int, int]:
    """Largest L2 over all (ref frame, target frame) pairs via the gram trick."""
    rn = (ref**2).sum(axis=1)
    tn = (tgt**2).sum(axis=1)
    sq = rn[:, None] + tn[None, :] - 2.0 * (ref @ tgt.T)
    i, j = np.unravel_index(np.argmax(sq), sq.shape)
    return float(np.sqrt(max(sq[i, j], 0.0))), int(i), int(j)


def main() -> None:
    refs = {int(k): v for k, v in json.loads(REFS_JSON.read_text())["refs"].items()}
    ref_frames = {t: load_frames(name) for t, name in refs.items()}
    n_pix = next(iter(ref_frames.values())).shape[1]

    episodes = []
    for d in sorted(SOURCE.iterdir()):
        if not d.is_dir() or not (d / "timestamp_annotations.json").exists():
            continue
        ann = json.loads((d / "timestamp_annotations.json").read_text())
        if not ann.get("attempts", {}).get("raw", []):
            continue
        episodes.append(d.name)

    results = {}
    ref_names = set(refs.values())
    for n, name in enumerate(episodes, 1):
        if name in ref_names:
            continue
        task = int(name.split("_")[0][4:])
        tgt = load_frames(name)
        l2, ri, ti = max_pair_l2(ref_frames[task], tgt)
        results[name] = {
            "task": task,
            "ref_episode": refs[task],
            "max_l2": l2,
            "max_rms": l2 / float(np.sqrt(n_pix)),
            "ref_frame": ri,
            "tgt_frame": ti,
            "n_ref_frames": int(ref_frames[task].shape[0]),
            "n_tgt_frames": int(tgt.shape[0]),
        }
        print(f"[{n}/{len(episodes)}] {name}: max_rms={results[name]['max_rms']:.4f} "
              f"(ref f{ri} vs tgt f{ti})", flush=True)

    OUT_JSON.write_text(json.dumps({
        "video": VIDEO_REL,
        "metric": "max over all frame pairs of L2 on RGB in [0,1]; max_rms = L2/sqrt(H*W*3)",
        "refs": {str(k): v for k, v in refs.items()},
        "episodes": results,
    }, indent=2))
    print(f"\nWrote {OUT_JSON} ({len(results)} episodes)")


if __name__ == "__main__":
    main()
