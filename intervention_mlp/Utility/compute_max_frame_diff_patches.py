#!/usr/bin/env python3
"""Per-patch max frame difference vs the task's no-intervention reference.

Patch analogue of ``compute_max_frame_diff.py``: frames are resized to
224x224 (the policy input resolution) and split into a 14x14 grid of 16x16
patches. For each patch position, the value is the LARGEST difference over
ALL (reference frame, target frame) combinations of the L2 norm between the
two patches (RGB in [0,1], normalized by sqrt(patch pixels) -> per-pixel
RMS). Same reference episodes, same videos, same metric — just 196 values
per episode instead of 1.

Output: datasets/max_frame_diff_patches224.json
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
OUT_JSON = REPO_ROOT / "datasets" / "max_frame_diff_patches224.json"
VIDEO_REL = "videos/plainVideo/plainVideo_agentview.mp4"
RES = 224
PATCH = 16
GRID = RES // PATCH  # 14


def load_patch_frames(episode: str) -> np.ndarray:
    """(T, GRID*GRID, PATCH*PATCH*3) float32 in [0, 1]."""
    path = SOURCE / episode / VIDEO_REL
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (RES, RES), interpolation=cv2.INTER_AREA)
        f = frame.astype(np.float32) / 255.0  # (RES, RES, 3)
        p = f.reshape(GRID, PATCH, GRID, PATCH, 3).transpose(0, 2, 1, 3, 4)
        frames.append(p.reshape(GRID * GRID, PATCH * PATCH * 3))
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)  # (T, 196, 768)


def per_patch_max_l2(ref: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    """(GRID*GRID,) largest L2 over all frame pairs, per patch position."""
    n_patch = ref.shape[1]
    out = np.empty(n_patch, dtype=np.float64)
    for p in range(n_patch):
        r, t = ref[:, p], tgt[:, p]  # (T1, D), (T2, D)
        sq = (
            (r**2).sum(1)[:, None]
            + (t**2).sum(1)[None, :]
            - 2.0 * (r @ t.T)
        )
        out[p] = np.sqrt(max(float(sq.max()), 0.0))
    return out


def main() -> None:
    refs = {int(k): v for k, v in json.loads(REFS_JSON.read_text())["refs"].items()}
    ref_frames = {t: load_patch_frames(name) for t, name in refs.items()}
    norm = float(np.sqrt(PATCH * PATCH * 3))

    episodes = []
    for d in sorted(SOURCE.iterdir()):
        ann = d / "timestamp_annotations.json"
        if not d.is_dir() or not ann.exists():
            continue
        if not json.loads(ann.read_text()).get("attempts", {}).get("raw", []):
            continue
        episodes.append(d.name)

    ref_names = set(refs.values())
    results = {}
    for n, name in enumerate(episodes, 1):
        if name in ref_names:
            continue
        task = int(name.split("_")[0][4:])
        tgt = load_patch_frames(name)
        l2 = per_patch_max_l2(ref_frames[task], tgt)
        results[name] = {
            "task": task,
            "ref_episode": refs[task],
            "patch_max_rms": [round(float(v / norm), 6) for v in l2],
        }
        print(f"[{n}/{len(episodes)}] {name}: mean={l2.mean()/norm:.4f} "
              f"max={l2.max()/norm:.4f}", flush=True)

    OUT_JSON.write_text(json.dumps({
        "video": VIDEO_REL,
        "resolution": RES,
        "patch_size": PATCH,
        "grid": [GRID, GRID],
        "n_values": GRID * GRID,
        "metric": (
            "per patch position: max over all frame pairs of L2 on RGB in "
            "[0,1], normalized by sqrt(16*16*3) -> per-pixel RMS"
        ),
        "refs": {str(k): v for k, v in refs.items()},
        "episodes": results,
    }, indent=2))
    print(f"\nWrote {OUT_JSON} ({len(results)} episodes x {GRID*GRID} values)")


if __name__ == "__main__":
    main()
