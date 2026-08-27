#!/usr/bin/env python3
"""Per-region max frame difference for coarse grids (2x2, 4x4, 8x8).

Same metric as ``compute_max_frame_diff_patches.py`` — for each grid cell,
the LARGEST per-pixel-RMS L2 difference over ALL (reference frame, target
frame) pairs, RGB in [0,1] at 224x224 — but the image is split into G x G
cells (G in {2, 4, 8} -> 4 / 16 / 64 values per episode) instead of the
14x14 grid of 16px patches. Each video is decoded once and all grids are
computed from the same frames; the pairwise Gram matrices run on the GPU.

Output: datasets/max_frame_diff_grid{G}x{G}_224.json (same schema as the
patches JSON, with ``patch_max_rms`` holding G*G values).
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from intervention_mlp import REPO_ROOT

SOURCE = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
REFS_JSON = REPO_ROOT / "datasets" / "no_intervention_refs.json"
VIDEO_REL = "videos/plainVideo/plainVideo_agentview.mp4"
RES = 224


def load_frames(episode: str) -> np.ndarray:
    """(T, RES, RES, 3) float32 in [0, 1]."""
    path = SOURCE / episode / VIDEO_REL
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frame = cv2.resize(frame, (RES, RES), interpolation=cv2.INTER_AREA)
        frames.append(frame.astype(np.float32) / 255.0)
    cap.release()
    if not frames:
        raise RuntimeError(f"no frames decoded from {path}")
    return np.stack(frames)


def to_cells(frames: np.ndarray, grid: int) -> torch.Tensor:
    """(T, grid*grid, cell_pixels*3) on the compute device."""
    t = frames.shape[0]
    cell = RES // grid
    p = frames.reshape(t, grid, cell, grid, cell, 3).transpose(0, 1, 3, 2, 4, 5)
    return torch.from_numpy(np.ascontiguousarray(p.reshape(t, grid * grid, cell * cell * 3)))


def per_cell_max_l2(ref: torch.Tensor, tgt: torch.Tensor, device: torch.device) -> np.ndarray:
    """(n_cells,) largest L2 over all frame pairs, per cell."""
    n_cells = ref.shape[1]
    out = np.empty(n_cells, dtype=np.float64)
    for c in range(n_cells):
        r = ref[:, c].to(device)
        t = tgt[:, c].to(device)
        sq = (r**2).sum(1)[:, None] + (t**2).sum(1)[None, :] - 2.0 * (r @ t.T)
        out[c] = float(sq.max().clamp_min(0.0).sqrt().cpu())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--grids", type=int, nargs="+", default=[2, 4, 8])
    p.add_argument("--device", type=str, default=None)
    args = p.parse_args()
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    for g in args.grids:
        if RES % g:
            raise SystemExit(f"grid {g} does not divide {RES}")

    refs = {int(k): v for k, v in json.loads(REFS_JSON.read_text())["refs"].items()}
    ref_cells = {
        t: {g: to_cells(f, g) for g in args.grids}
        for t, f in ((t, load_frames(name)) for t, name in refs.items())
    }

    episodes = []
    for d in sorted(SOURCE.iterdir()):
        ann = d / "timestamp_annotations.json"
        if not d.is_dir() or not ann.exists():
            continue
        if not json.loads(ann.read_text()).get("attempts", {}).get("raw", []):
            continue
        episodes.append(d.name)

    ref_names = set(refs.values())
    results: dict[int, dict] = {g: {} for g in args.grids}
    todo = [n for n in episodes if n not in ref_names]
    for n, name in enumerate(todo, 1):
        task = int(name.split("_")[0][4:])
        frames = load_frames(name)
        line = f"[{n}/{len(todo)}] {name}:"
        for g in args.grids:
            cell = RES // g
            norm = float(np.sqrt(cell * cell * 3))
            l2 = per_cell_max_l2(ref_cells[task][g], to_cells(frames, g), device)
            results[g][name] = {
                "task": task,
                "ref_episode": refs[task],
                "patch_max_rms": [round(float(v / norm), 6) for v in l2],
            }
            line += f"  {g}x{g}: max={l2.max()/norm:.4f}"
        print(line, flush=True)

    for g in args.grids:
        cell = RES // g
        out_json = REPO_ROOT / "datasets" / f"max_frame_diff_grid{g}x{g}_224.json"
        out_json.write_text(json.dumps({
            "video": VIDEO_REL,
            "resolution": RES,
            "patch_size": cell,
            "grid": [g, g],
            "n_values": g * g,
            "metric": (
                f"per grid cell ({g}x{g}, {cell}px): max over all frame pairs "
                f"of L2 on RGB in [0,1], normalized by sqrt({cell}*{cell}*3) "
                "-> per-pixel RMS"
            ),
            "refs": {str(k): v for k, v in refs.items()},
            "episodes": results[g],
        }, indent=2))
        print(f"Wrote {out_json} ({len(results[g])} episodes x {g*g} values)")


if __name__ == "__main__":
    main()
