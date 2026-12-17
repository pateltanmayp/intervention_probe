"""DINOv2-S embeddings of the policy's two camera views at every feature row (for build_dataset.py --extra image).

The main video is [exterior camera | wrist camera], the two images pi0.5 receives, at 640x360. Frame k is
written after control step k, so the policy's observation at row step s is frame s - 1 (frame 0 for s = 0).
Each view is resized to 392x224 (DINOv2 patch 14) and gives its CLS token and mean patch token. Writes
image_features_<run>.npz next to each features_<run>.npz: emb (T, 2 views, 2 tokens, 384) float16; skips
episodes that already have one.

    third_party/RoboLab/.venv/bin/python scripts/image_features.py third_party/RoboLab/output/collect
"""
import json
import os
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

sys.modules["torchaudio"] = None   # RoboLab's torchaudio is built for another CUDA; transformers then skips it
import torch                        # noqa: E402
from transformers import AutoModel  # noqa: E402

W, H = 392, 224
MEAN, STD = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)


def frames(job):
    """(out path, uint8 RGB frames (T, 2, H, W, 3)) for one episode."""
    task_dir, run = job
    steps = np.load(task_dir / f"features_{run}.npz")["step"]
    instr = {json.loads(l)["run"]: json.loads(l)["instruction"] for l in open(task_dir.parent / "episode_results.jsonl")}[run]
    cap = cv2.VideoCapture(str(task_dir / (re.sub(r"[^\w\s]", "", instr).replace(" ", "_") + f"_{run}.mp4")))
    want, got, k = np.maximum(steps - 1, 0), {}, 0
    while k <= want.max():
        ok, x = cap.read()
        assert ok, f"{task_dir} run {run}: video ends at frame {k}, need {want.max()}"
        if k in want:
            half = x.shape[1] // 2
            got[k] = np.stack([cv2.resize(v, (W, H), interpolation=cv2.INTER_AREA)[..., ::-1] for v in (x[:, :half], x[:, half:])])
        k += 1
    return task_dir / f"image_features_{run}.npz", np.stack([got[i] for i in want])


def main():
    jobs = [(r.parent / json.loads(l)["task_name"], json.loads(l)["run"])
            for r in sorted(Path(sys.argv[1]).glob("*_s*/episode_results.jsonl")) for l in open(r)]
    jobs = [j for j in jobs if not (j[0] / f"image_features_{j[1]}.npz").exists()]
    print(f"{len(jobs)} episodes to embed")
    model = AutoModel.from_pretrained("facebook/dinov2-small", use_safetensors=True).cuda().eval()
    mean, std = torch.tensor(MEAN, device="cuda"), torch.tensor(STD, device="cuda")
    with ProcessPoolExecutor(6) as pool, torch.no_grad():
        # 16 episodes at a time: map() keeps every decoded result in memory until it is consumed
        decoded = (r for i in range(0, len(jobs), 16) for r in pool.map(frames, jobs[i:i + 16]))
        for n, (out, x) in enumerate(decoded):
            t = (torch.from_numpy(x).cuda().float() / 255 - mean) / std           # (T, 2, H, W, 3)
            t = t.flatten(0, 1).permute(0, 3, 1, 2)
            emb = []
            for i in range(0, len(t), 128):
                o = model(pixel_values=t[i:i + 128])
                emb.append(torch.stack([o.pooler_output, o.last_hidden_state[:, 1:].mean(1)], dim=1))
            emb = torch.cat(emb).reshape(len(x), 2, 2, -1).half().cpu().numpy()
            with open(out.with_suffix(".tmp"), "wb") as fh:   # rename after writing: no partial files
                np.savez(fh, emb=emb)
            os.replace(out.with_suffix(".tmp"), out)
            if n % 50 == 0:
                print(f"{n + 1}/{len(jobs)} {out}")


if __name__ == "__main__":
    main()
