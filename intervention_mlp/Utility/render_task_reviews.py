#!/usr/bin/env python3
"""Render per-task overlay video reviews from saved score curves.

For each requested (experiment, task): classify every held-out episode at the
fold's frozen val-calibrated threshold (k=±1 s, F1 objective), split FP into
early / late / no-intervention, and render score-overlay videos for each
requested camera viewpoint. Videos are grouped within
``video_review_<viewpoint>/task{N}_video_review/<category>`` and accompanied
by per-task and combined JSON metadata.

Sources (no retraining):
  * val_calibrated_1frame_soft  -> online_fine_tuning/.../score_curves.pt
    (+ per-fold thresholds from results.json, k1_f1)
  * val_calibrated_1frame_soft_framediff -> heldout_curves.pt
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.train_eval_robot import first_positive_time
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.generate_test_overlays import render_episode

SRC = Path("/home/clear/openpi/examples/libero/libero10v2debounce")
EXP = REPO_ROOT / "experiments" / "HiddenMLP"
ORDER = {"TP": 0, "FP_early": 1, "FP_late": 2, "FP_no_intervention": 3, "FN": 4, "TN": 5}
VIEWPOINTS = ("agentview", "robot0_eye_in_hand", "robotview")


def categorize(human_t, model_t, k):
    if human_t is not None and model_t is not None and abs(model_t - human_t) <= k:
        return "TP"
    if human_t is None and model_t is None:
        return "TN"
    if model_t is None:
        return "FN"
    if human_t is None:
        return "FP_no_intervention"
    return "FP_early" if model_t < human_t else "FP_late"


def load_original(task: int):
    r = json.loads((EXP / "val_calibrated_1frame_soft" / "results.json").read_text())
    thr = float(r["results"]["k1_f1"]["thresholds"][f"task{task}"])
    curves = torch.load(
        EXP / "online_fine_tuning" / "online_calibrated_1frame_soft" / "score_curves.pt",
        weights_only=False,
    )
    fold = next(f for f in curves["folds"] if f["tag"] == f"task{task}")
    eps = [
        {"name": e["name"], "starts": np.asarray(e["times"], dtype=np.float64),
         "probs": np.asarray(e["scores"], dtype=np.float32)}
        for e in fold["test"]
    ]
    return thr, eps


def load_framediff(task: int):
    c = torch.load(
        EXP / "val_calibrated_1frame_soft_framediff" / "heldout_curves.pt",
        weights_only=False,
    )[task]
    thr = float(c["thr_by_k"]["1.0"])
    eps = [
        {"name": e["name"], "starts": np.asarray(e["starts"], dtype=np.float64),
         "probs": np.asarray(e["probs"], dtype=np.float32)}
        for e in c["episodes"]
    ]
    return thr, eps


def run_review(
    exp_dir: Path, loader, task: int, viewpoint: str, k: float = 1.0
) -> dict:
    thr, eps = loader(task)
    out_root = exp_dir / f"video_review_{viewpoint}"
    task_root = out_root / f"task{task}_video_review"
    task_root.mkdir(parents=True, exist_ok=True)
    rows = []
    for ep in eps:
        name, probs, starts = ep["name"], ep["probs"], ep["starts"]
        run_dir = SRC / name
        all_iv = collect_intervention_times(
            run_dir / "timestamp_annotations.json", streams=("augmented", "raw")
        )
        human_t = float(min(all_iv)) if all_iv else None
        model_t = first_positive_time(probs, starts, threshold=thr, window_sec=0.0)
        cat = categorize(human_t, model_t, k)
        category_root = task_root / cat
        category_root.mkdir(parents=True, exist_ok=True)
        out_path = category_root / f"{name}.mp4"
        if out_path.is_symlink() or out_path.exists():
            out_path.unlink()
        render_episode(
            name=name, run_dir=run_dir, starts=starts, probs=probs,
            window_sec=0.0, threshold=thr, gt_t=human_t, pred_t=model_t,
            out_path=out_path, prefer_video="raw",
            intervention_times=[float(t) for t in all_iv],
            viewpoint=viewpoint,
        )
        rows.append({
            "episode": name, "category": cat,
            "human_first_sec": human_t,
            "model_first_sec": None if model_t is None else float(model_t),
            "delta_sec": None if (human_t is None or model_t is None)
            else float(model_t - human_t),
            "peak_score": float(probs.max()),
            "peak_time_sec": float(starts[int(probs.argmax())]),
            "video": str(out_path),
        })
    rows.sort(key=lambda r: (ORDER[r["category"]], r["episode"]))
    detail = {
        "task": task,
        "viewpoint": viewpoint,
        "threshold": thr,
        "tolerance_k_sec": k,
        "objective": "f1",
        "rows": rows,
    }
    (task_root / f"task{task}_detail.json").write_text(
        json.dumps(detail, indent=2)
    )
    cnt = Counter(r["category"] for r in rows)
    print(
        f"{exp_dir.name} {viewpoint} task{task}: "
        f"thr={thr:g} counts={dict(cnt)} -> {out_root}"
    )
    return detail


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--original-tasks", type=int, nargs="*", default=list(range(10)))
    p.add_argument("--framediff-tasks", type=int, nargs="*", default=[5, 8])
    p.add_argument(
        "--viewpoints",
        choices=VIEWPOINTS,
        nargs="+",
        default=list(VIEWPOINTS),
    )
    args = p.parse_args()
    for viewpoint in args.viewpoints:
        details = [
            run_review(
                EXP / "val_calibrated_1frame_soft",
                load_original,
                task,
                viewpoint,
            )
            for task in args.original_tasks
        ]
        out_root = EXP / "val_calibrated_1frame_soft" / f"video_review_{viewpoint}"
        (out_root / "video_review_detail.json").write_text(
            json.dumps(
                {
                    "viewpoint": viewpoint,
                    "tolerance_k_sec": 1.0,
                    "objective": "f1",
                    "tasks": details,
                },
                indent=2,
            )
        )
    if args.framediff_tasks:
        for viewpoint in args.viewpoints:
            details = [
                run_review(
                    EXP / "val_calibrated_1frame_soft_framediff",
                    load_framediff,
                    task,
                    viewpoint,
                )
                for task in args.framediff_tasks
            ]
            out_root = (
                EXP
                / "val_calibrated_1frame_soft_framediff"
                / f"video_review_{viewpoint}"
            )
            (out_root / "video_review_detail.json").write_text(
                json.dumps(
                    {
                        "viewpoint": viewpoint,
                        "tolerance_k_sec": 1.0,
                        "objective": "f1",
                        "tasks": details,
                    },
                    indent=2,
                )
            )


if __name__ == "__main__":
    main()
