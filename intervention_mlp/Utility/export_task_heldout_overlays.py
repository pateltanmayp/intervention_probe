#!/usr/bin/env python3
"""Export overlay videos for selected leave-one-task-out held-out tasks.

For each requested task id we train an InterventionMLP on the other 9 tasks
(same protocol as ``task_heldout_generalization.py``), score the held-out
task's episodes, classify each as TP/FP/FN/TN at a chosen (threshold, k),
and write overlay mp4s under::

    <log-dir>/task{N}/{TP,FP,FN,TN}/<episode>.mp4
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
from typing import Any

import numpy as np
import torch

from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.generate_test_overlays import first_positive_end, render_episode, resolve_video_path
from intervention_mlp.Model.train_eval_robot import stratified_episode_split, timed_label, train_model
from intervention_mlp.Model.robot_mlp import InterventionMLP

from intervention_mlp import REPO_ROOT  # noqa: E402
DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_binary_label"
    / "libero10v2_debounce_fps3_win5s_15states_slide1s_with_hidden.pt"
)
DEFAULT_LOG = REPO_ROOT / "experiments" / "MLP" / "debounceV2" / "log"


def prefer_agentview(run_dir: Path, prefer: str) -> Path | None:
    """Like resolve_video_path but bias toward agentview files when globbing."""
    path = resolve_video_path(run_dir, prefer)
    if path is not None and "agentview" in path.name:
        return path
    for pat in (
        "videos/plainVideo/*agentview*.mp4",
        "videos/actionVideo/*agentview*.mp4",
        "videos/**/*agentview*.mp4",
    ):
        hits = sorted(run_dir.glob(pat))
        if hits:
            return hits[0]
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--log-dir", type=Path, default=DEFAULT_LOG)
    p.add_argument("--tasks", type=int, nargs="+", default=[2, 5, 8])
    p.add_argument(
        "--heldout-json",
        type=Path,
        default=REPO_ROOT
        / "experiments"
        / "MLP"
        / "debounceV2"
        / "task_heldout"
        / "task_heldout_k2s.json",
        help="JSON with per_task_best thresholds (used unless --threshold is set).",
    )
    p.add_argument("--k", type=float, default=2.0, help="Timing tolerance for TP/FP/FN/TN.")
    p.add_argument("--threshold", type=float, default=None, help="Override per-task best thr.")
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--hidden", type=int, nargs="+", default=[256, 128, 64])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--prefer-video", choices=("raw", "augmented"), default="raw")
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    print(f"Device: {device}")

    bundle = torch.load(args.data, weights_only=False)
    X_flat = bundle["X_flat"].float()
    y = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_start = np.asarray(meta["window_start_sec"], dtype=np.float64)
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    episode_task: list[int] = list(meta["episode_task"])
    ep_task = dict(zip(episode_names, episode_task))

    human_first: dict[str, float | None] = {}
    human_all: dict[str, list[float]] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_all[name] = [float(x) for x in its]
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    thr_by_task: dict[int, float] = {}
    if args.heldout_json.exists():
        held = json.loads(args.heldout_json.read_text(encoding="utf-8"))
        for row in held.get("per_task_best") or []:
            thr_by_task[int(row["task"])] = float(row["threshold"])

    args.log_dir.mkdir(parents=True, exist_ok=True)
    global_manifest: dict[str, Any] = {
        "k": args.k,
        "data": str(args.data),
        "tasks": {},
    }

    for t in args.tasks:
        test_eps = sorted(n for n in episode_names if ep_task[n] == t)
        train_eps_all = [n for n in episode_names if ep_task[n] != t]
        if not test_eps:
            print(f"[skip] no episodes for task {t}")
            continue
        thr = (
            float(args.threshold)
            if args.threshold is not None
            else float(thr_by_task.get(t, 0.5))
        )
        print(f"\n=== Task {t} held-out overlays | n={len(test_eps)} thr={thr:g} k=±{args.k:g}s ===")

        tr_set, va_set, _ = stratified_episode_split(
            train_eps_all,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        tr_mask = np.isin(episode_ids, list(tr_set))
        va_mask = np.isin(episode_ids, list(va_set))
        te_mask = sample_task == t

        Xtr_raw = X_flat[torch.from_numpy(tr_mask)]
        mean = Xtr_raw.mean(dim=0, keepdim=True)
        std = Xtr_raw.std(dim=0, keepdim=True).clamp_min(1e-6)
        Xn = (X_flat - mean) / std
        Xtr, ytr = Xn[torch.from_numpy(tr_mask)], y[torch.from_numpy(tr_mask)]
        Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
        Xte = Xn[torch.from_numpy(te_mask)]

        model = InterventionMLP(
            in_dim=X_flat.shape[1], hidden_dims=tuple(args.hidden), dropout=args.dropout
        ).to(device)
        train_model(
            model,
            Xtr,
            ytr,
            Xva,
            yva,
            device=device,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            weight_decay=args.weight_decay,
            patience=args.patience,
            log_every=10_000,
            Xte=Xte,
            yte=y[torch.from_numpy(te_mask)],
            thr_step=0.02,
        )

        with torch.no_grad():
            model.eval()
            probs_all = torch.sigmoid(model(Xn.to(device)).cpu()).numpy()

        categories = ("TP", "FP", "FN", "TN")
        task_dir = args.log_dir / f"task{t}"
        for cat in categories:
            (task_dir / cat).mkdir(parents=True, exist_ok=True)

        counts = {c: 0 for c in categories}
        videos: list[dict[str, Any]] = []
        for name in test_eps:
            idx = np.where(episode_ids == name)[0]
            starts = window_start[idx]
            probs = probs_all[idx]
            gt_t = human_first[name]
            pred_t = first_positive_end(
                starts, probs, threshold=thr, window_sec=window_sec
            )
            cat = timed_label(human_t=gt_t, model_t=pred_t, k=args.k)
            out_path = task_dir / cat / f"{name}.mp4"
            # Prefer agentview when available.
            run_dir = source_dir / name
            video_path = prefer_agentview(run_dir, args.prefer_video)
            entry = render_episode(
                name=name,
                run_dir=run_dir,
                starts=starts,
                probs=probs,
                window_sec=window_sec,
                threshold=thr,
                gt_t=gt_t,
                pred_t=pred_t,
                out_path=out_path,
                prefer_video=args.prefer_video,
                intervention_times=human_all[name],
            )
            if entry is None and video_path is not None:
                # render_episode already tried resolve; nothing more to do
                pass
            if entry:
                entry["category"] = cat
                entry["threshold"] = thr
                entry["k"] = args.k
                videos.append(entry)
                counts[cat] += 1
                print(
                    f"  [{cat}] {name}: GT={gt_t} PRED={pred_t} -> {out_path.name}"
                )

        manifest = {
            "task": t,
            "threshold": thr,
            "k": args.k,
            "counts": counts,
            "num_videos": len(videos),
            "videos": videos,
        }
        (task_dir / "overlays_manifest.json").write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        global_manifest["tasks"][str(t)] = {
            "threshold": thr,
            "counts": counts,
            "num_videos": len(videos),
            "dir": str(task_dir),
        }
        print(f"Task {t} counts: " + " ".join(f"{c}={counts[c]}" for c in categories))

    (args.log_dir / "overlays_manifest.json").write_text(
        json.dumps(global_manifest, indent=2), encoding="utf-8"
    )
    print(f"\nWrote overlays under {args.log_dir}")


if __name__ == "__main__":
    main()
