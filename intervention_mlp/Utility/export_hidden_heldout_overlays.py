#!/usr/bin/env python3
"""Export HiddenMLP overlay videos for selected leave-one-task-out folds.

Trains the same HiddenMLP protocol as ``run_hidden_val_calibrated.py`` for each
requested held-out task, scores episodes at the val-calibrated threshold, and
writes agentview overlays under::

    <out-dir>/task{N}/{TP,FP,FN,TN}/<episode>.mp4
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from typing import Any

import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.train_eval_robot import (
    first_positive_time,
    stratified_episode_split,
    timed_label,
    train_model,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.build_single_frame_soft_dataset import (
    build_or_load_full_inference_bundle,
)
from intervention_mlp.Utility.export_task_heldout_overlays import prefer_agentview
from intervention_mlp.Utility.features import (
    apply_feature_norm,
    load_hidden_features,
    normalize_train_stats,
)
from intervention_mlp.Utility.generate_test_overlays import render_episode

DEFAULT_DATA = (
    REPO_ROOT
    / "DebounceV2Data_soft_label_1frame"
    / "libero10v2_debounce_1frame_h1024_softgauss.pt"
)
DEFAULT_OUT = (
    REPO_ROOT
    / "experiments"
    / "HiddenMLP"
    / "val_calibrated_1frame_soft_fixed"
    / "tolerance_2s"
)
DEFAULT_HELDOUT = DEFAULT_OUT / "task_heldout.json"


@torch.no_grad()
def predict_batched(model, X, device, batch_size=256):
    model.eval()
    outs = []
    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size].to(device, non_blocking=True)
        outs.append(torch.sigmoid(model(xb)).cpu())
    return torch.cat(outs, dim=0)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=_Path, default=DEFAULT_DATA)
    p.add_argument("--out-dir", type=_Path, default=DEFAULT_OUT)
    p.add_argument("--heldout-json", type=_Path, default=DEFAULT_HELDOUT)
    p.add_argument("--tasks", type=int, nargs="+", default=[2, 5, 8])
    p.add_argument("--k", type=float, default=2.0)
    p.add_argument("--threshold", type=float, default=None)
    p.add_argument("--arch", choices=("structured", "flat", "pool_flat", "single"), default="single")
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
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
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True
    print(f"Device: {device}")

    thr_by_task: dict[int, float] = {}
    if args.heldout_json.exists():
        held = json.loads(args.heldout_json.read_text(encoding="utf-8"))
        for row in held.get("per_task") or []:
            thr_by_task[int(row["task"])] = float(
                row.get("val_calibrated_threshold", row.get("threshold", 0.5))
            )

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = _Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    episode_task: list[int] = list(meta["episode_task"])
    ep_task = dict(zip(episode_names, episode_task))

    inf_cache = _Path(str(args.data)).with_name(_Path(args.data).stem + "_full_inference.pt")
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache)
    feats_inf, _ = load_hidden_features(inf_bundle, args.arch)
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(inf_bundle["meta"]["window_start_sec"], dtype=np.float64)
    print(f"Overlay scoring: FULL VIDEO ({len(feats_inf)} frames)")

    human_first: dict[str, float | None] = {}
    human_all: dict[str, list[float]] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_all[name] = [float(x) for x in its]
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    global_manifest: dict[str, Any] = {
        "k": args.k,
        "data": str(args.data),
        "heldout_json": str(args.heldout_json),
        "score_full_episode": True,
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
        print(
            f"\n=== Task {t} overlays | n={len(test_eps)} thr={thr:g} k=±{args.k:g}s ==="
        )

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
        tr_t = torch.from_numpy(tr_mask)
        Xn, mean, std = normalize_train_stats(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        Xva, yva = Xn[torch.from_numpy(va_mask)], y[torch.from_numpy(va_mask)]
        Xte = Xn[torch.from_numpy(te_mask)]

        model = build_hidden_model(
            args.arch,
            h_shape=feat_shape,
            hidden_dims=tuple(args.hidden),
            dropout=args.dropout,
            d_model=args.d_model,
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
        probs_all = predict_batched(
            model,
            apply_feature_norm(feats_inf, mean, std),
            device,
            batch_size=args.batch_size,
        ).numpy()

        categories = ("TP", "FP", "FN", "TN")
        task_dir = args.out_dir / f"task{t}"
        for cat in categories:
            (task_dir / cat).mkdir(parents=True, exist_ok=True)

        counts = {c: 0 for c in categories}
        videos: list[dict[str, Any]] = []
        for name in test_eps:
            idx = np.where(episode_ids_inf == name)[0]
            starts = window_start_inf[idx]
            probs = probs_all[idx]
            gt_t = human_first[name]
            pred_t = first_positive_time(
                probs, starts, threshold=thr, window_sec=window_sec
            )
            cat = timed_label(human_t=gt_t, model_t=pred_t, k=args.k)
            out_path = task_dir / cat / f"{name}.mp4"
            run_dir = source_dir / name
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
            if entry is None:
                # Fall back: try agentview resolve for logging
                vp = prefer_agentview(run_dir, args.prefer_video)
                print(f"  [MISS] {name}: no video ({vp})")
                continue
            entry["category"] = cat
            entry["threshold"] = thr
            entry["k"] = args.k
            videos.append(entry)
            counts[cat] += 1
            print(
                f"  [{cat}] {name}: GT={gt_t} PRED={pred_t} -> {out_path.relative_to(args.out_dir)}"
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

        del model, Xn, Xtr, Xva, Xte
        if device.type == "cuda":
            torch.cuda.empty_cache()

    (args.out_dir / "overlays_manifest.json").write_text(
        json.dumps(global_manifest, indent=2), encoding="utf-8"
    )
    print(f"\nWrote overlays under {args.out_dir}")


if __name__ == "__main__":
    main()
