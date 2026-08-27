#!/usr/bin/env python3
"""Retrain the val-calibrated fold models AND save them (curves + weights).

``run_hidden_online_calibrated.py`` trained the 10 leave-one-task-out fold
models (plus a random split) and cached only their per-episode score curves —
the weights were discarded, which is why the published val-calibrated result
could never be regenerated from models.

This script replays that training phase **verbatim** — same argument defaults,
same seeding order, same fold order, same train/score code paths — so with an
identical software/hardware stack it consumes the global RNG streams in
exactly the same sequence as the original run. The only additions are pure
writes:

* ``fold_models/<tag>.pt`` — each fold's best-val model state plus the
  train-split normalization stats needed to reproduce its scores exactly.
* ``score_curves.pt`` — same cache format as the online run.
* the score-curve content hash (``hash_score_curves``) is printed and saved,
  so the result can be compared against the pinned published hash.

Evaluate the resulting curves with ``run_hidden_val_calibrated_repro
--curves <out>/score_curves.pt``.
"""

from __future__ import annotations

import sys
from pathlib import Path as _Path

_REPO_ROOT = _Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.run_hidden_online_calibrated import (
    DEFAULT_DATA,
    build_curves,
    curves_to_json,
)
from intervention_mlp.Model.task_heldout_robot import save_epoch_metrics
from intervention_mlp.Model.train_eval_robot import (
    stratified_episode_split,
    train_model,
)
from intervention_mlp.Utility.build_intervention_dataset import collect_intervention_times
from intervention_mlp.Utility.build_single_frame_soft_dataset import (
    build_or_load_full_inference_bundle,
)
from intervention_mlp.Utility.features import (
    apply_feature_norm,
    load_hidden_features,
    normalize_train_stats,
)
from intervention_mlp.Utility.reproducibility import hash_score_curves


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--device", type=str, default=None)
    p.add_argument(
        "--arch", choices=("structured", "flat", "pool_flat", "single"), default="single"
    )
    p.add_argument("--d-model", type=int, default=512)
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--test-frac", type=float, default=0.2)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--patience", type=int, default=25)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-every", type=int, default=1)
    p.add_argument("--skip-random-split", action="store_true")
    p.add_argument("--inference-data", type=Path, default=None)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    (out / "log").mkdir(exist_ok=True)
    (out / "fold_models").mkdir(exist_ok=True)

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    bundle = torch.load(args.data, weights_only=False)
    feats, feat_shape = load_hidden_features(bundle, args.arch)
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])
    episode_names: list[str] = list(meta["episode_names"])
    ep_task = dict(zip(episode_names, list(meta["episode_task"])))

    inf_cache = args.inference_data or Path(str(args.data)).with_name(
        Path(args.data).stem + "_full_inference.pt"
    )
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache, force=False)
    feats_inf, _ = load_hidden_features(inf_bundle, args.arch)
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(
        inf_bundle["meta"]["window_start_sec"], dtype=np.float64
    )

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    print(f"Device: {device} | arch={args.arch}")
    print(
        f"Episodes {len(episode_names)} ({sum(has_intervention.values())} intervened) "
        f"| train frames {len(feats)} | full-video frames {len(feats_inf)}"
    )

    def fit_fold(
        tr_set: set[str], va_set: set[str], te_names: list[str], tag: str
    ) -> dict[str, Any]:
        tr_mask = np.isin(episode_ids, list(tr_set))
        va_mask = np.isin(episode_ids, list(va_set))
        tr_t = torch.from_numpy(tr_mask)
        Xn, mean, std = normalize_train_stats(feats, tr_t)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        va_t = torch.from_numpy(va_mask)
        Xva, yva = Xn[va_t], y[va_t]

        model = build_hidden_model(
            args.arch,
            h_shape=feat_shape,
            hidden_dims=tuple(args.hidden),
            dropout=args.dropout,
            d_model=args.d_model,
        ).to(device)
        print(
            f"\n=== {tag} === train windows {int(tr_mask.sum())} "
            f"(val {int(va_mask.sum())}) | stream episodes {len(te_names)}"
        )
        history = train_model(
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
            log_every=args.log_every,
            thr_step=args.thr_step,
        )
        save_epoch_metrics(
            history, out / "log" / tag / "epoch_metrics", title_suffix=tag
        )

        model.eval()
        probs: list[torch.Tensor] = []
        Xinf = apply_feature_norm(feats_inf, mean, std)
        with torch.no_grad():
            for i in range(0, len(Xinf), args.batch_size):
                xb = Xinf[i : i + args.batch_size].to(device, non_blocking=True)
                probs.append(torch.sigmoid(model(xb)).cpu())
        probs_all = torch.cat(probs).numpy()

        torch.save(
            {
                "tag": tag,
                "model_state": {k: v.cpu() for k, v in model.state_dict().items()},
                "arch": args.arch,
                "hidden_dims": list(args.hidden),
                "dropout": args.dropout,
                "feat_shape": list(feat_shape),
                "feature_mean": mean.cpu(),
                "feature_std": std.cpu(),
                "window_sec": window_sec,
                "train_episodes": sorted(tr_set),
                "val_episodes": sorted(va_set),
                "test_episodes": list(te_names),
                "seed": args.seed,
                "epochs": args.epochs,
            },
            out / "fold_models" / f"{tag}.pt",
        )

        kw = dict(
            episode_ids=episode_ids_inf,
            window_start=window_start_inf,
            probs_all=probs_all,
            human_first=human_first,
            window_sec=window_sec,
            ep_task=ep_task,
        )
        record = {
            "tag": tag,
            "val": curves_to_json(build_curves(sorted(va_set), **kw)),
            "test": curves_to_json(build_curves(te_names, **kw)),
            "n_train_windows": int(tr_mask.sum()),
            "n_val_windows": int(va_mask.sum()),
        }
        del model, Xn, Xtr, Xva, Xinf
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return record

    folds: list[dict[str, Any]] = []
    for t in sorted(set(ep_task.values())):
        te_names = [n for n in episode_names if ep_task[n] == t]
        train_all = [n for n in episode_names if ep_task[n] != t]
        if not te_names or not train_all:
            continue
        tr_set, va_set, _ = stratified_episode_split(
            train_all,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        rec = fit_fold(tr_set, va_set, te_names, f"task{t}")
        rec["held_out_task"] = int(t)
        folds.append(rec)

    random_split = None
    if not args.skip_random_split:
        tr_set, va_set, te_set = stratified_episode_split(
            episode_names,
            has_intervention,
            test_frac=args.test_frac,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        random_split = fit_fold(tr_set, va_set, sorted(te_set), "random_split")

    cache = {
        "folds": folds,
        "random_split": random_split,
        "window_sec": window_sec,
        "config": {
            "data": str(args.data),
            "arch": args.arch,
            "hidden": list(args.hidden),
            "dropout": args.dropout,
            "epochs": args.epochs,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "batch_size": args.batch_size,
            "seed": args.seed,
        },
    }
    torch.save(cache, out / "score_curves.pt")
    content_hash = hash_score_curves(folds)
    (out / "retrain_manifest.json").write_text(
        json.dumps(
            {
                "generated_utc": datetime.now(timezone.utc).isoformat(),
                "score_curves_content_sha256": content_hash,
                "fold_models": sorted(
                    p.name for p in (out / "fold_models").glob("*.pt")
                ),
                "config": cache["config"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nCached score curves -> {out / 'score_curves.pt'}")
    print(f"score_curves content sha256: {content_hash}")


if __name__ == "__main__":
    main()
