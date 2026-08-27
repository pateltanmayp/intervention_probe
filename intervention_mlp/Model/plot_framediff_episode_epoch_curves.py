#!/usr/bin/env python3
"""Per-epoch EPISODE-level held-out metrics for the framediff experiments.

Re-runs the leave-one-task-out folds of ``run_hidden_val_calibrated_framediff``
(same seed, splits, model, optimizer schedule, epochs) but after EVERY epoch
applies the full episode-timing protocol at k=±1 s: threshold swept on that
fold's validation EPISODES only (first-crossing timing F1 — not the
window/batch-level F1 used for early stopping), frozen, then applied to the
held-out task's episodes. Pooled counts are summed across folds per epoch.

Supports the same variants: (default) scalar diff, ``--patch-diff``,
``--no-diff``. Writes ``epoch_curves_episode_level.json`` into the variant's
experiment directory.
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

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from intervention_mlp import REPO_ROOT
from intervention_mlp.Model.hidden_mlp import build_hidden_model
from intervention_mlp.Model.run_hidden_val_calibrated import (
    DEFAULT_DATA,
    episode_rows,
    eval_at_threshold,
    predict_batched,
)
from intervention_mlp.Model.run_hidden_val_calibrated_framediff import (
    DIFF_JSON,
    PATCH_JSON,
    REFS_JSON,
)
from intervention_mlp.Model.task_heldout_robot import sweep_best
from intervention_mlp.Model.train_eval_robot import (
    f1_from_counts,
    stratified_episode_split,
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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, default=DEFAULT_DATA)
    p.add_argument("--device", type=str, default=None)
    p.add_argument("--k", type=float, default=1.0)
    p.add_argument("--thr-step", type=float, default=0.02)
    p.add_argument("--val-frac-of-train", type=float, default=0.15)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.5)
    p.add_argument("--hidden", type=int, nargs="+", default=[2048, 1024, 512, 256])
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no-diff", action="store_true")
    p.add_argument("--patch-diff", action="store_true")
    p.add_argument(
        "--norm-diff",
        action="store_true",
        help=(
            "Min-max scale the concatenated diff value(s) to [0,1] over all "
            "included episodes, and exclude them from the train z-score."
        ),
    )
    p.add_argument("--output-dir", type=Path, default=None)
    p.add_argument("--patch-json", type=Path, default=None)
    p.add_argument("--variant-name", type=str, default=None)
    args = p.parse_args()
    if args.no_diff and args.patch_diff:
        raise SystemExit("--no-diff and --patch-diff are mutually exclusive")

    variant = args.variant_name or (
        "framediff_baseline" if args.no_diff
        else "framediff_patch" if args.patch_diff
        else "framediff"
    )
    out = args.output_dir or (
        REPO_ROOT / "experiments" / "HiddenMLP" / f"val_calibrated_1frame_soft_{variant}"
    )

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.backends.cudnn.benchmark = True

    refs = json.loads(REFS_JSON.read_text())["refs"]
    ref_names = set(refs.values())
    diff_src = (
        (args.patch_json or PATCH_JSON) if args.patch_diff else DIFF_JSON
    )
    diff_data = json.loads(diff_src.read_text())["episodes"]

    bundle = torch.load(args.data, weights_only=False)
    feats, _ = load_hidden_features(bundle, "single")
    y: torch.Tensor = bundle["y"].float()
    meta = bundle["meta"]
    episode_ids = np.asarray(meta["episode_id"])
    sample_task = np.asarray(bundle["task"].numpy())
    window_sec = float(meta["window_sec"])
    streams = tuple(meta["annotation_streams"])
    source_dir = Path(meta["source_dir"])

    episode_names = [n for n in meta["episode_names"] if n not in ref_names]
    episode_task = [
        t for n, t in zip(meta["episode_names"], meta["episode_task"]) if n not in ref_names
    ]
    ep_task = dict(zip(episode_names, episode_task))

    keep = ~np.isin(episode_ids, sorted(ref_names))
    feats, y = feats[torch.from_numpy(keep)], y[torch.from_numpy(keep)]
    episode_ids = episode_ids[keep]
    sample_task = sample_task[keep]

    inf_cache = Path(str(args.data)).with_name(Path(args.data).stem + "_full_inference.pt")
    inf_bundle = build_or_load_full_inference_bundle(meta, inf_cache)
    feats_inf, _ = load_hidden_features(inf_bundle, "single")
    episode_ids_inf = np.asarray(inf_bundle["meta"]["episode_id"])
    window_start_inf = np.asarray(inf_bundle["meta"]["window_start_sec"], dtype=np.float64)
    keep_inf = ~np.isin(episode_ids_inf, sorted(ref_names))
    feats_inf = feats_inf[torch.from_numpy(keep_inf)]
    episode_ids_inf = episode_ids_inf[keep_inf]
    window_start_inf = window_start_inf[keep_inf]

    if not args.no_diff:
        key = "patch_max_rms" if args.patch_diff else "max_rms"
        diff_of = {
            n: np.atleast_1d(np.asarray(diff_data[n][key], dtype=np.float32))
            for n in episode_names
        }
        if args.norm_diff:
            all_vals = np.concatenate([diff_of[n] for n in episode_names])
            dmin = float(all_vals.min())
            dmax = float(all_vals.max())
            scale = max(dmax - dmin, 1e-12)
            diff_of = {n: (v - dmin) / scale for n, v in diff_of.items()}
            print(f"Diff min-max normalization: min={dmin:.6f} max={dmax:.6f} -> [0,1]")
        feats = torch.cat(
            [feats, torch.from_numpy(np.stack([diff_of[e] for e in episode_ids]))], dim=1
        )
        feats_inf = torch.cat(
            [feats_inf, torch.from_numpy(np.stack([diff_of[e] for e in episode_ids_inf]))],
            dim=1,
        )
    feat_shape = (int(feats.shape[1]),)
    n_diff_cols = feat_shape[0] - 1024 if (args.norm_diff and not args.no_diff) else 0
    print(f"variant={variant} | input_dim={feat_shape[0]} | episodes={len(episode_names)}")

    human_first: dict[str, float | None] = {}
    for name in episode_names:
        its = collect_intervention_times(
            source_dir / name / "timestamp_annotations.json", streams=streams
        )
        human_first[name] = float(min(its)) if its else None
    has_intervention = {n: human_first[n] is not None for n in episode_names}

    tasks = sorted(set(episode_task))
    thresholds = [round(x, 3) for x in np.arange(0.0, 1.0 + 1e-9, args.thr_step)]

    curves: dict[str, list[dict]] = {}
    for t in tasks:
        test_eps = [n for n in episode_names if ep_task[n] == t]
        train_eps_all = [n for n in episode_names if ep_task[n] != t]
        tr_set, va_set, _ = stratified_episode_split(
            train_eps_all,
            has_intervention,
            test_frac=0.0,
            val_frac_of_train=args.val_frac_of_train,
            seed=args.seed,
        )
        tr_mask = np.isin(episode_ids, list(tr_set))

        tr_t = torch.from_numpy(tr_mask)
        Xn, mean, std = normalize_train_stats(feats, tr_t)
        if n_diff_cols:
            mean = mean.clone()
            std = std.clone()
            mean[..., -n_diff_cols:] = 0.0
            std[..., -n_diff_cols:] = 1.0
            Xn = apply_feature_norm(feats, mean, std)
        Xtr, ytr = Xn[tr_t], y[tr_t]
        feats_inf_n = apply_feature_norm(feats_inf, mean, std)

        model = build_hidden_model(
            "single", h_shape=feat_shape, hidden_dims=tuple(args.hidden), dropout=args.dropout
        ).to(device)

        n_pos = float(ytr.sum().item())
        n_neg = float((1.0 - ytr).clamp(min=0).sum().item())
        pos_weight = torch.tensor([n_neg / max(n_pos, 1e-6)], device=device)
        loader = DataLoader(
            TensorDataset(Xtr, ytr),
            batch_size=args.batch_size,
            shuffle=True,
            pin_memory=(device.type == "cuda"),
        )
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        use_amp = device.type == "cuda"
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        print(f"\n=== Hold out task {t} ===")
        rows: list[dict] = []
        for epoch in range(1, args.epochs + 1):
            model.train()
            for xb, yb in loader:
                xb = xb.to(device, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", enabled=use_amp):
                    loss = criterion(model(xb), yb)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            scheduler.step()

            probs_all = predict_batched(
                model, feats_inf_n, device, batch_size=args.batch_size
            ).numpy()
            val_rows = episode_rows(
                sorted(va_set),
                episode_ids=episode_ids_inf,
                window_start=window_start_inf,
                probs_all=probs_all,
                human_first=human_first,
            )
            test_rows = episode_rows(
                test_eps,
                episode_ids=episode_ids_inf,
                window_start=window_start_inf,
                probs_all=probs_all,
                human_first=human_first,
            )
            val_best = sweep_best(val_rows, thresholds, window_sec=window_sec, k=args.k)
            thr = float(val_best["threshold"])
            held = eval_at_threshold(
                test_rows, threshold=thr, window_sec=window_sec, k=args.k
            )
            rows.append({
                "epoch": epoch,
                "val_threshold": thr,
                "val_f1": val_best["f1"],
                "heldout_f1": held["f1"],
                "heldout_accuracy": held["accuracy"],
                "TP": held["TP"], "FP": held["FP"],
                "FN": held["FN"], "TN": held["TN"],
            })
            print(
                f"  epoch {epoch} | thr={thr:.2f} val_ep_F1={val_best['f1']:.3f} "
                f"-> heldout F1={held['f1']:.3f} acc={held['accuracy']:.3f}"
            )
        curves[f"task{t}"] = rows
        del model, Xn, Xtr
        if device.type == "cuda":
            torch.cuda.empty_cache()

    # Pooled (summed counts) per epoch
    pooled = []
    for i in range(args.epochs):
        c = {k: sum(curves[f"task{t}"][i][k] for t in tasks) for k in ("TP", "FP", "FN", "TN")}
        tp, fp, fn, tn = c["TP"], c["FP"], c["FN"], c["TN"]
        pooled.append({
            "epoch": i + 1,
            **c,
            "f1": f1_from_counts(tp, fp, fn),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
        })

    # MEAN = unweighted average of per-task held-out metrics, per epoch
    mean_across_tasks = []
    for i in range(args.epochs):
        mean_across_tasks.append({
            "epoch": i + 1,
            "f1": float(np.mean([curves[f"task{t}"][i]["heldout_f1"] for t in tasks])),
            "accuracy": float(
                np.mean([curves[f"task{t}"][i]["heldout_accuracy"] for t in tasks])
            ),
            "n_tasks": len(tasks),
        })

    out.mkdir(parents=True, exist_ok=True)
    (out / "epoch_curves_episode_level.json").write_text(
        json.dumps(
            {
                "k": args.k,
                "variant": variant,
                "norm_diff": bool(args.norm_diff),
                "mean_across_tasks": mean_across_tasks,
                "pooled": pooled,
                "curves": curves,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nMEAN per epoch ({variant}, avg over {len(tasks)} tasks, k=±{args.k:g}s):")
    for r in mean_across_tasks:
        print(f"  epoch {r['epoch']}: F1={r['f1']:.4f} acc={r['accuracy']:.4f}")
    print(f"\npooled per epoch ({variant}, k=±{args.k:g}s):")
    for r in pooled:
        print(f"  epoch {r['epoch']}: F1={r['f1']:.4f} acc={r['accuracy']:.4f} "
              f"(TP={r['TP']} FP={r['FP']} FN={r['FN']} TN={r['TN']})")
    print(f"Saved -> {out / 'epoch_curves_episode_level.json'}")


if __name__ == "__main__":
    main()
