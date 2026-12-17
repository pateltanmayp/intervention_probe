"""Concatenate datasets from build_dataset.py (same feature columns and W) into one.

An input given as path:tag gets `_tag` appended to its task names and `tag/` prepended to its folder names, so a
collection of an already-present task (e.g. CannedFood with the default instruction) stays a separate task and its
(folder, run) keys stay unique.

    third_party/RoboLab/.venv/bin/python scripts/merge_datasets.py data/dataset_4task_plus_pp.npz \
        data/dataset_cfd_plus_pp.npz:default --out data/dataset_5task_plus_pp.npz
"""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("inputs", nargs="+", help="dataset.npz or dataset.npz:tag")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    parts, episodes, names, window = {k: [] for k in ("X", "episode", "step", "gripper")}, [], None, None
    for inp in args.inputs:
        path, _, tag = inp.partition(":")
        d = np.load(path)
        if names is None:
            names, window = d["feature_names"], d["window"]
        assert np.array_equal(d["feature_names"], names) and d["window"] == window, f"{path}: different columns or W"
        eps = json.loads(str(d["episodes"]))
        if tag:
            eps = [{**e, "task": f"{e['task']}_{tag}", "folder": f"{tag}/{e['folder']}"} for e in eps]
        for k in parts:
            parts[k].append(d[k] + len(episodes) if k == "episode" else d[k])
        episodes += eps
        print(f"{path}: {len(d['step'])} rows, {len(eps)} episodes, tasks {sorted({e['task'] for e in eps})}")
    keys = [(e["folder"], e["run"]) for e in episodes]
    assert len(set(keys)) == len(keys), "duplicate (folder, run): tag one of the inputs"
    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(args.out, **{k: np.concatenate(v) for k, v in parts.items()}, episodes=json.dumps(episodes),
             feature_names=names, window=window)
    print(f"wrote {args.out}: {sum(len(v) for v in parts['step'])} rows, {len(episodes)} episodes")


if __name__ == "__main__":
    main()
