#!/usr/bin/env bash
# Rebuild the sim datasets behind the paper: data/dataset_9task216_plus_pp.npz = 4task + cfd (as _default) + sib + top-ups,
# with the reviewed labels in labels/ (the same commands as on 2026-11-22..24; see RECOVERY.md).
set -euo pipefail
cd "$(dirname "$0")/.."
PY=third_party/RoboLab/.venv/bin/python; O=third_party/RoboLab/output
G() { MIN_GB=15 bash scripts/run_guarded.sh nice "$@"; }
G $PY scripts/build_dataset.py --extra chunk prefix proprio --interventions labels/interventions_4task.json --out data/dataset_4task_plus_pp.npz
G $PY scripts/build_dataset.py --collect $O/collect_cfd --extra chunk prefix proprio --interventions labels/interventions_cfd.json \
    --corrections labels/review_corrections_cfd.json --nearmiss-review labels/none.json --out data/dataset_cfd_plus_pp.npz
G $PY scripts/merge_datasets.py data/dataset_4task_plus_pp.npz data/dataset_cfd_plus_pp.npz:default --out data/dataset_5task_plus_pp.npz
G $PY scripts/build_dataset.py --collect $O/collect_sib --extra chunk prefix proprio --interventions labels/interventions_sib.json \
    --corrections labels/review_corrections_sib.json --nearmiss-review labels/none.json --out data/dataset_sib_plus_pp.npz
G $PY scripts/merge_datasets.py data/dataset_5task_plus_pp.npz data/dataset_sib_plus_pp.npz --out data/dataset_9task_plus_pp.npz
G $PY scripts/build_dataset.py --collect $O/collect_topup --extra chunk prefix proprio --interventions labels/interventions_topup.json \
    --corrections labels/review_corrections_topup.json --nearmiss-review labels/none.json --out data/dataset_topup_plus_pp.npz
G $PY scripts/build_dataset.py --collect $O/collect_cfd_topup --extra chunk prefix proprio --interventions labels/interventions_cfd_topup.json \
    --corrections labels/review_corrections_topup.json --nearmiss-review labels/none.json --out data/dataset_cfd_topup_plus_pp.npz
G $PY scripts/merge_datasets.py data/dataset_9task_plus_pp.npz data/dataset_topup_plus_pp.npz data/dataset_cfd_topup_plus_pp.npz:default \
    --out data/dataset_9task216_plus_pp.npz
echo ALL BUILT
