#!/usr/bin/env bash
# The sim dataset behind the paper, data/dataset_9task216.npz: the 4-task collection, CannedFood with the default
# instruction (as task CannedFoodInBinTask_default), the sibling tasks and the top-ups, with the labels in labels/.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=third_party/RoboLab/.venv/bin/python; O=third_party/RoboLab/output
G() { MIN_GB=15 bash scripts/run_guarded.sh nice "$@"; }
G $PY scripts/build_dataset.py --interventions labels/interventions_4task.json --out data/dataset_4task.npz
G $PY scripts/build_dataset.py --collect $O/collect_cfd --interventions labels/interventions_cfd.json \
    --corrections labels/review_corrections_cfd.json --out data/dataset_cfd.npz
G $PY scripts/merge_datasets.py data/dataset_4task.npz data/dataset_cfd.npz:default --out data/dataset_5task.npz
G $PY scripts/build_dataset.py --collect $O/collect_sib --interventions labels/interventions_sib.json \
    --corrections labels/review_corrections_sib.json --out data/dataset_sib.npz
G $PY scripts/merge_datasets.py data/dataset_5task.npz data/dataset_sib.npz --out data/dataset_9task.npz
G $PY scripts/build_dataset.py --collect $O/collect_topup --interventions labels/interventions_topup.json \
    --corrections labels/review_corrections_topup.json --out data/dataset_topup.npz
G $PY scripts/build_dataset.py --collect $O/collect_cfd_topup --interventions labels/interventions_cfd_topup.json \
    --corrections labels/review_corrections_topup.json --out data/dataset_cfd_topup.npz
G $PY scripts/merge_datasets.py data/dataset_9task.npz data/dataset_topup.npz data/dataset_cfd_topup.npz:default \
    --out data/dataset_9task216.npz
