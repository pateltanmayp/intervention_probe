#!/usr/bin/env bash
# The real-robot results in the paper, from the recordings in data/real/cup_in_plate_plates_farther_apart_full:
# labels, the 287-episode dataset (31 near-miss successes left out), the detector runs (6 seeds in two runs of 3),
# the figures and the lead-time numbers.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=third_party/RoboLab/.venv/bin/python
L=labels/cup_in_plate_plates_farther_apart_full
G() { MIN_GB=15 bash scripts/run_guarded.sh nice "$@"; }
$PY scripts/cup_labels.py data/real/cup_in_plate_plates_farther_apart_full --out $L.json
$PY scripts/real_nearmiss.py $L.json ${L}_nonear.json
$PY scripts/build_real_dataset.py data/real ${L}_nonear.json --out data/real_cup3_nonear.npz
G $PY scripts/train_detector.py --data data/real_cup3_nonear.npz --out output/detector/real_cup3/nonear_ks --split episodes --seeds 42 43 44
G $PY scripts/train_detector.py --data data/real_cup3_nonear.npz --out output/detector/real_cup3/nonear_ks_s2 --split episodes --seeds 45 46 47
$PY scripts/plot_real_metrics.py output/detector/real_cup3/nonear_ks output/detector/real_cup3/nonear_ks_s2 \
    --data data/real_cup3_nonear.npz --out output/figures/real_cup3_nonear
$PY scripts/plot_real_paper_paths.py data/real/cup_in_plate_plates_farther_apart_full ${L}_nonear.json --out output/figures/real_cup3_nonear
$PY scripts/real_lead_times.py
