#!/usr/bin/env bash
# The sim detector runs in the paper: 5 tasks, leave-one-task-out, release and slip failures, 6 seeds in two runs of 3.
# Then: scripts/plot_sim_results.py output/detector/sim5_final/seeds54_56 output/detector/sim5_final/seeds57_59 \
#           --out output/figures/sim5_final
set -euo pipefail
cd "$(dirname "$0")/.."
run() { name=$1; shift
  MIN_GB=15 bash scripts/run_guarded.sh nice third_party/RoboLab/.venv/bin/python scripts/train_detector.py \
    --data data/dataset_9task216.npz --out output/detector/sim5_final/$name --split loto --drop-kinds wrong_object knock \
    --tasks CannedFoodInBinTask CannedFoodInBinTask_default MustardInLeftBinTask MustardInRightBinTask SauceBottlesCrateTask \
    "$@" > output/detector/sim5_final_$name.log 2>&1; }
mkdir -p output/detector
run seeds54_56 --seeds 54 55 56 &
run seeds57_59 --seeds 57 58 59 &
wait
