#!/usr/bin/env bash
# The sim detector runs in the paper (output/detector/sim5_final/seeds54_56 and seeds57_59): 5 tasks, leave-one-task-out,
# release + slip failures, the 4246 inputs shared with the real model, 5-model ensembles, 6 seeds in two lanes of 3.
# Then: scripts/plot_sim_results.py output/detector/sim5_final/seeds54_56 output/detector/sim5_final/seeds57_59 \
#           --out output/figures/sim5_final
set -euo pipefail
cd "$(dirname "$0")/.."
run() { name=$1; shift
  MIN_GB=15 bash scripts/run_guarded.sh nice third_party/RoboLab/.venv/bin/python scripts/train_detector.py \
    --data data/dataset_9task216_plus_pp.npz --out output/detector/sim5_final/$name --split loto \
    --drop-kinds wrong_object knock --tasks CannedFoodInBinTask CannedFoodInBinTask_default MustardInLeftBinTask MustardInRightBinTask SauceBottlesCrateTask \
    --features h dh act hid x dx elapsed chunk prefix --ensemble 5 --anchor intervention --target interval --sigma 0.5 \
    --ks 0.5 0.75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 "$@" > output/detector/sim5_final_$name.log 2>&1; }
mkdir -p output/detector
run seeds54_56 --seeds 54 55 56 &
run seeds57_59 --seeds 57 58 59 &
wait
echo ALL DONE
