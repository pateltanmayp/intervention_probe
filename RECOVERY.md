# Recovery after the accidental `rm -rf` (2026-12-16)

## Survived
`third_party/` (RoboLab and its sim recordings in `third_party/RoboLab/output/collect*`, openpi), `real_robot/`, `.cache/`.

## Rebuilt on 2026-12-17 from Claude Code's records (`~/.claude/file-history` and the session transcripts)
- **Code:** `scripts/*.py`, `scripts/*.sh`, `tasks/*.py`, `env.sh`, `.gitignore`.
  - Each file is its last saved version, plus every later edit replayed in order.
  - `intervention_sheets.py` and `tasks/*.py` were checked against printouts made at the time: they match.
- **Docs:** `README.md` (as of 2026-11-20), `HANDOFF.md` (2026-11-21), `labels/human_check/README.md`,
  `paper/problem_methodology.tex` (2026-11-30) and `paper/stage2_plan.tex` (2026-12-01). Edits made after those
  dates outside Claude are not in these copies.
- **New script names for former scratch helpers:**
  - `scripts/real_nearmiss.py` makes `labels/cup_in_plate_plates_farther_apart_full_nonear.json`.
  - `scripts/real_lead_times.py` gives the per-seed real numbers and lead times.
  - `scripts/run_guarded.sh` is the RAM watchdog used for long runs.
- `scripts/export_tokens.py` is left out: it was removed on 2026-11-20 at the user's request.

## Sim results rebuilt on 2026-12-17: they match the paper exactly
- **`labels/` (sim):** rebuilt from the visual-review records in the transcripts. Every replayed step was checked against
  the output it logged at the time.
  - Corrections and near-miss review: `review_corrections*.json`, `nearmiss_review.json`, `review_*.json`.
  - Intervention labels: `interventions_*.json`, rerun with `scripts/intervention_labels.py` exactly as before.
  - Placeholder: `none.json`.
  - The review keys, verdict batches and merges are in the session scratchpad under `recover/`.
- **`data/dataset_*_plus_pp.npz`:** built by `scripts/build_sim_datasets.sh`. Every logged row, episode and event count
  matches; the final set is 151,574 rows and 2,319 episodes.
- **`output/detector/sim5_final/seeds54_56` and `seeds57_59`:** trained by `scripts/train_sim5_final.sh`. Every
  per-task and pooled number equals the 2026-11-27 log; pooled at ±1 s: accuracy 0.716 ± 0.009, F1 0.656 ± 0.012,
  never-alarm 0.539, 926 episodes.
- **`output/figures/sim5_final`:** `paper_sim_tasks_v2`, `sim_summary.csv`, `sim_tasks_by_k.csv`.
- **`output/detector/sim5_final/task_table_k{1,2}_seeds54_59.csv`:** the per-task tables.

## Not yet rebuilt
- **Real robot:** the recordings (`data/real/...`) are not on this machine. Once they are copied back:
  1. `cup_labels.py` (cup labels), then `real_nearmiss.py` (the near-miss label copy).
  2. `build_real_dataset.py` (real dataset).
  3. The `train_detector.py` runs below.
  4. `plot_real_metrics.py` and `plot_real_paper_paths.py` (figures).
  5. `real_lead_times.py` (lead-time numbers).
- **Not used by the paper:** the sim side studies (sim6, sim9, subset search, calibration) and review sheets/videos.
- **Git history:** the project had no remote. The pre-move checkout on tensor (around 2026-11-18) may still exist.

## Commands behind the paper results (from the transcripts)
- **Sim dataset:**
  - `data/dataset_9task216_plus_pp.npz` = `merge_datasets.py data/dataset_9task_plus_pp.npz data/dataset_topup_plus_pp.npz data/dataset_cfd_topup_plus_pp.npz:default`.
  - `dataset_9task_plus_pp` = 5task + sib.
  - `dataset_5task_plus_pp` = 4task + cfd (`:default`).
  - Each part is built with `build_dataset.py --extra chunk prefix proprio` and its `--interventions` / `--corrections` / `--nearmiss-review` labels.
- **Sim detector:** `output/detector/sim5_final/seeds54_56` and `seeds57_59`:

      train_detector.py --data data/dataset_9task216_plus_pp.npz --split loto --drop-kinds wrong_object knock \
        --tasks CannedFoodInBinTask CannedFoodInBinTask_default MustardInLeftBinTask MustardInRightBinTask SauceBottlesCrateTask \
        --features h dh act hid x dx elapsed chunk prefix --ensemble 5 --anchor intervention --target interval --sigma 0.5 \
        --ks 0.5 0.75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 --seeds 54 55 56   (and 57 58 59)

- **Real labels:**
  - `cup_labels.py` makes `labels/cup_in_plate_plates_farther_apart_full.json`.
  - `real_nearmiss.py` makes the `_nonear` copy.
  - `build_real_dataset.py data/real labels/cup_in_plate_plates_farther_apart_full_nonear.json --out data/real_cup3_nonear.npz`
    gives 287 episodes and 7061 rows.
- **Real detector:** `output/detector/real_cup3/nonear_ks` and `nonear_ks_s2`:

      train_detector.py --data data/real_cup3_nonear.npz --split episodes --ensemble 5 --anchor intervention \
        --target interval --sigma 0.5 --ks 0.5 0.75 1 1.25 1.5 1.75 2 2.25 2.5 2.75 3 --seeds 42 43 44   (and 45 46 47)

- **Figures:** `plot_sim_results.py`, `plot_real_metrics.py` and `plot_real_paper_paths.py`, with the commands in their docstrings.
