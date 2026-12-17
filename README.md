# discriminator_isaac

Failure-warning detector for pi0.5 (DROID joint-position), trained on the policy's own features: RoboLab simulation
(leave-one-task-out) and a real Franka cup-in-plate task (5-fold cross-validation over episodes).

## Setup

Requires an RTX GPU, `git-lfs`, `ffmpeg` and [uv](https://docs.astral.sh/uv/). Tested on Ubuntu 24.04, RTX 5090.

```bash
source env.sh   # caches go to ./.cache; EULA and JAX memory flags
mkdir -p third_party && cd third_party

# RoboLab (Isaac Sim 5.0 / Isaac Lab 2.2), assets via LFS (~6 GB)
GIT_LFS_SKIP_SMUDGE=1 git clone https://github.com/NVlabs/RoboLab.git
cd RoboLab && git checkout dc33838 && git lfs pull
uv venv --python 3.11
UV_HTTP_TIMEOUT=600 uv sync --extra isaac50
cd ..

# openpi server (RoboLab's fork) in its own env
git clone https://github.com/xuningy/openpi.git
cd openpi && git checkout aa64205 && GIT_LFS_SKIP_SMUDGE=1 uv sync && cd ..

# openpi client inside RoboLab's env
cd RoboLab && uv pip install -e ../openpi/packages/openpi-client
```

Run RoboLab's Python as `third_party/RoboLab/.venv/bin/python`, not `uv run` (which re-syncs without the `isaac50`
extra and breaks Isaac Sim's cameras). Smoke test: `XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 scripts/serve_policy.sh` in
one terminal, then in another `source env.sh && cd third_party/RoboLab && .venv/bin/python policies/pi0_family/run.py
--policy pi05 --task BananaInBowlTask --num-envs 1 --num-runs 5 --headless --output-folder-name smoke_banana`.

## Simulation results

```bash
scripts/build_sim_datasets.sh          # data/dataset_9task216.npz (151,574 policy calls, 2,319 episodes)
scripts/train_sim5_final.sh            # output/detector/sim5_final/seeds54_56, seeds57_59
third_party/RoboLab/.venv/bin/python scripts/plot_sim_results.py output/detector/sim5_final/seeds54_56 \
    output/detector/sim5_final/seeds57_59 --out output/figures/sim5_final
third_party/RoboLab/.venv/bin/python scripts/loto_task_table.py output/detector/sim5_final/seeds54_56 \
    output/detector/sim5_final/seeds57_59 --k 1 --out output/detector/sim5_final/task_table_k1.csv
```

Paper numbers (5 tasks, 926 episodes, ±1 s): accuracy 0.716 ± 0.009, F1 0.656 ± 0.012, never-alert 0.539.

The datasets are built from the collections in `third_party/RoboLab/output/` with the labels in `labels/`:

- `label_events.py` labels each episode from the simulator state (release, slip, knock, wrong_object; near misses
  are events recovered within 10 s).
- `review_corrections*.json`: blind visual review of every labelled failure (sheets from `intervention_sheets.py`;
  review records in `review_*.json`). Failure times are shifted or the episode excluded.
- `interventions_*.json`: intervention times from `intervention_labels.py`, e.g.
  `intervention_labels.py third_party/RoboLab/output/collect --corrections labels/review_corrections.json
  --out labels/interventions_4task.json`. The top-up files hold the episodes added when a collection was labelled
  together with its top-up (`collect` + `collect_topup`, `collect_cfd` + `collect_cfd_topup`).

Collections (`scripts/collect_loop.sh`, which runs `scripts/collect.py` against `scripts/serve_features.sh`;
specific instructions and `--init-pose-noise 0.02` unless noted):

| Folder | Settings |
|---|---|
| `collect` | `TASKS="CannedFoodInBinTask SauceBottlesCrateTask YogurtInBowlTask" TARGET=216`, then `TASKS=MustardInLeftBinTask TARGET=216` |
| `collect_cfd` | `SUB=collect_cfd INSTR=default TASKS=CannedFoodInBinTask TARGET=250` |
| `collect_sib` | `SUB=collect_sib TASK_DIRS="benchmark $PWD/tasks"`, tasks `MugInCrateTask MustardInGreyBinTask OrangeInBowlTask` and `MustardInRightBinTask` with `POSE="--init-pose-noise 0.05"` |
| `collect_topup` | `SUB=collect_topup SEED=100`, the four `collect` tasks |
| `collect_cfd_topup` | `SUB=collect_cfd_topup SEED=200 INSTR=default TASKS=CannedFoodInBinTask` |

## Real-robot results

Copy the recordings to `data/real/` (`cup_in_plate_plates_farther_apart_full/<episode>/`, and
`cup_in_plate_plates_farther_apart/` for the human check), then

```bash
scripts/reproduce_real.sh
```

It labels the episodes (`cup_labels.py`: failure = release over the wrong plate, intervention = start of the final
approach to it), leaves out the 31 near-miss successes (`real_nearmiss.py`), builds `data/real_cup3_nonear.npz`
(287 episodes), trains the two 3-seed runs, draws `output/figures/real_cup3_nonear/paper_*` and prints the per-seed
metrics and lead times (`real_lead_times.py`). Paper numbers (±1 s): accuracy 0.743, F1 0.751.

`human_check.py` samples 30 failures (10 real, 10 sim release, 10 sim slip) for labelling by hand and compares
those labels with the automatic ones (`labels/human_check/README.md`).

## Layout

- `scripts/`: collection, labelling, datasets, detector, figures (each script's docstring has its usage).
- `tasks/`: RoboLab task definitions for the sibling tasks.
- `labels/`: reviewed labels.
- `real_robot/`: policy server, recorder and study interface used on the Franka.
- `data/`, `output/`, `third_party/`: generated or downloaded, not tracked.
