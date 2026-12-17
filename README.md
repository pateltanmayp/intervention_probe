# discriminator_isaac

Failure-detector dataset and training on RoboLab with zero-shot pi0.5 (DROID joint-position).

## Setup

Requires an RTX GPU, `git-lfs`, `ffmpeg`, and [uv](https://docs.astral.sh/uv/). Tested on Ubuntu 24.04, RTX 5090, driver 580.178 (open).

```bash
source env.sh   # caches go to ./.cache; sets UV_NO_SYNC, EULA, JAX memory flags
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

Run RoboLab's Python with `.venv/bin/python`, not `uv run`: `uv run` re-syncs without the `isaac50` extra, which upgrades numpy to 2.x and breaks Isaac Sim 5.0 cameras.

Verify (Isaac Sim's shutdown hides pytest's exit code, so read the per-test lines):

```bash
cd third_party/RoboLab && .venv/bin/python -m pytest -v tests/
```

## Run

```bash
# Terminal 1: policy server (downloads the 12.4 GB checkpoint on first run)
XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 scripts/serve_policy.sh

# Terminal 2: stock RoboLab eval
source env.sh && cd third_party/RoboLab
.venv/bin/python policies/pi0_family/run.py --policy pi05 --task BananaInBowlTask \
    --num-envs 1 --num-runs 5 --headless --output-folder-name smoke_banana
```

Results go to `third_party/RoboLab/output/<folder>/`.

## Collect the dataset

```bash
setsid nohup scripts/collect_loop.sh > /dev/null 2>&1 &   # detached; survives logout
cat output/collect/status.txt                             # progress
touch output/collect/STOP                                 # stop after the current chunk
```

It starts `scripts/serve_features.sh` and runs `scripts/collect.py` in chunks of 15 episodes per task:
CannedFoodInBinTask and SauceBottlesCrateTask, each with its `specific` instruction (set `TASKS` in the script).
Starting poses get `--init-pose-noise 0.02`, and each chunk uses a new seed. Results go to
`third_party/RoboLab/output/collect/<task>_s<seed>/<task>/`. Per episode, alongside RoboLab's files:

- `features_<k>.npz`: policy features every 5 steps (3 Hz), from 6 noise samples per call
  (see `scripts/feature_server.py`).
- `stop_<k>.json`: written if the episode was ended early, 10 s after a failure the robot did not recover from.

## Train and evaluate the detector

```bash
# one row per 3 Hz policy call of every collected episode (any tasks); relabels with label_events.py,
# then applies labels/review_corrections.json (failure times fixed or excluded after visual review)
third_party/RoboLab/.venv/bin/python scripts/build_dataset.py --out data/dataset.npz
# optional image features: DINOv2-S embeddings of the policy's two camera views (cached per episode), then
third_party/RoboLab/.venv/bin/python scripts/image_features.py third_party/RoboLab/output/collect
third_party/RoboLab/.venv/bin/python scripts/build_dataset.py --extra chunk prefix proprio image --out data/dataset_img.npz
# leave-one-task-out MLP + gripper-gated power-law threshold; writes results.json, per_episode.csv, test_scores.npz
third_party/RoboLab/.venv/bin/python scripts/train_detector.py --data data/dataset.npz --out output/detector/<name> \
    --seeds 42 43 44 45 46
# time-to-failure regression (fixed 10 s cap), scored with regression metrics instead of accuracy / F1
third_party/RoboLab/.venv/bin/python scripts/train_detector.py --data data/dataset.npz --split episodes --target regression \
    --ttf-max 10 --balance --out output/detector/<name>
third_party/RoboLab/.venv/bin/python scripts/regression_metrics.py output/detector/<name> --data data/dataset.npz
```

Label episodes offline and render review videos:

```bash
third_party/RoboLab/.venv/bin/python scripts/label_events.py third_party/RoboLab/output/<folder>
source env.sh && third_party/RoboLab/.venv/bin/python scripts/render_events.py \
    third_party/RoboLab/output/<folder> --episodes BananaInBowlTask:0 --out output/review
```
