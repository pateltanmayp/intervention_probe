# intervention_probe

Code for training **intervention discriminators** on LIBERO debounce rollouts:
predict whether / when a human should intervene, from either **robot proprioception**
or **VLA hidden states**.

Legacy VLM / motion-heuristic scripts also live at the repo root (`experiment_libero10.py`,
`vlm_client.py`, …); the MLP probe framework is under **`intervention_mlp/`**.

---

## Layout

```
discriminator-test-jonas/
├── intervention_mlp/          # MLP intervention probe (this framework)
│   ├── Utility/               # datasets, overlays, annotation analysis
│   └── Model/                 # robot-state MLP + hidden-state MLP + train/eval
├── datasets/                  # small robot-state .pt bundles (git-tracked)
├── DebounceV2Data_* /         # large hidden-state bundles (gitignored; build locally)
├── experiments/               # train outputs / plots (gitignored)
└── …
```

### `intervention_mlp/Utility/`

| Script | Role |
|---|---|
| `build_intervention_dataset.py` | Windowed robot (+ optional hidden) binary-label `.pt` |
| `build_single_frame_soft_dataset.py` | Single-frame 1024-D hidden + Gaussian soft labels |
| `generate_test_overlays.py` | Burn score / GT / PRED onto episode videos |
| `export_task_heldout_overlays.py` | Task-heldout TP/FP/FN/TN overlay export |
| `analyze_annotation_timing.py` | Augmented vs raw annotation timing plots |
| `features.py` | Hidden-feature load / z-score helpers |
| `online_calibration.py` | Streaming threshold calibrators + prequential runner |

### `intervention_mlp/Model/`

| Script | Role |
|---|---|
| `robot_mlp.py` | `InterventionMLP` + metrics (robot-state) |
| `hidden_mlp.py` | `InterventionHiddenNet` / flat 1024-D MLP |
| `train_eval_robot.py` | Train + confusion / F1 sweeps (robot) |
| `train_eval_hidden.py` | Train + confusion / F1 sweeps (hidden) |
| `task_heldout_robot.py` | Leave-one-task-out (robot) |
| `task_heldout_hidden.py` | Leave-one-task-out (hidden) |
| `run_hidden_online_calibrated.py` | Online (streaming) threshold calibration |
| `ARCHITECTURE_HIDDEN.md` | Hidden-net design notes |

---

## Paths you need

| Path | What |
|---|---|
| **Repo root** | `/home/clear/discriminator-test-jonas` (run commands from here) |
| **Raw rollouts (v1)** | e.g. `/home/clear/openpi/examples/libero/libero10Debounce` |
| **Raw rollouts (v2)** | `/home/clear/openpi/examples/libero/libero10v2debounce` |
| | Each run folder needs `log.json`, `timestamp_annotations.json`; hidden builds also need `hidden.npz` |
| **Robot `.pt`** | `datasets/libero10_debounce_fps3_win5s_15states_slide1s.pt` |
| **Hidden soft `.pt`** | `DebounceV2Data_soft_label_1frame/libero10v2_debounce_1frame_h1024_softgauss.pt` |
| **Outputs** | `experiments/MLP/…` and `experiments/HiddenMLP/…` |

Run all Python commands from the **repo root** so `intervention_mlp` imports resolve.

---

## Setup

```bash
cd /home/clear/discriminator-test-jonas
pip install -r requirements.txt   # torch, numpy, matplotlib, opencv-python, …
```

GPU is used automatically when CUDA is available (`--device cpu` to force CPU).

---

## Example: robot-state MLP

### 1) Build windowed dataset (optional if `datasets/*.pt` already exists)

```bash
python intervention_mlp/Utility/build_intervention_dataset.py \
  --source-dir /home/clear/openpi/examples/libero/libero10Debounce \
  --output-dir /home/clear/discriminator-test-jonas/datasets \
  --output-name libero10_debounce_fps3_win5s_15states_slide1s.pt
```

Defaults: 5 s windows @ 3 Hz (15 states), stride 1 s, binary labels.

### 2) Train + evaluate (confusion matrices, F1 vs threshold / k)

```bash
python intervention_mlp/Model/train_eval_robot.py \
  --data datasets/libero10_debounce_fps3_win5s_15states_slide1s.pt \
  --output-dir experiments/MLP/debounceV2/confusion \
  --episode-cm-ks 0.5 1 2 \
  --epochs 5
```

### 3) Task-heldout generalization

```bash
python intervention_mlp/Model/task_heldout_robot.py \
  --data datasets/libero10_debounce_fps3_win5s_15states_slide1s.pt \
  --output-dir experiments/MLP/debounceV2/task_heldout \
  --ks 0.5 1 2 \
  --epochs 5
```

### 4) Overlays (optional)

```bash
python intervention_mlp/Utility/generate_test_overlays.py \
  --data datasets/libero10_debounce_fps3_win5s_15states_slide1s.pt \
  --checkpoint experiments/MLP/debounceV2/confusion/intervention_mlp.pt \
  --splits experiments/MLP/debounceV2/confusion/splits.json \
  --output-dir experiments/MLP/test_overlays
```

---

## Example: hidden-state MLP (single-frame soft labels)

### 1) Build dataset from v2 debounce + `hidden.npz`

```bash
python intervention_mlp/Utility/build_single_frame_soft_dataset.py \
  --source-dir /home/clear/openpi/examples/libero/libero10v2debounce \
  --output-dir DebounceV2Data_soft_label_1frame \
  --gaussian-sigma 1.0
```

Produces `H`/`H_flat` shape `(N, 1024)` and soft labels  
`y(t) = max_i exp(-(t-τ_i)²/(2σ²))`.

### 2) Train + evaluate

```bash
python intervention_mlp/Model/train_eval_hidden.py \
  --episode-cm-ks 0.5 1 2 \
  --epochs 5
```

Defaults already point at `DebounceV2Data_soft_label_1frame/…softgauss.pt` and  
`experiments/HiddenMLP/debounceV2_1frame_soft/confusion`.

### 3) Task-heldout

```bash
python intervention_mlp/Model/task_heldout_hidden.py \
  --ks 0.5 1 2 \
  --epochs 5
```

---

## Training notes (current defaults)

- Episode-stratified splits (no window leakage across train/val/test)
- BCEWithLogits + `pos_weight`; soft labels use soft pos/neg mass
- Per-epoch metrics: **best-F1 threshold sweep**; early stop on **val F1**
- Robot MLP: input 120-D (15×8), trunk `[256, 128, 64]`, dropout 0.3  
- Hidden MLP (single-frame): input **1024-D**, trunk `[2048, 1024, 512, 256]`, dropout 0.5, AdamW wd `1e-3`
