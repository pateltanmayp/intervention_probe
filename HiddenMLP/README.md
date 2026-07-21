# HiddenMLP — single-frame soft-label (v1)

## Data

Built by `build_single_frame_soft_dataset.py` into
`DebounceV2Data_soft_label_1frame/`.

| Field | Shape | Meaning |
|---|---|---|
| `H` / `H_flat` | `(N, 1024)` | Mean-pooled `hidden_final` **one frame** |
| `H_tokens` | `(N, 10, 1024)` | Pre-pool tokens |
| `y` | `(N,)` float | Soft label `max_i exp(-(t-τ_i)²/(2σ²))`, default σ=1s |
| `meta.window_start_sec` | `(N,)` | Frame time (s); `window_sec=0` so pred time = frame time |

## Model (default `--arch single`)

```
H  (B, 1024)
  → Wide MLP [2048, 1024, 512, 256] + BN/GELU/Dropout(0.5)
  → 1 logit
```

Trained with BCEWithLogits on **soft** targets; F1/early-stop use hard cut `y≥0.5`.

## Run

```bash
# 1) Build data (already done if you followed the agent)
python HiddenMLP/build_single_frame_soft_dataset.py \
  --source-dir /home/clear/openpi/examples/libero/libero10v2debounce \
  --output-dir /home/clear/discriminator-test-jonas/DebounceV2Data_soft_label_1frame \
  --gaussian-sigma 1.0

# 2) Train + confusion matrices
cd /home/clear/discriminator-test-jonas/HiddenMLP
python train_eval_intervention_mlp.py --episode-cm-ks 0.5 1 2

# 3) Task-heldout
python task_heldout_generalization.py --ks 0.5 1 2
```
