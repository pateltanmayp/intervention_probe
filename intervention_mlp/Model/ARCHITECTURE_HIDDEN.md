# Hidden-state intervention discriminator — architecture

Parallel to the robot-state `MLP/` framework, but trained on VLA
`hidden_final` windows from DebounceV2 (`H` / `H_pool` / `H_flat`).

## Input

| Tensor | Shape | Role |
|---|---|---|
| `H` | `(N, 15, 10, 1024)` | Full final-layer hidden (T steps × K tokens × D) |
| `H_pool` | `(N, 15, 1024)` | Mean over tokens (fallback / ablation) |
| `H_flat` | `(N, 15360)` | Flattened `H_pool` |

Windowing matches the robot MLP: **5 s @ 3 Hz → 15 steps**, stride 1 s,
binary label = any human intervention in `[t, t+5]`.

Robot MLP input is only **120-D**. Hidden input is **~128× larger** even
after token pooling (`15 × 1024 = 15360`), and **~1280×** if flattened raw
(`15 × 10 × 1024 = 153600`). We therefore keep token structure and use a
much wider trunk than `[256, 128, 64]`.

## Model: `InterventionHiddenNet`

```
H  (B, T=15, K=10, D=1024)
        │
        ▼
 Linear(D → d_model) shared   # default d_model = 512
        │
        ▼
 (B, T, K, d_model)
        │
        ▼
 Token attention pool over K  # learned softmax weights per timestep
        │
        ▼
 (B, T, d_model)              # 15 × 512
        │
        ▼
 Flatten → (B, T · d_model)   # 7680-D
        │
        ▼
 Wide MLP trunk               # default [4096, 2048, 1024, 256]
   Linear → BN → GELU → Dropout
        │
        ▼
 Linear → 1 logit             # intervene vs not
```

### Why this shape

1. **Token pool, don’t flatten 10×1024** — the 10 tokens are not an
   independent time axis; pooling them (attention or mean) cuts dim by
   10× before the expensive first Linear and preserves VLA structure.
2. **Wide trunk** — first hidden width **4096** (vs 256 for robot MLP)
   so capacity scales with the 7680-D temporal embedding.
3. **Heavy regularization** — default dropout **0.5**, AdamW weight
   decay **1e-3**, train-only z-score on the projected features / flat
   input. ~3.7k windows; without this the wide net overfits immediately.
4. **Same decision head** — one logit + sigmoid; episode timing still
   uses first positive window end + threshold / k sweeps identical to
   `MLP/`.

### Default widths vs robot MLP

| | Robot `InterventionMLP` | Hidden `InterventionHiddenNet` |
|---|---|---|
| Effective in-dim | 120 | 7680 (after token pool + flatten) |
| Trunk | `[256, 128, 64]` | `[4096, 2048, 1024, 256]` |
| Dropout | 0.3 | 0.5 |
| ~params (order) | ~40k | ~40M |

### Ablations (CLI)

- `--arch structured` (default): token-attn pool + wide MLP on `H`
- `--arch flat`: wide MLP on `H_flat` (15360 → `[4096, 2048, 1024, 256]`)
- `--arch pool_flat`: mean tokens then same flat MLP on `H_pool` flattened

## Training protocol (same as robot framework)

- Episode-stratified split / leave-one-task-out
- BCEWithLogits + `pos_weight`
- Best-F1 threshold sweep for epoch metrics; early stop on **val F1**
- Max epochs default **20**
- Outputs under `experiments/HiddenMLP/debounceV2/`
