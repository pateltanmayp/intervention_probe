# Inference — intervention scoring from policy hidden states

Input: one policy hidden state (the 1024-D `hidden_final` token-mean vector).
Output: a single scalar in [0, 1] — the probability that a human should
intervene. Feature normalization is applied internally; feed the raw vector.

**This folder is self-contained.** It bundles the model (`all_task_model.pt`)
and the scorer inlines its architecture — copy the folder anywhere and it
runs with only `torch` and `numpy` installed; nothing is imported from the
rest of `intervention_mlp`. (Only retraining needs the full repo.)

## Quickstart

```python
# Standalone (copied folder on sys.path, or your cwd):
from intervention_scorer import InterventionScorer
# Inside this repo, equivalently:
# from intervention_mlp.Inference import InterventionScorer

scorer = InterventionScorer()      # loads all_task_model.pt next to the file
score = scorer.score(hidden)       # (1024,) numpy or torch -> float
fire  = scorer.predict(hidden)     # score >= calibrated threshold (0.94)
scores = scorer.score(batch)       # (N, 1024) -> np.ndarray of shape (N,)
```

CLI — score a `.npy` / `.pt` file holding one vector or a batch:

```bash
python intervention_scorer.py hidden.npy                  # standalone folder
python -m intervention_mlp.Inference hidden.npy           # inside the repo
python intervention_scorer.py hidden.npy --threshold 0.9 --device cpu
```

Both accept `--model` to point at a different artifact.

## The model

Same architecture and hyperparameters as the
`experiments/HiddenMLP/val_calibrated_1frame_soft` experiment — MLP
[2048, 1024, 512, 256] (BatchNorm + GELU + Dropout 0.5), AdamW lr 3e-4,
weight decay 1e-3, batch 256, 5 epochs, seed 42, 1-frame soft labels — but
trained on **all 10 tasks at once** (no task held out, no online
calibration). 31 episodes (spanning every task, stratified by
task x has-intervention) were held out as the validation set; weights are
selected by window-level validation F1 and the deployment threshold is swept
on the validation episodes' full score curves (first-crossing timing labels,
k=±1 s, F1 objective).

Headline validation numbers (all-task validation set, episode level, k=±1 s):

| best epoch | threshold | F1 | accuracy |
|---|---|---|---|
| 5 | 0.94 | **0.686** | **0.645** |

Per-epoch validation F1/accuracy: `val_metrics_per_epoch.png` (raw numbers in
`results.json → epoch_metrics`), both under
`experiments/HiddenMLP/all_task_inference/` in the repo.

Note: `scorer.threshold` (0.94) is the episode-timing threshold — cross it
once and the episode counts as an intervention call at that moment. The
artifact also stores `window_threshold` (0.8), the best window-level
threshold, if you need per-window classification instead.

## Files

| Path | Contents |
|---|---|
| `intervention_scorer.py` | `InterventionScorer` — self-contained Python API + CLI (architecture inlined) |
| `all_task_model.pt` | Bundled artifact: weights, feature mean/std, thresholds, config, episode splits |
| `train_all_task_model.py` | Training/calibration script (needs the full repo + dataset) |
| `../../experiments/HiddenMLP/all_task_inference/` | Experiment record: same artifact + `results.json` + `val_metrics_per_epoch.png` |

## Reproducing / retraining

```bash
python -m intervention_mlp.Inference.train_all_task_model            # defaults
python -m intervention_mlp.Inference.train_all_task_model --epochs 10 --output-dir <dir>
```

Training needs the dataset bundle
(`DebounceV2Data_soft_label_1frame/libero10v2_debounce_1frame_h1024_softgauss.pt`)
and its `_full_inference` cache. It writes the artifact both to the
experiment dir and to this folder (the bundled copy the scorer loads by
default).

## Streaming use

Score each incoming hidden state as it arrives and compare against
`scorer.threshold`; the first crossing is the intervention call. Batch
scoring of a whole episode's states gives the same result faster. Online
threshold calibration (ACI/OGD/rolling, as in the online experiments) is
intentionally **not** part of this pipeline yet — the threshold is static.
