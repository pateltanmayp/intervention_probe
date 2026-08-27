# `intervention_mlp`

See the **[repository README](../README.md)** for paths, setup, and full run examples.

```
intervention_mlp/
├── Utility/   # dataset builders, overlays, annotation timing
└── Model/     # robot MLP, hidden MLP, train/eval, task-heldout
```

Quick entry points (from repo root):

```bash
python intervention_mlp/Model/train_eval_robot.py --help
python intervention_mlp/Model/train_eval_hidden.py --help
python intervention_mlp/Model/run_hidden_val_calibrated.py --help
python intervention_mlp/Model/run_hidden_functional_cp.py --help
python intervention_mlp/Utility/build_single_frame_soft_dataset.py --help
```

**Val-calibrated held-out:** constant threshold swept on **validation only**,
then applied to held-out / test. Artifacts go under
`experiments/HiddenMLP/val_calibrated_1frame_soft/`, grouped by tolerance:

```
val_calibrated_1frame_soft/
  experiment_config.json
  tolerance_0.5s/   # task-heldout + CMs + F1 curves for k=±0.5s
  tolerance_1s/
  tolerance_2s/
  log/  random_split/
```

```bash
python intervention_mlp/Model/run_hidden_val_calibrated.py \
  --output-dir experiments/HiddenMLP/val_calibrated_1frame_soft \
  --ks 0.5 1 2 \
  --epochs 5
```

**3-frame causal context** (same protocol; input is ``3×1024`` flattened):

```bash
python intervention_mlp/Utility/build_single_frame_soft_dataset.py --context-frames 3
python intervention_mlp/Model/run_hidden_val_calibrated.py \
  --data DebounceV2Data_soft_label_3frame/libero10v2_debounce_3frame_h1024_softgauss.pt \
  --output-dir experiments/HiddenMLP/val_calibrated_3frame_soft \
  --ks 0.5 1 2 --epochs 5
```

**Binned time-varying thresholds** (n=2 → first/second half; thr per bin from val accuracy):

```bash
python intervention_mlp/Model/run_hidden_binned_threshold.py \
  --n-bins 2 \
  --output-dir experiments/HiddenMLP/binned_thr_2bins_1frame_soft \
  --ks 0.5 1 2 --epochs 5
```

**Online calibration:** the threshold **adapts as held-out episodes stream in**
instead of being frozen on validation. Evaluation is *prequential*
(test-then-train): at step ``i`` the calibrator commits to ``θ_i``, the episode
is scored, and only then is ground truth revealed — so ``θ_i`` depends only on
episodes ``1..i-1``. Each held-out task is one stream; every method is run over
many seeded arrival orders (mean ± std). γ / α_target / window are selected on
**validation half-streams only**.

Methods: `static` (frozen baseline), `ogd` (error-driven step whose sign depends
on the FP subtype — a *late* fire lowers θ), `aci` (adaptive conformal inference
on the false-alarm rate), `rolling` (re-sweep on a sliding buffer), plus an
`oracle` upper bound swept on the test stream itself.

```bash
python intervention_mlp/Model/run_hidden_online_calibrated.py \
  --output-dir experiments/HiddenMLP/online_calibrated_1frame_soft \
  --k 1.0 --epochs 5 --permutations 200
```

Score curves are cached to `score_curves.pt`, so re-running the calibration
study is instant; pass `--retrain` to refit the models.

Result at **k=±1s**, leave-one-task-out, 197 episodes, 200 arrival orders:

| method | accuracy | F1 | vs static | wins |
|---|---|---|---|---|
| static (frozen) | 0.5635 | 0.570 | — | — |
| ogd | 0.5808 ± 0.0145 | 0.606 | +0.0174 | 84.5% |
| aci | **0.5822 ± 0.0127** | 0.608 | +0.0187 | 88.0% |
| rolling | 0.5430 ± 0.0171 | 0.574 | −0.0205 | 10.5% |
| best constant θ (hindsight) | 0.6294 | 0.654 | +0.0660 | — |

Both online rules beat the frozen threshold in the large majority of arrival
orders, but a paired bootstrap over episodes puts the gain inside noise
(ACI p≈0.32, 95% CI [−0.017, +0.056]) — directionally consistent, not
significant at n=197. The gain correlates **+0.70** with per-task headroom, so
it comes from the folds where the validation threshold was miscalibrated.
`running_accuracy.png` separates the two mechanisms: OGD starts exactly at the
frozen threshold and climbs (real adaptation), while ACI is already ahead at
step 1 because its conformal quantile is a better *initialization*.

The stratified random-split control (39 episodes, no task shift) supports that
split: ACI keeps its edge (0.576 vs 0.539 static) while OGD's disappears
(0.525). Both `summary.json` blocks report it.

**Functional CP (SAFE-style):** time-varying ``δ_t`` from a one-sided CP band on
**successful validation** rollouts; ``α*`` chosen on validation (not test).
- SAFE metrics: α* maximizes val bal-acc
- Timing F1 bars (same layout as constant-threshold): α* maximizes val timing F1 per ``k``

```
functional_cp_1frame_soft/
  experiment_config.json
  task_heldout/              # Fig-9 + detect F1/acc bars @ bal-acc α*
  tolerance_0.5s/            # timing F1/acc per held-out task @ val α*
  tolerance_1s/
  tolerance_2s/
  random_split/
  log/
```

```bash
python intervention_mlp/Model/run_hidden_functional_cp.py \
  --output-dir experiments/HiddenMLP/functional_cp_1frame_soft \
  --epochs 5
```
