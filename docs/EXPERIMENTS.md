# Experiment configurations and recorded trials

This document preserves the detailed server commands, model configurations,
and recorded results developed during the project. For a short project entry
point, see the root [`README.md`](../README.md). All shell launchers now live in
[`workflows/`](../workflows/).

## Fast weather-training precision

The default runtime is configured for accelerator training:

- QG dynamics and FFTs use `float32`/`complex64`.
- Keras variables and optimizer state remain `float32`.
- Neural layers compute in `bfloat16` and cast their closure output back to
  `float32` before it enters the QG solver.

Use the original full-precision configuration for reference runs:

```bash
QG_ENABLE_X64=1 QG_MIXED_PRECISION=0 python scripts/train.py
```

To disable neural mixed precision while retaining the faster 32-bit QG
solver:

```bash
QG_MIXED_PRECISION=0 python scripts/train.py
```

`QG_LOG_EVERY` controls how often training synchronizes a loss value for
logging; it defaults to every 50 optimizer steps.

## Standard FNO experiments

Two Equinox FNO variants use the same data, online QG rollout, nine training
windows, stochastic ensemble sizes, forecast artifacts, and scoring code as
the CNN variants:

```bash
python -m pip install equinox==0.12.2 optax==0.2.5

bash workflows/run_deterministic_fno_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_fno_weather_new"

# Controlled second FNO trial: the standard Fourier and pointwise branches
# are unchanged, with one zero-initialized periodic 3x3 branch added per block.
bash workflows/run_deterministic_fno_local_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_fno_local_weather_new"

# Controlled third FNO trial: broader spectral coverage, closely matched to
# the CNN parameter count, without the local 3x3 branch.
bash workflows/run_deterministic_fno_m28w7_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_fno_m28w7_weather_new" \
  --gpus 0,1

# Matched large-model comparison: more retained scales (32 modes).
bash workflows/run_deterministic_fno_m32w12_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_fno_m32w12_weather_new" \
  --gpu 0

# Matched large-model comparison: more channel capacity (width 24).
bash workflows/run_deterministic_fno_m16w24_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_fno_m16w24_weather_new" \
  --gpu 0

# Precision-only ablation of m16w24: all neural pointwise operations use
# FP32 while the QG solver and FFTs remain FP32/complex64.
bash workflows/run_deterministic_fno_m16w24_fp32_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_fno_m16w24_fp32_weather_new" \
  --gpu 0

bash workflows/run_stochastic_fno_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/stochastic_fno_weather_new"

# Width-24 stochastic FNO, architecture-matched to deterministic m16w24 and
# training-protocol-matched to the stochastic CNN.
bash workflows/run_stochastic_fno_m16w24_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/stochastic_fno_m16w24_weather_new" \
  --gpus 0,1

# Recommended stochastic FNO trial: same width-24 architecture and stochastic
# protocol, with FP32 pointwise compute to match the deterministic FP32 trial.
bash workflows/run_stochastic_fno_m16w24_fp32_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/stochastic_fno_m16w24_fp32_weather_new" \
  --gpus 0,1
```

The fair baseline is a standard four-block FNO with width 12, 16 retained
modes in each direction, and the textbook learned 1x1 residual. It has about
0.59 million real parameters, compared with about 0.62 million in the CNN.
There are no coordinate channels and no custom spatial convolution. FFTs and
spectral multiplication stay in `float32`/`complex64`; only real pointwise
maps use mixed-bfloat16 compute. FNO checkpoints use `.eqx` files and include
`model_config.json`, while forecast arrays have exactly the existing format.

The launchers first run a model/data preflight and a one-batch 360-step memory
probe. Add `--skip-memory-probe` only after the same configuration has already
passed on the target GPU.

The controlled follow-up keeps the spectral and 1x1 paths unchanged and adds
one FP32 periodic 3x3 branch per Fourier block. The added kernels start at
zero, so the initial forward map is exactly the standard FNO; training can
then learn local spatial corrections. It has 596,198 real parameters. The
separate `deterministic_fno_local` variant and workspace preserve the standard
FNO as the baseline.

The third deterministic trial remains a standard FNO but reallocates capacity
to 28 retained modes in each direction with width 7. It retains four Fourier
blocks, projection width 32, the pointwise 1x1 residual, and no coordinate or
local-convolution branch. It has 615,223 real parameters, within 1.3% of the
623,256-parameter CNN. The separate `deterministic_fno_m28w7` variant and
workspace preserve both earlier FNO trials.

FNO launchers accept `--gpus 0,1` for synchronous two-GPU data parallelism.
The global training batch remains four: each GPU advances two independent QG
trajectories, gradients are averaged, and one identical optimizer update is
applied on both devices. Weather evaluation assigns a different initial
condition to each GPU. `--gpu 0` retains the original single-GPU behavior.
The numerical objective and global batch size are unchanged, but wall-time
speedup will be less than exactly 2x because gradient synchronization,
compilation, data loading, checkpointing, and scoring remain shared overheads.

### Recorded deterministic FNO trials

The first standard-FNO trial used commit `b07c91b`, 590,966 parameters,
four blocks, width 12, 16x16 modes, a pointwise 1x1 residual, no coordinate
channels, and the unchanged nine-stage online curriculum. Training took
1,807 seconds on one RTX A6000. Its 30-day checkpoint was finite for all 50
weather cases and had day-30 mean L2 `1.5187885e-4`. The matched CNN result was
`1.0904165e-4`. The standard FNO was therefore 30.2% faster to train but had
39.3% higher day-30 error. Its two-hour checkpoint was unstable in 20 of 50
30-day forecasts. These results remain the frozen Trial 1 baseline for the
local-branch ablation.

The second local-branch trial used commit `3f62f1a`, 596,198 parameters, and
the same curriculum. Its 30-day checkpoint was finite for all 50 cases and
had day-30 mean L2 `1.8046685e-4`, 18.8% higher than Trial 1 and 65.5% higher
than the matched CNN. Its two-hour checkpoint was unstable in all 50 cases.
These results remain the frozen Trial 2 local-branch ablation. Trial 3 changes
only the standard-FNO mode/width allocation to 28 modes and width 7; all data,
online windows, solver precision, optimizer procedure, forecasts, and scores
remain unchanged.

The two large standard-FNO trials form a controlled capacity-allocation test.
`deterministic_fno_m32w12` retains 32 modes in each direction at width 12 and
has 2,360,438 real parameters. `deterministic_fno_m16w24` retains the original
16 modes at width 24 and has 2,362,634 real parameters. Both use four blocks,
projection width 32, the pointwise 1x1 residual, and no local branch. Their
parameter counts differ by only 2,196 (0.093%), so the comparison primarily
tests broader spectral coverage against wider channel mixing. The loss, data,
online curriculum, optimizer procedure, mixed precision, global batch size,
forecast cases, and scoring are identical to the preceding deterministic FNO
trials.

The `deterministic_fno_m16w24_fp32` trial is a precision-only ablation of
`deterministic_fno_m16w24`. It has the same 2,362,634 parameters, seed,
architecture, data, loss, optimizer procedure, curriculum, and evaluation.
Only the pointwise lift, residual maps, and projections change from BF16 to
FP32 compute. FFTs and the QG trajectory remain complex64/FP32, so this is not
an x64 reference run. The separate model name and workspace preserve the
original BF16 result.

The width-24 stochastic variant is the direct probabilistic counterpart of
`deterministic_fno_m16w24`. It adds two noise-input channels and therefore has
2,362,682 real parameters, only 48 more than the deterministic model. Its
stochastic protocol is unchanged from the CNN: four ensemble members train
the fair energy-score objective, the same nine online rollout windows are
used, and 20-member ensembles are generated for each of the same 50 weather
cases. Data, split, scalers, batch size, optimizer schedule, random-forcing
construction, QG solver, mixed precision, checkpoints, and daily scoring all
follow the existing shared pipeline. This leaves architecture as the main
intentional difference between stochastic CNN and stochastic FNO.

The recommended `stochastic_fno_m16w24_fp32` trial keeps that stochastic
protocol and the same 2,362,682 parameters, seed, noise inputs, loss,
curriculum, optimizer, data, and evaluation cases. It changes only the neural
pointwise calculations from BF16 to FP32. FFTs and the QG trajectory remain
complex64/FP32. This makes it the probabilistic counterpart of
`deterministic_fno_m16w24_fp32` and avoids mixing the stochastic comparison
with the earlier FNO precision question.

## A6000 quick test

Before a full training run, execute the isolated smoke-test pipeline on the
Linux server:

```bash
bash workflows/run_quick_test.sh --workspace /scratch/qg-run \
  --data-dir /scratch/qg-data
```

The data directory must contain `nx1024/m.pkl`, `training_data.npy`, and
`validation_data.npy`. The script checks the GPU/JAX backend, Fourier PV
inversion, a differentiable 12-step QG rollout, mixed-precision neural output,
four small optimizer updates, checkpoint loading, and two one-day ensemble
weather forecasts. Results are written to a new timestamped `quick_test_*`
directory and never overwrite full-run models. The console and log report
per-stage and total wall time, and `timings.tsv` stores the same durations for
later comparisons between FP32 and mixed-BF16 runs.

When `--data-dir` is omitted, the launcher prefers a complete
`data_32bit/nx1024` dataset beside the repository and falls back to
`data/nx1024`. It never generates or overwrites these source arrays.

For a CPU-only development smoke test, skip the GPU requirement with
`QG_REQUIRE_GPU=0`. This checks correctness only and is not a performance test.

## Full deterministic 30-day experiment

After the quick test passes, the complete optimized deterministic experiment
can be launched with one command in a persistent terminal session:

```bash
bash workflows/run_deterministic_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_weather_new"
```

The pipeline verifies the GPU and input arrays, removes all smoke-test limits,
trains the nine-window deterministic online curriculum, runs 50 independent
30-day forecasts for every checkpoint, validates all 450 forecast files, and
writes daily L2 scores. The run directory contains the exact configuration,
complete log, per-stage timings, checkpoints, forecasts, and scores. A partial
checkpoint curriculum is rejected because the current trainer cannot resume it
without changing the scientific training sequence.

## Full stochastic 30-day experiment

The matching optimized stochastic experiment preserves the paper's ensemble
structure: four members estimate the energy-score training objective and 20
members are used for weather evaluation. It uses the same nine training windows
and 30-day forecast configuration as the deterministic optimized run:

```bash
bash workflows/run_stochastic_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/stochastic_weather_new" \
  --deterministic-scores \
    "$HOME/qg-runs/deterministic_weather_new/scores/deterministic_l2_by_day.csv"
```

Before the full curriculum, the launcher runs one four-member training batch at
the maximum 360-step horizon to detect GPU memory problems early. It then trains
all stochastic checkpoints, generates 20-member ensembles for 50 independent
30-day weather cases, verifies finite outputs and noncollapsed ensemble spread,
computes the fair energy score, and optionally creates a matched deterministic
versus stochastic comparison table. Stochastic forecast arrays require roughly
9 GiB; the launcher requires at least 15 GiB of free workspace storage.

## Focused deterministic–stochastic weather evaluation

After both weather experiments finish, run the scale-and-training-horizon
evaluation without retraining either model:

```bash
bash workflows/run_pruned_weather_eval.sh \
  --data-dir "$PWD/data_32bit" \
  --deterministic-workspace "$HOME/qg-runs/deterministic_weather_new" \
  --stochastic-workspace "$HOME/qg-runs/stochastic_weather_new" \
  --output-dir "$HOME/qg-runs/weather_evaluation"
```

To evaluate the FNO pair with exactly the same calculations, add:

```bash
  --deterministic-model deterministic_fno \
  --stochastic-model stochastic_fno
```

For the architecture-matched width-24 pair, use complete width-24 workspaces
and replace those model names with:

```bash
  --deterministic-model deterministic_fno_m16w24 \
  --stochastic-model stochastic_fno_m16w24
```

For the recommended precision-controlled pair, use the FP32 workspaces and:

```bash
  --deterministic-model deterministic_fno_m16w24_fp32 \
  --stochastic-model stochastic_fno_m16w24_fp32
```

The first 25 contiguous weather cases select one training horizon separately
for the deterministic and stochastic models. The remaining 25 cases are used
for reporting. The fixed selection objective averages a dimensionless fair
energy score across large, intermediate, and near-cutoff Fourier bands over
forecast days 10–30. Layer and scale normalizations are calculated from the
selection truth only.

The evaluation produces three figures: scale-specific score versus lead time,
training-horizon saturation, and a scale-by-horizon improvement heatmap. CSV
files retain all case-level scores, bootstrap intervals, checkpoint selection,
and the selected-model comparison. `evaluation_manifest.json` records every
input, split, metric convention, and normalization. Because there is only one
truth trajectory per initial condition, the output evaluates forecast
distributions but deliberately does not claim conditional ensemble calibration.

## Deterministic failure atlas

The failure-atlas pipeline compares any set of frozen deterministic checkpoints
against an automatically included no-closure reference. It performs no
retraining and never writes into the supplied model workspaces. By default it
generates 50 independent 90-day forecasts, with initial conditions separated
by the full 90-day lead. Each `--model` entry gives an output ID, architecture
(`cnn` or `fno`), checkpoint variant, and completed training workspace:

```bash
bash workflows/run_deterministic_failure_atlas.sh \
  --data-dir "$PWD/data_32bit" \
  --model cnn cnn deterministic "$HOME/qg-runs/deterministic_weather_new" \
  --model standard_fno fno deterministic_fno "$HOME/qg-runs/deterministic_fno_weather_new" \
  --model local_fno fno deterministic_fno_local "$HOME/qg-runs/deterministic_fno_local_weather_new" \
  --model m28w7_fno fno deterministic_fno_m28w7 "$HOME/qg-runs/deterministic_fno_m28w7_weather_new" \
  --model m16w24_bf16_fno fno deterministic_fno_m16w24 "$HOME/qg-runs/deterministic_fno_m16w24_weather_new" \
  --model m16w24_fp32_fno fno deterministic_fno_m16w24_fp32 "$HOME/qg-runs/deterministic_fno_m16w24_fp32_weather_new" \
  --output-dir "$HOME/qg-runs/deterministic_failure_atlas_all_90d" \
  --gpus 0,1
```

Leave out any model whose training did not reach `l360`. For example, only add
`--model m32w12_fno fno deterministic_fno_m32w12 WORKSPACE` after that run has
a complete `model_l360.eqx` checkpoint and both scaler files. The launcher
checks every requested model before starting the expensive forecast stage.

The weather-break definition is the first of three consecutive daily outputs
with pattern correlation below 0.6 and climatology-normalized RMSE above 1.
Numerical failure is kept separate. Potential vorticity, streamfunction, and
velocity skill are resolved by layer and spatial scale. Per-wavenumber phase
coherence and power error show where spectral information is lost, while EKE,
PV variance, and near-cutoff energy diagnose physical drift after event-level
predictability is lost. Outputs include five figures, daily summaries,
case-level break horizons, wavenumber diagnostics, physical diagnostics, a
manifest, and a plain-language Markdown summary. Use `--skip-forecasts` to
rerun scoring after a completed forecast stage without regenerating arrays.

This is a forced, dissipative QG system, so “obeys physics” does not mean that
energy or PV variance must remain constant. The physical figure instead tests
whether each learned closure follows the truth's evolving total kinetic energy,
near-cutoff energy share, and layerwise PV variance. Zero on its log-ratio axis
means agreement with truth; +1 means ten times too much and -1 means ten times
too little. Numerical NaN/Inf failure remains a separate diagnostic.

### Stochastic CNN–FNO failure atlas

The ensemble-aware launcher applies the same 90-day, 50-case, `l360` atlas to
the stochastic CNN and stochastic FNO. It generates 20 matched members per
case and includes the no-closure control automatically:

```bash
bash workflows/run_stochastic_failure_atlas.sh \
  --data-dir "$PWD/data_32bit" \
  --model stochastic_cnn cnn stochastic \
    "$HOME/qg-runs/stochastic_weather_new" \
  --model stochastic_fno_fp32 fno stochastic_fno_m16w24_fp32 \
    "$HOME/qg-runs/stochastic_fno_m16w24_fp32_weather_new" \
  --output-dir "$HOME/qg-runs/stochastic_cnn_fno_failure_atlas_90d" \
  --lead-days 90 \
  --n-cases 50 \
  --checkpoint 360 \
  --ensemble-members 20 \
  --gpus 0,1
```

Weather correlation, normalized RMSE, and break horizons use the ensemble-mean
trajectory. Physical ratios do not use that smoothed field: energy, PV
variance, spectral power, and near-cutoff content are calculated for every
member and averaged within each forecast case before cases are summarized.
`probabilistic_skill.csv` and `06_probabilistic_skill.png` report the fair
finite-ensemble energy score, accuracy term, dispersion reward, and ensemble-
mean RMSE by spatial band. The 20-member raw forecasts require roughly 6–7 GiB
for the two stochastic models plus the no-closure control.

### Five report figures

Generate the five Section 4 figures from the completed deterministic atlas,
matched ensemble atlas, and focused 30-day evaluation:

```bash
bash workflows/run_generate_5_figures.sh \
  --deterministic-atlas "$HOME/qg-runs/deterministic_failure_atlas_90d" \
  --matched-atlas "$HOME/qg-runs/matched_input_noise_ensemble_atlas_90d" \
  --weather-evaluation "$HOME/qg-runs/weather_evaluation" \
  --output-dir "$HOME/qg-runs/5_figures"
```

The `5_figures` folder contains each figure as a vector PDF and 300-dpi PNG,
the exact plotting rows under `figure_data/`, and a README with captions and
comparison limits. The launcher verifies that the two 90-day atlases use the
same 50 initial states and the `l360` checkpoint before plotting.
