# QG-FNO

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

## A6000 quick test

Before a full training run, execute the isolated smoke-test pipeline on the
Linux server:

```bash
bash run_quick_test.sh --workspace /scratch/qg-run \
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
bash run_deterministic_weather.sh \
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
bash run_stochastic_weather.sh \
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
bash run_pruned_weather_eval.sh \
  --data-dir "$PWD/data_32bit" \
  --deterministic-workspace "$HOME/qg-runs/deterministic_weather_new" \
  --stochastic-workspace "$HOME/qg-runs/stochastic_weather_new" \
  --output-dir "$HOME/qg-runs/weather_evaluation"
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
