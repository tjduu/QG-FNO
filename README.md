# QG-FNO

Online deterministic and stochastic neural closures for a two-layer
quasi-geostrophic model. The repository contains the original CNN closure,
Equinox Fourier neural operator (FNO) variants, online training pipelines, and
the matched weather/failure-atlas evaluation used in the project report.

## Repository layout

```text
qg_closure/   QG solver, closures, training utilities, and diagnostics
scripts/      Python entry points for data, training, evaluation, and figures
tests/        Fast unit and integration tests
workflows/    Reproducible shell launchers for server runs
docs/         Detailed experiment notes and recorded configurations
```

Generated data, checkpoints, logs, and figures are intentionally excluded from
Git.

## Installation

Create and activate a Python environment, then install the project from the
repository root:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

FNO experiments require the pinned Equinox and Optax versions listed in
`requirements.txt`.

## Data

The workflows consume existing training and validation arrays; they do not
regenerate or overwrite them. Pass a directory with this structure:

```text
data_32bit/
└── nx1024/
    ├── m.pkl
    ├── training_data.npy
    └── validation_data.npy
```

The original `data/` layout is also supported. Large arrays should remain on
the server and are ignored by Git.

## Recommended workflow

Run commands from the repository root. First validate the environment, data,
JAX backend, differentiable QG rollout, and short training/evaluation path:

```bash
bash workflows/run_quick_test.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-quick-runs"
```

The quick test reports stage and total wall time and writes into a new
timestamped directory.

### CNN baselines

```bash
# Deterministic CNN: nine-stage online curriculum and 30-day forecasts
bash workflows/run_deterministic_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_weather_new"

# Stochastic CNN: four training members and 20 forecast members
bash workflows/run_stochastic_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/stochastic_weather_new"
```

### Recommended FNO pair

The final deterministic/stochastic comparison uses the four-block,
16-mode, width-24 FP32 FNO.

```bash
bash workflows/run_deterministic_fno_m16w24_fp32_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/deterministic_fno_m16w24_fp32_weather_new" \
  --gpus 0,1

bash workflows/run_stochastic_fno_m16w24_fp32_weather.sh \
  --data-dir "$PWD/data_32bit" \
  --workspace "$HOME/qg-runs/stochastic_fno_m16w24_fp32_weather_new" \
  --gpus 0,1
```

`--gpu 0` selects one GPU. `--gpus 0,1` enables synchronous two-GPU data
parallelism while preserving the global batch size and objective.

## Evaluation

The failure atlas reuses frozen checkpoints and performs no retraining:

```bash
bash workflows/run_deterministic_failure_atlas.sh \
  --data-dir "$PWD/data_32bit" \
  --model cnn cnn deterministic \
    "$HOME/qg-runs/deterministic_weather_new" \
  --model fno_fp32 fno deterministic_fno_m16w24_fp32 \
    "$HOME/qg-runs/deterministic_fno_m16w24_fp32_weather_new" \
  --output-dir "$HOME/qg-runs/deterministic_failure_atlas_90d" \
  --gpus 0,1
```

For stochastic CNN/FNO ensembles, use
`workflows/run_stochastic_failure_atlas.sh`. For the matched deterministic
input-noise ensemble experiment, use
`workflows/run_deterministic_ensemble_failure_atlas.sh`.

Generate the five report figures from completed evaluation folders:

```bash
bash workflows/run_generate_5_figures.sh \
  --deterministic-atlas "$HOME/qg-runs/deterministic_failure_atlas_90d" \
  --matched-atlas "$HOME/qg-runs/matched_input_noise_ensemble_atlas_90d" \
  --weather-evaluation "$HOME/qg-runs/weather_evaluation" \
  --output-dir "$HOME/qg-runs/5_figures"
```

## Precision defaults

- QG physical fields and FFT inputs use `float32`.
- Spectral states and weights use `complex64`.
- CNN and mixed-precision FNO pointwise layers use BF16 compute with FP32
  parameters unless the model variant ends in `_fp32`.
- Neural closure outputs are cast to FP32 before re-entering the QG solver.

Set `QG_ENABLE_X64=1 QG_MIXED_PRECISION=0` only for an explicit full-precision
reference run.

## Documentation

- [Workflow launcher reference](workflows/README.md)
- [Experiment configurations and recorded trials](docs/EXPERIMENTS.md)

Run `pytest -q` for the local test suite. Full weather training is intended for
the GPU server and is not part of the unit tests.
