# QG-FNO

QG-FNO builds on the [code](https://github.com/mtbrolly/qg_closure) accompanying
[Brolly (2026), *Stochasticity and probabilistic trajectory scoring are essential
for data-driven closures of chaotic systems*](https://doi.org/10.1073/pnas.2609143123).
It adds deterministic and stochastic Fourier neural operator (FNO) closures
for the two-layer quasi-geostrophic model and compares them with CNN closures
using the same online training and forecast evaluation pipeline.

## Repository layout

```text
qg_closure/   QG solver, closures, training utilities, and diagnostics
scripts/      Python entry points for data, training, evaluation, and figures
tests/        Fast unit and integration tests
workflows/    Reproducible shell launchers for server runs
docs/         Detailed experiment notes and recorded configurations
```

Large generated datasets, checkpoints, logs, and evaluation figures stay
outside Git. The README demo GIFs live in `docs/media/`.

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

## Bonus: 90-day QG forecast

| Coarse QG without closure | Coarse QG with Standard FNO |
| :---: | :---: |
| ![Upper-layer PV forecast without closure](docs/media/coarse.gif) | ![Upper-layer PV forecast with Standard FNO closure](docs/media/coarse_fno.gif) |

Daily upper-layer potential vorticity (PV) anomalies on the same $64\times64$
grid, from the same initial condition and with a fixed shared colour scale.
The FNO is deterministic ($m=16$, $W=12$), using the checkpoint trained
on 30-day rollouts. This is a selected example (case 1, zero-based).
The no-closure forecast met the upper-layer high-band weather-break criterion
on day 49. The FNO forecast had no joint weather break by day 90 in this case.

To regenerate the two forecasts and render two error animations against the
fine-grid reference mapped to the coarse grid, activate your QG environment and run
the following from the repository root. Rendering uses NumPy and Pillow
(10.1 or newer).

```bash
bash workflows/run_generate_readme_gifs.sh \
  --atlas-dir "$HOME/qg-runs/deterministic_failure_atlas_90d" \
  --data-dir "$PWD/data_32bit"
```

The forecast directory must include `forecast_manifest.json` and the raw
`forecasts/no_closure` and `forecasts/standard_fno` arrays. The script writes
the following files to `docs/media/`.

| GIF | Upper-layer PV field |
| --- | --- |
| `coarse.gif` | Coarse QG forecast |
| `coarse_fno.gif` | Coarse QG forecast with Standard FNO |
| `coarse_error.gif` | Coarse QG minus reference |
| `coarse_fno_error.gif` | Coarse QG with Standard FNO minus reference |

The two error animations use the same zero-centred colour scale. Red means
the forecast PV exceeds the reference and blue means it falls below. Omit
`--data-dir` to regenerate only the two forecast GIFs. Use `--case` and
`--output-dir` to save a different example separately.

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
