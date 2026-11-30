# Configuration and reproduction map

Prepared for commit `cf3d3e9272f8de536fd5de9ac2229589cb284fec`.

## Scientific constants

The shared values live in `qg_closure/pipeline_config.py`:

| Setting | Code value | Meaning |
|---|---:|---|
| `FINE_RESOLUTION` | 1024 | Fine `nx=ny` |
| `COARSE_RESOLUTION` | 64 | Closure/coarse `nx=ny` |
| `COARSE_FACTOR` | 16 | Spatial truncation and fine-step sampling factor |
| `FINE_DT_SECONDS` | 450 | 15 min |
| `COARSE_DT_SECONDS` | 7200 | 2 h; obtained in scripts by multiplying fine `dt` by 16 |
| `COARSE_TIMESTEPS_PER_DAY` | 12 | Conversion for coarse lead times |
| `DATA_DURATION_YEARS` | 100 | Each major fine-data segment |
| `LONG_RUN_YEARS` | 100 | Climate evaluation duration |
| `LONG_RUN_SAMPLE_INTERVAL` | 360 | Save every 30 days |
| `LEAD_N` | 360 | 30-day weather horizon |
| `N_WEATHERS` | 50 | Forecast initial conditions |
| `N_SAMPLES` | 20 | Evaluation ensemble size |
| `RANDOM_SEED` | 1 | Default evaluation seed |
| `U_1` | 0.025 m/s | Upper-layer imposed zonal flow |
| `L_X`, `L_Y` | 1e6 m | Periodic domain dimensions |
| `BETA` | 1e-11 s^-1 m^-1 | Beta-plane gradient |
| `GAMMA` | 7e-8 s^-1 | Bottom-friction rate |
| `H_1`, `H_2` | 500 m, 5000 m | Layer depths |
| Grid default `r_d` | 15000 m | First deformation radius; not repeated in `pipeline_config.py` |

## Curriculum windows

`WINDOW_LENGTHS` contains 29 values:

- `1` step = 2 h;
- `12, 24, 48, 96, ...` steps for selected 1-100 day windows;
- the largest value is `1200` steps = 100 d.

Convert using `days = length / 12` and `hours = 2 * length`. Do not confuse this training horizon with the 30-day forecast horizon or the 100-year climate run.

## Closure variants

`qg_closure/ml/closures.py` defines intended metadata, while `scripts/train.py` contains the active construction:

| Variant | NN input | Training score | Train ensemble |
|---|---|---|---:|
| no closure | none | none | none |
| deterministic | 2 state channels | `online_l2` | 1 |
| stochastic | 2 state + 2 noise channels | `online_energy_score` | 4 |

The evaluation ensemble for the stochastic model is 20, not 4.

## Paths and outputs

`qg_closure/config.py` reads:

- `QG_DATA_DIR`
- `QG_MODEL_DIR`
- `QG_FIGURE_DIR`

`run_pipeline.sh --workspace DIR` sets them to `DIR/data`, `DIR/models`, and `DIR/figures`. Prefer explicit environment paths or `--workspace` for reproducibility.

Important artifacts include:

- `data/nx1024/m.pkl`, `training_data.npy`, `validation_data.npy`;
- `models/{deterministic,stochastic}/nn_1_l<L>.keras`;
- `Xscaler.pkl`, `Mscaler.pkl`, and currently unused `Rscaler.pkl`;
- weather directories `weather_runs_l<L>/`;
- climate directories `long_run_100yr_l<L>/`;
- `data/scores_pnas.pkl` and `data/specs_val.pkl`.

## Pipeline stages

The executable shell script uses:

0. 100-year fine-model spin-up;
1. training and validation data generation;
2. deterministic training via source-text replacement, then normal stochastic training;
3. long runs, spectra, weather ensembles, and forecast scores;
4. figures 1-7.

The full workflow is extremely expensive: 1024-grid, float64 JAX integrations over centuries plus 29-phase differentiable training for two models. Use reduced settings only for smoke tests, and clearly distinguish them from paper reproduction.

## Implementation caveats to verify before reproduction

- `config.py` labels `Path(__file__).parent` as the repository root, but that path is the package directory. Without environment overrides, outputs go under `qg_closure/qg_closure/{data,models,figures}`, not necessarily where the README suggests.
- `run_pipeline.sh` hard-codes `/workspace/git` into `PYTHONPATH`; outside that container, installing the package or setting `PYTHONPATH` to the actual checkout is safer.
- The shell script always installs dependencies, even when starting at a later stage. It installs TensorFlow because `training.py` uses `tf.data`, although TensorFlow is absent from `requirements.txt` and `pyproject.toml`.
- Deterministic training is invoked by reading `scripts/train.py` and replacing the literal `loss_fn = 'energy'` in memory. This is brittle if that exact line changes.
- `generate_validation_data.py::run_spinup` returns a spun-up field, but `run_trajectory` reconstructs its state from the module-level `qh`; the assigned `qh_after_spinup` is not passed into it. Inspect and correct this if an independent validation spin-up is scientifically required.
- `Rscaler`, `nn_2`, `Rh`, and `aux_func` are scaffolding for an auxiliary closure but are unused in the reported state-only experiments.
- There is no automated test suite in this checkout. Validate small invariants (shapes, finite values, step/time conversion, zero mode, filtering, deterministic repeatability, stochastic member diversity) before committing major compute.
- Package metadata explicitly lists only `qg_closure` under setuptools; verify subpackage installation in the target environment rather than assuming an editable or wheel install exposes `core`, `ml`, and `analysis` correctly.

## Minimal verification ladder

1. Import `qg_closure`, JAX, Keras with JAX backend, TensorFlow, and plotting dependencies.
2. Construct a small grid and verify `qh -> ph -> qh` away from the zero mode.
3. Run a few unparameterized steps and confirm shapes and finite values.
4. Build deterministic and stochastic JamesNet instances; confirm two output channels and periodic-size preservation.
5. Confirm deterministic repeated calls agree and stochastic calls with different keys differ.
6. Run one tiny multistep gradient update with reduced grid/window/data.
7. Only then schedule the full data, training, weather, and climate pipeline on suitable HPC/GPU resources.
