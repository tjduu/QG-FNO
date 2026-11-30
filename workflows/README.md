# Workflow launchers

Run these scripts from the repository root with `bash workflows/<name>.sh`.
Every launcher resolves the repository root from its own location, so it also
works when called through an absolute path or from a `screen` session.

## Validation and legacy pipeline

| Script | Purpose |
| --- | --- |
| `run_quick_test.sh` | Timed synthetic, training, forecast, and artifact smoke test |
| `run_pipeline.sh` | Original end-to-end data-generation/training/evaluation pipeline |

The legacy pipeline can generate data and is computationally expensive. The
weather launchers below consume existing arrays and do not regenerate them.

## Training and weather evaluation

| Script | Model |
| --- | --- |
| `run_deterministic_weather.sh` | Deterministic CNN |
| `run_stochastic_weather.sh` | Stochastic CNN |
| `run_deterministic_fno_weather.sh` | Standard deterministic FNO, m16w12 |
| `run_deterministic_fno_local_weather.sh` | Deterministic FNO with local 3x3 branch |
| `run_deterministic_fno_m28w7_weather.sh` | Deterministic FNO, m28w7 |
| `run_deterministic_fno_m32w12_weather.sh` | Deterministic FNO, m32w12 |
| `run_deterministic_fno_m16w24_weather.sh` | Deterministic FNO, m16w24 BF16 |
| `run_deterministic_fno_m16w24_fp32_weather.sh` | Deterministic FNO, m16w24 FP32 |
| `run_stochastic_fno_weather.sh` | Standard stochastic FNO, m16w12 |
| `run_stochastic_fno_m16w24_weather.sh` | Stochastic FNO, m16w24 BF16 |
| `run_stochastic_fno_m16w24_fp32_weather.sh` | Stochastic FNO, m16w24 FP32 |

The small model-specific files are intentional wrappers around
`run_fno_weather.sh`; they fix the model flavor while sharing one implementation.

## Evaluation and figures

| Script | Purpose |
| --- | --- |
| `run_pruned_weather_eval.sh` | Horizon-selected 30-day comparison |
| `run_deterministic_failure_atlas.sh` | Configurable deterministic or ensemble failure atlas |
| `run_deterministic_ensemble_failure_atlas.sh` | Deterministic input-noise ensemble atlas |
| `run_stochastic_failure_atlas.sh` | 20-member stochastic atlas |
| `run_generate_5_figures.sh` | Generate the five report figures from completed evaluations |
| `run_generate_readme_gifs.sh` | Render paired 90-day coarse QG and Standard FNO animations from saved atlas forecasts |

Use `-h` or `--help` on a launcher for its complete arguments. Detailed model
history, parameter counts, and server examples are retained in
[`docs/EXPERIMENTS.md`](../docs/EXPERIMENTS.md).
