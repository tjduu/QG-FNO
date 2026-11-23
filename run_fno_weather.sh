#!/usr/bin/env bash

# Train and evaluate a standard Equinox FNO in the existing online QG pipeline.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
if [[ $# -lt 1 ]] || [[ "$1" != "deterministic" && "$1" != "stochastic" ]]; then
    echo "Usage: bash run_fno_weather.sh {deterministic|stochastic} [options]" >&2
    exit 2
fi
MODE="$1"
shift

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
FNO_FLAVOR="${QG_FNO_FLAVOR:-standard}"
case "$FNO_FLAVOR" in
    standard) VARIANT="${MODE}_fno" ;;
    m28w7)
        if [[ "$MODE" != "deterministic" ]]; then
            echo "The m28w7 trial is currently configured for deterministic training only." >&2
            exit 2
        fi
        VARIANT="deterministic_fno_m28w7"
        ;;
    m32w12)
        if [[ "$MODE" != "deterministic" ]]; then
            echo "The m32w12 trial is currently configured for deterministic training only." >&2
            exit 2
        fi
        VARIANT="deterministic_fno_m32w12"
        ;;
    m16w24)
        VARIANT="${MODE}_fno_m16w24"
        ;;
    m16w24fp32)
        if [[ "$MODE" != "deterministic" ]]; then
            echo "The m16w24fp32 trial is configured for deterministic training only." >&2
            exit 2
        fi
        VARIANT="deterministic_fno_m16w24_fp32"
        ;;
    local3x3)
        if [[ "$MODE" != "deterministic" ]]; then
            echo "The local3x3 trial is currently configured for deterministic training only." >&2
            exit 2
        fi
        VARIANT="deterministic_fno_local"
        ;;
    *) echo "Unknown QG_FNO_FLAVOR: $FNO_FLAVOR" >&2; exit 2 ;;
esac
LOSS_FN="l2"
if [[ "$MODE" == "stochastic" ]]; then
    LOSS_FN="energy"
fi
DATA_DIR="${QG_DATA_DIR:-}"
WORKSPACE_DIR="${QG_WORKSPACE_DIR:-$HOME/qg-runs/${VARIANT}_weather_$TIMESTAMP}"
GPU_IDS="${QG_GPU_IDS:-${QG_GPU_ID:-0}}"
SKIP_TRAINING=0
SKIP_MEMORY_PROBE=0

usage() {
    cat <<EOF
Usage: bash run_fno_weather.sh $MODE [options]

Options:
  --data-dir DIR       Data root containing nx1024/ (default: auto-detect)
  --workspace DIR      Run directory (default: ~/qg-runs/${VARIANT}_weather_TIMESTAMP)
  --gpu ID             One physical GPU (backward-compatible shorthand)
  --gpus IDS           Comma-separated physical GPUs, for example 0,1
  --skip-training      Use complete checkpoints already in WORKSPACE/models
  --skip-memory-probe  Skip the one-batch 360-step GPU memory test
  -h, --help           Show this help

Example:
  bash run_${VARIANT}_weather.sh \\
    --data-dir "\$PWD/data_32bit" \\
    --workspace "\$HOME/qg-runs/${VARIANT}_weather_new"
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --data-dir=*) DATA_DIR="${1#*=}"; shift ;;
        -w|--workspace) WORKSPACE_DIR="$2"; shift 2 ;;
        --workspace=*) WORKSPACE_DIR="${1#*=}"; shift ;;
        --gpu|--gpus) GPU_IDS="$2"; shift 2 ;;
        --gpu=*|--gpus=*) GPU_IDS="${1#*=}"; shift ;;
        --skip-training) SKIP_TRAINING=1; shift ;;
        --skip-memory-probe) SKIP_MEMORY_PROBE=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

has_complete_dataset() {
    local root="$1/nx1024"
    [[ -r "$root/m.pkl" ]] \
        && [[ -r "$root/training_data.npy" ]] \
        && [[ -r "$root/validation_data.npy" ]]
}

if [[ -z "$DATA_DIR" ]]; then
    for candidate in "$SCRIPT_DIR/data_32bit" "$SCRIPT_DIR/data"; do
        if has_complete_dataset "$candidate"; then
            DATA_DIR="$candidate"
            break
        fi
    done
fi
if [[ -z "$DATA_DIR" ]] || ! has_complete_dataset "$DATA_DIR"; then
    echo "A complete dataset was not found; pass --data-dir." >&2
    exit 2
fi
if ! command -v python >/dev/null 2>&1; then
    echo "python was not found. Activate qg_env first." >&2
    exit 2
fi
if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "nvidia-smi was not found; this full run requires the GPU server." >&2
    exit 2
fi

mkdir -p "$WORKSPACE_DIR/logs" "$WORKSPACE_DIR/models" \
    "$WORKSPACE_DIR/figures" "$WORKSPACE_DIR/scores"
LOG_FILE="$WORKSPACE_DIR/logs/pipeline.log"
TIMING_FILE="$WORKSPACE_DIR/timings.tsv"
if [[ -s "$LOG_FILE" ]] && [[ "$SKIP_TRAINING" -ne 1 ]]; then
    echo "Workspace already contains a pipeline log: $LOG_FILE" >&2
    echo "Choose a new workspace, or use --skip-training after reviewing it." >&2
    exit 2
fi
if [[ "$MODE" == "stochastic" ]]; then
    available_kb="$(df -Pk "$WORKSPACE_DIR" | awk 'NR==2 {print $4}')"
    required_kb=$((15 * 1024 * 1024))
    if [[ "$available_kb" -lt "$required_kb" ]]; then
        echo "At least 15 GiB of free workspace storage is required." >&2
        echo "Available: $((available_kb / 1024 / 1024)) GiB" >&2
        exit 2
    fi
fi

exec > >(tee -a "$LOG_FILE") 2>&1
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export KERAS_BACKEND=jax
export CUDA_VISIBLE_DEVICES="$GPU_IDS"
IFS=',' read -r -a QG_GPU_ARRAY <<< "$GPU_IDS"
if [[ "${#QG_GPU_ARRAY[@]}" -lt 1 ]]; then
    echo "At least one GPU ID is required." >&2
    exit 2
fi
for gpu in "${QG_GPU_ARRAY[@]}"; do
    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "Invalid GPU list '$GPU_IDS'; expected IDs such as 0 or 0,1." >&2
        exit 2
    fi
done
export QG_NUM_GPUS="${#QG_GPU_ARRAY[@]}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"
export QG_DATA_DIR="$DATA_DIR"
export QG_MODEL_DIR="$WORKSPACE_DIR/models"
export QG_FIGURE_DIR="$WORKSPACE_DIR/figures"
export QG_WINDOW_LENGTHS="1,12,24,48,96,144,216,288,360"
export QG_WEATHER_LEAD_STEPS=360
export QG_N_WEATHERS=50
export QG_N_SAMPLES=20
export QG_TRAIN_SAMPLES=4
export QG_MODELS="$VARIANT"
export QG_MODEL_VARIANT="$VARIANT"
export QG_MODEL_NAME="$VARIANT"
export QG_LOSS_FN="$LOSS_FN"
export QG_ENABLE_X64=0
if [[ "$FNO_FLAVOR" == "m16w24fp32" ]]; then
    export QG_MIXED_PRECISION=0
else
    export QG_MIXED_PRECISION=1
fi
export QG_LOG_EVERY="${QG_LOG_EVERY:-50}"
unset QG_MAX_DATA_SNAPSHOTS QG_MAX_TRAIN_BATCHES QG_MAX_TEST_BATCHES
unset QG_QUICK_WINDOWS QG_QUICK_TEST_DIR QG_ZERO_INIT_CLOSURE

format_seconds() {
    local total="$1"
    printf '%02d:%02d:%02d' \
        "$((total / 3600))" "$(((total % 3600) / 60))" "$((total % 60))"
}

declare -a TIMING_ROWS=()
run_stage() {
    local key="$1"
    local label="$2"
    shift 2
    local started elapsed
    echo
    echo "[$(date --iso-8601=seconds)] $label"
    started="$(date +%s)"
    "$@"
    elapsed="$(($(date +%s) - started))"
    TIMING_ROWS+=("$key\t$elapsed")
    echo "$label completed in $(format_seconds "$elapsed") (${elapsed}s)"
}
write_timings() {
    {
        printf 'stage\tseconds\n'
        printf '%b\n' "${TIMING_ROWS[@]}"
    } > "$TIMING_FILE"
}
trap write_timings EXIT

echo "Standard FNO online QG weather pipeline"
echo "Mode: $MODE"
echo "Variant: $VARIANT"
if [[ "$FNO_FLAVOR" == "local3x3" ]]; then
    echo "Architecture: width=12, modes=16x16, blocks=4, pointwise 1x1 + periodic 3x3 residual"
elif [[ "$FNO_FLAVOR" == "m28w7" ]]; then
    echo "Architecture: width=7, modes=28x28, blocks=4, pointwise 1x1 residual"
elif [[ "$FNO_FLAVOR" == "m32w12" ]]; then
    echo "Architecture: width=12, modes=32x32, blocks=4, pointwise 1x1 residual"
elif [[ "$FNO_FLAVOR" == "m16w24" ]]; then
    echo "Architecture: width=24, modes=16x16, blocks=4, pointwise 1x1 residual"
elif [[ "$FNO_FLAVOR" == "m16w24fp32" ]]; then
    echo "Architecture: width=24, modes=16x16, blocks=4, pointwise 1x1 residual"
    echo "Neural compute: FP32 (BF16 disabled); FFT/QG arithmetic: complex64/FP32"
else
    echo "Architecture: width=12, modes=16x16, blocks=4, pointwise 1x1 residual"
fi
echo "Workspace: $WORKSPACE_DIR"
echo "Data: $DATA_DIR"
echo "Selected physical GPU(s): $GPU_IDS"
echo "Data-parallel JAX devices: $QG_NUM_GPUS"

run_stage preflight "FNO and dataset preflight" \
    python -u scripts/preflight_fno_weather.py \
    --variant "$VARIANT" --output "$WORKSPACE_DIR/configuration.json"

checkpoint_dir="$QG_MODEL_DIR/$VARIANT"
complete_checkpoints=1
for length in 1 12 24 48 96 144 216 288 360; do
    if [[ ! -f "$checkpoint_dir/model_l${length}.eqx" ]]; then
        complete_checkpoints=0
    fi
done

if [[ "$SKIP_TRAINING" -eq 1 ]]; then
    if [[ "$complete_checkpoints" -ne 1 ]]; then
        echo "--skip-training requested, but one or more checkpoints are missing." >&2
        exit 2
    fi
    echo "Training skipped: all nine FNO checkpoints are present."
else
    if [[ "$complete_checkpoints" -eq 1 ]]; then
        echo "All checkpoints already exist; refusing to overwrite them." >&2
        exit 2
    fi
    if find "$checkpoint_dir" -maxdepth 1 -name 'model_l*.eqx' \
        -print -quit 2>/dev/null | grep -q .; then
        echo "Only some checkpoints exist; use a fresh workspace." >&2
        exit 2
    fi
    if [[ "$SKIP_MEMORY_PROBE" -ne 1 ]]; then
        probe_root="$WORKSPACE_DIR/memory_probe"
        mkdir -p "$probe_root/models" "$probe_root/figures"
        run_stage memory_probe "360-step FNO GPU memory probe" \
            env \
            QG_MODEL_DIR="$probe_root/models" \
            QG_FIGURE_DIR="$probe_root/figures" \
            QG_WINDOW_LENGTHS=360 \
            QG_MAX_DATA_SNAPSHOTS=7220 \
            QG_MAX_TRAIN_BATCHES=1 \
            QG_MAX_TEST_BATCHES=1 \
            QG_LOG_EVERY=1 \
            QG_ZERO_INIT_CLOSURE=1 \
            python -u scripts/train.py
    fi
    run_stage training "Full $MODE FNO online training" \
        python -u scripts/train.py
fi

run_stage checkpoint_validation "FNO checkpoint and loss validation" \
    python -u scripts/validate_fno_weather.py \
    --variant "$VARIANT" --checkpoints-only
run_stage weather "Thirty-day $MODE FNO weather forecasts" \
    python -u scripts/eval/weather_runs.py
run_stage forecast_validation "FNO forecast artifact validation" \
    python -u scripts/validate_fno_weather.py --variant "$VARIANT" \
    --stability-report "$WORKSPACE_DIR/scores/forecast_stability.csv"

if [[ "$MODE" == "deterministic" ]]; then
    SCORE_FILE="$WORKSPACE_DIR/scores/deterministic_fno_l2_by_day.csv"
    run_stage scoring "Daily deterministic FNO scoring" \
        python -u scripts/eval/deterministic_weather_scores.py --output "$SCORE_FILE"
else
    SCORE_FILE="$WORKSPACE_DIR/scores/stochastic_fno_energy_score_by_day.csv"
    run_stage scoring "Daily stochastic FNO scoring" \
        python -u scripts/eval/stochastic_weather_scores.py --output "$SCORE_FILE"
fi

TOTAL_SECONDS=0
for row in "${TIMING_ROWS[@]}"; do
    seconds="${row#*\\t}"
    TOTAL_SECONDS=$((TOTAL_SECONDS + seconds))
done
TIMING_ROWS+=("total\t$TOTAL_SECONDS")
write_timings
trap - EXIT

echo
echo "Pipeline PASS"
echo "Total time: $(format_seconds "$TOTAL_SECONDS")"
echo "Run directory: $WORKSPACE_DIR"
echo "Log: $LOG_FILE"
echo "Timings: $TIMING_FILE"
echo "Scores: $SCORE_FILE"
