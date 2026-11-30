#!/usr/bin/env bash

# Train and evaluate the optimized deterministic online QG closure.
#
# The pipeline is intentionally self-contained for a long-running screen
# session. It validates inputs, records the exact configuration, trains all
# weather-window checkpoints, produces 30-day forecasts, validates every
# artifact, computes daily L2 forecast scores, and records wall-clock times.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
DATA_DIR="${QG_DATA_DIR:-}"
WORKSPACE_DIR="${QG_WORKSPACE_DIR:-$HOME/qg-runs/deterministic_weather_$TIMESTAMP}"
GPU_ID="${QG_GPU_ID:-0}"
SKIP_TRAINING=0

usage() {
    cat <<'EOF'
Usage: bash workflows/run_deterministic_weather.sh [options]

Options:
  --data-dir DIR       Data root containing nx1024/ (default: auto-detect)
  --workspace DIR      New run directory (default: ~/qg-runs/<timestamp>)
  --gpu ID             Physical GPU selected through CUDA_VISIBLE_DEVICES
  --skip-training      Use complete checkpoints already in WORKSPACE/models
  -h, --help           Show this help

Example:
  bash workflows/run_deterministic_weather.sh \
    --data-dir "$PWD/data_32bit" \
    --workspace "$HOME/qg-runs/deterministic_weather_new"
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir)
            DATA_DIR="$2"
            shift 2
            ;;
        --data-dir=*)
            DATA_DIR="${1#*=}"
            shift
            ;;
        -w|--workspace)
            WORKSPACE_DIR="$2"
            shift 2
            ;;
        --workspace=*)
            WORKSPACE_DIR="${1#*=}"
            shift
            ;;
        --gpu)
            GPU_ID="$2"
            shift 2
            ;;
        --gpu=*)
            GPU_ID="${1#*=}"
            shift
            ;;
        --skip-training)
            SKIP_TRAINING=1
            shift
            ;;
        -h|--help)
            usage
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

has_complete_dataset() {
    local root="$1/nx1024"
    [[ -r "$root/m.pkl" ]] \
        && [[ -r "$root/training_data.npy" ]] \
        && [[ -r "$root/validation_data.npy" ]]
}

if [[ -z "$DATA_DIR" ]]; then
    for candidate in "$REPO_ROOT/data_32bit" "$REPO_ROOT/data"; do
        if has_complete_dataset "$candidate"; then
            DATA_DIR="$candidate"
            break
        fi
    done
fi

if [[ -z "$DATA_DIR" ]] || ! has_complete_dataset "$DATA_DIR"; then
    echo "A complete dataset was not found." >&2
    echo "Expected nx1024/m.pkl, training_data.npy, and validation_data.npy." >&2
    echo "Pass the root directory with --data-dir." >&2
    exit 2
fi

if ! command -v python >/dev/null 2>&1; then
    echo "python was not found. Activate qg_env before starting the pipeline." >&2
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

if [[ -s "$LOG_FILE" ]]; then
    echo "Workspace already contains a pipeline log: $LOG_FILE" >&2
    echo "Use a new --workspace, or use --skip-training only after reviewing it." >&2
    if [[ "$SKIP_TRAINING" -ne 1 ]]; then
        exit 2
    fi
fi

exec > >(tee -a "$LOG_FILE") 2>&1

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export KERAS_BACKEND=jax
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

export QG_DATA_DIR="$DATA_DIR"
export QG_MODEL_DIR="$WORKSPACE_DIR/models"
export QG_FIGURE_DIR="$WORKSPACE_DIR/figures"
export QG_WINDOW_LENGTHS="1,12,24,48,96,144,216,288,360"
export QG_WEATHER_LEAD_STEPS=360
export QG_N_WEATHERS=50
export QG_N_SAMPLES=20
export QG_MODELS=deterministic
export QG_LOSS_FN=l2
export QG_ENABLE_X64=0
export QG_MIXED_PRECISION=1
export QG_LOG_EVERY="${QG_LOG_EVERY:-50}"

# A full run must never inherit the smoke-test workload limits.
unset QG_MAX_DATA_SNAPSHOTS QG_MAX_TRAIN_BATCHES QG_MAX_TEST_BATCHES
unset QG_TRAIN_SAMPLES QG_QUICK_WINDOWS QG_QUICK_TEST_DIR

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

echo "Deterministic online QG weather pipeline"
echo "Workspace: $WORKSPACE_DIR"
echo "Data: $QG_DATA_DIR"
echo "Selected physical GPU: $GPU_ID"
echo "Started: $(date --iso-8601=seconds)"

run_stage preflight "Preflight validation" \
    python -u scripts/preflight_deterministic_weather.py \
    --output "$WORKSPACE_DIR/configuration.json"

checkpoint_dir="$QG_MODEL_DIR/deterministic"
complete_checkpoints=1
for length in 1 12 24 48 96 144 216 288 360; do
    if [[ ! -f "$checkpoint_dir/nn_1_l${length}.keras" ]]; then
        complete_checkpoints=0
    fi
done

if [[ "$SKIP_TRAINING" -eq 1 ]]; then
    if [[ "$complete_checkpoints" -ne 1 ]]; then
        echo "--skip-training was requested, but one or more checkpoints are missing." >&2
        exit 2
    fi
    echo "Training skipped: all nine checkpoints are present."
else
    if [[ "$complete_checkpoints" -eq 1 ]]; then
        echo "All checkpoints already exist; refusing to overwrite them." >&2
        echo "Use --skip-training after verifying this workspace, or select a new workspace." >&2
        exit 2
    fi
    if find "$checkpoint_dir" -maxdepth 1 -name 'nn_1_l*.keras' \
        -print -quit 2>/dev/null | grep -q .; then
        echo "Only some checkpoints exist; automatic training resume is not supported." >&2
        echo "Select a fresh workspace so the curriculum starts consistently." >&2
        exit 2
    fi
    run_stage training "Full deterministic online training" \
        python -u scripts/train.py
fi

run_stage checkpoint_validation "Checkpoint and loss validation" \
    python -u scripts/validate_deterministic_weather.py --checkpoints-only

run_stage weather "Thirty-day deterministic weather forecasts" \
    python -u scripts/eval/weather_runs.py

run_stage forecast_validation "Forecast artifact validation" \
    python -u scripts/validate_deterministic_weather.py

run_stage scoring "Daily deterministic forecast scoring" \
    python -u scripts/eval/deterministic_weather_scores.py \
    --output "$WORKSPACE_DIR/scores/deterministic_l2_by_day.csv"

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
echo "Scores: $WORKSPACE_DIR/scores/deterministic_l2_by_day.csv"
