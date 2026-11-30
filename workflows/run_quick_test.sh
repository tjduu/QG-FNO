#!/usr/bin/env bash

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_DIR="${QG_WORKSPACE_DIR:-$PWD}"
DATA_DIR_OVERRIDE="${QG_DATA_DIR:-}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -w|--workspace)
            WORKSPACE_DIR="$2"
            shift 2
            ;;
        --workspace=*)
            WORKSPACE_DIR="${1#*=}"
            shift
            ;;
        --data-dir)
            DATA_DIR_OVERRIDE="$2"
            shift 2
            ;;
        --data-dir=*)
            DATA_DIR_OVERRIDE="${1#*=}"
            shift
            ;;
        -h|--help)
            echo "Usage: bash workflows/run_quick_test.sh [--workspace DIR] [--data-dir DIR]"
            echo ""
            echo "Runs synthetic checks, four tiny optimizer updates, and"
            echo "two one-day ensemble forecasts without touching full-run models."
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 2
            ;;
    esac
done

PYTHON_BIN="${PYTHON_BIN:-python}"
if ! command -v "$PYTHON_BIN" >/dev/null 2>&1; then
    echo "Python executable not found: $PYTHON_BIN" >&2
    exit 2
fi

has_complete_dataset() {
    local root="$1/nx1024"
    [[ -r "$root/m.pkl" ]] \
        && [[ -r "$root/training_data.npy" ]] \
        && [[ -r "$root/validation_data.npy" ]]
}

if [[ -z "$DATA_DIR_OVERRIDE" ]]; then
    # Prefer converted 32-bit arrays when a complete set exists beside the
    # repository. Fall back to the original generated data. Workspace-local
    # copies are also considered for cluster layouts that separate code/data.
    for candidate in \
        "$REPO_ROOT/data_32bit" \
        "$WORKSPACE_DIR/data_32bit" \
        "$REPO_ROOT/data" \
        "$WORKSPACE_DIR/data"; do
        if has_complete_dataset "$candidate"; then
            DATA_DIR_OVERRIDE="$candidate"
            break
        fi
    done
fi

if [[ -z "$DATA_DIR_OVERRIDE" ]]; then
    echo "No complete dataset was found automatically." >&2
    echo "Use --data-dir with a directory containing nx1024/m.pkl," >&2
    echo "training_data.npy, and validation_data.npy." >&2
    exit 2
fi

TIMESTAMP="$(date '+%Y%m%d_%H%M%S')"
QUICK_ROOT="${QG_QUICK_TEST_DIR:-$WORKSPACE_DIR/quick_test_$TIMESTAMP}"
LOG_DIR="$QUICK_ROOT/logs"
mkdir -p "$LOG_DIR" "$QUICK_ROOT/models" "$QUICK_ROOT/figures"
LOG_FILE="$LOG_DIR/quick_test.log"
TIMING_FILE="$QUICK_ROOT/timings.tsv"

exec > >(tee -a "$LOG_FILE") 2>&1

format_seconds() {
    local total="$1"
    printf '%02d:%02d:%02d' \
        "$((total / 3600))" "$(((total % 3600) / 60))" "$((total % 60))"
}

run_timed_stage() {
    local label="$1"
    shift
    local started
    local elapsed
    started="$(date +%s)"
    if "$@"; then
        elapsed="$(($(date +%s) - started))"
        LAST_STAGE_SECONDS="$elapsed"
        echo "$label time: $(format_seconds "$elapsed") (${elapsed}s)"
    else
        local status="$?"
        elapsed="$(($(date +%s) - started))"
        echo "$label FAILED after $(format_seconds "$elapsed") (${elapsed}s)" >&2
        return "$status"
    fi
}

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1
export QG_DATA_DIR="$DATA_DIR_OVERRIDE"
export QG_MODEL_DIR="$QUICK_ROOT/models"
export QG_FIGURE_DIR="$QUICK_ROOT/figures"

# Minimal real-data workload that still exercises online gradients, optimizer
# updates, checkpoint serialization, stochastic ensembles, and weather output.
export QG_WINDOW_LENGTHS="${QG_QUICK_WINDOWS:-1,12}"
export QG_MAX_DATA_SNAPSHOTS="${QG_MAX_DATA_SNAPSHOTS:-256}"
export QG_MAX_TRAIN_BATCHES="${QG_MAX_TRAIN_BATCHES:-2}"
export QG_MAX_TEST_BATCHES="${QG_MAX_TEST_BATCHES:-1}"
export QG_TRAIN_SAMPLES="${QG_TRAIN_SAMPLES:-2}"
export QG_WEATHER_LEAD_STEPS="${QG_WEATHER_LEAD_STEPS:-12}"
export QG_N_WEATHERS="${QG_N_WEATHERS:-2}"
export QG_N_SAMPLES="${QG_N_SAMPLES:-2}"
export QG_MODELS="${QG_MODELS:-no_closure,stochastic}"
export QG_LOSS_FN="energy"
export QG_LOG_EVERY="1"
export QG_REQUIRE_GPU="${QG_REQUIRE_GPU:-1}"
export QG_MIXED_PRECISION="${QG_MIXED_PRECISION:-1}"
export QG_ENABLE_X64="${QG_ENABLE_X64:-0}"
export XLA_PYTHON_CLIENT_PREALLOCATE="${XLA_PYTHON_CLIENT_PREALLOCATE:-false}"

echo "Quick-test workspace: $QUICK_ROOT"
echo "Data directory: $QG_DATA_DIR"
echo "Python: $PYTHON_BIN"
echo "Started: $(date --iso-8601=seconds 2>/dev/null || date)"
if command -v nvidia-smi >/dev/null 2>&1; then
    nvidia-smi --query-gpu=name,memory.total,driver_version \
        --format=csv,noheader
fi
OVERALL_START="$(date +%s)"

echo "[1/4] Synthetic QG, AD, JIT, and neural-precision checks"
run_timed_stage "Synthetic checks" "$PYTHON_BIN" -u scripts/smoke_test.py
SYNTHETIC_SECONDS="$LAST_STAGE_SECONDS"

TRAINING_DATA="$QG_DATA_DIR/nx1024/training_data.npy"
VALIDATION_DATA="$QG_DATA_DIR/nx1024/validation_data.npy"
MODEL_FILE="$QG_DATA_DIR/nx1024/m.pkl"
for required_file in "$TRAINING_DATA" "$VALIDATION_DATA" "$MODEL_FILE"; do
    if [[ ! -f "$required_file" ]]; then
        echo "Required real-data artifact is missing: $required_file" >&2
        echo "Synthetic checks passed, but the real-data smoke test cannot run." >&2
        exit 2
    fi
done

echo "[2/4] Two-window stochastic online micro-training"
run_timed_stage "Micro-training" "$PYTHON_BIN" -u scripts/train.py
TRAINING_SECONDS="$LAST_STAGE_SECONDS"

echo "[3/4] One-day no-closure and stochastic weather forecasts"
run_timed_stage "Weather evaluation" "$PYTHON_BIN" -u scripts/eval/weather_runs.py
WEATHER_SECONDS="$LAST_STAGE_SECONDS"

echo "[4/4] Artifact, shape, dtype, and finite-value validation"
run_timed_stage "Artifact validation" \
    "$PYTHON_BIN" -u scripts/validate_quick_outputs.py
VALIDATION_SECONDS="$LAST_STAGE_SECONDS"

TOTAL_SECONDS="$(($(date +%s) - OVERALL_START))"

{
    printf 'stage\tseconds\n'
    printf 'synthetic_checks\t%s\n' "$SYNTHETIC_SECONDS"
    printf 'micro_training\t%s\n' "$TRAINING_SECONDS"
    printf 'weather_evaluation\t%s\n' "$WEATHER_SECONDS"
    printf 'artifact_validation\t%s\n' "$VALIDATION_SECONDS"
    printf 'total\t%s\n' "$TOTAL_SECONDS"
} > "$TIMING_FILE"

echo "Timing summary"
echo "  Synthetic checks:   $(format_seconds "$SYNTHETIC_SECONDS")"
echo "  Micro-training:     $(format_seconds "$TRAINING_SECONDS")"
echo "  Weather evaluation: $(format_seconds "$WEATHER_SECONDS")"
echo "  Artifact validation: $(format_seconds "$VALIDATION_SECONDS")"
echo "  Total:               $(format_seconds "$TOTAL_SECONDS")"

echo "Quick test completed successfully."
echo "Artifacts: $QUICK_ROOT"
echo "Log: $LOG_FILE"
echo "Timings: $TIMING_FILE"
