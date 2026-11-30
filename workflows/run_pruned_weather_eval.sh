#!/usr/bin/env bash

# Focused scale-and-training-horizon evaluation for completed deterministic
# and stochastic weather workspaces. This script performs no training.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DATA_DIR="${QG_DATA_DIR:-}"
DETERMINISTIC_WORKSPACE=""
STOCHASTIC_WORKSPACE=""
OUTPUT_DIR=""
DETERMINISTIC_MODEL_NAME="deterministic"
STOCHASTIC_MODEL_NAME="stochastic"
SELECTION_CASES=25
BOOTSTRAP_SAMPLES=1000
BOOTSTRAP_BLOCK_SIZE=2

usage() {
    cat <<'EOF'
Usage: bash workflows/run_pruned_weather_eval.sh [options]

Required:
  --deterministic-workspace DIR  Completed deterministic weather workspace
  --stochastic-workspace DIR     Completed stochastic weather workspace

Options:
  --data-dir DIR          Data root containing nx1024/ (default: auto-detect)
  --output-dir DIR        Evaluation output (default: ~/qg-runs/weather_evaluation_TIMESTAMP)
  --deterministic-model NAME
                          Model directory name (default: deterministic)
  --stochastic-model NAME Model directory name (default: stochastic)
  --selection-cases N     First N cases used to select horizon (default: 25)
  --bootstrap-samples N   Block-bootstrap replicates (default: 1000)
  --bootstrap-block N     Adjacent cases per bootstrap block (default: 2)
  -h, --help              Show this help

Example:
  bash workflows/run_pruned_weather_eval.sh \
    --data-dir "$PWD/data_32bit" \
    --deterministic-workspace "$HOME/qg-runs/deterministic_weather_new" \
    --stochastic-workspace "$HOME/qg-runs/stochastic_weather_new" \
    --output-dir "$HOME/qg-runs/weather_evaluation"
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --data-dir=*) DATA_DIR="${1#*=}"; shift ;;
        --deterministic-workspace) DETERMINISTIC_WORKSPACE="$2"; shift 2 ;;
        --deterministic-workspace=*) DETERMINISTIC_WORKSPACE="${1#*=}"; shift ;;
        --stochastic-workspace) STOCHASTIC_WORKSPACE="$2"; shift 2 ;;
        --stochastic-workspace=*) STOCHASTIC_WORKSPACE="${1#*=}"; shift ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
        --deterministic-model) DETERMINISTIC_MODEL_NAME="$2"; shift 2 ;;
        --deterministic-model=*) DETERMINISTIC_MODEL_NAME="${1#*=}"; shift ;;
        --stochastic-model) STOCHASTIC_MODEL_NAME="$2"; shift 2 ;;
        --stochastic-model=*) STOCHASTIC_MODEL_NAME="${1#*=}"; shift ;;
        --selection-cases) SELECTION_CASES="$2"; shift 2 ;;
        --selection-cases=*) SELECTION_CASES="${1#*=}"; shift ;;
        --bootstrap-samples) BOOTSTRAP_SAMPLES="$2"; shift 2 ;;
        --bootstrap-samples=*) BOOTSTRAP_SAMPLES="${1#*=}"; shift ;;
        --bootstrap-block) BOOTSTRAP_BLOCK_SIZE="$2"; shift 2 ;;
        --bootstrap-block=*) BOOTSTRAP_BLOCK_SIZE="${1#*=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

has_reference_data() {
    [[ -r "$1/nx1024/m.pkl" ]] && [[ -r "$1/nx1024/validation_data.npy" ]]
}

if [[ -z "$DATA_DIR" ]]; then
    for candidate in "$REPO_ROOT/data_32bit" "$REPO_ROOT/data"; do
        if has_reference_data "$candidate"; then
            DATA_DIR="$candidate"
            break
        fi
    done
fi

if [[ -z "$DETERMINISTIC_WORKSPACE" ]] || [[ -z "$STOCHASTIC_WORKSPACE" ]]; then
    echo "Both completed weather workspaces are required." >&2
    usage >&2
    exit 2
fi
if [[ -z "$DATA_DIR" ]] || ! has_reference_data "$DATA_DIR"; then
    echo "Reference data not found; pass --data-dir containing nx1024/." >&2
    exit 2
fi
if [[ ! -d "$DETERMINISTIC_WORKSPACE" ]] || [[ ! -d "$STOCHASTIC_WORKSPACE" ]]; then
    echo "One or both weather workspaces do not exist." >&2
    exit 2
fi
if ! command -v python >/dev/null 2>&1; then
    echo "python was not found. Activate qg_env first." >&2
    exit 2
fi

if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$HOME/qg-runs/weather_evaluation_$(date '+%Y%m%d_%H%M%S')"
fi
if [[ -e "$OUTPUT_DIR" ]] && [[ -n "$(find "$OUTPUT_DIR" -mindepth 1 -maxdepth 1 -print -quit 2>/dev/null)" ]]; then
    echo "Output directory is not empty: $OUTPUT_DIR" >&2
    echo "Choose a new directory to keep the evaluation reproducible." >&2
    exit 2
fi

mkdir -p "$OUTPUT_DIR/logs"
LOG_FILE="$OUTPUT_DIR/logs/evaluation.log"
STARTED="$(date +%s)"
exec > >(tee -a "$LOG_FILE") 2>&1

cd "$REPO_ROOT"
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export KERAS_BACKEND=jax
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "Focused QG weather evaluation"
echo "Deterministic workspace: $DETERMINISTIC_WORKSPACE"
echo "Stochastic workspace: $STOCHASTIC_WORKSPACE"
echo "Deterministic model directory: $DETERMINISTIC_MODEL_NAME"
echo "Stochastic model directory: $STOCHASTIC_MODEL_NAME"
echo "Reference data: $DATA_DIR"
echo "Output: $OUTPUT_DIR"
echo "Started: $(date --iso-8601=seconds)"

python -u scripts/eval/pruned_weather_evaluation.py \
    --data-dir "$DATA_DIR" \
    --deterministic-workspace "$DETERMINISTIC_WORKSPACE" \
    --stochastic-workspace "$STOCHASTIC_WORKSPACE" \
    --deterministic-model-name "$DETERMINISTIC_MODEL_NAME" \
    --stochastic-model-name "$STOCHASTIC_MODEL_NAME" \
    --output-dir "$OUTPUT_DIR" \
    --selection-cases "$SELECTION_CASES" \
    --bootstrap-samples "$BOOTSTRAP_SAMPLES" \
    --bootstrap-block-size "$BOOTSTRAP_BLOCK_SIZE"

ELAPSED="$(($(date +%s) - STARTED))"
printf 'stage\tseconds\nevaluation\t%s\ntotal\t%s\n' "$ELAPSED" "$ELAPSED" \
    > "$OUTPUT_DIR/timings.tsv"

echo
echo "Evaluation PASS"
echo "Elapsed: ${ELAPSED}s"
echo "Figures: $OUTPUT_DIR/figures"
echo "CSVs: $OUTPUT_DIR/csv"
echo "Summary: $OUTPUT_DIR/evaluation_summary.md"
echo "Log: $LOG_FILE"
