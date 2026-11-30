#!/bin/bash

################################################################################
# QG Closure Pipeline
# Usage: bash workflows/run_pipeline.sh [--workspace DIR] [stage_start] [stage_end]
# Example: bash workflows/run_pipeline.sh --workspace /scratch/myrun 0 4  (run all)
################################################################################

set -e

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
WORKSPACE_DIR="${QG_WORKSPACE_DIR:-$PWD}"

POSITIONAL_ARGS=()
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
        -h|--help)
            echo "Usage: bash workflows/run_pipeline.sh [--workspace DIR] [stage_start] [stage_end]"
            echo ""
            echo "Options:"
            echo "  -w, --workspace DIR  Writable workspace for outputs (data/models/figures)"
            echo ""
            echo "Environment overrides:"
            echo "  QG_WORKSPACE_DIR     Same as --workspace"
            echo "  QG_DATA_DIR          Explicit data output directory"
            echo "  QG_MODEL_DIR         Explicit model output directory"
            echo "  QG_FIGURE_DIR        Explicit figure output directory"
            exit 0
            ;;
        *)
            POSITIONAL_ARGS+=("$1")
            shift
            ;;
    esac
done

set -- "${POSITIONAL_ARGS[@]}"

cd "$REPO_ROOT"

# Environment
# Make qg_closure importable (filesystem is read-only, so we use PYTHONPATH)
export PYTHONPATH="$REPO_ROOT:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1

export QG_DATA_DIR="${QG_DATA_DIR:-$WORKSPACE_DIR/data}"
export QG_MODEL_DIR="${QG_MODEL_DIR:-$WORKSPACE_DIR/models}"
export QG_FIGURE_DIR="${QG_FIGURE_DIR:-$WORKSPACE_DIR/figures}"
LOG_DIR="$WORKSPACE_DIR/logs"

mkdir -p "$QG_DATA_DIR" "$QG_MODEL_DIR" "$QG_FIGURE_DIR" "$LOG_DIR"

LOG_FILE="$LOG_DIR/pipeline_$(date '+%Y%m%d_%H%M%S').log"

# Function to log and print
log_msg() {
    echo "$1" | tee -a "$LOG_FILE"
}

# Install dependencies
log_msg "[$(date '+%H:%M:%S')] Installing dependencies..."
# pip install --upgrade pip 2>&1 | tee -a "$LOG_FILE"
# pip install -q numpy scipy matplotlib pandas cmocean natsort h5py tensorflow keras jax jaxlib 2>&1 | tee -a "$LOG_FILE"

# Make qg_closure importable (filesystem is read-only, so we use PYTHONPATH)
# PYTHONPATH points to the repository root so the package is importable.

# Stages
STAGE_START="${1:-0}"
STAGE_END="${2:-4}"

log_msg "[$(date '+%H:%M:%S')] Running stages $STAGE_START-$STAGE_END"
log_msg "  Workspace: $WORKSPACE_DIR"
log_msg "  Data: $QG_DATA_DIR"
log_msg "  Models: $QG_MODEL_DIR"
log_msg "  Figures: $QG_FIGURE_DIR"
log_msg "  Log: $LOG_FILE"
log_msg ""

OVERALL_START=$(date +%s)

# Declare associative arrays for timing
declare -A STAGE_TIMES
declare -A STAGE_NAMES

STAGE_NAMES[0]="Spinup"
STAGE_NAMES[1]="Data generation"
STAGE_NAMES[2]="Training"
STAGE_NAMES[3]="Evaluation"
STAGE_NAMES[4]="Figures"

for stage in $(seq "$STAGE_START" "$STAGE_END"); do
    STAGE_START_TIME=$(date +%s)
    log_msg "[$(date '+%H:%M:%S')] Stage $stage: ${STAGE_NAMES[$stage]}"
    
    case $stage in
        0) python -u scripts/data/spinup.py 2>&1 | tee -a "$LOG_FILE" ;;
        1) python -u scripts/data/generate_training_data.py 2>&1 | tee -a "$LOG_FILE" && python -u scripts/data/generate_validation_data.py 2>&1 | tee -a "$LOG_FILE" ;;
        2) QG_LOSS_FN=l2 python -u scripts/train.py 2>&1 | tee -a "$LOG_FILE" && log_msg "[$(date '+%H:%M:%S')] Stage 2: Training (energy)" && QG_LOSS_FN=energy python -u scripts/train.py 2>&1 | tee -a "$LOG_FILE" ;;
        3) python -u scripts/eval/long_runs.py 2>&1 | tee -a "$LOG_FILE" && python -u scripts/eval/spectrum_errors.py 2>&1 | tee -a "$LOG_FILE" && python -u scripts/eval/weather_runs.py 2>&1 | tee -a "$LOG_FILE" && python -u scripts/eval/energy_score_vs_time.py 2>&1 | tee -a "$LOG_FILE" ;;
        4) python -u scripts/figures/figure_1.py 2>&1 | tee -a "$LOG_FILE" \
           && python -u scripts/figures/figure_2.py 2>&1 | tee -a "$LOG_FILE" \
           && python -u scripts/figures/figure_3.py 2>&1 | tee -a "$LOG_FILE" \
           && python -u scripts/figures/figure_4.py 2>&1 | tee -a "$LOG_FILE" \
           && python -u scripts/figures/figure_5_and_6.py 2>&1 | tee -a "$LOG_FILE" \
           && python -u scripts/figures/figure_7.py 2>&1 | tee -a "$LOG_FILE" ;;
        *) log_msg "Unknown stage: $stage" && exit 1 ;;
    esac
    
    STAGE_END_TIME=$(date +%s)
    STAGE_ELAPSED=$((STAGE_END_TIME - STAGE_START_TIME))
    STAGE_TIMES[$stage]=$STAGE_ELAPSED
    log_msg "[$(date '+%H:%M:%S')] Stage $stage completed in $((STAGE_ELAPSED/60))m $((STAGE_ELAPSED%60))s"
    log_msg ""
done

OVERALL_ELAPSED=$(($(date +%s) - OVERALL_START))

# Print summary
log_msg "================================================================================"
log_msg "Pipeline Summary"
log_msg "================================================================================"
for stage in $(seq "$STAGE_START" "$STAGE_END"); do
    stage_mins=$((${STAGE_TIMES[$stage]}/60))
    stage_secs=$((${STAGE_TIMES[$stage]}%60))
    log_msg "Stage $stage (${STAGE_NAMES[$stage]}): ${stage_mins}m ${stage_secs}s"
done
log_msg "================================================================================"
log_msg "Total elapsed time: $((OVERALL_ELAPSED/3600))h $((($OVERALL_ELAPSED%3600)/60))m $((OVERALL_ELAPSED%60))s"
log_msg "Log file: $LOG_FILE"
log_msg ""

