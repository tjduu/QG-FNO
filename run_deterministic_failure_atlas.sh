#!/usr/bin/env bash
set -euo pipefail

# Read-only evaluation around four frozen deterministic checkpoints.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
DATA_DIR="${QG_DATA_DIR:-}"
CNN_WORKSPACE=""
STANDARD_FNO_WORKSPACE=""
M28W7_WORKSPACE=""
LOCAL_FNO_WORKSPACE=""
OUTPUT_DIR=""
GPU_IDS="${QG_GPU_IDS:-${QG_GPU_ID:-0}}"
LEAD_DAYS=90
N_CASES=50
CHECKPOINT=360
SKIP_FORECASTS=0

usage() {
    cat <<'EOF'
Usage: bash run_deterministic_failure_atlas.sh [options]

Required:
  --cnn-workspace DIR           Completed deterministic CNN workspace
  --standard-fno-workspace DIR  Completed standard-FNO workspace
  --m28w7-workspace DIR         Completed 28-mode width-7 FNO workspace
  --local-fno-workspace DIR     Completed local-branch FNO workspace

Options:
  --data-dir DIR       Data root containing nx1024/ (default: auto-detect)
  --output-dir DIR     Output directory (default: ~/qg-runs/deterministic_failure_atlas_TIMESTAMP)
  --gpus IDS           Comma-separated physical GPUs, for example 0,1
  --lead-days N        Independent forecast length in days (default: 90)
  --n-cases N          Number of independent cases (default: 50)
  --checkpoint N       Frozen training checkpoint (default: 360)
  --skip-forecasts     Score already completed forecasts in output directory
  -h, --help           Show this help

Example:
  bash run_deterministic_failure_atlas.sh \
    --data-dir "$PWD/data_32bit" \
    --cnn-workspace "$HOME/qg-runs/deterministic_weather_new" \
    --standard-fno-workspace "$HOME/qg-runs/deterministic_fno_weather_new" \
    --m28w7-workspace "$HOME/qg-runs/deterministic_fno_m28w7_weather_new" \
    --local-fno-workspace "$HOME/qg-runs/deterministic_fno_local_weather_new" \
    --output-dir "$HOME/qg-runs/deterministic_failure_atlas_90d" \
    --gpus 0,1
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --data-dir=*) DATA_DIR="${1#*=}"; shift ;;
        --cnn-workspace) CNN_WORKSPACE="$2"; shift 2 ;;
        --cnn-workspace=*) CNN_WORKSPACE="${1#*=}"; shift ;;
        --standard-fno-workspace) STANDARD_FNO_WORKSPACE="$2"; shift 2 ;;
        --standard-fno-workspace=*) STANDARD_FNO_WORKSPACE="${1#*=}"; shift ;;
        --m28w7-workspace) M28W7_WORKSPACE="$2"; shift 2 ;;
        --m28w7-workspace=*) M28W7_WORKSPACE="${1#*=}"; shift ;;
        --local-fno-workspace) LOCAL_FNO_WORKSPACE="$2"; shift 2 ;;
        --local-fno-workspace=*) LOCAL_FNO_WORKSPACE="${1#*=}"; shift ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
        --gpu|--gpus) GPU_IDS="$2"; shift 2 ;;
        --gpu=*|--gpus=*) GPU_IDS="${1#*=}"; shift ;;
        --lead-days) LEAD_DAYS="$2"; shift 2 ;;
        --lead-days=*) LEAD_DAYS="${1#*=}"; shift ;;
        --n-cases) N_CASES="$2"; shift 2 ;;
        --n-cases=*) N_CASES="${1#*=}"; shift ;;
        --checkpoint) CHECKPOINT="$2"; shift 2 ;;
        --checkpoint=*) CHECKPOINT="${1#*=}"; shift ;;
        --skip-forecasts) SKIP_FORECASTS=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

has_reference_data() {
    [[ -r "$1/nx1024/m.pkl" ]] && [[ -r "$1/nx1024/validation_data.npy" ]]
}
if [[ -z "$DATA_DIR" ]]; then
    for candidate in "$SCRIPT_DIR/data_32bit" "$SCRIPT_DIR/data"; do
        if has_reference_data "$candidate"; then DATA_DIR="$candidate"; break; fi
    done
fi
if [[ -z "$DATA_DIR" ]] || ! has_reference_data "$DATA_DIR"; then
    echo "Reference data not found; pass --data-dir containing nx1024/." >&2
    exit 2
fi
for entry in "CNN:$CNN_WORKSPACE" "standard FNO:$STANDARD_FNO_WORKSPACE" \
    "m28w7 FNO:$M28W7_WORKSPACE" "local FNO:$LOCAL_FNO_WORKSPACE"; do
    label="${entry%%:*}"; path="${entry#*:}"
    if [[ -z "$path" ]] || [[ ! -d "$path" ]]; then
        echo "Missing $label workspace: $path" >&2; exit 2
    fi
done
if ! command -v python >/dev/null 2>&1; then
    echo "python was not found. Activate qg_env first." >&2; exit 2
fi
if [[ -z "$OUTPUT_DIR" ]]; then
    OUTPUT_DIR="$HOME/qg-runs/deterministic_failure_atlas_$(date '+%Y%m%d_%H%M%S')"
fi

IFS=',' read -r -a QG_GPU_ARRAY <<< "$GPU_IDS"
for gpu in "${QG_GPU_ARRAY[@]}"; do
    if [[ ! "$gpu" =~ ^[0-9]+$ ]]; then
        echo "Invalid GPU list '$GPU_IDS'; expected IDs such as 0 or 0,1." >&2; exit 2
    fi
done
if [[ "${#QG_GPU_ARRAY[@]}" -lt 1 ]]; then
    echo "At least one GPU ID is required." >&2; exit 2
fi

mkdir -p "$OUTPUT_DIR/logs"
LOG_FILE="$OUTPUT_DIR/logs/failure_atlas.log"
TIMING_FILE="$OUTPUT_DIR/timings.tsv"
exec > >(tee -a "$LOG_FILE") 2>&1
cd "$SCRIPT_DIR"
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}"
export PYTHONUNBUFFERED=1 KERAS_BACKEND=jax CUDA_VISIBLE_DEVICES="$GPU_IDS"
export QG_NUM_GPUS="${#QG_GPU_ARRAY[@]}" QG_ENABLE_X64=0 QG_MIXED_PRECISION=1
export XLA_PYTHON_CLIENT_PREALLOCATE=false

echo "Deterministic QG failure atlas"
echo "Forecast lead: $LEAD_DAYS days; cases: $N_CASES; checkpoint: l$CHECKPOINT"
echo "GPU(s): $GPU_IDS; output: $OUTPUT_DIR"
echo "Started: $(date --iso-8601=seconds)"

STARTED_TOTAL="$(date +%s)"; FORECAST_SECONDS=0
if [[ "$SKIP_FORECASTS" -ne 1 ]]; then
    STARTED="$(date +%s)"
    python -u scripts/eval/generate_failure_atlas_forecasts.py \
        --data-dir "$DATA_DIR" --cnn-workspace "$CNN_WORKSPACE" \
        --standard-fno-workspace "$STANDARD_FNO_WORKSPACE" \
        --m28w7-workspace "$M28W7_WORKSPACE" \
        --local-fno-workspace "$LOCAL_FNO_WORKSPACE" \
        --output-dir "$OUTPUT_DIR" --lead-days "$LEAD_DAYS" \
        --n-cases "$N_CASES" --checkpoint "$CHECKPOINT"
    FORECAST_SECONDS="$(($(date +%s) - STARTED))"
else
    echo "Forecast generation skipped; existing manifest will be validated."
fi

STARTED="$(date +%s)"
python -u scripts/eval/deterministic_failure_atlas.py \
    --data-dir "$DATA_DIR" --forecast-dir "$OUTPUT_DIR" --output-dir "$OUTPUT_DIR"
EVALUATION_SECONDS="$(($(date +%s) - STARTED))"
TOTAL_SECONDS="$(($(date +%s) - STARTED_TOTAL))"
printf 'stage\tseconds\nforecast_generation\t%s\nevaluation\t%s\ntotal\t%s\n' \
    "$FORECAST_SECONDS" "$EVALUATION_SECONDS" "$TOTAL_SECONDS" > "$TIMING_FILE"

echo "Failure atlas PASS"
echo "Total: ${TOTAL_SECONDS}s"
echo "Summary: $OUTPUT_DIR/failure_atlas_summary.md"
echo "Figures: $OUTPUT_DIR/figures"
echo "CSVs: $OUTPUT_DIR/csv"
echo "Log: $LOG_FILE"
