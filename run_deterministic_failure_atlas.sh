#!/usr/bin/env bash
set -euo pipefail

# Read-only physical evaluation around deterministic or stochastic checkpoints.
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
ENSEMBLE_MEMBERS="${QG_ATLAS_ENSEMBLE_MEMBERS:-20}"
DETERMINISTIC_ENSEMBLE=0
DETERMINISTIC_INPUT_NOISE_STD="${QG_DETERMINISTIC_INPUT_NOISE_STD:-}"
DETERMINISTIC_OUTPUT_NOISE_STD="${QG_DETERMINISTIC_OUTPUT_NOISE_STD:-}"
DETERMINISTIC_NOISE_SEED="${QG_DETERMINISTIC_NOISE_SEED:-1}"
MODEL_ARGS=()

usage() {
    cat <<'EOF'
Usage: bash run_deterministic_failure_atlas.sh [options]

Required (repeat once per trained model):
  --model ID ARCH VARIANT DIR
      ID       Short unique output name, using lowercase letters, numbers, underscores
      ARCH     cnn or fno
      VARIANT  Model subdirectory/checkpoint variant
      DIR      Completed training workspace containing the l360 checkpoint

The no-closure control is included automatically. Models that did not finish
training should simply be left out.

Options:
  --data-dir DIR       Data root containing nx1024/ (default: auto-detect)
  --output-dir DIR     Output directory (default: ~/qg-runs/deterministic_failure_atlas_TIMESTAMP)
  --gpus IDS           Comma-separated physical GPUs, for example 0,1
  --lead-days N        Independent forecast length in days (default: 90)
  --n-cases N          Number of independent cases (default: 50)
  --checkpoint N       Frozen training checkpoint (default: 360)
  --ensemble-members N Members for ensemble variants (default: 20)
  --deterministic-ensemble
                       Generate the same number of noise-perturbed members for
                       deterministic CNN/FNO models
  --deterministic-input-noise-std X
                       Input noise in standardized PV units
  --deterministic-output-noise-std X
                       Output noise in standardized closure-increment units
  --deterministic-noise-seed N
                       Shared deterministic ensemble seed (default: 1)
  --skip-forecasts     Score already completed forecasts in output directory
  -h, --help           Show this help

Example:
  bash run_deterministic_failure_atlas.sh \
    --data-dir "$PWD/data_32bit" \
    --model cnn cnn deterministic "$HOME/qg-runs/deterministic_weather_new" \
    --model standard_fno fno deterministic_fno "$HOME/qg-runs/deterministic_fno_weather_new" \
    --model local_fno fno deterministic_fno_local "$HOME/qg-runs/deterministic_fno_local_weather_new" \
    --model m28w7_fno fno deterministic_fno_m28w7 "$HOME/qg-runs/deterministic_fno_m28w7_weather_new" \
    --model m16w24_bf16_fno fno deterministic_fno_m16w24 "$HOME/qg-runs/deterministic_fno_m16w24_weather_new" \
    --model m16w24_fp32_fno fno deterministic_fno_m16w24_fp32 "$HOME/qg-runs/deterministic_fno_m16w24_fp32_weather_new" \
    --output-dir "$HOME/qg-runs/deterministic_failure_atlas_all_90d" \
    --gpus 0,1

The older four --*-workspace options remain accepted for compatibility, but
cannot be mixed with --model.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --data-dir) DATA_DIR="$2"; shift 2 ;;
        --data-dir=*) DATA_DIR="${1#*=}"; shift ;;
        --model)
            if [[ $# -lt 5 ]]; then
                echo "--model requires ID ARCH VARIANT DIR" >&2; exit 2
            fi
            MODEL_ARGS+=("--model" "$2" "$3" "$4" "$5")
            shift 5
            ;;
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
        --ensemble-members) ENSEMBLE_MEMBERS="$2"; shift 2 ;;
        --ensemble-members=*) ENSEMBLE_MEMBERS="${1#*=}"; shift ;;
        --deterministic-ensemble) DETERMINISTIC_ENSEMBLE=1; shift ;;
        --deterministic-input-noise-std)
            DETERMINISTIC_INPUT_NOISE_STD="$2"; shift 2 ;;
        --deterministic-input-noise-std=*)
            DETERMINISTIC_INPUT_NOISE_STD="${1#*=}"; shift ;;
        --deterministic-output-noise-std)
            DETERMINISTIC_OUTPUT_NOISE_STD="$2"; shift 2 ;;
        --deterministic-output-noise-std=*)
            DETERMINISTIC_OUTPUT_NOISE_STD="${1#*=}"; shift ;;
        --deterministic-noise-seed) DETERMINISTIC_NOISE_SEED="$2"; shift 2 ;;
        --deterministic-noise-seed=*) DETERMINISTIC_NOISE_SEED="${1#*=}"; shift ;;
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

legacy_count=0
for path in "$CNN_WORKSPACE" "$STANDARD_FNO_WORKSPACE" "$M28W7_WORKSPACE" "$LOCAL_FNO_WORKSPACE"; do
    [[ -n "$path" ]] && legacy_count=$((legacy_count + 1))
done
if [[ "${#MODEL_ARGS[@]}" -gt 0 ]] && [[ "$legacy_count" -gt 0 ]]; then
    echo "Do not mix --model with the legacy --*-workspace options." >&2; exit 2
fi
if [[ "${#MODEL_ARGS[@]}" -eq 0 ]]; then
    if [[ "$legacy_count" -ne 4 ]]; then
        echo "Pass at least one --model entry (or all four legacy workspace options)." >&2
        usage >&2
        exit 2
    fi
    MODEL_ARGS=(
        --model cnn cnn deterministic "$CNN_WORKSPACE"
        --model standard_fno fno deterministic_fno "$STANDARD_FNO_WORKSPACE"
        --model m28w7_fno fno deterministic_fno_m28w7 "$M28W7_WORKSPACE"
        --model local_fno fno deterministic_fno_local "$LOCAL_FNO_WORKSPACE"
    )
fi

SEEN_MODEL_IDS=()
for ((index=0; index<${#MODEL_ARGS[@]}; index+=5)); do
    model_id="${MODEL_ARGS[index+1]}"
    architecture="${MODEL_ARGS[index+2]}"
    workspace="${MODEL_ARGS[index+4]}"
    if [[ ! "$model_id" =~ ^[a-z0-9_]+$ ]] || [[ "$model_id" == "no_closure" ]]; then
        echo "Invalid or reserved model ID: $model_id" >&2; exit 2
    fi
    if [[ "$architecture" != "cnn" ]] && [[ "$architecture" != "fno" ]]; then
        echo "Invalid architecture '$architecture' for $model_id; use cnn or fno." >&2; exit 2
    fi
    for existing_id in "${SEEN_MODEL_IDS[@]:-}"; do
        if [[ "$existing_id" == "$model_id" ]]; then
            echo "Duplicate model ID: $model_id" >&2; exit 2
        fi
    done
    SEEN_MODEL_IDS+=("$model_id")
    if [[ ! -d "$workspace" ]]; then
        echo "Missing workspace for $model_id: $workspace" >&2; exit 2
    fi
done
if ! command -v python >/dev/null 2>&1; then
    echo "python was not found. Activate qg_env first." >&2; exit 2
fi
if [[ ! "$ENSEMBLE_MEMBERS" =~ ^[0-9]+$ ]] || [[ "$ENSEMBLE_MEMBERS" -lt 2 ]]; then
    echo "--ensemble-members must be an integer of at least two." >&2; exit 2
fi
DETERMINISTIC_ENSEMBLE_ARGS=()
if [[ "$DETERMINISTIC_ENSEMBLE" -eq 1 ]]; then
    if [[ -z "$DETERMINISTIC_INPUT_NOISE_STD" ]] || [[ -z "$DETERMINISTIC_OUTPUT_NOISE_STD" ]]; then
        echo "Deterministic ensemble inference requires both noise-std options." >&2
        exit 2
    fi
    if [[ ! "$DETERMINISTIC_NOISE_SEED" =~ ^[0-9]+$ ]]; then
        echo "--deterministic-noise-seed must be a nonnegative integer." >&2
        exit 2
    fi
    DETERMINISTIC_ENSEMBLE_ARGS=(
        --deterministic-ensemble
        --deterministic-input-noise-std "$DETERMINISTIC_INPUT_NOISE_STD"
        --deterministic-output-noise-std "$DETERMINISTIC_OUTPUT_NOISE_STD"
        --deterministic-noise-seed "$DETERMINISTIC_NOISE_SEED"
    )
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

echo "QG failure atlas"
echo "Forecast lead: $LEAD_DAYS days; cases: $N_CASES; checkpoint: l$CHECKPOINT"
echo "Stochastic ensemble members: $ENSEMBLE_MEMBERS"
if [[ "$DETERMINISTIC_ENSEMBLE" -eq 1 ]]; then
    echo "Deterministic ensemble members: $ENSEMBLE_MEMBERS"
    echo "Deterministic noise: input=$DETERMINISTIC_INPUT_NOISE_STD, output=$DETERMINISTIC_OUTPUT_NOISE_STD, seed=$DETERMINISTIC_NOISE_SEED"
fi
echo "GPU(s): $GPU_IDS; output: $OUTPUT_DIR"
echo "Models: ${SEEN_MODEL_IDS[*]} (plus no_closure)"
echo "Started: $(date --iso-8601=seconds)"

STARTED_TOTAL="$(date +%s)"; FORECAST_SECONDS=0
if [[ "$SKIP_FORECASTS" -ne 1 ]]; then
    STARTED="$(date +%s)"
    python -u scripts/eval/generate_failure_atlas_forecasts.py \
        --data-dir "$DATA_DIR" "${MODEL_ARGS[@]}" \
        --output-dir "$OUTPUT_DIR" --lead-days "$LEAD_DAYS" \
        --n-cases "$N_CASES" --checkpoint "$CHECKPOINT" \
        --ensemble-members "$ENSEMBLE_MEMBERS" \
        "${DETERMINISTIC_ENSEMBLE_ARGS[@]}"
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
