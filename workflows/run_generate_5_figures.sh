#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
DETERMINISTIC_ATLAS="${QG_DETERMINISTIC_ATLAS:-$HOME/qg-runs/deterministic_failure_atlas_90d}"
MATCHED_ATLAS="${QG_MATCHED_ATLAS:-$HOME/qg-runs/matched_input_noise_ensemble_atlas_90d}"
WEATHER_EVALUATION="${QG_WEATHER_EVALUATION:-$HOME/qg-runs/weather_evaluation}"
OUTPUT_DIR="${QG_FIGURE_OUTPUT:-$HOME/qg-runs/5_figures}"

usage() {
    cat <<'EOF'
Usage: bash workflows/run_generate_5_figures.sh [options]

Options:
  --deterministic-atlas DIR  Original 90-day deterministic failure atlas
  --matched-atlas DIR        Matched 20-member ensemble failure atlas
  --weather-evaluation DIR   Focused 30-day weather evaluation
  --output-dir DIR           Output folder (default: ~/qg-runs/5_figures)
  -h, --help                 Show this help

The output directory contains five numbered figures as PDF and PNG, their
plotting tables under figure_data/, and a caption/readme file.
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --deterministic-atlas) DETERMINISTIC_ATLAS="$2"; shift 2 ;;
        --deterministic-atlas=*) DETERMINISTIC_ATLAS="${1#*=}"; shift ;;
        --matched-atlas) MATCHED_ATLAS="$2"; shift 2 ;;
        --matched-atlas=*) MATCHED_ATLAS="${1#*=}"; shift ;;
        --weather-evaluation) WEATHER_EVALUATION="$2"; shift 2 ;;
        --weather-evaluation=*) WEATHER_EVALUATION="${1#*=}"; shift ;;
        --output-dir) OUTPUT_DIR="$2"; shift 2 ;;
        --output-dir=*) OUTPUT_DIR="${1#*=}"; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown argument: $1" >&2; usage >&2; exit 2 ;;
    esac
done

for required_dir in "$DETERMINISTIC_ATLAS" "$MATCHED_ATLAS" "$WEATHER_EVALUATION"; do
    if [[ ! -d "$required_dir" ]]; then
        echo "Missing evaluation directory: $required_dir" >&2
        exit 2
    fi
done
if ! command -v python >/dev/null 2>&1; then
    echo "python was not found. Activate qg_env first." >&2
    exit 2
fi

mkdir -p "$OUTPUT_DIR"
export MPLCONFIGDIR="${MPLCONFIGDIR:-/tmp/qg_matplotlib_${USER:-user}}"
mkdir -p "$MPLCONFIGDIR"

cd "$REPO_ROOT"
python -u scripts/eval/generate_report_figures.py \
    --deterministic-atlas "$DETERMINISTIC_ATLAS" \
    --matched-atlas "$MATCHED_ATLAS" \
    --weather-evaluation "$WEATHER_EVALUATION" \
    --output-dir "$OUTPUT_DIR"

echo "Figure package complete: $OUTPUT_DIR"
find "$OUTPUT_DIR" -maxdepth 1 -type f -print | sort
