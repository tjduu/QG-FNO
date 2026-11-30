#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
export PYTHONPATH="$REPO_ROOT${PYTHONPATH:+:$PYTHONPATH}"

exec python "$REPO_ROOT/scripts/eval/generate_readme_gifs.py" \
    --atlas-dir "$HOME/qg-runs/deterministic_failure_atlas_90d" \
    --output-dir "$REPO_ROOT/docs/media" \
    "$@"
