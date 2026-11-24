#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export QG_ATLAS_ENSEMBLE_MEMBERS="${QG_ATLAS_ENSEMBLE_MEMBERS:-20}"
exec bash "$SCRIPT_DIR/run_deterministic_failure_atlas.sh" "$@"
