#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
exec bash "$SCRIPT_DIR/run_deterministic_failure_atlas.sh" \
    --deterministic-ensemble "$@"
