#!/usr/bin/env bash
set -euo pipefail
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export QG_FNO_FLAVOR=m16w24fp32
exec bash "$SCRIPT_DIR/run_fno_weather.sh" deterministic "$@"
