#!/usr/bin/env bash
# Serve pi0.5 DROID joint-position with policy features (scripts/feature_server.py) on localhost:${PORT:-8000}.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$ROOT/third_party/openpi"
export PATH="$PWD/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin:$PATH"  # system ptxas may be too old for sm_120
exec .venv/bin/python "$ROOT/scripts/feature_server.py" --port "${PORT:-8000}" "$@"
