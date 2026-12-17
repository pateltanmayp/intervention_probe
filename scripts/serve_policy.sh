#!/usr/bin/env bash
# Serve pi0.5 DROID joint-position over WebSocket (port ${PORT:-8000}).
set -euo pipefail
source "$(dirname "$0")/../env.sh"
cd "$ROOT/third_party/openpi"
export PATH="$PWD/.venv/lib/python3.11/site-packages/nvidia/cuda_nvcc/bin:$PATH"  # system ptxas is too old for sm_120
exec .venv/bin/python scripts/serve_policy.py --port "${PORT:-8000}" policy:checkpoint \
    --policy.config=pi05_droid_jointpos \
    --policy.dir=gs://openpi-assets-simeval/pi05_droid_jointpos
