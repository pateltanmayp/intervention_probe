# Source before running anything: keeps caches inside this folder and sets GPU-sharing limits.
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export PATH="$HOME/.local/bin:$PATH"
export XDG_CACHE_HOME="$ROOT/.cache"
export UV_CACHE_DIR="$ROOT/.cache/uv"
export PIP_CACHE_DIR="$ROOT/.cache/pip"
export HF_HOME="$ROOT/.cache/huggingface"
export OPENPI_DATA_HOME="$ROOT/.cache/openpi"
export OMNI_KIT_ACCEPT_EULA=Y
export XLA_PYTHON_CLIENT_PREALLOCATE=false
