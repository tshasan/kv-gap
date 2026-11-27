#!/usr/bin/env bash
# Run a command with the NixOS NVIDIA driver libraries on LD_LIBRARY_PATH.
#
# The CUDA wheel ships the runtime, but `libcuda.so.1` comes from the host
# driver and is not on the default loader path in a plain `nix develop` shell.
# Usage:
#   experiments/gpu_env.sh .venv/bin/python experiments/collect_attention.py --device cuda ...
set -euo pipefail

driver=""
if command -v nvidia-smi >/dev/null 2>&1; then
  driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d '[:space:]')"
fi

lib=""
if [ -n "$driver" ]; then
  lib="$(find /nix/store -maxdepth 3 -path "*nvidia-x11-${driver}/lib/libcuda.so.1" 2>/dev/null | head -1)"
fi
if [ -z "$lib" ]; then
  lib="$(find /nix/store -maxdepth 3 -path '*nvidia-x11-*/lib/libcuda.so.1' 2>/dev/null | head -1)"
fi
if [ -z "$lib" ]; then
  echo "gpu_env: could not find libcuda.so.1 under /nix/store" >&2
  exit 1
fi

export LD_LIBRARY_PATH="$(dirname "$lib"):${LD_LIBRARY_PATH:-}"
exec "$@"
