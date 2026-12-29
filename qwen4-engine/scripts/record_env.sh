#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="$ROOT/results/env.txt"
{
  echo "== date =="; date -Is
  echo "== uname =="; uname -a
  echo "== os-release =="; cat /etc/os-release
  echo "== cpu =="; lscpu
  echo "== mem =="; free -h
  echo "== gpu =="; nvidia-smi
  echo "== gpu power limit =="; nvidia-smi -q -d POWER | grep -E 'Power Limit|Min Power|Max Power|Enforced' | head -20
  echo "== driver/cuda =="; nvidia-smi --query-gpu=driver_version,compute_cap,power.limit --format=csv
  echo "== nvcc =="; nvcc --version 2>&1 || true
  echo "== gcc =="; gcc --version | head -1
  echo "== cmake =="; cmake --version | head -1
  echo "== git llama.cpp =="; (cd "$ROOT/llama.cpp" && git log -1 --format='%H %ci %s')
} > "$OUT"
echo "wrote $OUT"
