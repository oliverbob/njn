#!/usr/bin/env bash
# Build the layer-0 MoE CUDA kernel test driver (sm_89 / RTX 4090).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$HERE"
nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo \
     -Xcompiler -fopenmp \
     test_moe.cu -o test_moe
echo "built $HERE/test_moe"