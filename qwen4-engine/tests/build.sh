#!/usr/bin/env bash
# Build test_convert_scratch against the local llama.cpp build (qwen4-engine fork).
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"          # qwen4-engine/
LL="$ROOT/llama.cpp"
BIN="$LL/build/bin"

g++ -O2 -std=c++17 \
  -I"$LL/ggml/include" -I"$LL/ggml/src" \
  "$HERE/test_convert_scratch.cpp" \
  "$BIN/libggml.so" "$BIN/libggml-base.so" "$BIN/libggml-cpu.so" "$BIN/libggml-cuda.so" \
  -lpthread -ldl -lm \
  -Wl,-rpath,"$BIN" \
  -o "$HERE/test_convert_scratch"
echo "built $HERE/test_convert_scratch"