#!/usr/bin/env bash
# Build the layer-0 MoE reference-capture tool against the local llama.cpp build.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"          # qwen4-engine/
LL="$ROOT/llama.cpp"
BIN="$LL/build/bin"

g++ -O2 -std=c++17 \
  -I"$LL/include" -I"$LL/ggml/include" -I"$LL/common" -I"$LL/src" -I"$LL" \
  "$HERE/capture_ref.cpp" \
  "$BIN/libllama.so" "$BIN/libllama-common.so" \
  "$BIN/libggml.so" "$BIN/libggml-base.so" "$BIN/libggml-cpu.so" "$BIN/libggml-cuda.so" \
  -lpthread -ldl -lm \
  -Wl,-rpath,"$BIN" \
  -o "$HERE/capture_ref"
echo "built $HERE/capture_ref"

# dequant tests (CPU only; link ggml for the ground-truth dequant + quantize)
GGML_INC="-I$LL/ggml/include -I$LL/ggml/src"
GGML_LIBS="$BIN/libggml-cpu.so $BIN/libggml-base.so $BIN/libggml.so"
g++ -O2 -std=c++17 $GGML_INC "$HERE/test_dequant.cpp" $GGML_LIBS \
  -Wl,-rpath,"$BIN" -o "$HERE/test_dequant"
echo "built $HERE/test_dequant"
g++ -O2 -std=c++17 $GGML_INC "$HERE/test_dequant_real.cpp" $GGML_LIBS \
  -Wl,-rpath,"$BIN" -o "$HERE/test_dequant_real"
echo "built $HERE/test_dequant_real"
