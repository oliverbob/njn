#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/llama.cpp/build/bin"
LOG="$ROOT/logs/tiny_qwen4_test.log"
mkdir -p "$ROOT/logs" "$ROOT/../models"
python3 "$ROOT/scripts/make_tiny_qwen4.py" "$ROOT/../models/tiny-qwen4-moe.gguf" "$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" 2>&1 | tee "$LOG"
echo "=== LOAD TEST ===" | tee -a "$LOG"
"$BIN/llama-cli" -m "$ROOT/../models/tiny-qwen4-moe.gguf" -p "Hello" -n 4 -ngl 0 --temp 0 --seed 1 --single-turn --no-display-prompt 2>&1 | tee -a "$LOG" || true
echo "=== EXIT $? ===" | tee -a "$LOG"
