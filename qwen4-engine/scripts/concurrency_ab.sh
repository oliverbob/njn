#!/usr/bin/env bash
# concurrency_ab.sh - A/B the concurrent-stream graph optimizer.
# GGML_CUDA_GRAPH_OPT=1 makes ggml-cuda reorder independent nodes onto up to
# 8 streams (the overlap the reference design shows). Measures decode tg tok/s off vs on.
# Guarded to run only when enough VRAM is free.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"; source "$ROOT/scripts/env.sh" 2>/dev/null || source "$ROOT/scripts/env.sh"
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "free MiB: $FREE"
if [ "${FREE:-0}" -lt 22000 ]; then echo "SKIP: free ${FREE} MiB < 22000 (full-offload needs it)"; exit 0; fi
PROMPT="$(cat "$ROOT/prompts/short_chat.txt")"
for MODE in off on; do
    if [ "$MODE" = on ]; then export GGML_CUDA_GRAPH_OPT=1; else unset GGML_CUDA_GRAPH_OPT; fi
    echo "== GRAPH_OPT=$MODE =="
    RAW="$ROOT/logs/concurrency_ab.$MODE.log"
    "$BIN/llama-cli" -m "$MODEL_IQ4" -ngl "$NGL" -t "$THREADS" -c 4096 -n 256 \
        --temp 0 --seed "$SEED" -p "$PROMPT" --no-warmup >"$RAW" 2>&1 || true
    grep -E "llama_perf|eval time|tg=|error|failed|allocate" "$RAW" | tail -6 || true
done