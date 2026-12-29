#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/llama.cpp/build/bin/llama-bench"
LOGDIR="$ROOT/logs"
RESDIR="$ROOT/results"
mkdir -p "$LOGDIR" "$RESDIR"
MODEL_IQ4="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL_IQ3="$ROOT/../models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
THREADS=8; NGL=999; B=2048; UB=512

run_plain() {
  local tag="$1" model="$2" pp="$3" tg="$4" extra="$5" label="$6"
  local out="$LOGDIR/${tag}.jsonl"
  echo "== $tag ==" | tee -a "$LOGDIR/matrix.log"
  "$BIN" -m "$model" -p "$pp" -n "$tg" -ngl "$NGL" -t "$THREADS" -b "$B" -ub "$UB" -fa 1 --load-mode mmap -r 3 $extra -o jsonl 2>&1 | tee "$out" | tail -2 | tee -a "$LOGDIR/matrix.log"
}

# IQ4 plain at 8k/32k/128k prompt sizes (pp) with 512 gen
for pp in 8192 32768 131072; do
  run_plain "iq4xs.plain.pp${pp}.tg512" "$MODEL_IQ4" "$pp" 512 "" "plain"
done

# MoE cache sweeps at 32k (llama-bench has no --moe-cache-mib; record as N/A for llama-bench, do via cli)
# use llama-cli for MoE cache confirmation
for cache in 512 2048 8192; do
  python3 "$ROOT/scripts/run_bench.py" --name "iq4xs.plain.c32768.moe${cache}" \
    --model "$MODEL_IQ4" --prompt-file "$ROOT/prompts/long_32k.txt" --ctx 32768 \
    --mode plain --draft-n 0 --moe-cache-mib "$cache" --warmup 1 --runs 3 \
    --n-predict 128 --threads 8 --ngl 999 --seed 3407 --temp 0 \
    --out "$RESDIR/iq4xs.plain.c32768.moe${cache}.json" 2>&1 | tail -1 | tee -a "$LOGDIR/matrix.log" || true
done
