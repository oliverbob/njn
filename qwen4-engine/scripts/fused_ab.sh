#!/usr/bin/env bash
# fused_ab.sh - position-matched A/B for NJN_FUSED_DENSE (fused mmvq quantize prologue).
# Two passes, base/fused adjacent in each pass; interleaved order controls position drift.
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
M="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
B="$ROOT/llama.cpp/build/bin/llama-bench"
for pass in 1 2; do
    for mode in base fused; do
        if [ "$mode" = fused ]; then export NJN_FUSED_DENSE=1; else unset NJN_FUSED_DENSE; fi
        echo "== pass$pass $mode"
        "$B" -m "$M" -ngl 999 -t 8 -p 512 -n 256 -r 3 --no-warmup -o jsonl 2>/dev/null \
            | python3 -c 'import json,sys
for d in map(json.loads, sys.stdin):
    if d.get("n_prompt"):
        print("  pp", round(d["avg_ts"], 1), d.get("samples_ts"))
    elif d.get("n_gen"):
        print("  tg", round(d["avg_ts"], 1), d.get("samples_ts"))'
    done
done
unset NJN_FUSED_DENSE