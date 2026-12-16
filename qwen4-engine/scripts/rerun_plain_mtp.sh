#!/usr/bin/env bash
# rerun_plain_mtp.sh - task 4: rerun plain + MTP with the GPU idle, reporting
# DECODE separately from prefill and model load.
#
# Refuses to run unless the GPU is actually idle (this is the whole point: clean
# numbers). seppia serve + any other job must be stopped first.
#
# Usage: ./scripts/rerun_plain_mtp.sh [ctx-list]   e.g.  ./scripts/rerun_plain_mtp.sh 8192 32768
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/llama.cpp/build/bin"
RES="$ROOT/results"; LOG="$ROOT/logs"
mkdir -p "$RES" "$LOG"

CTX="${*:-8192 32768}"
MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PROMPT_8K="$ROOT/prompts/long_8k.txt"
PROMPT_32K="$ROOT/prompts/long_32k.txt"
WARMUP=1; RUNS=3; TOKENS=512; THREADS=8; NGL=999; SEED=3407; TEMP=0

# ---- GPU idle gate -----------------------------------------------------------
# Not "zero used" (other idle jobs hold ~2GB); we need: enough FREE VRAM for the
# model (~22GB) and nothing actively computing (low util) for clean timings.
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[gate] GPU used=${used} MiB util=${util}%"
if [ "$used" -gt 4000 ] || [ "$util" -gt 15 ]; then
  echo "[gate] FAIL: GPU not ready (need used<=4000 MiB so the ~22GB model fits, and util<=15% for clean timings)." >&2
  echo "[gate] Stop seppia serve (scripts/test_and_recover.sh does this) and any active GPU job, then rerun." >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2 || true
  exit 3
fi
echo "[gate] ok: GPU ready"

run_one(){ # name ctx mode draft_n prompt
  local name="$1" ctx="$2" mode="$3" dn="$4" prompt="$5"
  echo "== $name (ctx=$ctx mode=$mode draft_n=$dn) =="
  python3 "$ROOT/scripts/run_bench.py" \
    --name "$name" --model "$MODEL" --prompt-file "$prompt" \
    --ctx "$ctx" --mode "$mode" --draft-n "$dn" \
    --warmup "$WARMUP" --runs "$RUNS" --n-predict "$TOKENS" \
    --threads "$THREADS" --ngl "$NGL" --seed "$SEED" --temp "$TEMP" \
    --out "$RES/${name}.json"
}

for ctx in $CTX; do
  prompt="$PROMPT_8K"; [ "$ctx" -ge 32768 ] && prompt="$PROMPT_32K"
  run_one "iq4xs.c${ctx}.plain"  "$ctx" plain 0 "$prompt"
  for d in 1 2 3; do
    run_one "iq4xs.c${ctx}.mtp.d${d}" "$ctx" mtp "$d" "$prompt"
  done
done

echo
echo "== summary (median over $RUNS runs; decode=eval_tps is generation-only, excludes load+prefill) =="
python3 - "$RES" <<'PY'
import json, glob, os, sys
res=sys.argv[1]
for f in sorted(glob.glob(os.path.join(res,'iq4xs.c*.json'))):
    d=json.load(open(f)); a=d['agg']
    print(f"{a['name']:28s} ctx={a['ctx']:6d} mode={a['mode']:5s} d={a.get('draft_n',0)} "
          f"prefill={a.get('median_prompt_tps')} decode={a.get('median_eval_tps')} "
          f"ttft_ms={a.get('median_ttft_ms')} rcs={a.get('all_rcs')}")
PY
