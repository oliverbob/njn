#!/usr/bin/env bash
# fullvram_probe.sh - one-shot measurement window on a fully free GPU.
# Invoked by test_and_recover.sh AFTER the reference server is stopped; measures the
# llama.cpp full-offload ceiling with the same harness as RESULTS.md
# (run_bench.py: llama-server, 8k prompt, 1 warmup + 3 runs, 512 tok,
# temp 0, seed 3407): plain, MTP d3, DFlash2 n-max 8 and 16.
# Also pauses the coexisting :8081 chat server (frees ~7 GB) - the caller
# is responsible for restarting it afterwards.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
M="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFT="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
P="$ROOT/prompts/long_8k.txt"
RES="$ROOT/results"

systemctl --user stop qwen4-chat >/dev/null 2>&1 || true
sleep 3

free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[window] free VRAM: ${free:-?} MiB"
if [ "${free:-0}" -lt 21950 ]; then
  echo "[window] GATE FAIL: full offload needs >=21950 MiB free (bounds: weights+compute 21.3-21.9 GiB + KV)"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  exit 3
fi

run() { # name mode draft-n [drafter]
  local name="$1" mode="$2" dn="$3" draft="${4:-}"
  local extra=()
  [ -n "$draft" ] && extra=(--drafter "$draft")
  echo "[window] == $name (mode=$mode draft-n=$dn) =="
  if python3 "$ROOT/scripts/run_bench.py" --name "$name" --model "$M" --prompt-file "$P" \
      --ctx 8192 --mode "$mode" --draft-n "$dn" "${extra[@]}" \
      --warmup 1 --runs 3 --n-predict 512 --threads 8 --ngl 999 \
      --seed 3407 --temp 0 --out "$RES/${name}.json"; then
    echo "[window] $name OK"
  else
    echo "[window] $name FAILED rc=$? (continuing)"
  fi
}

run win.plain   plain    0
run win.mtp.d3  mtp      3
run win.df2.n8  dflash2  8  "$DRAFT"
run win.df2.n16 dflash2  16 "$DRAFT"

echo "[window] summary:"
python3 - "$RES" <<'PY'
import json, glob, os, sys
for f in sorted(glob.glob(os.path.join(sys.argv[1], "win.*.json"))):
    a = json.load(open(f))["agg"]
    print(f"{a['name']:12s} mode={a['mode']:8s} dn={a.get('draft_n',0):2d} "
          f"prefill={a.get('median_prompt_tps')} decode={a.get('median_eval_tps')} "
          f"ttft_ms={a.get('median_ttft_ms')} load_s={a.get('server_load_s')} rcs={a['all_rcs']}")
PY
