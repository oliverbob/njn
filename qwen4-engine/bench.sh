#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$ROOT/scripts/env.sh"
mkdir -p "$LOGDIR" "$RESDIR" "$ROOT/profiles"
STAMP=$(date +%Y%m%d-%H%M%S)

log(){ echo "[$(date -Is)] $*" | tee -a "$LOGDIR/bench.$STAMP.master.log"; }

need_bin(){
  for b in llama-cli llama-bench llama-server; do
    test -x "$BIN/$b" || { echo "missing $BIN/$b; build first" >&2; exit 1; }
  done
}

record_env(){
  bash "$ROOT/scripts/record_env.sh"
  log "env recorded"
}

build(){
  log "building llama.cpp (Release, CUDA sm89)"
  cmake -S "$ROOT/llama.cpp" -B "$ROOT/llama.cpp/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=89 -DLLAMA_CURL=OFF \
    2>&1 | tee "$LOGDIR/build.configure.$STAMP.log"
  cmake --build "$ROOT/llama.cpp/build" -j 8 2>&1 | tee "$LOGDIR/build.$STAMP.log"
  log "build done"
}

check_gpu_idle(){
  local total used free
  total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  free=$((total - used))
  log "GPU memory: ${used} MiB used, ${free} MiB free"
  if [ "$free" -lt 22700 ]; then
    log "WARNING: only ${free} MiB free; runs need >=22700 MiB free (32k) / 22000 (8k). Numbers may be contaminated or OOM. Stop other GPU processes for valid results."
  fi
}

run_case(){
  local name="$1" model="$2" prompt="$3" ctx="$4" mode="$5" draft_n="$6" moe_cache="$7" extra="${8:-}"
  log "CASE $name ctx=$ctx mode=$mode draft_n=$draft_n moe_cache=$moe_cache"
  python3 "$ROOT/scripts/run_bench.py" \
    --name "$name" --model "$model" --prompt-file "$prompt" \
    --ctx "$ctx" --mode "$mode" --draft-n "$draft_n" --moe-cache-mib "$moe_cache" \
    --warmup "$WARMUP" --runs "$RUNS" --n-predict "$TOKENS" --threads "$THREADS" --ngl "$NGL" \
    --seed "$SEED" --temp "$TEMP" --out "$RESDIR/${name}.json" $extra \
    2>&1 | tee -a "$LOGDIR/${name}.summary.log" || {
      log "CASE FAILED: $name (see logs)"; return 1; }
}

bench_matrix(){
  local model="$1" tag="$2" prompt="$3" ptag="$4"
  for ctx in 8192 32768 131072; do
    # plain baseline
    run_case "${tag}.${ptag}.c${ctx}.plain" "$model" "$prompt" "$ctx" plain 0 0 || true
    # MoE cache sweeps (only meaningful if model doesn't fully fit; still record)
    for cache in 512 2048 8192; do
      run_case "${tag}.${ptag}.c${ctx}.plain.moe${cache}" "$model" "$prompt" "$ctx" plain 0 "$cache" || true
    done
    # MTP
    for d in 1 2 3; do
      run_case "${tag}.${ptag}.c${ctx}.mtp.d${d}" "$model" "$prompt" "$ctx" mtp "$d" 0 || true
    done
    # DFlash2 (only if drafter is gguf or supported)
    if [ -f "$ROOT/../models/DFlash2-qwen4.gguf" ]; then
      run_case "${tag}.${ptag}.c${ctx}.dflash2" "$model" "$prompt" "$ctx" dflash2 8 0 "--drafter $ROOT/../models/DFlash2-qwen4.gguf" || true
    else
      log "SKIP dflash2: no GGUF drafter at $ROOT/../models/DFlash2-qwen4.gguf (source is safetensors; conversion/support not verified)"
    fi
  done
}

profile_plain(){
  local model="$1" tag="$2" ctx="$3" prompt="$4"
  local out="$ROOT/profiles/${tag}.c${ctx}.plain"
  log "nsys profile plain decode/prefill tag=$tag ctx=$ctx"
  nsys profile --trace=cuda,nvtx,osrt --sample=none --cpuctxsw=none \
    -o "$out" --force-overwrite=true \
    "$BIN/llama-cli" -m "$model" -ngl "$NGL" -t "$THREADS" -c "$ctx" -n 128 --temp 0 --seed "$SEED" \
    -p "$(cat "$prompt")" --single-turn --no-display-prompt \
    2>&1 | tee "$LOGDIR/profile.${tag}.c${ctx}.log" || true
  nsys stats --report cuda_gpu_kern_sum,cuda_gpu_mem_time_sum,nvtx_sum "$out.nsys-rep" \
    2>&1 | tee "$LOGDIR/profile.${tag}.c${ctx}.stats.txt" || true
}

main(){
  need_bin
  record_env
  check_gpu_idle

  # smoke / ladder step: real model, limited layers not supported by llama-cli (no --max-layers flag).
  # We record this explicitly.
  log "NOTE: llama.cpp llama-cli has no --max-layers flag; cannot do 0-3 layer partial-load ladder on real GGUF."
  log "Tiny-random qwen4exp GGUF load test (CPU) is separate: scripts/test_tiny.sh"

  # real benchmarks (require model files present)
  local iq4="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
  local iq3="$ROOT/../models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
  local prompt_chat="$ROOT/prompts/long_8k.txt"  # used as base; per-ctx prompts selected below

  if [ -f "$iq4" ]; then
    for ctx in 8192 32768 131072; do
      p="$ROOT/prompts/long_${ctx/\000/}"; 
    done
    # fixed prompt per context
    run_case "iq4xs.chat.c8192.plain"    "$iq4" "$ROOT/prompts/long_8k.txt"   8192   plain 0 0 || true
    run_case "iq4xs.chat.c32768.plain"   "$iq4" "$ROOT/prompts/long_32k.txt"  32768  plain 0 0 || true
    run_case "iq4xs.chat.c131072.plain"  "$iq4" "$ROOT/prompts/long_128k.txt" 131072 plain 0 0 || true
    # MoE cache sweeps at 32k (representative)
    for cache in 512 2048 8192; do
      run_case "iq4xs.chat.c32768.plain.moe${cache}" "$iq4" "$ROOT/prompts/long_32k.txt" 32768 plain 0 "$cache" || true
    done
    # MTP
    for d in 1 2 3; do
      run_case "iq4xs.chat.c32768.mtp.d${d}" "$iq4" "$ROOT/prompts/long_32k.txt" 32768 mtp "$d" 0 || true
    done
    # code prompt
    run_case "iq4xs.code.c8192.plain" "$iq4" "$ROOT/prompts/code_prompt.txt" 8192 plain 0 0 || true
  else
    log "SKIP IQ4_XS: model not found at $iq4"
  fi

  if [ -f "$iq3" ]; then
    run_case "iq3xxs.chat.c8192.plain"  "$iq3" "$ROOT/prompts/long_8k.txt"  8192  plain 0 0 || true
    run_case "iq3xxs.chat.c32768.plain" "$iq3" "$ROOT/prompts/long_32k.txt" 32768 plain 0 0 || true
  else
    log "SKIP IQ3_XXS: model not found at $iq3"
  fi

  # profiles
  if [ -f "$iq4" ]; then
    profile_plain "$iq4" "iq4xs" 8192 "$ROOT/prompts/long_8k.txt"
  fi

  log "DONE. Results in $RESDIR, logs in $LOGDIR"
}

case "${1:-all}" in
  build) build ;;
  env) record_env ;;
  bench) main ;;
  all) build; main ;;
  *) echo "usage: $0 {build|env|bench|all}" >&2; exit 2 ;;
esac
