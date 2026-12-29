#!/usr/bin/env bash
# iso_slots.sh — isolate the --parallel boot crash in qwen4-engine.
#
# Runs llama-server directly (bypassing fullvram_serve) across a matrix of
# (slots, GGML_CUDA_GRAPH_OPT, NJN_KV_VMM) with shipping KV flags, recording
# PASS/CRASH/TIMEOUT per config. Holds the bench lock + ginto timer down for
# the duration; the EXIT trap releases everything and lets the keepalive
# watchdog bring production seppia back on :8003.
#
# Launch:  cd ~/repo/njn/qwen4-engine && setsid nohup bash scripts/iso_slots.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/iso_slots.<stamp>.log  (+ .<tag>.log per config, .summary)
# Abort:   pkill -f iso_slot[s].sh   (trap restores production)
set -u
cd "$(dirname "$0")/.."
QWEN="$PWD"
ROOT="$(dirname "$QWEN")"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="$QWEN/logs/iso_slots.$STAMP.log"
SUMMARY="$QWEN/logs/iso_slots.$STAMP.summary"
mkdir -p "$QWEN/logs"
exec >>"$LOG" 2>&1

SOPHIA="$HOME/repo/sophia"
BENCH_LOCK=/tmp/njn_seppia_bench.lock
MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SERVER="$QWEN/llama.cpp/build/bin/llama-server"
BENCH_LOCK=/tmp/njn_seppia_bench.lock
LOCK_HELD=0
TIMER_STOPPED=0
SRV_PID=""

log(){ echo "[iso] $(date +%H:%M:%S) $*"; }
free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

finish(){
  log "=== finish ==="
  if [ -n "$SRV_PID" ] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill -TERM "$SRV_PID" 2>/dev/null; sleep 5
    kill -KILL "$SRV_PID" 2>/dev/null || true
  fi
  pkill -TERM -f "llama-server.*--port 8082" 2>/dev/null || true
  sleep 3
  pkill -KILL -f "llama-server.*--port 8082" 2>/dev/null || true
  if [ "$TIMER_STOPPED" = 1 ]; then
    systemctl --user start ginto-recovery.timer 2>/dev/null && log "ginto timer re-enabled"
  fi
  if [ "$LOCK_HELD" = 1 ]; then
    rm -f "$BENCH_LOCK"; log "bench lock released (keepalive will restart seppia)"
  fi
  local i=0
  while [ "$i" -lt 600 ]; do
    if curl -sf -m 10 http://127.0.0.1:8003/v1/models >/dev/null 2>&1; then
      log "seppia healthy on :8003 (pid $(pgrep -x seppia | head -1))"; return 0
    fi
    sleep 5; i=$((i+5))
  done
  log "WARN: seppia not healthy after 600s — manual start may be needed"
}
trap finish EXIT
trap 'log "INT/TERM received"; exit 130' INT TERM
trap 'log "HUP received"; exit 129' HUP

run_config(){ # run_config <slots> <gopt> <vmm>
  local slots="$1" gopt="$2" vmm="$3"
  local tag="s${slots}_g${gopt}_v${vmm}"
  local clog="$QWEN/logs/iso_slots.$STAMP.s${slots}_g${gopt}_v${vmm}.log"
  local tag="s${slots}_g${gopt}_v${vmm}"
  local i=0 status="TIMEOUT" detail="" j=0
  log "=== config $tag ==="
  SRV_PID=""
  (
    cd "$QWEN" || exit 1
    exec env GGML_CUDA_GRAPH_OPT="$gopt" NJN_KV_VMM="$vmm" NJN_KV_VMM_INIT=16384 \
      "$SERVER" -m "$MODEL" -ngl 999 -t 8 --threads-batch 8 -c 32768 --parallel "$slots" \
        -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
        --host 127.0.0.1 --port 8082
  ) >"$clog" 2>&1 </dev/null &
  SRV_PID=$!
  while [ "$i" -lt 420 ]; do
    if curl -sf -m 3 http://127.0.0.1:8082/health >/dev/null 2>&1; then status="PASS"; break; fi
    if ! kill -0 "$SRV_PID" 2>/dev/null; then status="CRASH"; break; fi
    sleep 2; i=$((i+2))
  done
  if [ "$status" = "CRASH" ]; then
    detail=$(grep -m2 -iE "error|abort|illegal|assert|failed|oom" "$clog" 2>/dev/null | head -2 | tr '\n' ' ' | cut -c1-220)
  elif [ "$status" = "PASS" ]; then
    if curl -sf -m 60 http://127.0.0.1:8082/v1/chat/completions -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0}' >/dev/null 2>&1; then
      detail="sanity-ok"
    else
      detail="sanity-FAIL"; status="SANITYFAIL"
    fi
  fi
  echo "RESULT $tag status=$status wait=${i}s detail=$detail" | tee -a "$SUMMARY"
  log "config $tag: $status ${detail:+($detail)}"
  # teardown
  if kill -0 "$SRV_PID" 2>/dev/null; then kill -TERM "$SRV_PID" 2>/dev/null; fi
  j=0
  while [ "$j" -lt 30 ] && kill -0 "$SRV_PID" 2>/dev/null; do sleep 2; j=$((j+2)); done
  kill -KILL "$SRV_PID" 2>/dev/null || true
  SRV_PID=""
  pkill -KILL -f "llama-server.*--port 8082" 2>/dev/null || true
  j=0
  while [ "$(free_mib)" -lt 20500 ] && [ "$j" -lt 90 ]; do sleep 2; j=$((j+2)); done
  log "vram free: $(free_mib) MiB"
}

log "=== iso_slots start (pid $$) ==="
[ -x "$SERVER" ] || { log "server binary missing"; exit 2; }
[ -f "$MODEL" ] || { log "model missing: $MODEL"; exit 2; }

echo $$ > "$BENCH_LOCK"; LOCK_HELD=1
systemctl --user stop ginto-recovery.timer 2>/dev/null && TIMER_STOPPED=1
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || pkill -TERM -x seppia 2>/dev/null || true
n=0
while [ "$n" -lt 60 ] && pgrep -x seppia >/dev/null; do sleep 2; n=$((n+2)); done
n=0
while [ "$(free_mib)" -lt 20500 ] && [ "$n" -lt 120 ]; do sleep 2; n=$((n+2)); done
log "seppia stopped; free=$(free_mib) MiB; lock held; timer stopped"

# matrix: slots / graph-opt / VMM-KV
run_config 1 1 1   # shipping baseline
run_config 1 0 0   # minimal baseline
run_config 4 0 0   # parallel, both features off  <- the key config
run_config 4 1 0   # parallel + graph-opt
run_config 4 0 1   # parallel + VMM
run_config 1 0 1   # baseline + VMM only

log "=== matrix complete ==="
grep RESULT "$SUMMARY" 2>/dev/null || true
log "finish runs via trap"