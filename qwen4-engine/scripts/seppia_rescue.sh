#!/usr/bin/env bash
# seppia_rescue.sh — bounded, lock-aware safety net for the seppia backend.
#
# WHY: njn_auto_bench.sh stops seppia (:8003) to free the card, then restarts it
# from an EXIT/TERM trap. Traps do NOT run on SIGKILL or an OOM-kill, so if the
# bench script is killed hard, seppia would stay down — and seppia is the agent's
# own LLM backend + the reference server. This watchdog closes that hole: it is
# detached, survives the bench script dying, and restarts seppia if it is down and
# no live bench owns it.
#
# COORDINATION (so it never fights the bench or other GPU work):
#   - njn_auto_bench.sh writes its PID to $LOCK before stopping seppia and removes
#     it after recovery. While $LOCK exists and its PID is alive, the bench owns
#     seppia and this watchdog does NOT touch it.
#   - If $LOCK is stale (its PID is gone) or absent AND seppia is down, the
#     watchdog restarts seppia.
#   - Bounded: exits when the bench is gone and seppia is healthy, or at a deadline.
#
# Spawned detached by njn_auto_bench.sh; can also run standalone.
set -uo pipefail

SOPHIA="${SOPHIA:-/home/oliverbob/repo/sophia}"
SEPPIA_BIN="$SOPHIA/build/sm89/seppia"
MODEL_REL="./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SUFFIX_CORPUS="${SUFFIX_CORPUS:-$HOME/.cache/seppia/agent.suffix.bin}"
DRAFTER_REL="./Qwen4-35B-A3B/DFlash2"
PORT=8003
LOCK="${NJN_LOCK:-/tmp/njn_seppia_bench.lock}"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOGDIR="${NJN_LOGDIR:-/home/oliverbob/repo/njn/qwen4-engine/logs}"
mkdir -p "$LOGDIR" 2>/dev/null
LOG="$LOGDIR/seppia_rescue.$STAMP.log"
DEADLINE_EPOCH=$(( $(date +%s) + ${RESCUE_SECS:-1800} ))

log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

restart_seppia(){
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then log "rescue: :$PORT already up"; return 0; fi
  log "rescue: seppia down and unowned -> restarting"
  (
    cd "$SOPHIA" || exit 1
    setsid nohup "$SEPPIA_BIN" serve "$MODEL_REL" \
      --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
      --vram-budget 18gb --host 0.0.0.0 --port "$PORT" --model-id qwen4-dflash \
      --drafter-path "$DRAFTER_REL" --suffix-corpus "$SUFFIX_CORPUS" \
      --kv-host-budget 4gb --kv-disk auto \
      >>"$SOPHIA/seppia.rescue.$STAMP.log" 2>&1 &
  )
  for i in $(seq 1 300); do
    ss -ltn 2>/dev/null | grep -q ":$PORT " && { log "rescue: seppia up after ~$((i*2))s"; return 0; }
    sleep 2
  done
  log "rescue: WARNING seppia not up after 600s"
}

holder_alive(){
  [ -f "$LOCK" ] || return 1
  local pid; pid="$(cat "$LOCK" 2>/dev/null || true)"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}
seppia_up(){ pgrep -f "seppia serve" >/dev/null 2>&1; }

log "rescue watchdog start (lock=$LOCK, deadline in $(( DEADLINE_EPOCH - $(date +%s) ))s)"
while [ "$(date +%s)" -lt "$DEADLINE_EPOCH" ]; do
  if holder_alive; then
    : # bench owns seppia (stopping / benching / recovering) — hands off
  elif seppia_up; then
    [ -f "$LOCK" ] && { log "rescue: clearing stale lock"; rm -f "$LOCK"; }
    log "rescue: bench gone + seppia healthy — job done"
    break
  else
    [ -f "$LOCK" ] && { log "rescue: clearing stale lock"; rm -f "$LOCK"; }
    restart_seppia
    for i in $(seq 1 300); do
      ss -ltn 2>/dev/null | grep -q ":$PORT " && { log "rescue: seppia up after ~$((i*2))s"; break; }
      sleep 2
    done
  fi
  sleep 10
done
log "rescue watchdog exit"