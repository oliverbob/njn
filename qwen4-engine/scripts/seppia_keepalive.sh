#!/usr/bin/env bash
# seppia_keepalive.sh — always-on watchdog for the seppia backend (:8003).
#
# Keeps seppia (the agent's LLM backend + reference server) alive 24/7, even when
# you are not logged in (runs as a systemd --user service; linger is enabled).
#
# It YIELDS in two cases so it never fights real work:
#   1. PAUSE flag present  (/tmp/seppia_keepalive.pause)  — you are doing GPU work
#      that needs the VRAM (video gen, SD, manual njn). Set it with `... pause`.
#   2. BENCH lock held     (/tmp/njn_seppia_bench.lock with a live PID) — njn_auto_bench
#      has seppia stopped on purpose. The bench sets/clears this automatically.
#
# Otherwise, if seppia is down, it restarts it with the exact reference command.
#
# Usage:
#   seppia_keepalive.sh loop      # the watchdog loop (what systemd runs)
#   seppia_keepalive.sh pause     # stop auto-restarting (I need the VRAM)
#   seppia_keepalive.sh resume    # start auto-restarting again
#   seppia_keepalive.sh status    # show keepalive + seppia + pause state
set -uo pipefail

SOPHIA="${SOPHIA:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
SEPPIA_BIN="$SOPHIA/build/sm89/seppia"
MODEL_REL="./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SUFFIX_CORPUS="${SUFFIX_CORPUS:-$HOME/.cache/seppia/agent.suffix.bin}"
DRAFTER_REL="./Qwen4-35B-A3B/DFlash2"
PORT=8003
PAUSE_FLAG="/tmp/seppia_keepalive.pause"
BENCH_LOCK="/tmp/njn_seppia_bench.lock"
OWNER_LOCK="${SEPPIA_OWNER_LOCK:-/tmp/seppia_engine.owner}"
LOGDIR="/home/oliverbob/repo/njn/qwen4-engine/logs"
mkdir -p "$LOGDIR" 2>/dev/null
LOG="$LOGDIR/seppia_keepalive.log"
INTERVAL="${KEEPALIVE_INTERVAL:-30}"

log(){ echo "[$(date -Is)] $*" >>"$LOG"; }
paused(){ [ -f "$PAUSE_FLAG" ]; }
bench_owns(){
  [ -f "$BENCH_LOCK" ] || return 1
  local pid; pid="$(cat "$BENCH_LOCK" 2>/dev/null || true)"
  [ -n "$pid" ] && kill -0 "$pid" 2>/dev/null
}
run_owner_active(){
  [ -f "$OWNER_LOCK" ] || return 1
  local pid cmd
  pid="$(tr -dc '0-9' <"$OWNER_LOCK" 2>/dev/null || true)"
  [ -n "$pid" ] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  cmd="$(tr '\0' ' ' <"/proc/$pid/cmdline" 2>/dev/null || true)"
  case "$cmd" in
    *seppia*|*run.sh*) return 0 ;;
    *) return 1 ;;
  esac
}
seppia_up(){ pgrep -f "seppia serve" >/dev/null 2>&1; }

start_seppia(){
  if run_owner_active; then
    log "keepalive: run.sh owns the engine -> not restarting"
    return 0
  fi
  log "keepalive: seppia DOWN + unpaused/unowned -> restarting"
  # caps live in this repo's .env (SEPPIA_CTX / SEPPA_VRAM_BUDGET /
  # SOPHIA_IMAGE_HEADROOM_GB); re-source on every respawn so edits take
  # effect without touching this script. Note: $SOPHIA is the build tree,
  # not the repo — resolve .env relative to this script instead.
  set -a
  REPO="$(cd "$(dirname "$0")/../.." && pwd)"
  [ -f "$REPO/.env" ] && . "$REPO/.env"
  set +a
  (
    cd "$REPO" || exit 1
    setsid nohup "$SOPHIA/engines/seppia/build/sm89/seppia" serve \
      "$SOPHIA/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
      --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx "${SEPPIA_CTX:-1048576}" \
      --vram-budget "${SEPPA_VRAM_BUDGET:-12gb}" --host 127.0.0.1 --port "$PORT" --model-id qwen4-dflash \
      --drafter-path "$SOPHIA/models/DFlash2" --suffix-corpus "$SUFFIX_CORPUS" \
      --kv-host-budget 4gb --kv-disk auto \
      >>"$REPO/logs/seppia.keepalive.log" 2>&1 &
  )
  for i in $(seq 1 300); do
    ss -ltn 2>/dev/null | grep -q ":$PORT " && { log "keepalive: seppia up after ~$((i*2))s"; return; }
    sleep 2
  done
  log "keepalive: WARNING seppia not up after 600s"
}

cmd="${1:-loop}"
case "$cmd" in
  loop)
    log "keepalive: started (interval=${INTERVAL}s, pause=$PAUSE_FLAG)"
    while true; do
      if paused; then
        : # user owns the GPU; hands off
      elif [ -f "$BENCH_LOCK" ] && kill -0 "$(cat "$BENCH_LOCK" 2>/dev/null)" 2>/dev/null; then
        : # bench owns seppia; hands off
      elif run_owner_active; then
        : # run.sh is starting/owning the engine; hands off
      elif ! seppia_up; then
        start_seppia
      fi
      sleep "$INTERVAL"
    done
    ;;
  pause)  touch "$PAUSE_FLAG"; echo "PAUSED — keepalive will not touch seppia (rm $PAUSE_FLAG or '$0 resume' to re-enable)" ;;
  resume) rm -f "$PAUSE_FLAG"; echo "RESUMED — keepalive will keep seppia up again" ;;
  status)
    echo "keepalive service: $(systemctl --user is-active seppia-keepalive.service 2>/dev/null || echo unknown)"
    echo "pause flag:        $([ -f "$PAUSE_FLAG" ] && echo "PRESENT (paused)" || echo absent)"
    echo "bench lock:        $([ -f "$BENCH_LOCK" ] && echo "held by $(cat "$BENCH_LOCK" 2>/dev/null)" || echo absent)"
    echo "seppia process:    $(pgrep -f 'seppia serve' >/dev/null 2>&1 && echo "up (pid $(pgrep -f 'seppia serve' | head -1))" || echo DOWN)"
    echo ":$PORT listening:  $(ss -ltn 2>/dev/null | grep -q ":$PORT " && echo yes || echo no)"
    ;;
  *) echo "unknown command: $cmd (expected loop|pause|resume|status)"; exit 2 ;;
esac