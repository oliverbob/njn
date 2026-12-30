#!/usr/bin/env bash
# seppia_autorecover.sh - run GPU work that takes seppia down, and guarantee it
# comes back up afterwards. Written for the agent workflow: the agent serving
# THIS box inferencing on seppia (:8003) launches benchmark windows that stop
# seppia; without a guaranteed restore the agent's own brain is gone until a
# human notices. This script makes the restore part of the command itself.
#
# Subcommands:
#   run [--timeout SECS] [--no-probe] <cmd...>
#       Hold the keepalive bench lock, run <cmd...> (a window script, serve
#       script, anything), release the lock, then bring seppia back: the
#       keepalive watchdog normally restarts it within one interval once the
#       lock is gone; if it does not, start it with the canonical command
#       (mirrors seppia_keepalive.sh - keep the two in sync). Then wait until
#       :8003 actually serves, gated by a 1-token inference probe, and exit 0
#       only when seppia is usable. --timeout kills a hung <cmd> first (its
#       own traps still restore). --no-probe skips the inference gate.
#   wait [SECS]
#       Block until :8003 serves (default: up to 600s). Exit 0 = healthy.
#       The agent calls this before resuming work after a window.
#   status
#       One-shot: keepalive service, pause flag, bench lock holder, seppia
#       process, :8003 listener, health.
#
# The bench lock (/tmp/njn_seppia_bench.lock) is the same contract
# seppia_keepalive.sh already honors: it yields while a live PID holds it.
# A stale lock (killed holder) is ignored by the watchdog, so even a
# SIGKILLed run degrades to "watchdog restarts seppia on its own".
#
# Usage:
#   bash scripts/seppia_autorecover.sh run bash scripts/hybrid_window.sh
#   bash scripts/seppia_autorecover.sh wait 900
#   bash scripts/seppia_autorecover.sh status
set -u

SEPPIA_HOME="${SOPHIA:-$HOME/repo/sophia}"
SEPPIA_BIN="$SEPPIA_HOME/build/sm89/seppia"
MODEL_REL="./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFTER_REL="./Qwen4-35B-A3B/DFlash2"
SUFFIX_CORPUS="${SUFFIX_CORPUS:-$HOME/.cache/seppia/agent.suffix.bin}"
PORT="${SEPPIA_PORT:-8003}"
BENCH_LOCK="/tmp/njn_seppia_bench.lock"
PAUSE_FLAG="/tmp/seppia_keepalive.pause"
URL="http://127.0.0.1:$PORT"

log() { echo "[autorecover] $(date +%H:%M:%S) $*"; }

seppia_proc() { pgrep -f "seppia serve" 2>/dev/null | head -1; }

healthy() { curl -sf -m 5 "$URL/v1/models" >/dev/null 2>&1; }

# true readiness: a tiny completion must come back (the HTTP server can be up
# while the model is still loading)
probe_ready() { # probe_ready <timeout_secs>
  local t="${1:-300}" code body
  body=$(curl -s -m "$t" "$URL/v1/chat/completions" \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen4-dflash","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"stream":false}' 2>/dev/null)
  code=$?
  [ "$code" -eq 0 ] && echo "$body" | grep -q '"choices"'
}

wait_healthy() { # wait_healthy <max_secs> -> 0 healthy, 1 timeout
  local max="${1:-600}" i=0
  while [ "$i" -lt "$max" ]; do
    healthy && return 0
    sleep 5; i=$((i+5))
  done
  return 1
}

start_seppia_manual() {
  # canonical command, mirrored from seppia_keepalive.sh start_seppia()
  log "starting seppia manually (canonical keepalive command)"
  (
    cd "$SEPPIA_HOME" || exit 1
    setsid nohup "$SEPPIA_BIN" serve \
      "$MODEL_REL" \
      --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
      --vram-budget 18gb --host 0.0.0.0 --port "$PORT" --model-id qwen4-dflash \
      --drafter-path "$DRAFTER_REL" --suffix-corpus "$SUFFIX_CORPUS" \
      --kv-host-budget 4gb --kv-disk auto \
      >>"$SEPPIA_HOME/seppia.keepalive.log" 2>&1 &
  )
}

cmd_run() {
  local timeout_secs=0 no_probe=0
  while [ $# -gt 0 ]; do
    case "$1" in
      --timeout)  timeout_secs="$2"; shift 2 ;;
      --no-probe) no_probe=1; shift ;;
      --) shift; break ;;
      *) break ;;
    esac
  done
  [ $# -gt 0 ] || { log "run: no command given"; exit 2; }

  # 1. take the bench lock so the watchdog stays off during the work
  echo $$ > "$BENCH_LOCK"
  log "run: bench lock held (pid $$); cmd: $*"

  # 2. run the work; --timeout kills it if it hangs (its traps still fire on TERM)
  local rc=0
  if [ "$timeout_secs" -gt 0 ]; then
    timeout --foreground -k 30 "$timeout_secs" "$@" || rc=$?
    [ "$rc" -eq 124 ] && log "run: command hit the ${timeout_secs}s timeout (killed)"
  else
    "$@" || rc=$?
  fi
  log "run: command exited rc=$rc"

  # 3. release the lock ONLY if we still hold it (a nested script may have
  #    taken over and already released it - e.g. fullvram_serve.sh)
  if [ "$(cat "$BENCH_LOCK" 2>/dev/null)" = "$$" ]; then
    rm -f "$BENCH_LOCK"
    log "run: bench lock released"
  else
    log "run: bench lock no longer held by us; leaving it"
  fi

  # 4. bring seppia back: prefer the keepalive watchdog (canonical command),
  #    fall back to a manual start if it does not pick it up
  local i=0
  while [ "$i" -lt 120 ]; do
    [ -n "$(seppia_proc)" ] && break
    sleep 2; i=$((i+2))
  done
  if [ -n "$(seppia_proc)" ]; then
    log "run: seppia process is back (pid $(seppia_proc)); waiting for it to serve"
  else
    [ -f "$PAUSE_FLAG" ] && log "run: WARN pause flag present but seppia is down - starting it anyway (remove $PAUSE_FLAG to keep it paused)"
    start_seppia_manual
    local j=0
    while [ "$j" -lt 60 ]; do
      [ -n "$(seppia_proc)" ] && break
      sleep 2; j=$((j+2))
    done
  fi

  # 5. gate on real readiness: HTTP healthy, then a 1-token completion
  if ! wait_healthy 600; then
    log "run: FAIL seppia not serving after 600s - manual intervention needed"
    exit 1
  fi
  log "run: seppia HTTP is up"
  if [ "$no_probe" -eq 0 ]; then
    if probe_ready 300; then
      log "run: seppia READY (1-token probe ok)"
    else
      log "run: WARN seppia HTTP up but the inference probe failed - check $SEPPIA_HOME/seppia.keepalive.log"
      exit 1
    fi
  fi
  log "run: done (seppia restored)"
}

cmd_wait() {
  local max="${1:-600}"
  if wait_healthy "$max"; then
    log "wait: seppia is serving (: $PORT healthy)"
    exit 0
  fi
  log "wait: seppia NOT healthy after ${max}s"
  exit 1
}

cmd_status() {
  echo "keepalive service: $(systemctl --user is-active seppia-keepalive.service 2>/dev/null || echo unknown)"
  echo "pause flag:        $([ -f "$PAUSE_FLAG" ] && echo PRESENT || echo absent)"
  local lockpid
  lockpid=$(cat "$BENCH_LOCK" 2>/dev/null)
  if [ -n "$lockpid" ] && kill -0 "$lockpid" 2>/dev/null; then
    echo "bench lock:        held by live pid $lockpid"
  elif [ -n "$lockpid" ]; then
    echo "bench lock:        stale (pid $lockpid dead)"
  else
    echo "bench lock:        absent"
  fi
  echo "seppia process:    $(seppia_proc >/dev/null && echo "up (pid $(seppia_proc))" || echo DOWN)"
  echo ":$PORT listening:  $(ss -ltn 2>/dev/null | grep -q ":$PORT " && echo yes || echo no)"
  if healthy; then echo "health:          OK (/v1/models)"; else echo "health:          FAIL"; fi
}

case "${1:-}" in
  run)    shift; cmd_run "$@" ;;
  wait)   shift; cmd_wait "${1:-600}" ;;
  status) cmd_status ;;
  *|-h|--help|help)
    sed -n '2,30p' "$0" | sed 's/^# \{0,1\}//'
    exit 2 ;;
esac