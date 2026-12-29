#!/usr/bin/env bash
# slots_window.sh — SLOTS=4 concurrent-serving smoke window with guaranteed restore.
#
# Verifies qwen4-engine serves 4 concurrent connections on one VRAM-resident
# model (llama-server --parallel 4), then returns the machine to production.
#
# Restore ownership: fullvram_serve.sh's own EXIT trap restores seppia, the
# bench lock, keepalive, and co-tenants. This driver adds preflight, probe
# rounds, ginto-timer handling, a df2->plain fallback, and a final health
# verification.
#
# Launch:  cd ~/repo/njn/qwen4-engine && setsid nohup bash scripts/slots_window.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/slots_window.<stamp>.log  (+ slots_window.<stamp>.engine.log)
# Abort:   pkill -f slots_window   (trap still restores the machine)
set -u
cd "$(dirname "$0")/.."
QWEN_DIR="$PWD"
ROOT_DIR="$(dirname "$QWEN_DIR")"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="$QWEN_DIR/logs/slots_window.$STAMP.log"
ENGINE_LOG="$QWEN_DIR/logs/slots_window.$STAMP.engine.log"
mkdir -p "$QWEN_DIR/logs"
exec >>"$LOG" 2>&1

log(){ echo "[slots] $(date +%H:%M:%S) $*"; }

RUN_PID=""
TIMER_STOPPED=0

cleanup(){
  log "=== cleanup ==="
  if [ -n "$RUN_PID" ] && kill -0 "$RUN_PID" 2>/dev/null; then
    log "stopping engine pid $RUN_PID (fullvram trap restores seppia)"
    kill -TERM "$RUN_PID" 2>/dev/null
    local i=0
    while [ "$i" -lt 120 ] && kill -0 "$RUN_PID" 2>/dev/null; do sleep 2; i=$((i+2)); done
    kill -KILL "$RUN_PID" 2>/dev/null || true
  fi
  pkill -TERM -f "llama.cpp/build/bin/llama-server" 2>/dev/null || true
  sleep 3
  pkill -KILL -f "llama.cpp/build/bin/llama-server" 2>/dev/null || true
  local i=0
  while [ "$i" -lt 600 ]; do
    if curl -sf -m 10 http://127.0.0.1:8003/v1/models >/dev/null 2>&1; then
      log "production seppia :8003 healthy (pid $(pgrep -x seppia | head -1))"
      break
    fi
    sleep 2; i=$((i+2))
  done
  [ "$i" -ge 600 ] && log "WARN: seppia not healthy after 600s — check logs"
  if [ "$TIMER_STOPPED" = 1 ]; then
    systemctl --user start ginto-recovery.timer 2>/dev/null && log "ginto timer re-enabled"
  fi
  log "=== cleanup done ==="
}
trap cleanup EXIT
trap 'log "INT/TERM received"; exit 130' INT TERM
trap 'log "HUP received"; exit 129' HUP

launch_engine(){ # launch_engine [extra-env-assignments]
  ( cd "$ROOT_DIR" && setsid nohup env SLOTS=4 $1 ./run.sh >"$ENGINE_LOG" 2>&1 </dev/null & )
  sleep 5
  RUN_PID=""
  local i=0
  while [ -z "$RUN_PID" ] && [ "$i" -lt 30 ]; do
    RUN_PID=$(pgrep -f "fullvram_serve.sh" | head -1)
    [ -z "$RUN_PID" ] && { sleep 2; i=$((i+2)); }
  done
  log "engine launched (pid ${RUN_PID:-<unknown>}) env: SLOTS=4 $1"
}

wait_backend(){ # wait_backend <timeout_s> -> 0 healthy | 1 died | 2 timeout
  local i=0
  while [ "$i" -lt "$1" ]; do
    curl -sf -m 3 http://127.0.0.1:8082/health >/dev/null 2>&1 && return 0
    if [ -n "$RUN_PID" ] && ! kill -0 "$RUN_PID" 2>/dev/null; then return 1; fi
    sleep 2; i=$((i+2))
  done
  return 2
}

log "=== slots window start (pid $$) ==="
# ---- preflight ----
# NOTE: only self-match-safe process patterns here. A bare `pgrep -f
# "fullvram_serve.sh"` matches ANY shell whose command line mentions the
# script (e.g. the launcher's own `bash -n` check) — false-aborted 01:11.
if pgrep -x llama-server >/dev/null 2>&1; then
  log "ABORT: llama-server already running"; exit 2
fi
if pgrep -f "fullvram_serve\.sh (df2|mtp3|plain|hybrid)" >/dev/null 2>&1; then
  log "ABORT: fullvram_serve.sh already running"; exit 2
fi
if ss -ltn 2>/dev/null | grep -q ':8082 '; then
  log "ABORT: backend port 8082 already bound"; exit 2
fi
if ! curl -sf -m 5 http://127.0.0.1:8003/v1/models >/dev/null 2>&1; then
  log "ABORT: production seppia not reachable — unexpected state"; exit 2
fi
systemctl --user stop ginto-recovery.timer 2>/dev/null && TIMER_STOPPED=1
log "ginto timer stopped; preflight OK (seppia healthy, no stray engines)"

# ---- launch: shipping config (df2), SLOTS=4 ----
launch_engine ""
wait_backend 900; rc=$?
if [ "$rc" -eq 1 ]; then
  log "df2 engine died during load; tail:"; tail -25 "$ENGINE_LOG"
  log "retrying plain (DRAFTER=none) after clearing any restoring seppia"
  pkill -TERM -x seppia 2>/dev/null || true
  i=0; while [ "$i" -lt 60 ] && pgrep -x seppia >/dev/null; do sleep 2; i=$((i+2)); done
  launch_engine "DRAFTER=none"
  wait_backend 900; rc=$?
fi
if [ "$rc" -ne 0 ]; then
  log "engine failed to become healthy (rc=$rc); aborting to cleanup"
  tail -25 "$ENGINE_LOG"
  exit 3
fi
log "backend healthy; free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB"

# ---- probes ----
MODEL_ID=$(python3 -c "import json,urllib.request;print(json.load(urllib.request.urlopen('http://127.0.0.1:8082/v1/models',timeout=5))['data'][0]['id'])" 2>/dev/null || echo "qwen4-fullvram-df2")
log "model id: $MODEL_ID"
log "== baseline: 1x256tok T=0 =="
SLOTS_MODEL="$MODEL_ID" python3 "$QWEN_DIR/scripts/slots_probe.py" http://127.0.0.1:8082/v1/chat/completions 1
log "== concurrent round 1: 4x256tok T=0 =="
SLOTS_MODEL="$MODEL_ID" python3 "$QWEN_DIR/scripts/slots_probe.py" http://127.0.0.1:8082/v1/chat/completions 4
log "== concurrent round 2: 4x256tok T=0 =="
SLOTS_MODEL="$MODEL_ID" python3 "$QWEN_DIR/scripts/slots_probe.py" http://127.0.0.1:8082/v1/chat/completions 4
log "window complete; cleanup runs via trap"