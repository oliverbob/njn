#!/usr/bin/env bash
# seppia_ab_window.sh — A/B the RUNNING seppia (v0.6.4-era sophia build) against the
# freshly pulled upstream build (~/repo/seppia/build/sm89/seppia, v0.8.0+) in one
# position-matched window: old -> new -> old (A-B-A reversal per repo methodology).
#
# Recovery contract (same as hybrid_window.sh / fullvram_serve.sh):
#   - claims /tmp/njn_seppia_bench.lock (keepalive watchdog yields while our PID lives)
#   - stops ginto-recovery.timer for the window, re-enables on restore
#   - EXIT trap ALWAYS restores the canonical old seppia (18gb budget command,
#     port 8003), restarts any co-tenant services it stopped, releases the lock.
#     A stale lock + dead window script is backstopped by the keepalive watchdog.
#
# Launch:  cd ~/repo/njn/qwen4-engine && setsid nohup bash scripts/seppia_ab_window.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/seppia_ab.<stamp>.log        main log
#          logs/seppia_ab.<stamp>.summary    one JSON line per probe run
#          logs/seppia_ab.<stamp>.new.log    candidate server output
# Abort:   pkill -f seppia_ab_window.sh      (trap still restores the machine)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="logs/seppia_ab.$STAMP.log"
SUMMARY="logs/seppia_ab.$STAMP.summary"
NEW_LOG="logs/seppia_ab.$STAMP.new.log"
mkdir -p logs
exec >>"$LOG" 2>&1

SOPHIA="$HOME/repo/sophia"
OLD_BIN="$SOPHIA/build/sm89/seppia"
NEW_BIN="$HOME/repo/seppia/build/sm89/seppia"
NEW_SRC_REPO="$HOME/repo/seppia"
MODEL_REL="./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFTER_REL="./Qwen4-35B-A3B/DFlash2"
CORPUS="$HOME/.cache/seppia/agent.suffix.bin"
PORT=8003
URL="http://127.0.0.1:8003"
BENCH_LOCK=/tmp/njn_seppia_bench.lock
PAUSE_FLAG=/tmp/seppia_keepalive.pause
PROBE="$ROOT/scripts/parity_probe.py"
PROMPTS="$ROOT/prompts/parity_prompts.txt"
REQUIRED_FREE=20000          # MiB free needed before loading the candidate
LOAD_TIMEOUT=900             # s; cold loads observed >5min
GRACE=30                     # s before touching the live session
SERVICES_STOPPED=()
CAND_PID=""
RESTORED=0

log(){ echo "[ab] $(date +%H:%M:%S) $*"; }
free_mib(){ nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
seppia_pid(){ pgrep -x seppia | head -1; }

wait_listen(){ # wait_listen <timeout_s> -> 0 if :8003 listening
  local t=0
  while [ "$t" -lt "$1" ]; do
    ss -ltn 2>/dev/null | grep -q ":$PORT " && return 0
    sleep 2; t=$((t+2))
  done
  return 1
}

wait_free(){ # wait_free <target_mib> <timeout_s>
  local t=0
  while [ "$t" -lt "$2" ]; do
    [ "$(free_mib)" -ge "$1" ] && return 0
    sleep 2; t=$((t+2))
  done
  [ "$(free_mib)" -ge "$1" ]
}

stop_seppia_any(){ # SIGTERM whatever seppia is running, wait for exit + drain
  local p
  p=$(seppia_pid)
  if [ -n "$p" ]; then
    log "stopping seppia pid $p (SIGTERM)"
    kill -TERM "$p" 2>/dev/null
    local t=0
    while [ "$t" -lt 30 ] && kill -0 "$p" 2>/dev/null; do sleep 1; t=$((t+1)); done
    kill -0 "$p" 2>/dev/null && { log "SIGTERM ignored; SIGKILL"; kill -KILL "$p" 2>/dev/null; sleep 2; }
  fi
  wait_free "$REQUIRED_FREE" 240 || log "WARN: VRAM still short after stop (free=$(free_mib) MiB)"
}

start_old(){ # canonical old seppia (exact keepalive command); idempotent
  [ "$RESTORED" = 1 ] && return 0
  RESTORED=1
  if [ -n "$(seppia_pid)" ]; then log "restore: seppia already running"; return 0; fi
  log "restore: starting canonical old seppia (detached)"
  (
    cd "$HOME/repo/sophia" || exit 1
    setsid nohup "$HOME/repo/sophia/build/sm89/seppia" serve "$MODEL_REL" \
      --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
      --vram-budget 18gb --host 0.0.0.0 --port "$PORT" --model-id qwen4-dflash \
      --drafter-path ./Qwen4-35B-A3B/DFlash2 --suffix-corpus "$CORPUS" \
      --kv-host-budget 4gb --kv-disk auto \
      >>"$HOME/repo/sophia/seppia.ab_restore.$STAMP.log" 2>&1 &
  )
  if wait_listen "$LOAD_TIMEOUT"; then log "restore: listening after ~${LOAD_TIMEOUT}s budget"; return 0; fi
  log "restore: WARNING not listening within budget; check sophia/seppia.ab_restore.$STAMP.log"
  return 1
}

health_check(){ # 1-token completion; returns 0 if healthy
  local j=0
  while [ "$j" -lt 60 ]; do
    if curl -sf -m 15 "$URL/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"model":"qwen4-dflash","messages":[{"role":"user","content":"hi"}],"max_tokens":1,"temperature":0}' >/dev/null 2>&1; then
      return 0
    fi
    sleep 2; j=$((j+2))
  done
  return 1
}

restore(){
  log "=== restore phase ==="
  # kill candidate if somehow still alive
  if [ -n "$CAND_PID" ] && kill -0 "$CAND_PID" 2>/dev/null; then
    kill -TERM "$CAND_PID" 2>/dev/null; sleep 5
    kill -KILL "$CAND_PID" 2>/dev/null || true
  fi
  # if the NEW binary is what's running, stop it before restoring old
  local p exe
  p=$(seppia_pid)
  if [ -n "$p" ]; then
    exe=$(readlink -f "/proc/$p/exe" 2>/dev/null || true)
    case "$exe" in
      "$NEW_BIN"|"$HOME/repo/seppia/build/sm89/seppia") log "restore: candidate still running; stopping"; stop_seppia_any ;;
    esac
  fi
  # only drain-wait if nothing is serving (when the old server is already
  # restored it holds ~19 GiB by design and free will never reach REQUIRED_FREE)
  [ -n "$(seppia_pid)" ] || wait_free "$REQUIRED_FREE" 120 || true
  start_old
  if health_check; then log "restore: health check OK (1-token completion)"; else log "restore: WARNING health check failed"; fi
  local svc
  for svc in "${SERVICES_STOPPED[@]:-}"; do
    [ -n "$svc" ] || continue
    log "restore: restarting $svc"
    systemctl --user start "$svc" >/dev/null 2>&1 || log "restore: WARN failed to restart $svc"
  done
  systemctl --user start ginto-recovery.timer >/dev/null 2>&1 || true
  rm -f /tmp/seppia_keepalive.pause
  [ "$(cat /tmp/njn_seppia_bench.lock 2>/dev/null)" = "$$" ] && rm -f /tmp/njn_seppia_bench.lock
  log "restore: done"
}
trap restore EXIT
trap 'log "INT/TERM received"; exit 130' INT TERM
trap 'log "HUP received"; exit 129' HUP

probe_pass(){ # probe_pass <tag> <record:0|1> — one pass over all prompts
  local tag="$1" record="$2" prompt i=0
  local sum="$SUMMARY"; [ "$record" = 1 ] || sum=/dev/null
  while IFS= read -r prompt || [ -n "$prompt" ]; do
    [ -n "$prompt" ] || continue
    i=$((i+1))
    PARITY_MODEL=qwen4-dflash PARITY_SUMMARY="$sum" \
      python3 "$ROOT/scripts/parity_probe.py" "$URL/v1/chat/completions" "$prompt" 256 "$tag-p$i" \
      >>"$LOG" 2>&1
  done < "$PROMPTS"
}

probe_position(){ # probe_position <tag> — warmup + 3 recorded passes
  local tag="$1" p
  log "probing position '$tag' (warmup + 3 passes x $(grep -c . "$PROMPTS") prompts)"
  probe_pass "$tag-warm" 0
  # NB: probe_pass arg2 is the record flag (0/1), NOT a pass number —
  # recording all three passes (an earlier version passed $p and silently
  # dropped passes 2-3 to /dev/null).
  for p in 1 2 3; do probe_pass "$tag" 1; done
}

log "=== seppia A/B window start (pid $$, stamp $STAMP) ==="
log "old binary: $HOME/repo/sophia/build/sm89/seppia"
log "new binary: $NEW_BIN"

# ---- preflight ---------------------------------------------------------------
if [ ! -x "$NEW_BIN" ]; then log "ABORT: new binary missing/not executable"; exit 2; fi
NEW_VER=$("$NEW_BIN" --version 2>/dev/null | head -1 || echo "?")
OLD_VER=$("$HOME/repo/sophia/build/sm89/seppia" --version 2>/dev/null | head -1 || echo "?")
log "versions: old='$OLD_VER' new='$NEW_VER'"
NEW_GIT=$(git -C "$NEW_SRC_REPO" log -1 --format='%h %s' 2>/dev/null || echo "?")
log "new source: $NEW_GIT"

# claim the bench lock (keepalive yields while our PID lives)
echo $$ > /tmp/njn_seppia_bench.lock
systemctl --user stop ginto-recovery.timer >/dev/null 2>&1 || true
log "bench lock claimed; ginto-recovery.timer stopped for the window"
log "grace ${GRACE}s (live session may be served until phase B)"
sleep "$GRACE"

# ---- phase A: probe the running (old) server -------------------------------
if curl -sf -m 5 "$URL/v1/models" >/dev/null 2>&1; then
  log "phase A: old server reachable; probing"
  probe_position old1
else
  log "phase A: old server NOT reachable; skipping old1 probe"
fi

# ---- phase B: swap to the candidate -----------------------------------------
log "phase B: stopping old server"
stop_seppia_any
if [ "$(free_mib)" -lt "$REQUIRED_FREE" ]; then
  for s in sdxs-api.service wangp.service; do
    [ "$(free_mib)" -ge "$REQUIRED_FREE" ] && break
    if systemctl --user is-active --quiet "$s"; then
      log "phase B: stopping $s (will restart at restore)"
      systemctl --user stop "$s" && SERVICES_STOPPED+=("$s")
      sleep 3
    fi
  done
fi
log "phase B: free=$(free_mib) MiB (need >= $REQUIRED_FREE)"

log "phase B: launching candidate (cwd=$HOME/repo/sophia, canonical args, port $PORT)"
(
  cd "$HOME/repo/sophia" || exit 1
  setsid nohup "$NEW_BIN" serve "$MODEL_REL" \
    --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
    --vram-budget 18gb --host 0.0.0.0 --port "$PORT" --model-id qwen4-dflash \
    --drafter-path ./Qwen4-35B-A3B/DFlash2 --suffix-corpus "$CORPUS" \
    --kv-host-budget 4gb --kv-disk auto \
    >>"$ROOT/$NEW_LOG" 2>&1 &
  echo $! > /tmp/seppia_ab_cand.pid
)
CAND_PID=$(cat /tmp/seppia_ab_cand.pid 2>/dev/null)
if ! wait_listen "$LOAD_TIMEOUT"; then
  log "ABORT: candidate not listening within ${LOAD_TIMEOUT}s; tail of $NEW_LOG:"
  tail -20 "$ROOT/$NEW_LOG" 2>/dev/null
  exit 3   # trap restores old
fi
log "candidate listening; health check"
if ! health_check; then
  log "ABORT: candidate failed health check; tail of $NEW_LOG:"
  tail -20 "$ROOT/$NEW_LOG" 2>/dev/null
  exit 4
fi
log "candidate healthy; probing"
probe_position new

# ---- phase C: restore old and re-probe (position control) ------------------
log "phase C: stopping candidate, restoring old"
stop_seppia_any
start_old
if curl -sf -m 5 "$URL/v1/models" >/dev/null 2>&1 && health_check; then
  log "old restored and healthy; probing old2 (position control)"
  probe_position old2
else
  log "phase C: WARNING old server not healthy after restore; skipping old2 probe"
fi

# ---- summary -----------------------------------------------------------------
log "=== SUMMARY ==="
python3 - "$SUMMARY" <<'EOF'
import json, sys, statistics
rows, ttfts = {}, {}
for ln in open(sys.argv[1]):
    try: r = json.loads(ln)
    except Exception: continue
    if r.get("error") or r.get("decode_tok_s") is None: continue
    cfg = r["label"].rsplit("-p", 1)[0]
    if cfg.endswith("-warm"): continue
    rows.setdefault(cfg, []).append(r["decode_tok_s"])
    ttfts.setdefault(cfg, []).append(r.get("ttft_ms") or 0)
for cfg in sorted(rows):
    v, t = rows[cfg], ttfts.get(cfg) or []
    print("%-8s decode median=%7.1f tok/s (min=%6.1f max=%6.1f, n=%d)"
          % (cfg, statistics.median(v), min(v), max(v), len(v)))
EOF
log "window complete (restore runs via trap)"