#!/usr/bin/env bash
# bench_window.sh - self-healing E2E benchmark window (mission: njn <-> reference parity).
#
# Autorecovery contract: whatever happens (bench failure, timeout, Ctrl-C, kill),
# the EXIT trap restores the machine: stopped systemd user services are restarted
# and the reference server is brought back up detached. Nothing is left paused.
#
# Phases:
#   0. VRAM prep: if free < REQUIRED_FREE (21950 MiB, the full-offload gate),
#      stop VRAM holders (sdxs-api, then wangp-dev) until the gate passes.
#   1. Stop the reference server via its own run.sh (the only sanctioned manager).
#   2. Bench matrix with llama-cli: 2 attempts per config, full per-config logs,
#      mid-window VRAM guard (reclaims if something respawns and steals VRAM).
#   3. Restore (trap): restart stopped services, starts the reference server, print summary.
#
# Launch:  cd <repo>/qwen4-engine && setsid nohup bash scripts/bench_window.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/bench_window.<stamp>.log            (main log + summary)
#          logs/bench_window.<stamp>.<config>.log  (full llama-cli output)
# Abort:   pkill -f bench_window.sh   (trap still restores the reference engine/services)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="logs/bench_window.$STAMP.log"
mkdir -p logs
exec >>"$LOG" 2>&1

REQUIRED_FREE=21950     # MiB - full offload: weights+compute 21.3-21.9 GiB + 8k KV
GRACE=30                # seconds before touching the reference engine (let the agent turn finish)
STOPPED_SERVICES=()

log() { echo "[bench] $(date +%H:%M:%S) $*"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

wait_free() { # wait until free >= $1 MiB, up to $2 seconds
  local want="$1" t="${2:-120}" i=0
  while [ "$(free_mib)" -lt "$want" ] && [ "$i" -lt "${2:-120}" ]; do sleep 2; i=$((i+2)); done
  [ "$(free_mib)" -ge "$want" ]
}

stop_ref_server() {
  (cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || log "WARN: run.sh stop reported failure"
  wait_free 4000 180 || log "WARN: VRAM not fully drained (free=$(free_mib) MiB)"
}

ensure_ref_server() {
  if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; then log "reference: already up"; return 0; fi
  log "reference: starting detached (cold load takes minutes)"
  (cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/the reference server.window.log" 2>&1 </dev/null &)
  sleep 8
  ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN && log "reference: process alive" \
    || log "WARN: the reference engine not up - check ~/repo/sophia/the reference server.window.log"
}

restore() {
  log "=== restore phase ==="
  local svc
  for svc in "${STOPPED_SERVICES[@]:-}"; do
    [ -n "$svc" ] || continue
    log "restore: restarting $svc"
    systemctl --user start "$svc" >/dev/null 2>&1 || log "WARN: failed to restart $svc"
  done
  ensure_ref_server
  log "restore: done"
}
trap restore EXIT
trap 'log "INT/TERM received"; exit 130' INT TERM

log "start (pid $$), log=$LOG, gate: free >= ${REQUIRED_FREE} MiB"
log "grace sleep ${GRACE}s"
sleep "$GRACE"

# ---- phase 1: stop the reference server FIRST (it holds ~20 GiB; the gate below is
#      measured without it - checking before this point can never pass) ----
stop_ref_server
log "the reference engine stopped; free=$(free_mib) MiB"

# ---- phase 0: VRAM prep (evict holders if still short) ---------------------
if [ "$(free_mib)" -lt "$REQUIRED_FREE" ]; then
  for svc in sdxs-api.service wangp-dev; do
    [ "$(free_mib)" -ge "$REQUIRED_FREE" ] && break
    if systemctl --user is-active --quiet "$svc"; then
      log "phase 0: stopping $svc (will restart at the end)"
      if systemctl --user stop "$svc"; then STOPPED_SERVICES+=("$svc"); fi
      sleep 3
      log "phase 0: free=$(free_mib) MiB after $svc"
    fi
  done
fi
log "phase 0 result: free=$(free_mib) MiB (need >= $REQUIRED_FREE)"
[ "$(free_mib)" -lt "$REQUIRED_FREE" ] && { log "ABORT: still short on VRAM; restoring"; exit 3; }

# ---- phase 2: bench matrix ---------------------------------------------------
BIN="$ROOT/llama.cpp/build/bin/llama-cli"
M="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFT="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
P="$ROOT/prompts/long_8k.txt"
KV16="-ctk f16 -ctv f16"
KV8="-ctk f8_e4m3 -ctv f8_e4m3 -ctkd q8_0 -ctvd q8_0"
SUMMARY="logs/bench_window.$STAMP.summary"
: > "$SUMMARY"

run_cfg() { # run_cfg <name> <llama-cli args...>
  local name="$1"; shift
  local slug; slug=$(echo "$name" | tr ' =/' '___')
  local out="logs/bench_window.$STAMP.$slug.log"
  local attempt=1 rc=1 tps=""
  while [ "$attempt" -le 2 ]; do
    log "== $name (attempt $attempt): $*"
    if [ "$(free_mib)" -lt 20000 ]; then
      log "WARN: free VRAM dropped to $(free_mib) MiB mid-window; reclaiming"
      stop_ref_server
    fi
    if timeout 900 "$BIN" -m "$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" \
        -ngl 999 -t 8 -c 8192 -n 256 --temp 0 --seed 3407 \
        -p "$(cat "$ROOT/prompts/long_8k.txt")" --single-turn --no-display-prompt \
        "$@" > "$out" 2>&1; then rc=0; break; else rc=$?; fi
    log "attempt $attempt failed (rc=$rc); tail:"; tail -3 "$out"
    log "compute apps now:"; nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader || true
    attempt=$((attempt + 1)); sleep 5
  done
  [ "$rc" -eq 0 ] && tps=$(grep -aoE "Generation: [0-9.]+ t/s|[0-9.]+ tokens per second" "$out" | tail -1)
  echo "$name | rc=$rc | ${tps:-FAILED}" >> "$SUMMARY"
  log "== $name done: ${tps:-FAILED} (rc=$rc)"
}

DRAFT="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
KV16="-ctk f16 -ctv f16"
KV8="-ctk f8_e4m3 -ctv f8_e4m3 -ctkd q8_0 -ctvd q8_0"

run_cfg "df2-kv-f16-baseline" --spec-type draft-dflash2 -md "$DRAFT" --spec-draft-n-max 8 $KV16
run_cfg "df2-kv-f8-parity"    --spec-type draft-dflash2 -md "$DRAFT" --spec-draft-n-max 8 $KV8
run_cfg "mtp3-kv-f8"          --spec-type draft-mtp --spec-draft-n-max 3 $KV8
run_cfg "plain-kv-f8"         $KV8

log "=== SUMMARY ==="
cat "$SUMMARY"
log "window complete (restore runs via trap)"