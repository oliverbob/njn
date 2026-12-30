#!/usr/bin/env bash
# gpu_window.sh — take the GPU for a benchmark with GUARANTEED seppia recovery.
#
# Lifecycle: pause keepalive -> stop seppia -> run your command -> ALWAYS
# restore seppia (exact original command line) -> verify :8003 -> resume
# keepalive. The restore runs on EXIT no matter how the window ends (error,
# Ctrl-C, timeout), so the box always comes back with a serving path.
#
# Usage:
#   ./gpu_window.sh <command> [args...]     # run command inside the window
#   DRYRUN=1 ./gpu_window.sh <command>      # assemble + verify, kill nothing
#
# Env overrides: SEPPIA_PORT, GPU_WINDOW_LOG
set -uo pipefail

ROOT="/home/oliverbob/repo/njn"
SEPPA_BIN="$ROOT/engines/seppia/build/sm89/seppia"
MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFTER="$ROOT/models/DFlash2"
SUFFIX="$HOME/.cache/seppia/agent.suffix.bin"
PORT="${SEPPIA_PORT:-8003}"
LOG="${GPU_WINDOW_LOG:-$ROOT/logs/gpu_window.log}"
KEEPALIVE="$ROOT/qwen4-engine/scripts/seppia_keepalive.sh"
PAUSE_FLAG="/tmp/seppia_keepalive.pause"
mkdir -p "$(dirname "$LOG")"

ts() { date -Is; }
log() { echo "[$(ts)] $*" | tee -a "$LOG"; }

seppia_up() { curl -sf -m 3 "http://127.0.0.1:$PORT/v1/models" >/dev/null 2>&1; }

stop_seppia() {
    log "stopping seppia (SIGTERM)"
    pkill -TERM -f "seppia serve" 2>/dev/null || true
    for _ in $(seq 1 20); do
        pgrep -f "seppia serve" >/dev/null 2>&1 || { log "seppia stopped"; break; }
        sleep 1
    done
    # orphaned whisper-server from a previous seppia instance can squat ~1 GiB
    pkill -TERM -f "whisper-server" 2>/dev/null || true
    pkill -KILL -f "seppia serve" 2>/dev/null || true
    sleep 2
}

restore_seppia() {
    if seppia_up; then log "seppia already up — nothing to restore"; return 0; fi
    log "restoring seppia (exact original command line)"
    (
        cd "$ROOT" || exit 1
        setsid nohup "$SEPPA_BIN" serve "$MODEL" \
            --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host \
            --ctx 1048576 --vram-budget 17gb --host 0.0.0.0 --port "$PORT" \
            --model-id qwen4-dflash --drafter-path "$DRAFTER" \
            --suffix-corpus "$SUFFIX" --kv-host-budget 4gb --kv-disk auto \
            >>"$ROOT/logs/seppia.restore.log" 2>&1 &
    )
    for i in $(seq 1 300); do
        if seppia_up; then log "seppia RESTORED after ~$((i*2))s"; return 0; fi
        sleep 2
    done
    log "FATAL: seppia not restored after 600s — check $ROOT/logs/seppia.restore.log"
    return 1
}

window() {
    # keepalive out of the way (no-op if the service is inactive)
    [ -f "$KEEPALIVE" ] && bash "$KEEPALIVE" pause >/dev/null 2>&1 || true
    stop_seppia
    "$@"
    local rc=$?
    log "window command finished rc=$rc"
    return $rc
}

cleanup() {
    local rc=$?
    restore_seppia || true
    [ -f "$KEEPALIVE" ] && bash "$KEEPALIVE" resume >/dev/null 2>&1 || true
    log "window closed (command rc=$rc)"
    exit $rc
}

if [ $# -eq 0 ]; then
    echo "usage: $0 <command> [args...]" >&2
    exit 2
fi

if [ "${DRYRUN:-0}" = 1 ]; then
    log "DRYRUN: would run: $*"
    if seppia_up; then log "DRYRUN: seppia currently UP (restore path would no-op)"; fi
    pgrep -af "seppia serve" | head -2 | tee -a "$LOG"
    log "DRYRUN: keepalive pause/resume target: $KEEPALIVE (exists: $([ -f "$KEEPALIVE" ] && echo yes || echo no))"
    log "DRYRUN: model exists: $([ -f "$MODEL" ] && echo yes || echo no); drafter: $([ -d "$DRAFTER" ] && echo yes || echo no); suffix: $([ -f "$SUFFIX" ] && echo yes || echo no)"
    exit 0
fi

trap cleanup EXIT
window "$@"
