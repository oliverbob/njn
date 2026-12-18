#!/usr/bin/env bash
# night_window.sh - exclusive-GPU test window with guaranteed recovery.
#
# Usage: night_window.sh <label> <cmd> [args...]
#
# The reference stack on this box is kept alive by a keepalive loop in the
# user's terminal session (bash, parent of the seppia process). That loop
# restarts seppia within ~60s of it dying, which breaks exclusive windows.
# This wrapper:
#   1. preflight: exactly one seppia, healthy on :8003, parent is bash
#   2. arms a failsafe watchdog (auto SIGCONT of the loop if we die)
#   3. SIGSTOPs the keepalive loop, stops seppia, stops co-tenant VRAM
#      services (sdxs-api, wangp), waits for the VRAM gate
#   4. runs the payload under `timeout`
#   5. ALWAYS restores (EXIT trap): SIGCONT the loop (it restarts seppia),
#      restart the services, verify :8003 health, manual-start fallback
#
# Exit codes: 0 payload ok + recovery verified; 2 preflight abort;
# 3 payload ran but recovery unverified (LOUD - check logs/night/).
set -u

LABEL="${1:?usage: night_window.sh <label> <cmd> [args...]}"
shift
[ $# -ge 1 ] || { echo "night_window: no payload given" >&2; exit 2; }

ENG="$HOME/repo/njn/qwen4-engine"
TS="$(date +%Y%m%d-%H%M%S)"
OUT="$ENG/logs/night/$TS.$LABEL"
mkdir -p "$ENG/logs/night" "$OUT"
exec > >(tee -a "$OUT/window.log") 2>&1

log() { echo "[$(date '+%F %T')] $*"; }

vram_used() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
vram_free() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

REQUIRED_FREE="${REQUIRED_FREE:-21000}"
PAYLOAD_TIMEOUT="${PAYLOAD_TIMEOUT:-3600}"
FAILSAFE_SECS="${FAILSAFE_SECS:-5400}"
SERVICES="sdxs-api.service wangp.service"

RESTORED=0
FAILSAFE_PID=""
MON_PID=""
SERVICES_STOPPED=""

restore_all() {
    [ "$RESTORED" = 1 ] && return 0
    RESTORED=1
    local rc=0
    log "restore: killing failsafe watchdog"
    [ -n "$FAILSAFE_PID" ] && kill "$FAILSAFE_PID" 2>/dev/null
    # unfreeze the keepalive loop: it restarts seppia by itself
    if [ -n "$MON_PID" ]; then
        log "restore: SIGCONT keepalive loop (pid $MON_PID)"
        kill -CONT "$MON_PID" 2>/dev/null || rc=1
    fi
    # bring co-tenant services back
    local svc
    for svc in $SERVICES_STOPPED; do
        log "restore: restarting $svc"
        systemctl --user start "$svc" 2>/dev/null || { log "restore: WARN failed to start $svc"; rc=1; }
    done
    # seppia may come back via a keepalive loop if one exists; empirically it
    # usually does not, so manual-start it ourselves rather than wait
    local ok=0 i
    for i in $(seq 1 18); do   # up to 90s for a loop-driven restart
        pgrep -x seppia >/dev/null 2>&1 && break
        sleep 5
    done
    if ! pgrep -x seppia >/dev/null 2>&1; then
        log "restore: no seppia process 90s after CONT; manual start"
        ( cd "$HOME/repo/sophia" && EXTRA_ARGS="--vram-budget 18gb" \
          setsid nohup ./run.sh >> "$OUT/recover-manual.log" 2>&1 </dev/null & )
    fi
    for i in $(seq 1 120); do   # up to 10 min for health
        if curl -sf -m 3 http://127.0.0.1:8003/health >/dev/null 2>&1; then ok=1; break; fi
        sleep 5
    done
    if [ "$ok" != 1 ]; then
        log "restore: FAILED - seppia not healthy on :8003 after 12 min. MANUAL INTERVENTION NEEDED."
        return 1
    fi
    log "restore: seppia healthy; gpu used=$(vram_used) MiB free=$(vram_free) MiB"
    return $rc
}
trap 'restore_all || true' EXIT
trap 'restore_all; exit 130' TERM INT

# ---------- preflight ----------
SEPP_PIDS="$(pgrep -x seppia 2>/dev/null || true)"
N_SEPP="$(echo "$SEPP_PIDS" | grep -c . || true)"
if [ "$N_SEPP" != 1 ]; then
    log "ABORT: expected exactly one seppia process, found $N_SEPP: [$SEPP_PIDS]"
    exit 2
fi
SEPP_PID="$SEPP_PIDS"
MON_PID="$(ps -o ppid= -p "$SEPP_PID" | tr -d ' ')"
MON_CMD="$(ps -o cmd= -p "$MON_PID" 2>/dev/null || true)"
case "$MON_PID" in
    ''|*[!0-9]*) log "ABORT: cannot resolve seppia parent"; exit 2 ;;
esac
case "$MON_CMD" in
    *bash*) ;;
    *) log "ABORT: seppia parent $MON_PID is not bash ('$MON_CMD'); keepalive model invalid"; exit 2 ;;
esac
if ! curl -sf -m 5 http://127.0.0.1:8003/health >/dev/null 2>&1; then
    log "ABORT: seppia on :8003 not healthy before window"
    exit 2
fi
MON_STATE="$(ps -o stat= -p "$MON_PID" | tr -d ' ')"
log "preflight OK: seppia=$SEPP_PID keepalive-bash=$MON_PID (state $MON_STATE) gpu used=$(vram_used) free=$(vram_free)"
{
    echo "label=$LABEL ts=$TS"
    echo "seppia_pid=$SEPP_PID monitor_pid=$MON_PID monitor_state=$MON_STATE"
    echo "gpu_used=$(vram_used) gpu_free=$(vram_free)"
    for svc in $SERVICES; do echo "$svc=$(systemctl --user is-active "$svc" 2>&1)"; done
} > "$OUT/presume.txt"

# ---------- freeze keepalive + evict ----------
WRAPPER_PID=$$
(
    sleep "$FAILSAFE_SECS"
    kill -CONT "$MON_PID" 2>/dev/null
    echo "[failsafe] auto-CONT fired after ${FAILSAFE_SECS}s"
    if ! kill -0 "$WRAPPER_PID" 2>/dev/null; then
        sleep 60
        if ! pgrep -x seppia >/dev/null 2>&1; then
            echo "[failsafe] wrapper gone, no seppia; manual start"
            cd "$HOME/repo/sophia" && EXTRA_ARGS="--vram-budget 18gb" \
                setsid nohup ./run.sh >> "$OUT/failsafe-recover.log" 2>&1 </dev/null &
        fi
    fi
) &
FAILSAFE_PID=$!
log "failsafe watchdog armed (auto-CONT after ${FAILSAFE_SECS}s, pid $FAILSAFE_PID)"

kill -STOP "$MON_PID" || { log "ABORT: SIGSTOP failed"; exit 2; }
sleep 1
MON_STATE="$(ps -o stat= -p "$MON_PID" | tr -d ' ')"
case "$MON_STATE" in
    T*) log "keepalive loop frozen (state $MON_STATE)" ;;
    *) log "ABORT: monitor state is '$MON_STATE' after SIGSTOP, not frozen"; exit 2 ;;
esac

log "stopping seppia via run.sh stop"
( cd "$HOME/repo/sophia" && ./run.sh stop ) >> "$OUT/stop.log" 2>&1 || log "WARN: run.sh stop reported failure"
for _ in $(seq 1 60); do
    [ "$(vram_used)" -lt 4000 ] && break
    sleep 2
done
log "seppia stopped; gpu used=$(vram_used) free=$(vram_free)"

for svc in $SERVICES; do
    if [ "$(systemctl --user is-active "$svc" 2>&1)" = active ]; then
        log "stopping co-tenant $svc"
        systemctl --user stop "$svc" && SERVICES_STOPPED="$SERVICES_STOPPED $svc"
    fi
done
for _ in $(seq 1 60); do
    [ "$(vram_free)" -ge "$REQUIRED_FREE" ] && break
    sleep 2
done
FREE=$(vram_free)
if [ "$FREE" -lt "$REQUIRED_FREE" ]; then
    log "ABORT: free VRAM $FREE < $REQUIRED_FREE after eviction; restoring"
    exit 2   # EXIT trap restores everything
fi
log "VRAM gate passed: free=$FREE MiB (need $REQUIRED_FREE)"

# ---------- payload ----------
log "payload: $* (timeout ${PAYLOAD_TIMEOUT}s)"
timeout "$PAYLOAD_TIMEOUT" "$@" > "$OUT/payload.log" 2>&1
PAYLOAD_RC=$?
log "payload rc=$PAYLOAD_RC"

# ---------- restore ----------
if restore_all; then
    log "WINDOW OK: label=$LABEL payload_rc=$PAYLOAD_RC"
    echo "$TS $LABEL payload_rc=$PAYLOAD_RC restored=ok" >> "$ENG/logs/night/INDEX.md"
    [ "$PAYLOAD_RC" -eq 0 ] && exit 0 || exit 1
else
    log "WINDOW DEGRADED: label=$LABEL payload_rc=$PAYLOAD_RC restored=FAILED"
    echo "$TS $LABEL payload_rc=$PAYLOAD_RC restored=FAILED" >> "$ENG/logs/night/INDEX.md"
    exit 3
fi