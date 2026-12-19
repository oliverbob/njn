#!/usr/bin/env bash
# vram_window.sh — run a command in a temporary VRAM window without losing the
# seppia server that serves this agent.
#
# seppia (`seppia serve`) holds ~17 GB of the 4090. The Rust engine benches
# need the whole card, so a bench window must stop seppia first. This script:
#
#   1. captures the running server's exact argv, cwd, and environment
#   2. stops it gracefully and waits for its VRAM to be released
#   3. runs the given command (stdout/stderr passed through)
#   4. restarts seppia detached (setsid+nohup, survives this shell dying)
#      and waits until it answers again
#
# The restore runs from an EXIT trap armed *before* the server is touched, so
# Ctrl-C / a failed command / a killed shell still brings the server back. If
# everything fails, run:  scripts/vram_window.sh restore
#
# Usage:
#   scripts/vram_window.sh status              # server state + free VRAM
#   scripts/vram_window.sh restore             # (re)start seppia if it is down
#   scripts/vram_window.sh <cmd> [args...]    # window: stop -> cmd -> restore
#
# Env overrides:
#   SEPPIA_MATCH   pgrep pattern for the server   (default: build/sm89/seppia serve)
#   HEALTH_URL     readiness probe URL            (default: http://127.0.0.1:8003/v1/models)
#   RESTORE_LOG    log of the restored server     (default: /tmp/seppia_restore.log)
set -euo pipefail

SEPPIA_MATCH="${SEPPIA_MATCH:-build/sm89/seppia serve}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8003/v1/models}"
RESTORE_LOG="${RESTORE_LOG:-/tmp/seppia_restore.log}"

STATE_DIR=/tmp/vram_window
CMDLINE_FILE="$STATE_DIR/cmdline"      # raw NUL-separated argv
ENVIRON_FILE="$STATE_DIR/environ"      # raw NUL-separated KEY=VALUE
CWD_FILE="$STATE_DIR/cwd"
ACTIVE_FILE="$STATE_DIR/active"        # exists => we stopped seppia; restore on exit
# Overridable so a window can dodge a lock stuck on an old server's inherited fd.
LOCK_FILE="${VRAM_LOCK:-/tmp/vram_window.lock}"

STOP_WAIT_S=30        # graceful-stop budget
VRAM_WAIT_S=20        # extra budget for the driver to release memory
HEALTH_WAIT_S=480     # server load budget (model mmap + weight init)

log() { echo "[vram_window] $*"; }

server_pid() {
  local pids
  pids=$(pgrep -f "$SEPPIA_MATCH" 2>/dev/null | grep -vw "$$" || true)
  [ -n "$pids" ] && echo "$pids" | head -1 || true
}

# Read a NUL-separated capture file into `out` (array name), dropping empties.
read_nul_file() {
  local out=$1 file=$2
  local -a raw
  mapfile -d '' -t raw < "$file" || raw=()
  local -a clean=()
  local e
  for e in "${raw[@]}"; do
    [ -n "$e" ] && clean+=("$e")
  done
  eval "$out=(\"\${clean[@]}\")"
}

cmd_status() {
  local pid
  pid=$(server_pid)
  if [ -n "$pid" ]; then
    log "seppia: running (pid $pid)"
  else
    log "seppia: NOT running"
  fi
  nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader 2>/dev/null \
    | sed 's/^/gpu: /' || true
  if [ -e "$ACTIVE_FILE" ]; then
    log "WARNING: a window was left active ($ACTIVE_FILE); run 'restore'"
  fi
}

# Restart seppia from the saved capture. Idempotent: no-op if already running.
cmd_restore() {
  if [ -n "$(server_pid)" ]; then
    log "restore: seppia already running; nothing to do"
    rm -f "$ACTIVE_FILE"
    return 0
  fi
  if [ ! -f "$CMDLINE_FILE" ]; then
    log "restore: no capture at $CMDLINE_FILE — cannot restart" >&2
    return 1
  fi
  local cwd
  cwd=$(cat "$CWD_FILE" 2>/dev/null || echo ".")
  local -a argv env_args
  read_nul_file argv "$CMDLINE_FILE"
  if [ -s "$ENVIRON_FILE" ]; then
    read_nul_file env_args "$ENVIRON_FILE"
  fi
  if [ ${#argv[@]} -eq 0 ]; then
    log "restore: empty capture; refusing" >&2
    return 1
  fi
  log "restore: starting in '$cwd' :: ${argv[0]} ${argv[1]:-} ... (log: $RESTORE_LOG)"
  # Close the lock fd (9) before spawning: otherwise the server inherits it and
  # holds the window lock forever, blocking every later window. The main shell
  # keeps its own fd 9, so the lock stays held until this window ends.
  (
    exec 9>&-
    cd "$cwd" 2>/dev/null || exit 70
    if [ ${#env_args[@]} -gt 0 ]; then
      setsid nohup env -i "${env_args[@]}" "${argv[@]}" \
        >>"$RESTORE_LOG" 2>&1 </dev/null &
    else
      setsid nohup "${argv[@]}" >>"$RESTORE_LOG" 2>&1 </dev/null &
    fi
  )
  local rc=$?
  if [ $rc -ne 0 ]; then
    log "restore: could not spawn (rc=$rc, does '$cwd' exist?)" >&2
    return $rc
  fi
  log "restore: waiting for $HEALTH_URL (up to ${HEALTH_WAIT_S}s)..."
  local waited=0
  while true; do
    if curl -sf -m 3 "$HEALTH_URL" >/dev/null 2>&1; then
      log "restore: seppia healthy after ~${waited}s"
      rm -f "$ACTIVE_FILE"
      return 0
    fi
    sleep 3
    waited=$((waited + 3))
    if [ "$waited" -ge "$HEALTH_WAIT_S" ]; then
      log "restore: TIMEOUT — check $RESTORE_LOG" >&2
      return 1
    fi
  done
}

on_exit() {
  local rc=$?
  if [ -e "$ACTIVE_FILE" ]; then
    log "EXIT trap (rc=$rc): restoring seppia"
    cmd_restore || log "EXIT trap: restore FAILED — run '$0 restore'" >&2
  fi
  exit $rc
}

cmd_window() {
  mkdir -p /tmp/vram_window
  exec 9>"$LOCK_FILE"
  if ! flock -n 9; then
    log "another vram window holds $LOCK_FILE; refusing" >&2
    exit 1
  fi
  # Arm the restore trap BEFORE touching the server: any exit path from here
  # (kill, Ctrl-C, a failed command) still brings seppia back.
  trap on_exit EXIT INT TERM

  local pid
  pid=$(server_pid)
  if [ -n "$pid" ]; then
    log "capturing seppia (pid $pid)"
    # Clear stale captures first: cp preserves the /proc source modes
    # (cmdline 444, environ 400), which would leave read-only dests that a
    # later window cannot overwrite.
    rm -f "$CMDLINE_FILE" "$ENVIRON_FILE" "$CWD_FILE"
    cp "/proc/$pid/cmdline" "$CMDLINE_FILE"
    cp "/proc/$pid/environ" "$ENVIRON_FILE" 2>/dev/null || : >"$ENVIRON_FILE"
    readlink "/proc/$pid/cwd" >"$CWD_FILE"
    # Mark the window active only once we are about to stop the server, so a
    # later crash restores it; on_exit is a no-op when this file is absent.
    touch "$ACTIVE_FILE"
    log "stopping seppia (SIGTERM, pid $pid)"
    kill -TERM "$pid"
    local waited=0
    while kill -0 "$pid" 2>/dev/null; do
      sleep 1
      waited=$((waited + 1))
      if [ "$waited" -ge "$STOP_WAIT_S" ]; then
        log "seppia still alive after ${STOP_WAIT_S}s; SIGKILL"
        kill -KILL "$pid" 2>/dev/null || true
        break
      fi
    done
    # Give the driver a moment to release the memory.
    waited=0
    while [ "$waited" -lt "$VRAM_WAIT_S" ]; do
      if ! nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null \
          | tr -d ' ' | grep -qx "$pid"; then
        break
      fi
      sleep 1
      waited=$((waited + 1))
    done
  else
    log "seppia not running; window is a no-op stop"
  fi

  log "running: $*"
  local rc=0
  # Run in a subshell with the lock fd closed so no child inherits it; the main
  # shell keeps its fd 9, so the window lock stays held for the bench's duration.
  ( exec 9>&-; "$@" ) || rc=$?
  log "command finished (rc=$rc)"

  # Restore now; the EXIT trap retries only if this failed (ACTIVE_FILE left).
  if ! cmd_restore; then
    log "restore FAILED — server may be down; run '$0 restore'" >&2
  fi
  log "window closed"
  exit $rc
}

case "${1:-status}" in
  status) cmd_status ;;
  restore) cmd_restore ;;
  window) shift; cmd_window "$@" ;;
  -h|--help|help) sed -n '2,21p' "$0" ;;
  *) cmd_window "$@" ;;
esac