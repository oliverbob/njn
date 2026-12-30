#!/usr/bin/env bash
# sandboxd_keepalive.sh — convergence loop for the sandbox stack.
#
# The agent runs tools inside per-user production containers managed by
# tools/sandboxd.py (the :8091 allocator), which needs the production docker
# daemon underneath it. After a reboot both can be down, and either can die
# mid-session — which leaves the agent answering "cannot resolve your sandbox".
# This loop keeps both converged while the stack is meant to run:
#
#   1. production docker daemon up?  drive/docker/boot.sh is idempotent and
#      mount-aware (data drive first), so retrying it is cheap;
#   2. sandboxd alive?               restart it with the same env, pid file
#      and log run.sh uses.
#
# run.sh starts exactly one loop via nohup (pid in
# drive/sandboxd-keepalive.pid); `./run.sh stop` and a systemd unit stop kill
# it, so it never outlives the stack it protects. Containers themselves are
# created with --restart unless-stopped, so docker brings them back on its own.
#
#   sandboxd_keepalive.sh loop      # the loop (what run.sh runs)
#   sandboxd_keepalive.sh status    # daemon + allocator + loop state
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SANDPID="$ROOT/drive/sandboxd.pid"
KPID="$ROOT/drive/sandboxd-keepalive.pid"
LOG="$ROOT/drive/sandboxd.log"
KLOG="$ROOT/drive/sandboxd-keepalive.log"
SOCK="$ROOT/drive/docker/runtime/production/docker.sock"
DOCKER="$ROOT/drive/docker/bin/docker"
INTERVAL="${SANDBOX_KEEPALIVE_INTERVAL:-5}"

log() { echo "[$(date -Is)] $*" >>"$KLOG"; }
# pid alive = exists AND is not a zombie: a reaped-pending corpse answers
# kill -0 too, which would let a dead sandboxd look healthy forever.
alive() {
  local p="$1" s
  [ -n "$p" ] || return 1
  kill -0 "$p" 2>/dev/null || return 1
  s=$(ps -o stat= -p "$p" 2>/dev/null | tr -d ' ')
  [ -n "$s" ] && [ "${s#Z}" = "$s" ]
}
docker_ok() { [ -S "$SOCK" ] && DOCKER_HOST="unix://$SOCK" "$DOCKER" info >/dev/null 2>&1; }
sandboxd_ok() { [ -f "$SANDPID" ] && alive "$(cat "$SANDPID" 2>/dev/null)"; }

cmd="${1:-loop}"
case "$cmd" in
  loop)
    log "keepalive: started (interval=${INTERVAL}s)"
    while true; do
      if ! docker_ok; then
        log "docker daemon down — retrying via drive/docker/boot.sh"
        "$ROOT/drive/docker/boot.sh" production >>"$KLOG" 2>&1 \
          || log "boot.sh failed (will retry next tick)"
      fi
      if ! sandboxd_ok; then
        log "sandboxd down — starting"
        # session tokens are verified by the harness proxy when there is one
        # (run.sh exports SOPHIA_AUTH_URL when it launches this loop)
        SOPHIA_AUTH_URL="${SOPHIA_AUTH_URL:-http://127.0.0.1:8003}" \
          nohup python3 "$ROOT/tools/sandboxd.py" >>"$LOG" 2>&1 &
        echo $! > "$SANDPID"
      fi
      sleep "$INTERVAL"
    done
    ;;
  status)
    printf 'keepalive loop: %s\n' \
      "$([ -f "$KPID" ] && alive "$(cat "$KPID" 2>/dev/null)" && echo "running (pid $(cat "$KPID"))" || echo "not running")"
    printf 'sandboxd:        %s\n' \
      "$([ -f "$SANDPID" ] && alive "$(cat "$SANDPID" 2>/dev/null)" && echo "running (pid $(cat "$SANDPID"))" || echo "not running")"
    printf 'docker daemon:   %s\n' "$(docker_ok && echo "up" || echo "down")"
    ;;
  *)
    echo "usage: sandboxd_keepalive.sh [loop|status]" >&2
    exit 2
    ;;
esac