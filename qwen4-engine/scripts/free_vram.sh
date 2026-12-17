#!/usr/bin/env bash
# free_vram.sh — reclaim GPU VRAM by stopping leftover inference processes
# (sophia engine ladder / stray llama-server) that share this GPU with the
# benchmark harness, then wait until the GPU is actually free.
#
# NOTE: this does NOT touch "the reference server" — that is the server running the
# agent session itself (see the PATTERNS note below).
#
# Usage:
#   ./free_vram.sh            # free VRAM (kill matching procs, wait for idle)
#   ./free_vram.sh --status   # only report current GPU usage + matching procs
#   TARGET_MIB=1000 ./free_vram.sh   # wait until used < TARGET_MIB (default 2000)
#
# It only kills processes whose cmdline matches the patterns below; it never
# touches unrelated processes. Every kill is logged to stderr.
set -uo pipefail

TARGET_MIB="${TARGET_MIB:-2000}"
WAIT_SECS="${WAIT_SECS:-120}"
# NOTE: "the reference server" is deliberately NOT a kill target. It is the server that
# runs this agent session; killing it terminates the session and it is respawned
# by a watchdog, so there is no clean self-restart. Free VRAM for benchmarks by
# running compute CPU-side (-ngl 0) or with a small footprint instead.
PATTERNS=(
  "sophia/engine"
  "ladder-"
  "llama-server"
)

gpu_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }

matching_pids() {
  local pids=()
  for pat in "${PATTERNS[@]}"; do
    while IFS= read -r pid; do
      [ -n "$pid" ] && pids+=("$pid")
    done < <(pgrep -f "$pat" 2>/dev/null)
  done
  printf '%s\n' "${pids[@]}" | awk '!seen[$0]++'
}

status() {
  echo "GPU used: $(gpu_used_mib) MiB / $(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1) MiB"
  echo "Compute apps:"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader 2>/dev/null | sed 's/^/  /'
  echo "Matching (killable) procs:"
  local found=0
  for pat in "${PATTERNS[@]}"; do
    while IFS= read -r pid; do
      [ -n "$pid" ] && { echo "  [$pat] pid=$pid $(ps -o comm= -p "$pid" 2>/dev/null)"; found=1; }
    done < <(pgrep -f "$pat" 2>/dev/null)
  done
  [ "$found" -eq 0 ] && echo "  (none)"
}

if [ "${1:-}" = "--status" ]; then status; exit 0; fi

BEFORE="$(gpu_used_mib)"
echo "[free_vram] before: ${BEFORE} MiB used"
status

PIDS="$(matching_pids)"
if [ -z "$PIDS" ]; then
  echo "[free_vram] no matching processes to stop"
else
  for pid in $PIDS; do
    echo "[free_vram] stopping pid=$pid ($(ps -o args= -p "$pid" 2>/dev/null | cut -c1-80))"
    kill "$pid" 2>/dev/null || true
  done
  # give them a moment, then force-kill survivors
  sleep 3
  for pid in $PIDS; do
    if kill -0 "$pid" 2>/dev/null; then
      echo "[free_vram] force killing pid=$pid"
      kill -9 "$pid" 2>/dev/null || true
    fi
  done
fi

# wait for VRAM to drop below target
ELAPSED=0
while [ "$ELAPSED" -lt "$WAIT_SECS" ]; do
  USED="$(gpu_used_mib)"
  if [ "$USED" -lt "$TARGET_MIB" ]; then
    echo "[free_vram] ok: ${USED} MiB used (< ${TARGET_MIB}) after ${ELAPSED}s"
    exit 0
  fi
  sleep 2
  ELAPSED=$((ELAPSED+2))
done
echo "[free_vram] WARNING: still ${USED} MiB used after ${WAIT_SECS}s (target ${TARGET_MIB})" >&2
exit 1
