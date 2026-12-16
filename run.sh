#!/usr/bin/env bash
# njn runner - single entry point for the qwen4-engine serving/tuning stack.
#
#   ./run.sh df2 | mtp3 | plain   serve UD-IQ4_XS on :8081 (override with PORT=).
#                                 Stops seppia + VRAM holders via the gate;
#                                 seppia does NOT auto-restart (cmd printed).
#   ./run.sh stop                 kill whatever serves on :8081
#   ./run.sh tune                 spec-decode tuning sweep (stops AND restores
#                                 seppia + services on exit)
#   ./run.sh status               GPU / seppia / :8081 snapshot
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENG="$ROOT/qwen4-engine"

case "${1:-help}" in
  df2|mtp3|plain|stop)
    exec "$ENG/scripts/fullvram_serve.sh" "$1" ;;
  tune)
    exec bash "$ENG/scripts/tune_window.sh" ;;
  status)
    echo "GPU: used $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB, free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB"
    if pgrep -x seppia >/dev/null 2>&1; then
      echo "seppia: up (pid $(pgrep -x seppia | head -1))"
    else
      echo "seppia: down"
    fi
    p="${PORT:-8081}"
    if ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN; then
      echo ":$p: listening"
    else
      echo ":$p: nothing listening"
    fi
    ;;
  *)
    echo "usage: $0 [df2|mtp3|plain|stop|tune|status]" >&2
    exit 2 ;;
esac