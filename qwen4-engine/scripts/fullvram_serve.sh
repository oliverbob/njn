#!/usr/bin/env bash
# fullvram_serve.sh - standalone full-VRAM inference test.
#
# Stops seppia, waits for its VRAM to drain, then serves Qwen4-35B-A3B
# (UD-IQ4_XS) with -ngl 999 on PORT (default 8081) for manual testing.
# Does NOT restart seppia - not on exit, not on Ctrl-C. The exact command
# to bring seppia back is printed before the server starts.
#
# Usage:   ./scripts/fullvram_serve.sh [plain|mtp3|df2|stop]
#            mtp3 (default)  MTP speculative decoding, n-max 3   (~227 tok/s)
#            plain           no speculation                      (~151 tok/s)
#            stop            kill the server on $PORT and exit
#            df2             DFlash2 drafter, n-max 7            (~164 tok/s parity; seppia drafts 7/block)
# Env:     PORT=8081  CTX=8192  AIMD=1  CHAIN=1  CORPUS=<path>   (df2 mode knobs)
#          COMBO=1     (mtp3 mode: serving-knob pack, see below)
#
# Prereq:  >= 21950 MiB free VRAM after seppia stops - i.e. pause sdxs/wan2gp
#          (they hold ~2 GB), otherwise the gate refuses and seppia stays down.
set -uo pipefail

MODE="${1:-mtp3}"
case "$MODE" in plain|mtp3|df2|stop) ;; *) echo "usage: $0 [plain|mtp3|df2|stop]"; exit 2 ;; esac
PORT="${PORT:-8081}"
CTX="${CTX:-8192}"
# seppia-parity KV tuning: their 4090 config runs --quant kv=seal2,draft=int8.
# llama.cpp has no seal2, and fp8 KV is NOT supported for arch qwen4exp
# (context creation fails), so the closest match is q8_0 on target+draft -
# the parity-window winner (df2-kvq8-dq8 164.5 vs df2-f16 155.6 tok/s median).
# A/B against f16 with: KVFLAGS="-ctk f16 -ctv f16" ./scripts/fullvram_serve.sh df2
KVFLAGS="${KVFLAGS:--ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0}"
# concurrent-stream graph: overlap independent ops on up to 8 streams.
# Measured +9.7% decode / +43% prefill (2026-12-17). Override with GGML_CUDA_GRAPH_OPT=0.
export GGML_CUDA_GRAPH_OPT="${GGML_CUDA_GRAPH_OPT:-1}"

# ---- stop mode: kill whatever is serving on $PORT, touch nothing else ----
if [ "$MODE" = stop ]; then
  pids=$(ss -ltnp "sport = :$PORT" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
  if [ -z "$pids" ]; then
    echo "[fullvram] nothing listening on :$PORT"
    exit 0
  fi
  for pid in $pids; do
    echo "[fullvram] stopping pid $pid ($(ps -o comm= -p "$pid" 2>/dev/null))"
    kill "$pid" 2>/dev/null || true
  done
  sleep 2
  for pid in $pids; do
    kill -0 "$pid" 2>/dev/null && { echo "[fullvram] force killing $pid"; kill -9 "$pid" 2>/dev/null || true; }
  done
  echo "[fullvram] :$PORT is free. seppia is still STOPPED; bring it back with:"
  echo "  cd $HOME/repo/sophia && ./run.sh start"
  exit 0
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SOPHIA="${SOPHIA:-$HOME/repo/sophia}"
DRAFT="$SOPHIA/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

# ---- 1. stop seppia (same call test_and_recover.sh uses) ----
echo "[fullvram] stopping seppia..."
( cd "$SOPHIA" && ./run.sh stop ) >/dev/null 2>&1 || true
if pgrep -f "seppia serve" >/dev/null 2>&1; then
  pkill -f "seppia serve" 2>/dev/null || true
  sleep 2
fi
# free the :8081 experiment server too, if it is around
systemctl --user stop qwen4-chat >/dev/null 2>&1 || true
systemctl --user reset-failed qwen4-chat >/dev/null 2>&1 || true

# ---- 1b. make sure nothing else holds the target port ----
port_pids=$(ss -ltnp "sport = :$PORT" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
for pid in $port_pids; do
  echo "[fullvram] freeing port $PORT: killing pid $pid"
  kill "$pid" 2>/dev/null || true
done
[ -n "$port_pids" ] && sleep 1

# ---- wait for seppia's VRAM to drain ----
for _ in $(seq 1 60); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "[fullvram] GPU used: ${used:-?} MiB"
  [ "${used:-99999}" -lt 4000 ] && break
  sleep 2
done

# ---- gate: full offload needs ~22 GiB free ----
# evict sdxs/wan2gp like bench_window/parity_window do; restart them when this
# server stops (EXIT trap below), so a single ./run.sh df2 is self-contained.
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
STOPPED_SERVICES=()
SRV_PID=""
restore_done=0
restore_services() {
  [ "$restore_done" = 1 ] && return
  restore_done=1
  local svc
  for svc in "${STOPPED_SERVICES[@]:-}"; do
    [ -n "$svc" ] || continue
    echo "[fullvram] restore: restarting $svc"
    systemctl --user start "$svc" >/dev/null 2>&1 || echo "[fullvram] WARN: failed to restart $svc"
  done
}
trap 'restore_services' EXIT
trap '[ -n "$SRV_PID" ] && kill "$SRV_PID" 2>/dev/null; exit 130' INT TERM

free=$(free_mib)
if [ "${free:-0}" -lt 21950 ]; then
  for svc in sdxs-api.service wangp-dev; do
    [ "$(free_mib)" -ge 21950 ] && break
    if systemctl --user is-active --quiet "$svc"; then
      echo "[fullvram] gate: stopping $svc (will restart when this server stops)"
      if systemctl --user stop "$svc"; then STOPPED_SERVICES+=("$svc"); fi
      sleep 3
      echo "[fullvram] gate: free=$(free_mib) MiB after $svc"
    fi
  done
  free=$(free_mib)
fi
echo "[fullvram] free VRAM: ${free:-?} MiB (need >= 21950)"
if [ "${free:-0}" -lt 21950 ]; then
  echo "[fullvram] NOT enough free even after eviction. Current holders:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  exit 3
fi

# ---- spec-decode flags ----
SPEC=()
case "$MODE" in
  # tune_window sweep 2026-12-17: mtp d3 + p-min 0.10 = 210.4 tok/s median on
  # the parity suite (vs 170.6 without p-min); df2 n4 + p-min 0.10 = 186.3
  # COMBO=1 adds the serving-knob pack: +12.6% vs plain mtp3 at 256 tok on the
  # 20-prompt agent suite (229.4 vs 203.9, windows 5+7); neutral at 512 tok
  # (-1.3%) -> opt-in, not default (re-confirmed 2026-12-17).
  mtp3) SPEC=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.10)
        [ "${COMBO:-0}" = 1 ] && SPEC+=(--moe-cache-mib 2048 -b 4096 -ub 1024 --poll 100 --poll-draft 1) ;;
  # seppia dflash2 block_size 8 -> 7 draft tokens; n4 measured best for df2
  # AIMD=1 adds --spec-draft-aimd: draft length adapts per round from measured
  # acceptance (seppia SuffixAimd rule), window [max(2,n_min), n_max]
  # CHAIN=1 prepends ngram-map-k: context ngram drafts first, dflash2 falls back
  # CORPUS=<path>: persistent suffix corpus for the ngram layer (text or token ids)
  df2)  SPEC_TYPE=draft-dflash2
        [ "${CHAIN:-0}" = 1 ] && SPEC_TYPE="ngram-map-k,$SPEC_TYPE"
        SPEC=(--spec-type "$SPEC_TYPE" --model-draft "$DRAFT" --spec-draft-n-max 4 --spec-draft-p-min 0.10)
        [ "${AIMD:-0}" = 1 ] && SPEC+=(--spec-draft-aimd)
        [ -n "${CORPUS:-}" ] && SPEC+=(--spec-corpus "$CORPUS") ;;
esac
# extra spec-decode tuning, e.g. SPEC_EXTRA="--spec-draft-p-min 0.05 --spec-draft-n-min 1"
[ -n "${SPEC_EXTRA:-}" ] && SPEC+=(${SPEC_EXTRA})

cat <<EOF

[fullvram] seppia is STOPPED and will NOT auto-restart.
[fullvram] serving Qwen4-35B-A3B UD-IQ4_XS full-VRAM (mode=$MODE) at:
[fullvram]   http://127.0.0.1:$PORT   (built-in web UI + OpenAI-style API)
[fullvram] Ctrl-C stops the server. To bring seppia back afterwards:

  cd $SOPHIA && setsid nohup ./build/sm89/seppia serve \\
    ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \\
    --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \\
    --vram-budget 16gb --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \\
    --drafter-path ./Qwen4-35B-A3B/DFlash2 \\
    --suffix-corpus $HOME/.cache/seppia/agent.suffix.bin \\
    --kv-host-budget 4gb --kv-disk auto >> seppia.manual.log 2>&1 &

For automated numbers instead, use the flow that DOES restart seppia:
  ./scripts/test_and_recover.sh --test "bash scripts/fullvram_probe.sh"

EOF

mkdir -p "$ROOT/logs"
SRV_LOG="$ROOT/logs/fullvram.$MODE.$(date +%Y%m%d-%H%M%S).log"
echo "[fullvram] server log: $SRV_LOG"

./llama.cpp/build/bin/llama-server \
  -m models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
  -ngl 999 -t 8 -c "$CTX" --parallel 1 \
  ${KVFLAGS} \
  --host 127.0.0.1 --port "$PORT" \
  "${SPEC[@]}" --alias "qwen4-fullvram-$MODE" > "$SRV_LOG" 2>&1 &
SRV_PID=$!
tail -f "$SRV_LOG" &
TAIL_PID=$!
wait "$SRV_PID"
kill "$TAIL_PID" 2>/dev/null
