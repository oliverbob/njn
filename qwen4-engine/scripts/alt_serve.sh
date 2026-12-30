#!/usr/bin/env bash
# alt_serve.sh — serve an arbitrary GGUF on the njn stack.
#
# Companion to fullvram_serve.sh (which is Qwen4-UD-IQ4_XS-specific: drafter
# modes, KV-VMM, n-cpu-moe tiers). This script takes ANY gguf + alias and runs
# it on a dory-capable llama.cpp build (qwen4exp / inkling2 / dory2 all in one
# binary), with the same public surface:
#
#   llama-server   on $BACKEND_PORT (internal API only)
#   agentd + web   on $PORT (gateway, /v1/agent, UI)
#   vision sidecar on $SIDECAR_PORT (optional — a second llama-server that
#                  agentd uses to describe images for text-only main models;
#                  exported to agentd as SOPHIA_VISION_URL)
#
# Env (run.sh sets all of these):
#   ALT_GGUF        required — main model .gguf
#   ALT_ALIAS       required — llama-server --alias (the /v1 model id)
#   ALT_BIN         required — llama-server binary (dory-capable build)
#   ALT_EXTRA_ARGS  optional — extra llama-server flags (word-split)
#   ALT_MMPROJ      optional — mmproj for the MAIN model (native vision)
#   SIDE_GGUF       optional — vision sidecar .gguf (pairs with text-only mains)
#   SIDE_MMPROJ     optional — sidecar mmproj .gguf
#   SIDE_EXTRA_ARGS optional — extra sidecar flags (later -ngl wins over the
#                  built-in 999; used e.g. to keep the sidecar on CPU)
#   SIDE_ALIAS      optional — sidecar alias (default: vision-sidecar)
#   PORT            gateway port (default 8003)
#                   web UI itself is served by sophia-harness on 2020/8003)
#   BACKEND_PORT    engine port (default 8082)
#   SIDECAR_PORT    sidecar port (default 8084)
#   CTX             main context (default 8192)
#   SIDE_CTX        sidecar context (default 4096)
#   ALT_VRAM_FLOOR_MIB  fail-fast floor (default 8000)
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"   # qwen4-engine/
REPO="$(cd "$ROOT/.." && pwd)"                             # njn repo root
cd "$ROOT"

: "${ALT_GGUF:?alt_serve: ALT_GGUF must point at a .gguf}"
: "${ALT_ALIAS:?alt_serve: ALT_ALIAS is required}"
# default to the dory-capable build (qwen4exp + inkling2 + dory2 in one binary)
ALT_BIN="${ALT_BIN:-$ROOT/llama.cpp-dory/build-cuda/bin/llama-server}"
[ -f "$ALT_GGUF" ] || { echo "[alt] ERROR: model file not found: $ALT_GGUF" >&2; exit 2; }
[ -x "$ALT_BIN" ] || { echo "[alt] ERROR: llama-server not found/executable: $ALT_BIN" >&2; echo "[alt] build it first:  cd qwen4-engine/llama.cpp-dory && cmake -B build-cuda -G Ninja -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=ON -DLLAMA_BUILD_SERVER=ON && cmake --build build-cuda --target llama-server --parallel" >&2; exit 2; }

PORT="${PORT:-8003}"
BACKEND_PORT="${BACKEND_PORT:-8082}"
SIDECAR_PORT="${SIDECAR_PORT:-8084}"
CTX="${CTX:-8192}"
SIDE_CTX="${SIDE_CTX:-4096}"
SIDE_ALIAS="${SIDE_ALIAS:-vision-sidecar}"
ALT_VRAM_FLOOR_MIB="${ALT_VRAM_FLOOR_MIB:-8000}"
UI_DIR="${UI_DIR:-$REPO/web}"
AGENTD="$REPO/tools/agentd.py"

# the dory-capable build ships shared libs next to the binary
export LD_LIBRARY_PATH="$(dirname "$ALT_BIN")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# ── yield the njn seppia watchdog (same lock fullvram_serve.sh claims) ───────
BENCH_LOCK=/tmp/njn_seppia_bench.lock
echo $$ > "$BENCH_LOCK"
release_bench_lock() { [ "$(cat "$BENCH_LOCK" 2>/dev/null)" = "$$" ] && rm -f "$BENCH_LOCK"; }

# ── evict co-tenant VRAM services (restored on exit; NJN_CO_TENANTS="" disables)
CO_TENANTS="${NJN_CO_TENANTS:-sdxs-api.service wangp.service}"
STOPPED_SERVICES=()
evict_co_tenants() {
  local svc
  for svc in $CO_TENANTS; do
    if [ "$(systemctl --user is-active "$svc" 2>/dev/null)" = active ]; then
      if systemctl --user stop "$svc" 2>/dev/null; then
        STOPPED_SERVICES+=("$svc")
        echo "[alt] stopped co-tenant $svc (VRAM); will restart on exit"
      fi
    fi
  done
}
restore_co_tenants() {
  local svc
  for svc in ${STOPPED_SERVICES[@]+"${STOPPED_SERVICES[@]}"}; do
    systemctl --user start "$svc" 2>/dev/null && echo "[alt] restarted co-tenant $svc"
  done
  STOPPED_SERVICES=()
}

SRV_PID=""; SIDE_PID=""; AGENT_PID=""; COL_PID=""; TAIL_PID=""
cleanup() {
  kill "${SRV_PID:-}" 2>/dev/null
  kill "${SIDE_PID:-}" 2>/dev/null
  kill "${AGENT_PID:-}" 2>/dev/null
  kill "${COL_PID:-}" 2>/dev/null
  kill "${TAIL_PID:-}" 2>/dev/null
  restore_co_tenants
  release_bench_lock
}
trap cleanup EXIT
trap 'exit 130' INT TERM

# ── free the ports we are about to bind ──────────────────────────────────────
free_port() {
  local p pids pid i
  for p in "$PORT" "$BACKEND_PORT" "$SIDECAR_PORT"; do
    pids=$(ss -ltnp "sport = :$p" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
    for pid in $pids; do
      echo "[alt] freeing port $p: killing pid $pid"
      kill "$pid" 2>/dev/null || true
    done
    for i in $(seq 1 30); do
      ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN || break
      sleep 1
    done
    pids=$(ss -ltnp "sport = :$p" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
    for pid in $pids; do kill -9 "$pid" 2>/dev/null || true; done
  done
}
free_port
evict_co_tenants

# ── wait for the previous engine's VRAM to drain ─────────────────────────────
if command -v nvidia-smi >/dev/null 2>&1; then
  for _ in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [ "${used:-99999}" -lt 4000 ] && break
    sleep 2
  done
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [ "${free:-0}" -lt "$ALT_VRAM_FLOOR_MIB" ]; then
    echo "[alt] ERROR: only ${free:-?} MiB VRAM free (floor $ALT_VRAM_FLOOR_MIB). Holders:" >&2
    nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2 || true
    exit 3
  fi
  echo "[alt] VRAM free: ${free} MiB"
fi

mkdir -p "$ROOT/logs"
SRV_LOG="$ROOT/logs/alt.$ALT_ALIAS.$(date +%Y%m%d-%H%M%S).log"
echo "[alt] serving $ALT_ALIAS from $ALT_GGUF"
echo "[alt] engine on :$BACKEND_PORT (internal API), agent gateway on :$PORT (harness serves the UI)"
[ -n "${SIDE_GGUF:-}" ] && echo "[alt] vision sidecar ($SIDE_ALIAS) on :$SIDECAR_PORT -> agentd SOPHIA_VISION_URL"

# ── main engine ──────────────────────────────────────────────────────────────
MAIN_ARGS=(-m "$ALT_GGUF" -ngl 999 --alias "$ALT_ALIAS"
           --host 127.0.0.1 --port "$BACKEND_PORT")
[ -n "${ALT_MMPROJ:-}" ] && MAIN_ARGS+=(--mmproj "$ALT_MMPROJ")
# shellcheck disable=SC2206  # ALT_EXTRA_ARGS is intentionally word-split
[ -n "${ALT_EXTRA_ARGS:-}" ] && read -r -a _extra <<< "$ALT_EXTRA_ARGS" && MAIN_ARGS+=("${_extra[@]}")
# shellcheck disable=SC2206
"$ALT_BIN" "${MAIN_ARGS[@]}" > "$SRV_LOG" 2>&1 &
SRV_PID=$!
sleep 3
if ! kill -0 "$SRV_PID" 2>/dev/null; then
  echo "[alt] engine died during startup — last lines of $SRV_LOG:" >&2
  tail -20 "$SRV_LOG" >&2
  exit 4
fi

# ── vision sidecar (text-only mains get image understanding through it) ─────
SIDE_LOG=""
if [ -n "${SIDE_GGUF:-}" ]; then
  if [ ! -f "$SIDE_GGUF" ]; then
    echo "[alt] WARN: sidecar gguf missing ($SIDE_GGUF) — serving without vision pairing" >&2
  else
    SIDE_LOG="$ROOT/logs/alt.sidecar.$(date +%Y%m%d-%H%M%S).log"
    SIDE_ARGS=(-m "$SIDE_GGUF" -ngl 999 --alias "$SIDE_ALIAS"
               --host 127.0.0.1 --port "$SIDECAR_PORT" -c "$SIDE_CTX" --parallel 1)
    [ -n "${SIDE_MMPROJ:-}" ] && SIDE_ARGS+=(--mmproj "$SIDE_MMPROJ")
    # shellcheck disable=SC2206  # SIDE_EXTRA_ARGS word-split; later -ngl wins
    [ -n "${SIDE_EXTRA_ARGS:-}" ] && read -r -a _sextra <<< "$SIDE_EXTRA_ARGS" && SIDE_ARGS+=("${_sextra[@]}")
    # shellcheck disable=SC2206
    "$ALT_BIN" "${SIDE_ARGS[@]}" > "$SIDE_LOG" 2>&1 &
    SIDE_PID=$!
    sleep 3
    if ! kill -0 "$SIDE_PID" 2>/dev/null; then
      echo "[alt] WARN: sidecar died during startup — continuing without it:" >&2
      tail -10 "$SIDE_LOG" >&2
      SIDE_PID=""
    fi
  fi
fi

# ── HUD telemetry (the UI shows its image chip when the stack can see) ──────
HAS_VISION=0
[ -n "$SIDE_PID" ] && HAS_VISION=1
if [ -d "$UI_DIR" ]; then
  "$ROOT/scripts/stats_collector.sh" "$UI_DIR/v1/stats" "$BACKEND_PORT" none "$HAS_VISION" &
  COL_PID=$!
fi

# ── agent gateway ────────────────────────────────────────────────────────────
VISION_URL=""
[ -n "$SIDE_PID" ] && VISION_URL="http://127.0.0.1:${SIDECAR_PORT}/v1"
start_agentd() {
  AGENTD_PORT="$PORT" BACKEND_URL="http://127.0.0.1:$BACKEND_PORT" \
  SOPHIA_VISION_URL="$VISION_URL" \
  UI_DIR="$UI_DIR" AGENT_WORKSPACE="${AGENT_WORKSPACE:-$REPO}" \
  python3 "$AGENTD" &
  AGENT_PID=$!
}
if [ -f "$AGENTD" ]; then
  start_agentd
  echo "[alt] agentd on :$PORT (workspace ${AGENT_WORKSPACE:-$REPO})"
else
  echo "[alt] WARN: $AGENTD missing — no /v1/agent, UI served by the engine only" >&2
fi

# ── load progress + fail fast + follow ───────────────────────────────────────
python3 -u "$ROOT/scripts/load_progress.py" "$BACKEND_PORT" "$SRV_PID"
if ! kill -0 "$SRV_PID" 2>/dev/null; then
  echo "[alt] engine died during load — last lines of $SRV_LOG:" >&2
  tail -20 "$SRV_LOG" >&2
  exit 4
fi

tail -f "$SRV_LOG" &
TAIL_PID=$!
if [ -n "$AGENT_PID" ]; then
  wait "$SRV_PID" "$AGENT_PID" 2>/dev/null
else
  wait "$SRV_PID" 2>/dev/null
fi