#!/usr/bin/env bash
# run.sh — free the 4090 from strata and serve Qwen4-35B-A3B.
#
# This is sophia's run.sh; the only change is the engine underneath: the
# model is loaded by qwen4-engine (our llama.cpp-based engine, served via
# qwen4-engine/scripts/fullvram_serve.sh) instead of the reference engine. Everything else
# — clients, CLI installers, harness fallback — is unchanged.
#
# Tweak the settings below (or override via environment, e.g. `DRAFTER=mtp ./run.sh`),
# then run:  ./run.sh            start (default; foreground)
#           ./run.sh stats      start with quant_stats instrumentation (see below)
#           ./run.sh stop       gracefully stop the server
#           ./run.sh restart    stop if running, then start again
#
# NOTE: chat sessions served by the previous run may be lost on restart.
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
ENG="$ROOT/qwen4-engine"
SERVE="$ENG/scripts/fullvram_serve.sh"

stop_ref_server() {
  local pids
  pids=$(ss -ltnp "sport = :${PORT}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
  if [ -z "$pids" ]; then
    echo "[run] reference server is not running (nothing listening on :${PORT})"
    return 0
  fi
  echo "[run] stopping reference server (SIGTERM)..."
  for p in $pids; do kill -TERM "$p" 2>/dev/null; done
  for _ in $(seq 1 15); do
    ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q LISTEN || break
    sleep 1
  done
  pids=$(ss -ltnp "sport = :${PORT}" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
  if [ -n "$pids" ]; then
    echo "[run] SIGTERM ignored after 15s, sending SIGKILL"
    for p in $pids; do kill -KILL "$p" 2>/dev/null; done
    sleep 1
  fi
  if ss -ltn "sport = :${PORT}" 2>/dev/null | grep -q LISTEN; then
    echo "[run] ERROR: reference server is still listening on :${PORT}" >&2
    return 1
  fi
  echo "[run] reference server stopped; VRAM now $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB used"
}

# Port: sophia's clients expect the server on :8003 (the reference server's original
# port), overriding the engine script's own 8081 default. Set BEFORE dispatch
# so `./run.sh stop` targets the same port the server binds.
PORT="${PORT:-8003}"
export PORT

CMD="${1:-start}"
STATS_MODE=0
case "$CMD" in
  start)
    stop_ref_server || true  # Ensure clean start even if already running
    ;;
  stats)
    # Same as start, plus quantize-path instrumentation: with
    # GGML_CUDA_QUANT_STATS=1 the engine logs "quant_stats: onsite=N
    # scratch=M" lines (per captured graph run) counting q8_1 quantize
    # sites and the consumers served from the pre-quantized convert
    # scratch (GGML_CUDA_CONVERT_SCRATCH, on by default; =0 disables).
    # Lines land in qwen4-engine/logs/fullvram.<mode>.<ts>.log.
    STATS_MODE=1
    stop_ref_server || true
    ;;
  stop)
    # kill whatever serves on $PORT (our engine's llama-server, or a stray
    # reference server that still holds the port)
    exec "$SERVE" stop
    ;;
  restart)
    stop_ref_server || true
    "$SERVE" stop || true
    ;;
  -h|--help|help)
    echo "usage: ./run.sh [start|stats|stop|restart]   (tunables live in the settings block below)"
    echo "  stats = start with quant_stats instrumentation (onsite/scratch counters in the server log)"
    echo "clients: sophia = Rust TUI (default) · sophia-cpp = legacy C++ TUI · rust/ = client sources"
    exit 0
    ;;
  *)
    echo "run.sh: unknown command '$CMD' (expected start|stats|stop|restart)" >&2
    exit 1
    ;;
esac

# stats mode: export the engine's quantize-path counters so fullvram_serve.sh
# -> llama-server logs "quant_stats: onsite=N scratch=M" per captured graph run.
if [ "$STATS_MODE" = 1 ]; then
  export GGML_CUDA_QUANT_STATS=1
fi

# ─── settings ────────────────────────────────────────────────────────────────

# Context window. qwen4-engine keeps the KV cache in VRAM (-ngl 999), so this
# is VRAM-bounded (engine default: 8192). The reference engine's 1M-context host-parked
# window does NOT carry over to this engine.
CTX="${CTX:-8192}"
export CTX

# Speculative drafter: dflash2 | mtp (native, zero download) | none | auto
# Mapped to the engine's serve modes: dflash2/auto -> df2, mtp -> mtp3,
# none -> plain (see fullvram_serve.sh).
DRAFTER="${DRAFTER:-dflash2}"

# Port: sophia's clients expect the server on :8003 (the reference server's original
# port), overriding the engine script's own 8081 default. The engine binds
# 127.0.0.1.
PORT="${PORT:-8003}"
export PORT

# Bind address (used by the harness fallback below; the engine itself binds
# 127.0.0.1 via fullvram_serve.sh).
HOST="${HOST:-0.0.0.0}"

# Engine tuning passes through as environment to fullvram_serve.sh:
# KVFLAGS, AIMD, CHAIN, CORPUS, COMBO, SPEC_EXTRA, GGML_CUDA_GRAPH_OPT.

# ─── settings end ────────────────────────────────────────────────────────────

MODEL="./qwen4-engine/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
# df2-mode drafter (Q8_0 gguf) used by fullvram_serve.sh; lives in the sophia tree
DRAFTER_PATH="${SOPHIA:-$HOME/repo/sophia}/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

# Ensure the Rust client (sophia-rs) is built and installed so the Rust track
# is available from a shell after this script runs. The C++ TUI (`sophia`) is
# still installed below until the Rust REPL/TUI lands (rust/README.md phases
# 2-3) — flipping the `sophia` name now would leave no interactive client.
ensure_rust_cli() {
  if command -v sophia-rs >/dev/null 2>&1; then return 0; fi
  command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"
  if ! command -v cargo >/dev/null 2>&1; then
    echo "[run] NOTE: cargo not found — skipping sophia-rs install (rust/README.md)"
    return 0
  fi
  if ! (cd rust && cargo build --release -p sophia-cli >/dev/null 2>&1); then
    echo "[run] WARNING: sophia-rs build failed" >&2
    return 0
  fi
  mkdir -p "$HOME/.local/bin"
  cp -f rust/target/release/sophia-rs "$HOME/.local/bin/sophia-rs"
  if [ -w /usr/local/bin ] && [ ! -e /usr/local/bin/sophia-rs ]; then
    ln -s "$HOME/.local/bin/sophia-rs" /usr/local/bin/sophia-rs 2>/dev/null
  fi
  echo "[run] installed sophia-rs (Rust client) into ~/.local/bin"
}
ensure_rust_cli

# Ensure the sophia CLI (sophia code / sophiacode) is installed so `sophia` works
# from a shell after this script runs: PATH first, then ~/.local/bin, then any
# local build tree, then a direct g++/c++ compile of the single translation unit.
ensure_sophia_cli() {
  if command -v sophia >/dev/null 2>&1; then return 0; fi
  local dest="$HOME/.local/bin/sophia"
  if [ -x "$dest" ]; then
    if [ -w /usr/local/bin ] && [ ! -e /usr/local/bin/sophia ]; then
      ln -s "$dest" /usr/local/bin/sophia 2>/dev/null
    fi
    return 0
  fi
  local d
  for d in build/sm89 build/sm86 build/sm120 build/dev build/release build/cpu-asan; do
    if [ -x "$d/sophia" ]; then
      mkdir -p "$HOME/.local/bin"
      cp -f "$d/sophia" "$dest"
      if [ -w /usr/local/bin ] && [ ! -e /usr/local/bin/sophia ]; then
        ln -s "$dest" /usr/local/bin/sophia 2>/dev/null
      fi
      echo "[run] installed sophia CLI from $d/sophia"
      return 0
    fi
  done
  if command -v g++ >/dev/null 2>&1 || command -v c++ >/dev/null 2>&1; then
    mkdir -p "$HOME/.local/bin"
    local cxx=g++
    command -v g++ >/dev/null 2>&1 || cxx=c++
    if "$cxx" -std=c++20 -O2 -Ithird_party -Iinclude tools/sophia_code.cpp -o "$dest" -pthread 2>/dev/null; then
      echo "[run] compiled sophia CLI into ~/.local/bin"
      if [ -w /usr/local/bin ] && [ ! -e /usr/local/bin/sophia ]; then
        ln -s "$dest" /usr/local/bin/sophia 2>/dev/null
      fi
      return 0
    fi
    echo "[run] WARNING: sophia CLI compile failed" >&2
  else
    echo "[run] NOTE: sophia CLI not installed (no build tree, no C++ compiler);" >&2
    echo "[run]       run ./install.sh or build on a toolchain machine" >&2
  fi
  return 0
}
ensure_sophia_cli

echo "[run] strata stopping disabled — proceeding directly to server start"
# VRAM readiness: only block if something LARGE is still holding VRAM (a
# transient job that may exit soon). Persistent small holders (desktop apps,
# studio/wan services) must NOT stall startup — the engine's serve script
# handles contention via its own VRAM gate. Baseline-relative so we never burn
# the full timeout on services that will never exit.
VRAM_WAIT_CEILING_MB="${VRAM_WAIT_CEILING_MB:-8000}"
VRAM_WAIT_SECS="${VRAM_WAIT_SECS:-30}"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
used=${used:-99999}
if [ "$used" -ge "$VRAM_WAIT_CEILING_MB" ]; then
  echo "[run] VRAM busy (${used} MiB) — waiting up to ${VRAM_WAIT_SECS:-30}s for it to free..."
  for _ in $(seq 1 "${VRAM_WAIT_SECS:-30}"); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    used=${used:-99999}
    [ "$used" -lt "$VRAM_WAIT_CEILING_MB" ] && break
    sleep 1
  done
fi
echo "[run] VRAM now ${used} MiB used"
if [ "$used" -ge "${VRAM_WAIT_CEILING_MB}" ]; then
  echo "[run] WARNING: other processes still hold VRAM:"
  nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
fi

if [ ! -f "$MODEL" ]; then
  echo "[run] no local weights found — starting harness mode (OpenAI-compatible proxy)"
  HB="./build/sm89/sophia_harness"
  for cand in "$(command -v sophia_harness 2>/dev/null)" "$HOME/.local/bin/sophia_harness" "$HB"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then HB="$cand"; break; fi
  done
  [ -x "$HB" ] || { echo "run.sh: ERROR: no weights and no sophia_harness binary" >&2; exit 1; }
  HB_ARGS=(--host "$HOST" --upstream "${HARNESS_UPSTREAM:-http://127.0.0.1:11434/v1}"
           --port "${PORT:-8003}")
  [ -n "${HARNESS_MODEL:-}" ] && HB_ARGS+=(--model "$HARNESS_MODEL")
  exec "$HB" "${HB_ARGS[@]}"
fi
if [ ! -f "$(dirname "$MODEL")/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" ]; then
  echo "run.sh: ERROR: shard 2 must sit next to shard 1 in $(dirname "$MODEL")" >&2
  exit 1
fi
case "$DRAFTER" in
  dflash2|auto)
    if [ ! -f "$DRAFTER_PATH" ]; then
      echo "run.sh: ERROR: DFlash2 drafter weights missing at $DRAFTER_PATH" >&2
      exit 1
    fi ;;
esac

# ─── engine start (qwen4-engine) ─────────────────────────────────────────────

# Map the DRAFTER setting to the engine's serve mode (fullvram_serve.sh):
# it stops the reference server, gates on free VRAM, and serves UD-IQ4_XS full-VRAM.
case "$DRAFTER" in
  dflash2|auto) ENGINE_MODE=df2 ;;
  mtp)          ENGINE_MODE=mtp3 ;;
  none)         ENGINE_MODE=plain ;;
  *)
    echo "run.sh: unknown DRAFTER '$DRAFTER' (expected dflash2|mtp|none|auto)" >&2
    exit 1 ;;
esac

echo "[run] starting qwen4-engine serve (mode=$ENGINE_MODE, port=$PORT)..."
exec "$SERVE" "$ENGINE_MODE"
