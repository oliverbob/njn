#!/usr/bin/env bash
# run.sh — free the 4090 from strata and serve Qwen4-35B-A3B with seppia.
#
# Tweak the settings below (or override via environment, e.g. `DRAFTER=mtp ./run.sh`),
# then run:  ./run.sh            start (default; foreground)
#           ./run.sh stop       gracefully stop the seppia server
#           ./run.sh restart    stop if running, then start again
#
# NOTE: chat sessions served by the previous seppia run may be lost on restart.
set -uo pipefail
cd "$(dirname "$0")"

stop_seppia() {
  if ! pgrep -x seppia >/dev/null 2>&1; then
    echo "[run] seppia is not running"
    return 0
  fi
  echo "[run] stopping seppia (SIGTERM)..."
  pkill -TERM -x seppia 2>/dev/null
  for _ in $(seq 1 15); do
    pgrep -x seppia >/dev/null 2>&1 || break
    sleep 1
  done
  if pgrep -x seppia >/dev/null 2>&1; then
    echo "[run] SIGTERM ignored after 15s, sending SIGKILL"
    pkill -KILL -x seppia 2>/dev/null
    sleep 1
  fi
  if pgrep -x seppia >/dev/null 2>&1; then
    echo "[run] ERROR: seppia is still running" >&2
    return 1
  fi
  echo "[run] seppia stopped; VRAM now $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB used"
}

CMD="${1:-start}"
case "$CMD" in
  start)
    stop_seppia || true  # Ensure clean start even if already running
    ;;
  stop)
    stop_seppia
    exit $?
    ;;
  restart)
    stop_seppia || exit 1
    ;;
  -h|--help|help)
    echo "usage: ./run.sh [start|stop|restart]   (tunables live in the settings block below)"
    echo "clients: sophia = Rust TUI (default) · sophia-cpp = legacy C++ TUI · rust/ = client sources"
    exit 0
    ;;
  *)
    echo "run.sh: unknown command '$CMD' (expected start|stop|restart)" >&2
    exit 1
    ;;
esac

# ─── settings ────────────────────────────────────────────────────────────────

# Context: full 1M native window. Safe now that the host-RAM pools are
# bounded below (kv-host-budget + pin ceiling + NVMe overflow): the freezes
# came from unbounded pinned host RAM (PLE table + auto-sized KV pool + MoE
# cache), not from the context length itself.
CTX="${CTX:-1048576}"

# Speculative drafter: dflash2 | mtp (native, zero download) | none | auto
DRAFTER="${DRAFTER:-dflash2}"

# KV cache quant: seal2 (2.41 bits, README default) | seal3 | seal4 | int8 | bf16
KV_QUANT="${KV_QUANT:-seal2}"

# Drafter weight quant: int8 | int4 | bf16 (empty = engine default).
# int8 is the config behind the 852 tok/s HumanEval report on 4090
# (kv=seal2,draft=int8): less bandwidth per draft step, ~0.4 GiB less VRAM.
DRAFT_QUANT="${DRAFT_QUANT:-int8}"

# Tier-2 suffix-drafting corpus from local agent history (seppia suffix-build).
# Missing/empty file = disabled. Refresh: python3 ~/.cache/seppia/export_history.py
# then re-run the suffix-build command noted in that script's header.
SUFFIX_CORPUS="${SUFFIX_CORPUS:-$HOME/.cache/seppia/agent.suffix.bin}"

# Host-RAM guardrails: seppia pins the PLE n-gram table (~10.7 GiB) plus the KV
# parking pool in host RAM. On a shared desktop the auto-sized pool (≈ RAM/4)
# over-commits; cap the pool and park overflow on NVMe instead of thriving RAM.
# KV_HOST_BUDGET: pinned host-RAM KV parking budget (4gb ≈ 5× a full 256K ctx).
KV_HOST_BUDGET="${KV_HOST_BUDGET:-4gb}"
# KV_DISK: NVMe KV parking tier (auto = ~/.cache/seppia/kv, 16gb default budget).
KV_DISK="${KV_DISK:-auto}"
# Hard ceiling on ALL pinned host RAM (PLE + embed + KV pool + staging). If the
# PLE table can't fit under it, the engine falls back to direct-SSD streaming.
SEPPIA_HOST_PIN_LIMIT_MB="${SEPPIA_HOST_PIN_LIMIT_MB:-24576}"
export SEPPIA_HOST_PIN_LIMIT_MB

# Built-in agent harness: on by default, workspace = seppia's current directory
# (this repo). AGENT_WS optionally points it elsewhere — comma-separated for
# multiple roots; AGENT_BASH=0 disables the shell tool, AGENT_MAX_TURNS caps
# tool-use turns per run.
AGENT_WS="${AGENT_WS:-}"
AGENT_BASH="${AGENT_BASH:-1}"
AGENT_MAX_TURNS="${AGENT_MAX_TURNS:-}"

# ── perf knobs (empty = seppia's tuned default; don't set unless telemetry says so) ──
# Server-default sampling temperature. Lower T => higher DFlash2 acceptance
# => faster decode (README benchmarks are T=0: 583-929 tok/s by domain).
# Note: clients that send their own temperature override this.
TEMP="${TEMP:-}"
# Adaptive draft cutoff: min draft-token probability kept per round. 0 = never
# cut (verify all 7 every round: more accepted tokens, more verify work).
MIN_CONFIDENCE="${MIN_CONFIDENCE:-}"
# Max draft tokens per round. dflash2 clamps to block_size-1 = 7, which is the
# default anyway — only useful with dspark/mtp/suffix drafters.
DRAFT_TOKENS="${DRAFT_TOKENS:-}"
# Prompt tokens per prefill chunk: higher = faster TTFT on long prompts, more VRAM.
PREFILL_CHUNK="${PREFILL_CHUNK:-}"
# Waiting requests allowed behind the active job: raise for aggregate throughput
# under concurrent load (single-stream tok/s unaffected).
MAX_QUEUE="${MAX_QUEUE:-}"

HOST="${HOST:-0.0.0.0}"   # bind address for both serve and harness mode
PORT="${PORT:-8003}"
MODEL_ID="${MODEL_ID:-qwen4-dflash}"

# We no longer stop the strata stack; proceed directly to server start.
STOP_STRATA="${STOP_STRATA:-0}"

# Extra seppia flags, e.g. "--hud" or "--vram-budget 16gb --kv-disk auto"
EXTRA_ARGS="${EXTRA_ARGS:-}"

MODEL="./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFTER_PATH="./Qwen4-35B-A3B/DFlash2"

# ─── settings end ────────────────────────────────────────────────────────────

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
# studio/wan services) must NOT stall startup — seppia handles contention via
# --vram-budget / --kv-disk. Baseline-relative so we never burn the full
# timeout on services that will never exit.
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

# hf download nests shards under UD-IQ4_XS/UD-IQ4_XS/; accept both layouts
[ -f "$MODEL" ] || MODEL="./Qwen4-35B-A3B/UD-IQ4_XS/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
if [ ! -f "$MODEL" ]; then
  echo "[run] no local weights found — starting harness mode (OpenAI-compatible proxy)"
  HB="./build/sm89/sophia_harness"
  for cand in "$(command -v sophia_harness 2>/dev/null)" "$HOME/.local/bin/sophia_harness" "$HOME/.local/bin/seppia_harness" "$HB"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then HB="$cand"; break; fi
  done
  [ -x "$HB" ] || { echo "run.sh: ERROR: no weights and no sophia_harness binary" >&2; exit 1; }
  HB_ARGS=(--host "$HOST" --upstream "${HARNESS_UPSTREAM:-http://127.0.0.1:11434/v1}"
           --port "${PORT:-8003}")
  [ -n "${HARNESS_MODEL:-}" ] && HB_ARGS+=(--model "$HARNESS_MODEL")
  exec "$HB" "${HB_ARGS[@]}"
fi
if [ ! -f "$(dirname "$MODEL")/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" ]; then
  echo "run.sh: ERROR: shard 2 (PLE table) must sit next to shard 1 in $(dirname "$MODEL")" >&2
  exit 1
fi
if [ "$DRAFTER" = "dflash2" ] && [ ! -f "$DRAFTER_PATH/model.safetensors" ]; then
  echo "run.sh: ERROR: DFlash2 drafter weights missing at $DRAFTER_PATH" >&2
  exit 1
fi

QUANT_SPEC="kv=$KV_QUANT"
if [ -n "$DRAFT_QUANT" ] && [ "$DRAFTER" != "none" ]; then
  QUANT_SPEC="$QUANT_SPEC,draft=$DRAFT_QUANT"
fi

# Try to start the seppia serve server; if CUDA device initialization fails,
# fall back to harness mode (OpenAI-compatible proxy). This handles environments
# where the GPU is present but CUDA device assignment is contested (e.g. multi-user
# host, container restarts, or driver/process conflicts).
echo "[run] proceeding directly to server start"

# Try to start seppia serve; on CUDA fallback, switch to harness mode
if [ -n "$MODEL" ] && [ -f "$MODEL" ]; then
  SEPPIA_BIN="./build/sm89/seppia"
  ARGS=(serve "$MODEL"
        --drafter "$DRAFTER"
        --quant "$QUANT_SPEC"
        --embed-host
        --ctx "$CTX"
        --host "$HOST"
        --port "$PORT"
        --model-id "$MODEL_ID")
  [ "$DRAFTER" = "dflash2" ] && ARGS+=(--drafter-path "$DRAFTER_PATH")
  [ -n "$TEMP" ] && ARGS+=(--temperature "$TEMP")
  [ -n "$MIN_CONFIDENCE" ] && ARGS+=(--min-confidence "$MIN_CONFIDENCE")
  [ -n "$DRAFT_TOKENS" ] && ARGS+=(--draft-tokens "$DRAFT_TOKENS")
  if [ -n "$SUFFIX_CORPUS" ] && [ -f "$SUFFIX_CORPUS" ]; then
    ARGS+=(--suffix-corpus "$SUFFIX_CORPUS")
  fi
  if [ -n "$KV_HOST_BUDGET" ]; then
    ARGS+=(--kv-host-budget "$KV_HOST_BUDGET")
  fi
  if [ -n "$KV_DISK" ]; then
    ARGS+=(--kv-disk "$KV_DISK")
  fi
  if [ -n "$AGENT_WS" ]; then
    ARGS+=(--agent "$AGENT_WS")
  fi
  [ "$AGENT_BASH" = "0" ] && ARGS+=(--no-agent-bash)
  [ -n "$AGENT_MAX_TURNS" ] && ARGS+=(--agent-max-turns "$AGENT_MAX_TURNS")
  [ -n "$PREFILL_CHUNK" ] && ARGS+=(--prefill-chunk "$PREFILL_CHUNK")
  [ -n "$MAX_QUEUE" ] && ARGS+=(--max-queue "$MAX_QUEUE")
  if [ -n "$EXTRA_ARGS" ]; then
    read -ra EXTRA <<<"$EXTRA_ARGS"
    ARGS+=("${EXTRA[@]}")
  fi

  # seppia draws its load HUD on stdout only when stdout is a TTY, and logs to
  # stderr (spdlog). Keep stdout on the terminal so the HUD renders, and tee
  # stderr to a log so the CUDA fallback check below can inspect it. Piping
  # stdout through tee would hide the HUD (non-TTY stdout disables it).
  echo "[run] starting seppia serve..."
  if "$SEPPIA_BIN" "${ARGS[@]}" 2> >(tee /tmp/seppia_serve.log >&2); then
    echo "[run] seppia serve exited cleanly"
  else
    RC=$?
    echo "[run] seppia serve exited with RC=$RC — checking log"
    if grep -q "cudaError" /tmp/seppia_serve.log 2>/dev/null; then
      echo "[run] CUDA device unavailable — switching to harness mode"
      HB="./build/sm89/sophia_harness"
      for cand in "$(command -v sophia_harness 2>/dev/null)" "$HOME/.local/bin/sophia_harness" "$HOME/.local/bin/seppia_harness" "$HB"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then HB="$cand"; break; fi
      done
      [ -x "$HB" ] || { echo "run.sh: ERROR: no weights and no sophia_harness binary" >&2; exit 1; }
      HB_ARGS=(--host "$HOST" --upstream "${HARNESS_UPSTREAM:-http://127.0.0.1:11434/v1}"
               --port "${PORT:-8003}")
      [ -n "${HARNESS_MODEL:-}" ] && HB_ARGS+=(--model "$HARNESS_MODEL")
      exec "$HB" "${HB_ARGS[@]}"
    fi
    exit "$RC"
  fi
else
  echo "[run] no model found — starting harness mode (OpenAI-compatible proxy)"
  HB="./build/sm89/sophia_harness"
  for cand in "$(command -v sophia_harness 2>/dev/null)" "$HOME/.local/bin/sophia_harness" "$HOME/.local/bin/seppia_harness" "$HB"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then HB="$cand"; break; fi
  done
  [ -x "$HB" ] || { echo "run.sh: ERROR: no weights and no sophia_harness binary" >&2; exit 1; }
  HB_ARGS=(--host "$HOST" --upstream "${HARNESS_UPSTREAM:-http://127.0.0.1:11434/v1}"
           --port "${PORT:-8003}")
  [ -n "${HARNESS_MODEL:-}" ] && HB_ARGS+=(--model "$HARNESS_MODEL")
  exec "$HB" "${HB_ARGS[@]}"
fi