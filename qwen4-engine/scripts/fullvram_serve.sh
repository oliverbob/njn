#!/usr/bin/env bash
# fullvram_serve.sh - standalone full-VRAM inference server.
#
# Stops the reference server, waits for its VRAM to drain, then serves Qwen4-35B-A3B
# (UD-IQ4_XS) with -ngl 999 on PORT for manual testing.
#
# Usage:   ./scripts/fullvram_serve.sh [plain|mtp3|df2|stop]
#            mtp3 (default)  MTP speculative decoding, n-max 3   (~227 tok/s)
#            plain           no speculation                      (~151 tok/s)
#            stop            kill the server on $PORT and exit
#            df2             DFlash2 drafter, n-max 7            (~164 tok/s parity; the reference drafts 7/block)
# Env:     PORT=8081  CTX=8192  AIMD=1  CHAIN=1  CORPUS=<path>   (df2 mode knobs)
#          COMBO=1     (mtp3 mode: serving-knob pack, see below)
#
# Prereq:  >= ~21 GiB free VRAM (the reference server stopped; VRAM_GATE_MIB to override).
set -uo pipefail

MODE="${1:-mtp3}"
case "$MODE" in plain|mtp3|df2|stop) ;; *) echo "usage: $0 [plain|mtp3|df2|stop]"; exit 2 ;; esac
PORT="${PORT:-8081}"
# agentd (tools/agentd.py) owns the public $PORT: it serves the web UI, proxies
# OpenAI traffic, and runs the /v1/agent tool loop. llama-server itself binds
# the internal backend port below (run.sh sets PORT=8003 for the clients).
BACKEND_PORT="${BACKEND_PORT:-8082}"
CTX="${CTX:-8192}"
# reference-parity KV tuning: their 4090 config runs --quant kv=seal2,draft=int8.
# llama.cpp has no seal2, and fp8 KV is NOT supported for arch qwen4exp
# (context creation fails), so the closest match is q8_0 on target+draft -
# the parity-window winner (df2-kvq8-dq8 164.5 vs df2-f16 155.6 tok/s median).
# A/B against f16 with: KVFLAGS="-ctk f16 -ctv f16" ./scripts/fullvram_serve.sh df2
KVFLAGS="${KVFLAGS:--ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0}"
# concurrent-stream graph: overlap independent ops on up to 8 streams.
# Measured +9.7% decode / +43% prefill (2026-12-17). Override with GGML_CUDA_GRAPH_OPT=0.
export GGML_CUDA_GRAPH_OPT="${GGML_CUDA_GRAPH_OPT:-1}"

# ---- stop mode: kill whatever is serving on $PORT/$BACKEND_PORT, touch nothing else ----
if [ "$MODE" = stop ]; then
  pids=$( { ss -ltnp "sport = :$PORT" 2>/dev/null; ss -ltnp "sport = :$BACKEND_PORT" 2>/dev/null; } | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
  if [ -z "$pids" ]; then
    echo "[fullvram] nothing listening on :$PORT or :$BACKEND_PORT"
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
  echo "[fullvram] :$PORT and :$BACKEND_PORT are free."
  exit 0
fi

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
SOPHIA="${SOPHIA:-$HOME/repo/sophia}"
DRAFT="$SOPHIA/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

# sophia web UI: mount the repo's web/ dir at / so the server serves sophia's
# UI instead of llama.cpp's built-in chat UI (--path replaces the embedded UI;
# see tools/server/server-http.cpp: public_path mount point). Override with
# UI_DIR=/some/dir. Falls back to the built-in UI if web/index.html is missing.
UI_DIR="${UI_DIR:-$ROOT/../web}"
UI_ARGS=()
if [ -f "$UI_DIR/index.html" ]; then
  UI_ARGS=(--path "$UI_DIR")
else
  echo "[fullvram] WARN: no $UI_DIR/index.html — using the built-in llama.cpp UI"
fi

# ---- 1. stop the reference server (we take over its port/model slot) ----
echo "[fullvram] stopping the reference server..."
( cd "$SOPHIA" && ./run.sh stop ) >/dev/null 2>&1 || true
if pgrep -f "the reference server" >/dev/null 2>&1; then
  pkill -f "the reference server" 2>/dev/null || true
  sleep 2
fi

# ---- 1b. make sure nothing else holds the target ports ----
free_port() {
  local pids pid p
  for p in "$PORT" "$BACKEND_PORT"; do
    pids=$(ss -ltnp "sport = :$p" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
    for pid in $pids; do
      echo "[fullvram] freeing port $p: killing pid $pid"
      kill "$pid" 2>/dev/null || true
    done
    # graceful shutdowns can take seconds; wait for the socket to actually be
    # released (else the new server races the old one and fails to bind)
    for i in $(seq 1 60); do
      ss -ltn "sport = :$p" 2>/dev/null | grep -q LISTEN || break
      [ $((i % 10)) -eq 1 ] && echo "[fullvram] waiting for :$p listener to release (${i}s/60s)..."
      sleep 1
    done
    # TIME_WAIT sockets do NOT block the bind: the server sets SO_REUSEADDR on
    # its listen socket before ::bind (server-http.cpp set_socket_options ->
    # httplib create_socket applies options before bind_or_connect). This short
    # grace period is belt-and-suspenders only.
    for i in $(seq 1 5); do
      ss -tn state time-wait "sport = :$p" 2>/dev/null | grep -q . || break
      [ $((i % 10)) -eq 1 ] && echo "[fullvram] waiting for :$p TIME_WAIT sockets to drain (${i}s/5s)..."
      sleep 1
    done
    pids=$(ss -ltnp "sport = :$p" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u)
    for pid in $pids; do kill -9 "$pid" 2>/dev/null || true; done
    sleep 2
  done
}
free_port

# ---- wait for the reference engine's VRAM to drain ----
for _ in $(seq 1 60); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  echo "[fullvram] GPU used: ${used:-?} MiB"
  [ "${used:-99999}" -lt 4000 ] && break
  sleep 2
done

# ---- gate: tiered by free VRAM ----
# full tier (free >= VRAM_GATE_MIB): -ngl 999 full offload, as before.
#   Measured 2026-12-17: works with ~21.5 GiB free on the 4090.
# degraded tier (VRAM_FLOOR_MIB <= free < VRAM_GATE_MIB): --n-cpu-moe K keeps
#   the first K layers' MoE experts in host RAM so the model still loads on a
#   tight card (policy 2026-12-18: minimum ~15 GB, consume more when free).
#   Decode is slower: per-token host<->device traffic for those layers.
# below VRAM_FLOOR_MIB: fail fast.
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
VRAM_GATE_MIB="${VRAM_GATE_MIB:-21900}"       # full-offload threshold: 21935 free served fine (2026-12-18 12:38), 21515 OOMed in dflash verify (13:06)
VRAM_FLOOR_MIB="${VRAM_FLOOR_MIB:-15000}"     # hard minimum to attempt a load
NJN_FOOTPRINT_MIB="${NJN_FOOTPRINT_MIB:-22200}"     # GPU peak incl. spec-decode scratch + margin
NJN_MOE_LAYER_MIB="${NJN_MOE_LAYER_MIB:-420}"       # expert MiB per layer (GGUF scan 2026-12-18: 16.89 GiB / 40 layers)
NJN_MARGIN_MIB="${NJN_MARGIN_MIB:-750}"             # headroom kept below the budget
# Budget mode (seppia-style): NJN_VRAM_BUDGET_MIB=18000 pins placement so the
# engine fits the declared VRAM budget regardless of what is free. 0 (default)
# = auto tier from free VRAM. Budget must fit in free VRAM (+ margin) or exit 3.
NJN_VRAM_BUDGET_MIB="${NJN_VRAM_BUDGET_MIB:-0}"
NCMOE=0
SOLVER_EXTRA=""
compute_tier() {
  free=$(free_mib)
  NCMOE=0
  if [ "$NJN_VRAM_BUDGET_MIB" -gt 0 ]; then
    # Solver mode: vram_solver.py synthesizes the placement for the declared
    # budget (batch trim first, then expert spill). rc 2 = budget does not fit
    # free VRAM; rc 3 = budget below the achievable floor.
    local out src
    out=$(python3 "$ROOT/scripts/vram_solver.py" \
            --budget "$NJN_VRAM_BUDGET_MIB" --free "${free:-0}" --ctx "${CTX:-8192}" 2>&1)
    src=$?
    if [ "$src" -eq 0 ]; then
      eval "$out"
      NCMOE="$SOLVER_NCMOE"
      SOLVER_EXTRA="$SOLVER_EXTRA"
      return 0
    fi
    SOLVER_ERR="$out"
    [ "$src" -eq 3 ] && return 4
    return 2
  fi
  if [ "${free:-0}" -lt "$VRAM_FLOOR_MIB" ]; then
    return 1
  fi
  if [ "${free:-0}" -lt "$VRAM_GATE_MIB" ]; then
    shortfall=$(( NJN_FOOTPRINT_MIB - free + NJN_MARGIN_MIB ))
    NCMOE=$(( (shortfall + NJN_MOE_LAYER_MIB - 1) / NJN_MOE_LAYER_MIB ))
    [ "$NCMOE" -gt 40 ] && NCMOE=40
  fi
  return 0
}
compute_tier; TIER_RC=$?
if [ "$TIER_RC" -ne 0 ]; then
  if [ "$TIER_RC" -eq 4 ]; then
    echo "[fullvram] solver: ${SOLVER_ERR:-declared budget is below the achievable floor}"
    exit 3
  fi
  if [ "$TIER_RC" -eq 2 ]; then
    echo "[fullvram] NJN_VRAM_BUDGET_MIB=$NJN_VRAM_BUDGET_MIB does not fit: only ${free:-?} MiB free (${SOLVER_ERR:-}). Current holders:"
  else
    echo "[fullvram] free VRAM ${free:-?} MiB below floor ${VRAM_FLOOR_MIB} MiB. Current holders:"
  fi
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  exit 3
fi
echo "[fullvram] free VRAM: ${free} MiB (full offload >= $VRAM_GATE_MIB, floor $VRAM_FLOOR_MIB)"
if [ "$NJN_VRAM_BUDGET_MIB" -gt 0 ]; then
  echo "[fullvram] budget mode: ${NJN_VRAM_BUDGET_MIB} MiB -> ${SOLVER_SUMMARY:-n-cpu-moe $NCMOE}"
elif [ "$NCMOE" -gt 0 ]; then
  echo "[fullvram] tight VRAM: --n-cpu-moe $NCMOE (first $NCMOE layers' MoE experts stay on host; decode will be slower)"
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
  # the reference engine dflash2 block_size 8 -> 7 draft tokens; n4 measured best for df2
  # AIMD=1 adds --spec-draft-aimd: draft length adapts per round from measured
  # acceptance (the reference server SuffixAimd rule), window [max(2,n_min), n_max]
  # CHAIN=1 prepends ngram-map-k: context ngram drafts first, dflash2 falls back
  # CORPUS=<path>: persistent suffix corpus for the ngram layer (text or token ids)
  df2)  SPEC_TYPE=draft-dflash2
        [ "${CHAIN:-0}" = 1 ] && SPEC_TYPE="ngram-map-k,$SPEC_TYPE"
        SPEC=(--spec-type "$SPEC_TYPE" --model-draft "$DRAFT" --spec-draft-n-max 4 --spec-draft-p-min 0.10)
        [ "${AIMD:-0}" = 1 ] && SPEC+=(--spec-draft-aimd)
        [ -n "${CORPUS:-}" ] && SPEC+=(--spec-corpus "$CORPUS") ;;
esac
# extra spec-decode tuning, e.g. SPEC_EXTRA="--spec-draft-p-min 0.05 --spec-draft-p-min 1"
[ -n "${SPEC_EXTRA:-}" ] && SPEC+=(${SPEC_EXTRA})

# vision projector: enable image input when an mmproj sits next to the model
# (override with MMPROJ=<path> or MMPROJ=none to disable)
MMPROJ="${MMPROJ-}"
if [ -z "$MMPROJ" ] && [ "$MMPROJ" != none ]; then
  for c in models/UD-IQ4_XS/mmproj*.gguf; do
    [ -f "$c" ] && MMPROJ="$c" && break
  done
fi

echo "[fullvram] serving Qwen4-35B-A3B UD-IQ4_XS full-VRAM (mode=$MODE): engine on :$BACKEND_PORT, agent gateway + UI on :$PORT"
echo "[fullvram] Ctrl-C stops the server."

# telemetry: keep the sophia HUD's /v1/stats fresh (static file under the
# mounted web/ dir; the UI polls it same-origin every second). It polls the
# engine's /props + /slots, so point it at the backend port.
COL_KIND=none
case "$MODE" in df2) COL_KIND=dflash2 ;; mtp3) COL_KIND=mtp ;; esac
"$ROOT/scripts/stats_collector.sh" "$UI_DIR/v1/stats" "$BACKEND_PORT" "$COL_KIND" &
COL_PID=$!

mkdir -p "$ROOT/logs"
SRV_LOG="$ROOT/logs/fullvram.$MODE.$(date +%Y%m%d-%H%M%S).log"
echo "[fullvram] server log: $SRV_LOG"

# start the server; retry a few times if something steals the port between
# free_port and bind (e.g. the reference engine relaunched from another terminal)
SRV_PID=""
AGENT_PID=""
trap 'kill "$SRV_PID" "$AGENT_PID" 2>/dev/null; [ -n "${COL_PID:-}" ] && kill "$COL_PID" 2>/dev/null; exit 130' INT TERM
trap 'kill "$AGENT_PID" 2>/dev/null; [ -n "${COL_PID:-}" ] && kill "$COL_PID" 2>/dev/null' EXIT
# Race guard: the tier above can go stale within seconds if another process
# grabs VRAM (e.g. a reference-server restart overlapping the model load).
# Recompute right before launching so K matches current reality.
compute_tier; TIER_RC=$?
if [ "$TIER_RC" -ne 0 ]; then
  echo "[fullvram] VRAM tier invalid before launch (rc=$TIER_RC, free=${free:-?} MiB); holders:"
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader || true
  exit 3
fi
EXTRA_ARGS=""
if [ "$NCMOE" -gt 0 ]; then
  EXTRA_ARGS="--n-cpu-moe $NCMOE"
fi
if [ -n "${SOLVER_EXTRA:-}" ]; then
  EXTRA_ARGS="${EXTRA_ARGS:+$EXTRA_ARGS }$SOLVER_EXTRA"
fi

attempt=1
while :; do
  ./llama.cpp/build/bin/llama-server \
    -m models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    -ngl 999 -t 8 -c "$CTX" --parallel 1 \
    ${KVFLAGS} \
    ${EXTRA_ARGS} \
    ${MMPROJ:+--mmproj "$MMPROJ"} \
    --host 127.0.0.1 --port "$BACKEND_PORT" \
    "${SPEC[@]}" --alias "qwen4-fullvram-$MODE" ${UI_ARGS[@]+"${UI_ARGS[@]}"} > "$SRV_LOG" 2>&1 &
  SRV_PID=$!
  sleep 3
  if kill -0 "$SRV_PID" 2>/dev/null || [ "$attempt" -ge 3 ]; then break; fi
  if grep -q "couldn't bind" "$SRV_LOG" 2>/dev/null; then
    echo "[fullvram] bind failed (attempt $attempt) — re-freeing ports and retrying"
    free_port
    attempt=$((attempt + 1))
  else
    break
  fi
done

# Fail fast if the engine died during startup (e.g. VRAM OOM while loading):
# agentd against a dead backend only produces connection-refused noise.
if ! kill -0 "$SRV_PID" 2>/dev/null; then
  echo "[fullvram] engine died during startup — last lines of $SRV_LOG:" >&2
  tail -20 "$SRV_LOG" >&2
  exit 4
fi

# ---- agent gateway: owns the public $PORT (web UI + /v1/agent tool loop),
# proxies OpenAI traffic to the engine on $BACKEND_PORT ----
AGENTD="$ROOT/../tools/agentd.py"
if [ -f "$AGENTD" ]; then
  AGENTD_PORT="$PORT" BACKEND_URL="http://127.0.0.1:$BACKEND_PORT" \
  UI_DIR="$UI_DIR" AGENT_WORKSPACE="${AGENT_WORKSPACE:-$ROOT/..}" \
  python3 "$AGENTD" &
  AGENT_PID=$!
  echo "[fullvram] agentd on :$PORT (workspace ${AGENT_WORKSPACE:-$ROOT/..})"
else
  echo "[fullvram] WARN: $AGENTD missing — no /v1/agent, UI served by the engine only"
fi

# ---- load progress bar (server SSE status stream; exits on loaded/dead/stall) ----
python3 -u "$ROOT/scripts/load_progress.py" "$BACKEND_PORT" "$SRV_PID"

if ! kill -0 "$SRV_PID" 2>/dev/null; then
  echo "[fullvram] engine died during load - last lines of $SRV_LOG:" >&2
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
kill "$TAIL_PID" 2>/dev/null
