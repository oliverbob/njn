#!/usr/bin/env bash
# fullvram_serve.sh - standalone full-VRAM inference server.
#
# Stops the reference server, waits for its VRAM to drain, then serves Qwen4-35B-A3B
# (UD-IQ4_XS) with -ngl 999 on PORT for manual testing.
#
# Usage:   ./scripts/fullvram_serve.sh [plain|mtp3|df2|hybrid|stop]
#            mtp3 (default)  MTP speculative decoding, n-max 3   (~227 tok/s)
#            plain           no speculation                      (~151 tok/s)
#            stop            kill the server on $PORT and exit
#            df2             DFlash2 drafter, n-max 7            (~164 tok/s parity; the reference drafts 7/block)
#            hybrid          MTP drafts first, DFlash2 covers the rounds MTP skips
# Env:     PORT=8081  CTX=8192  AIMD=1  CHAIN=1  CORPUS=<path>   (df2 mode knobs)
#          COMBO=1     (mtp3 mode: serving-knob pack, see below)
#
# Prereq:  >= ~21 GiB free VRAM (the reference server stopped; VRAM_GATE_MIB to override).
set -uo pipefail

MODE="${1:-mtp3}"
case "$MODE" in plain|mtp3|df2|hybrid|stop) ;; *) echo "usage: $0 [plain|mtp3|df2|hybrid|stop]"; exit 2 ;; esac
PORT="${PORT:-8081}"
# agentd (tools/agentd.py) owns the public $PORT: it serves the web UI, proxies
# OpenAI traffic, and runs the /v1/agent tool loop. llama-server itself binds
# the internal backend port below (run.sh sets PORT=8003 for the clients).
BACKEND_PORT="${BACKEND_PORT:-8082}"
CTX="${CTX:-8192}"
# CPU threads for the engine (off|single -> 1). SLOTS = concurrent connections
# sharing ONE VRAM-resident model (llama-server --parallel); KV is per-slot, the
# weights are loaded once and shared.
THREADS="${THREADS:-8}"
SLOTS="${SLOTS:-1}"
# reference-parity KV tuning: their 4090 config runs --quant kv=seal2,draft=int8.
# llama.cpp has no seal2, and fp8 KV is NOT supported for arch qwen4exp
# (context creation fails), so the closest match is q8_0 on target+draft -
# the parity-window winner (df2-kvq8-dq8 164.5 vs df2-f16 155.6 tok/s median).
# A/B against f16 with: KVFLAGS="-ctk f16 -ctv f16" ./scripts/fullvram_serve.sh df2
KVFLAGS="${KVFLAGS:--ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0}"
# concurrent-stream graph: overlap independent ops on up to 8 streams.
# Measured +9.7% decode / +43% prefill (2026-12-17). Override with GGML_CUDA_GRAPH_OPT=0.
export GGML_CUDA_GRAPH_OPT="${GGML_CUDA_GRAPH_OPT:-1}"
# grow-on-demand KV mapping via CUDA VMM: reserve the -c VA range at load, map
# physical pages as cells fill (kv-grow log lines). NJN_KV_VMM=0 restores eager
# full allocation. NJN_KV_VMM_INIT sizes the initially mapped window (tokens).
# NOTE: VMM grow-on-demand is incompatible with --parallel > 1 — illegal memory
# access at warmup (isolated 2026-12-19, logs/iso_slots.20261219-010635.*:
# slots=4+VMM crashes, slots=4 without VMM passes, slots=1+VMM passes).
# Auto-off when SLOTS>1 unless explicitly set; eager KV at 32K ctx ~360 MB.
_slots_v="${SLOTS:-1}"
case "$_slots_v" in ''|*[!0-9]*) _slots_v=1 ;; esac
if [ "$_slots_v" -gt 1 ] && [ -z "${NJN_KV_VMM:-}" ]; then
  export NJN_KV_VMM=0
  echo "[fullvram] SLOTS=$_slots_v > 1: NJN_KV_VMM auto-disabled (VMM x parallel-slot crash); eager KV allocation"
else
  export NJN_KV_VMM="${NJN_KV_VMM:-1}"
fi
export NJN_KV_VMM_INIT="${NJN_KV_VMM_INIT:-16384}"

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
# drafter weights: repo-local copy (gitignored models/), sophia tree as fallback
DRAFT="$ROOT/../models/DFlash2-qwen4.gguf"
[ -f "$DRAFT" ] || DRAFT="$SOPHIA/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

# sophia web UI: agentd serves the repo's web/ dir on the public $PORT (with
# /v1/agent). Mounting it into llama-server as well (--path) used to put a
# degraded copy of the UI on :$BACKEND_PORT — no /v1/agent there, so the UI
# hides its agent controls and looks like "agent mode is gone". The engine is
# API-only by default now; opt back into serving the UI from it with SERVE_UI=1
# (UI_DIR=/some/dir overrides the directory).
UI_DIR="${UI_DIR:-$ROOT/../web}"
UI_ARGS=()
if [ "${SERVE_UI:-0}" = 1 ]; then
  if [ -f "$UI_DIR/index.html" ]; then
    UI_ARGS=(--path "$UI_DIR")
  else
    echo "[fullvram] WARN: SERVE_UI=1 but no $UI_DIR/index.html — using the built-in llama.cpp UI"
  fi
fi

# ---- 0. freeze the reference keepalive loop ---------------------------------
# The reference stack is babysat by a bash loop (the parent of the seppia
# process) that restarts seppia within ~60s of it dying. If it fires while we
# are starting, seppia re-grabs :$PORT (agentd dies with EADDRINUSE -> no web
# UI / /v1/agent on the public port) and ~19 GiB of VRAM (OOMs the engine or
# forces the n-cpu-moe degraded tier). Freeze the loop before touching seppia;
# the EXIT trap below resumes it, so seppia comes back when we stop.
KEEPALIVE_PIDS=()
SEPPIA_WAS_UP=0
freeze_keepalive() {
  local spids pid p pcmd st b cwd
  spids=$(pgrep -x seppia 2>/dev/null || true)
  if [ -n "$spids" ]; then
    SEPPIA_WAS_UP=1
    for pid in $spids; do
      p=$(ps -o ppid= -p "$pid" 2>/dev/null | tr -d ' ')
      [ -n "$p" ] || continue
      pcmd=$(ps -o cmd= -p "$p" 2>/dev/null || true)
      case "$pcmd" in
        *bash*) ;;
        *) echo "[fullvram] note: seppia $pid parent is not bash ('$pcmd'); not freezing"; continue ;;
      esac
      [ "$p" = "$$" ] && continue
      st=$(ps -o stat= -p "$p" 2>/dev/null | tr -d ' ')
      case "$st" in T*) continue ;; esac  # already frozen
      if kill -STOP "$p" 2>/dev/null; then
        KEEPALIVE_PIDS+=("$p")
        echo "[fullvram] froze keepalive bash $p (parent of seppia $pid); manual unfreeze: kill -CONT $p"
      fi
    done
  else
    # seppia momentarily down (loop between restarts): find the loop by cwd
    for b in $(pgrep -x bash 2>/dev/null || true); do
      [ "$b" = "$$" ] && continue
      cwd=$(readlink "/proc/$b/cwd" 2>/dev/null || true)
      [ "$cwd" = "$SOPHIA" ] || continue
      st=$(ps -o stat= -p "$b" 2>/dev/null | tr -d ' ')
      case "$st" in ''|T*) continue ;; esac
      if kill -STOP "$b" 2>/dev/null; then
        KEEPALIVE_PIDS+=("$b")
        echo "[fullvram] froze suspected keepalive bash $b (cwd $SOPHIA); manual unfreeze: kill -CONT $b"
      fi
    done
  fi
}
resume_keepalive() {
  local p had_loop=0
  [ ${#KEEPALIVE_PIDS[@]} -gt 0 ] && had_loop=1
  for p in ${KEEPALIVE_PIDS[@]+"${KEEPALIVE_PIDS[@]}"}; do
    kill -CONT "$p" 2>/dev/null && echo "[fullvram] resumed keepalive bash $p (seppia will restart)"
  done
  KEEPALIVE_PIDS=()
  KEEPALIVE_RESUMED=$had_loop
}
manual_start_reference() {
  pgrep -x seppia >/dev/null 2>&1 && { echo "[fullvram] reference already back"; return 0; }
  echo "[fullvram] reference not back on its own; manual start"
  mkdir -p "$ROOT/logs"
  ( cd "$SOPHIA" && EXTRA_ARGS="--vram-budget 18gb" \
      setsid nohup ./run.sh >> "$ROOT/logs/seppia_recover.$(date +%Y%m%d-%H%M%S).log" 2>&1 </dev/null & )
}
# seppia recovery (mirrors night_window.sh restore): if seppia was up when we
# started, make sure it is up when we exit — the resumed keepalive loop
# restarts it within ~60s; if there was no loop (manual start), start it here.
restore_reference() {
  [ "${SEPPIA_WAS_UP:-0}" = 1 ] || return 0
  if [ "${KEEPALIVE_RESUMED:-0}" != 1 ]; then
    manual_start_reference
    return 0
  fi
  local i
  for i in $(seq 1 18); do   # up to 90s for a loop-driven restart
    pgrep -x seppia >/dev/null 2>&1 && { echo "[fullvram] reference server is back"; return 0; }
    sleep 5
  done
  manual_start_reference
}
freeze_keepalive

# ---- 0a2. yield the njn seppia watchdog ---------------------------------------
# seppia_keepalive.sh (systemd --user) restarts seppia whenever it is down; it
# only yields on its pause flag or a live bench lock. Claim the bench lock with
# this script's PID so the watchdog does not restart seppia into our VRAM budget
# while the engine loads (this raced an OOM on 2026-12-18). The EXIT trap below
# removes it; if we are SIGKILLed the lock goes stale and the watchdog resumes.
BENCH_LOCK=/tmp/njn_seppia_bench.lock
echo $$ > "$BENCH_LOCK"
release_bench_lock() { [ "$(cat "$BENCH_LOCK" 2>/dev/null)" = "$$" ] && rm -f "$BENCH_LOCK"; }

# ---- 0b. evict co-tenant VRAM services (restored on exit) --------------------
# Full offload needs >= VRAM_GATE_MIB (~21.9 GiB) free; co-tenant services like
# sdxs-api (studio, ~1.6 GiB) push free below the gate and force the slow
# --n-cpu-moe tier. Stop them for the duration (night_window.sh does the same);
# the EXIT trap restarts whatever we stopped. Override/disable: NJN_CO_TENANTS="".
CO_TENANTS="${NJN_CO_TENANTS:-sdxs-api.service wangp.service}"
STOPPED_SERVICES=()
evict_co_tenants() {
  local svc
  for svc in $CO_TENANTS; do
    if [ "$(systemctl --user is-active "$svc" 2>/dev/null)" = active ]; then
      if systemctl --user stop "$svc" 2>/dev/null; then
        STOPPED_SERVICES+=("$svc")
        echo "[fullvram] stopped co-tenant $svc (VRAM); will restart on exit"
      fi
    fi
  done
}
restore_co_tenants() {
  local svc
  for svc in ${STOPPED_SERVICES[@]+"${STOPPED_SERVICES[@]}"}; do
    systemctl --user start "$svc" 2>/dev/null && echo "[fullvram] restarted co-tenant $svc"
  done
  STOPPED_SERVICES=()
}
evict_co_tenants

# cleanup on EVERY exit path (normal stop, INT/TERM, VRAM-gate failure):
# engine first, then co-tenants back, then unfreeze the keepalive and make
# sure seppia is running again (loop-driven restart or manual start).
trap 'kill "${SRV_PID:-}" 2>/dev/null; kill "${AGENT_PID:-}" 2>/dev/null; kill "${COL_PID:-}" 2>/dev/null; restore_co_tenants; resume_keepalive; restore_reference; release_bench_lock; true' EXIT
trap 'exit 130' INT TERM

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
  # MTP_NMAX / MTP_PMIN override draft depth / acceptance threshold for manual
  # sweeps; defaults are the measured-best at 8k ctx (depth 3, p-min 0.10).
  mtp3) SPEC=(--spec-type draft-mtp --spec-draft-n-max "${MTP_NMAX:-3}" --spec-draft-p-min "${MTP_PMIN:-0.10}")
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
  # hybrid: both neural drafters active in one chain. MTP (measured best at depth 3)
  # drafts first; when it stops early (p-min cutoff) DFlash2 covers the round instead
  # of falling back to a plain decode. n-max applies to both; 3 favors the MTP primary.
  hybrid) SPEC=(--spec-type draft-mtp,draft-dflash2 --model-draft "$DRAFT" --spec-draft-n-max "${HYBRID_NMAX:-3}" --spec-draft-p-min "${MTP_PMIN:-0.10}") ;;
esac
# extra spec-decode tuning, e.g. SPEC_EXTRA="--spec-draft-p-min 0.05 --spec-draft-p-min 1"
[ -n "${SPEC_EXTRA:-}" ] && SPEC+=(${SPEC_EXTRA})

# vision projector: enable image input when an mmproj sits next to the model
# (override with MMPROJ=<path> or MMPROJ=none to disable)
MMPROJ="${MMPROJ-}"
if [ -z "$MMPROJ" ] && [ "$MMPROJ" != none ]; then
  for c in ../models/UD-IQ4_XS/mmproj*.gguf; do
    [ -f "$c" ] && MMPROJ="$c" && break
  done
fi

echo "[fullvram] serving Qwen4-35B-A3B UD-IQ4_XS full-VRAM (mode=$MODE): engine on :$BACKEND_PORT (internal API), agent gateway + UI on :$PORT"
echo "[fullvram] kv: grow-on-demand VMM=$NJN_KV_VMM init=$NJN_KV_VMM_INIT ctx=$CTX"
echo "[fullvram] Ctrl-C stops the server."

# telemetry: keep the sophia HUD's /v1/stats fresh (static file under the
# mounted web/ dir; the UI polls it same-origin every second). It polls the
# engine's /props + /slots, so point it at the backend port. has_vision comes
# from whether an mmproj was loaded (the UI shows its image-attach chip on it).
COL_KIND=none
case "$MODE" in df2) COL_KIND=dflash2 ;; mtp3|hybrid) COL_KIND=mtp ;; esac
COL_HAS_VISION=0
if [ -n "$MMPROJ" ] && [ "$MMPROJ" != none ]; then COL_HAS_VISION=1; fi
"$ROOT/scripts/stats_collector.sh" "$UI_DIR/v1/stats" "$BACKEND_PORT" "$COL_KIND" "$COL_HAS_VISION" &
COL_PID=$!

mkdir -p "$ROOT/logs"
SRV_LOG="$ROOT/logs/fullvram.$MODE.$(date +%Y%m%d-%H%M%S).log"
echo "[fullvram] server log: $SRV_LOG"

# start the server; retry a few times if something steals the port between
# free_port and bind (e.g. the reference engine relaunched from another terminal)
SRV_PID=""
AGENT_PID=""
# EXIT/INT/TERM cleanup (kill children + resume the frozen keepalive) is
# installed by the freeze_keepalive block near the top, so early-exit paths
# (VRAM gate failures etc.) also resume the reference keepalive.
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
case "$THREADS" in
  off|OFF|single|0) ENG_THREADS=1 ;;
  ''|*[!0-9]*) echo "[fullvram] bad THREADS '$THREADS', falling back to 8"; ENG_THREADS=8 ;;
  *) ENG_THREADS="$THREADS" ;;
esac
case "$SLOTS" in
  ''|*[!0-9]*|0) SLOTS=1 ;;
esac
echo "[fullvram] threads=$ENG_THREADS slots=$SLOTS (one VRAM-resident model, $SLOTS connections share it)"
while :; do
  ./llama.cpp/build/bin/llama-server \
    -m ../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    -ngl 999 -t "$ENG_THREADS" --threads-batch "$ENG_THREADS" -c "$CTX" --parallel "$SLOTS" \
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
port_holders() {
  ss -ltnp "sport = :$PORT" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u
}
start_agentd() {
  AGENTD_PORT="$PORT" BACKEND_URL="http://127.0.0.1:$BACKEND_PORT" \
  UI_DIR="$UI_DIR" AGENT_WORKSPACE="${AGENT_WORKSPACE:-$ROOT/..}" \
  python3 "$AGENTD" &
  AGENT_PID=$!
}
if [ -f "$AGENTD" ]; then
  # race guard: a reference restart can re-grab :$PORT during the engine load
  # window (happened 2026-12-18: agentd died with EADDRINUSE -> no UI on
  # :$PORT). agentd itself retries the bind for ~90s (logging the holders);
  # if it still cannot take the port, clear whatever holds it and relaunch —
  # the reference must not win the public port.
  _taken=$(port_holders)
  if [ -n "$_taken" ]; then
    echo "[fullvram] WARN: :$PORT taken during load (pids: $_taken) — clearing before agentd"
    for _pid in $_taken; do kill "$_pid" 2>/dev/null || true; done
    sleep 2
  fi
  start_agentd
  echo "[fullvram] agentd on :$PORT (workspace ${AGENT_WORKSPACE:-$ROOT/..})"
  for round in 1 2 3; do
    up=0
    # agentd retries the bind on its own; wait it out, watching for the listen
    while kill -0 "$AGENT_PID" 2>/dev/null; do
      if ss -ltnp "sport = :$PORT" 2>/dev/null | grep -qE "pid=$AGENT_PID([^0-9]|$)"; then
        up=1; break
      fi
      sleep 1
    done
    [ "$up" = 1 ] && break
    _taken=$(port_holders)
    echo "[fullvram] WARN: agentd could not take :$PORT (holders: ${_taken:-none}) — round $round/3"
    if [ "$round" = 3 ]; then
      echo "[fullvram] ERROR: agent gateway down — no UI and no /v1/agent on :$PORT" >&2
      break
    fi
    for _pid in $_taken; do kill -9 "$_pid" 2>/dev/null || true; done
    sleep 1
    start_agentd
  done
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
