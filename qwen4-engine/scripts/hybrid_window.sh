#!/usr/bin/env bash
# hybrid_window.sh - benchmark the hybrid drafter (draft-mtp,draft-dflash2) against
# its anchors in ONE position-matched window (README methodology: temp 0, seed 3407,
# position-matched A/B with reversal; identical configs at different positions give
# the noise floor).
#
# Phases:
#   A. probe the live reference server (:8003; seppia dflash2 + suffix corpus, which
#      resolve_drafter_kind turns into HybridDFlash2 - the reference's own hybrid).
#   B. stop it (bench lock claimed first so the keepalive watchdog stays off),
#      evict co-tenants until the full-offload gate passes.
#   C. njn matrix on :8085, q8_0 KV everywhere (the shipping fullvram_serve.sh
#      KVFLAGS), GGML_CUDA_GRAPH_OPT=1 + grow-on-demand KV as run.sh exports them:
#        mtp-1 -> hybrid-1 -> plain -> hybrid-2 -> mtp-2
#      hybrid vs mtp are adjacent in pass 1 (A/B) and reversed in pass 2 (B/A);
#      hybrid-1 vs hybrid-2 and mtp-1 vs mtp-2 bound the position noise.
#   D. summary table + restore: stopped services back, bench lock released, the
#      keepalive watchdog restarts seppia with its canonical command (manual start
#      as fallback).
#
# Launch:  cd <repo>/qwen4-engine && setsid nohup bash scripts/hybrid_window.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/hybrid_window.<stamp>.log            main log
#          logs/hybrid_window.<stamp>.summary        one JSON line per probe run
#          logs/hybrid_window.<stamp>.<cfg>.server.log  per-config llama-server log
# Abort:   pkill -f hybrid_window.sh   (trap still restores the machine)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="logs/hybrid_window.$STAMP.log"
SUMMARY="logs/hybrid_window.$STAMP.summary"
mkdir -p logs
exec >>"$LOG" 2>&1

REQUIRED_FREE=21950     # MiB - full-offload gate (parity_window/bench_window value)
GRACE=60                # seconds before touching the reference engine (let any turn finish)
PORT=8085               # njn llama-server (8003 is the reference server's)
REF_URL="http://127.0.0.1:8003"
BENCH_LOCK="/tmp/njn_seppia_bench.lock"
STOPPED_SERVICES=()

# shipping fullvram env (fullvram_serve.sh exports these; match the shipped config)
export GGML_CUDA_GRAPH_OPT="${GGML_CUDA_GRAPH_OPT:-1}"
export NJN_KV_VMM="${NJN_KV_VMM:-1}"
export NJN_KV_VMM_INIT="${NJN_KV_VMM_INIT:-16384}"

PROBE="$ROOT/scripts/parity_probe.py"
PROMPTS="$ROOT/prompts/parity_prompts.txt"
BIN_SERVER="$ROOT/llama.cpp/build/bin/llama-server"
M="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFT="$ROOT/../models/DFlash2-qwen4.gguf"
[ -f "$DRAFT" ] || DRAFT="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
KVQ8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"

log() { echo "[hybrid] $(date +%H:%M:%S) $*"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

probe_all() { # probe_all <label-prefix> <base-url> <model-name>
  local tag="$1" base="$2" model="$3" prompt i=0
  while IFS= read -r prompt || [ -n "$prompt" ]; do
    [ -n "$prompt" ] || continue
    i=$((i+1))
    PARITY_MODEL="$3" PARITY_SUMMARY="$SUMMARY" \
      python3 "$PROBE" "$base/v1/chat/completions" "$prompt" 256 "$tag-p$i"
  done < "$PROMPTS"
}

run_cfg() { # run_cfg <name> <llama-server args...>
  local name="$1"; shift
  local srv_log="logs/hybrid_window.$STAMP.$name.server.log"
  log "== cfg $name: $*"
  if [ ! -x "$BIN_SERVER" ]; then log "cfg $name: SKIP (no $BIN_SERVER)"; return 1; fi
  "$BIN_SERVER" -m "$M" --host 127.0.0.1 --port "$PORT" -np 1 \
      -ngl 999 -t 8 -c 8192 --jinja "$@" >"$srv_log" 2>&1 &
  local pid=$! i=0
  until curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
    if ! kill -0 "$pid" 2>/dev/null; then
      log "cfg $name: server died during load; tail:"; tail -5 "$srv_log"; return 1
    fi
    sleep 2; i=$((i+2))
    if [ "$i" -ge 300 ]; then log "cfg $name: load timeout (300s)"; kill "$pid" 2>/dev/null; return 1; fi
  done
  log "cfg $name: server ready after ${i}s; probing"
  probe_all "$name" "http://127.0.0.1:$PORT" "parity"
  kill "$pid" 2>/dev/null
  wait "$pid" 2>/dev/null
  local j=0
  while [ "$(free_mib)" -lt 20000 ] && [ "$j" -lt 60 ]; do sleep 2; j=$((j+2)); done
  log "cfg $name: done (free=$(free_mib) MiB)"
}

stop_ref_server() {
  (cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || log "WARN: run.sh stop reported failure"
  local i=0
  while [ "$(free_mib)" -lt 4000 ] && [ "$i" -lt 180 ]; do sleep 2; i=$((i+2)); done
  [ "$(free_mib)" -ge 4000 ] || log "WARN: VRAM not fully drained (free=$(free_mib) MiB)"
}

restore() {
  log "=== restore phase ==="
  local svc
  for svc in "${STOPPED_SERVICES[@]:-}"; do
    [ -n "$svc" ] || continue
    log "restore: restarting $svc"
    systemctl --user start "$svc" >/dev/null 2>&1 || log "WARN: failed to restart $svc"
  done
  # hand seppia back to the keepalive watchdog (it restarts the canonical command
  # within one interval); manual start as fallback if it does not pick it up
  rm -f "$BENCH_LOCK"
  local i=0
  while [ "$i" -lt 90 ]; do
    pgrep -f "seppia serve" >/dev/null 2>&1 && break
    sleep 2; i=$((i+2))
  done
  if pgrep -f "seppia serve" >/dev/null 2>&1; then
    log "restore: keepalive is restarting seppia (pid $(pgrep -f 'seppia serve' | head -1))"
  else
    log "restore: keepalive did not restart seppia; manual start"
    (cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/the reference server.window.log" 2>&1 </dev/null &)
  fi
  log "restore: done"
}
trap restore EXIT
trap 'log "INT/TERM received"; exit 130' INT TERM

log "start (pid $$), log=$LOG, gate: free >= ${REQUIRED_FREE} MiB"
log "grace sleep ${GRACE}s (the live session may be served by :8003 until phase B)"
sleep "$GRACE"

# bench lock: the keepalive watchdog yields while this pid lives (same contract as
# fullvram_serve.sh). Released by the restore trap; a stale lock is harmless
# (keepalive kill -0's it).
echo $$ > "$BENCH_LOCK"

# ---- phase A: the live reference server on the identical prompts --------------------
if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN && curl -sf -m 3 "$REF_URL/v1/models" >/dev/null 2>&1; then
  log "phase A: probing the live reference server at $REF_URL (dflash2 + suffix corpus = HybridDFlash2)"
  PARITY_MODEL=qwen4-dflash probe_all "ref" "$REF_URL" "qwen4-dflash"
else
  log "phase A: the reference engine not reachable; skipping live reference"
fi

# ---- phase B: stop the reference server, free VRAM ----------------------------------
log "phase B: stopping the reference server"
stop_ref_server
log "the reference engine stopped; free=$(free_mib) MiB"

if [ "$(free_mib)" -lt "$REQUIRED_FREE" ]; then
  for svc in sdxs-api.service wangp.service; do
    [ "$(free_mib)" -ge "$REQUIRED_FREE" ] && break
    if systemctl --user is-active --quiet "$svc"; then
      log "phase B: stopping $svc (will restart at the end)"
      if systemctl --user stop "$svc"; then STOPPED_SERVICES+=("$svc"); fi
      sleep 3
      log "phase B: free=$(free_mib) MiB after $svc"
    fi
  done
fi
log "phase B result: free=$(free_mib) MiB (need >= $REQUIRED_FREE)"
if [ "$(free_mib)" -lt "$REQUIRED_FREE" ]; then
  log "ABORT: still short on VRAM; restoring"
  exit 3
fi

# ---- phase C: njn config matrix -----------------------------------------------------
log "phase C: njn matrix (server :$PORT, parity prompts, temp 0, 256 tok, q8_0 KV)"
run_cfg "mtp-1"    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.10 $KVQ8
run_cfg "hybrid-1" --spec-type draft-mtp,draft-dflash2 --model-draft "$DRAFT" --spec-draft-n-max 3 --spec-draft-p-min 0.10 $KVQ8
run_cfg "plain"    $KVQ8
run_cfg "hybrid-2" --spec-type draft-mtp,draft-dflash2 --model-draft "$DRAFT" --spec-draft-n-max 3 --spec-draft-p-min 0.10 $KVQ8
run_cfg "mtp-2"    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.10 $KVQ8

# ---- phase D: restore (trap) + summary ----------------------------------------------
log "=== SUMMARY (median decode tok/s over prompts) ==="
python3 - "$SUMMARY" <<'EOF'
import json, sys, statistics
rows = {}
ttfts = {}
for ln in open(sys.argv[1]):
    try:
        r = json.loads(ln)
    except Exception:
        continue
    if r.get("error") or r.get("decode_tok_s") is None:
        continue
    cfg = r["label"].rsplit("-p", 1)[0]
    rows.setdefault(cfg, []).append(r["decode_tok_s"])
    ttfts.setdefault(cfg, []).append(r.get("ttft_ms") or 0)
for cfg in sorted(rows):
    v = rows[cfg]
    print("%-16s median=%7.1f tok/s  ttft_med=%6.1f ms  n=%d  all=%s"
          % (cfg, statistics.median(v), statistics.median(ttfts[cfg]), len(v), v))
EOF
log "window complete (restore runs via trap)"