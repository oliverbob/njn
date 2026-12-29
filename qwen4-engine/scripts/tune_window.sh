#!/usr/bin/env bash
# tune_window.sh - spec-decode tuning sweep (fork of parity_window.sh).
# Goal: find the best llama.cpp dflash2/MTP knobs on the parity prompts.
# Same gates/restore contract as parity_window.sh (the reference server + services restored).
#
# Measures BOTH engines on the identical workload: prompts/parity_prompts.txt,
# chat completions, temp 0, max 256 tokens; TTFT + decode tok/s are measured
# from the SSE stream by scripts/parity_probe.py (usage-based token counts).
#
#   Phase A: probe the the live reference server (:8003) - reference numbers, same machine/day.
#   Phase B: stop the reference server (run.sh stop), evict VRAM holders until the
#            full-offload gate passes (same gates as bench_window.sh).
#   Phase C: for each njn config: start llama-server (:8085, -ngl 999, jinja
#            chat template, 1 slot), probe the same prompts, stop the server.
#            Configs: plain | df2 f16 | df2+poll | df2 q8_0 KV | df2 q8_0 KV
#            (draft KV q8_0 too) | mtp d3.
#   Phase D: restore stopped services, restarts the reference server detached, print table.
#
# Self-healing: the EXIT trap always restores the machine (same contract as
# bench_window.sh): stopped services restarted, the reference engine brought back up.
#
# Launch:  cd <repo>/qwen4-engine && setsid nohup bash scripts/tune_window.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/parity_window.<stamp>.log            main log
#          logs/parity_window.<stamp>.summary        one JSON line per probe run
#          logs/parity_window.<stamp>.<cfg>.server.log  per-config llama-server log
# Abort:   pkill -f parity_window.sh   (trap still restores the reference engine/services)
#
# MEASUREMENT HAZARD (found 2026-12-17, windows 5-7): configs early in phase C
# run ~10% slower than later ones (position gradient; the same config measured
# 203.7 at 1st position and 229.4-229.9 at 2nd+). A/B comparisons MUST be
# position-matched: run pairs adjacently in both orders, or repeat configs
# across windows. Single-run deltas below ~10% are not resolvable.
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="logs/tune_window.$STAMP.log"
SUMMARY="logs/tune_window.$STAMP.summary"
mkdir -p logs
exec >>"$LOG" 2>&1

REQUIRED_FREE=21950     # MiB - full offload: weights+compute + 8k KV
GRACE="${GRACE:-30}"    # seconds before touching the reference engine (let any turn finish)
GEN_TOKENS="${GEN_TOKENS:-256}"  # generation length per probe prompt
# fast-loop knobs for active tuning:
#   PROBE_REF=0     skip the live reference-server probe (phase A)
#   KEEP_DOWN=1     do NOT restart the reference server in the restore phase
PROBE_REF="${PROBE_REF:-1}"
KEEP_DOWN="${KEEP_DOWN:-0}"
PORT=8085               # njn llama-server (avoid 8003 the reference server, 8081 qwen4-chat)
REF_URL="http://127.0.0.1:8003"
STOPPED_SERVICES=()

PROBE="$ROOT/scripts/parity_probe.py"
PROMPTS="${PROMPTS:-$ROOT/prompts/parity_prompts.txt}"
BIN_SERVER="$ROOT/llama.cpp/build/bin/llama-server"
M="${NJN_MODEL:-$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
DRAFT="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

log() { echo "[parity] $(date +%H:%M:%S) $*"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

probe_all() { # probe_all <label-prefix> <base-url> <model-name>
  local tag="$1" base="$2" model="$3" prompt i=0
  while IFS= read -r prompt || [ -n "$prompt" ]; do
    [ -n "$prompt" ] || continue
    i=$((i+1))
    PARITY_MODEL="$3" PARITY_SUMMARY="$SUMMARY" \
      python3 "$PROBE" "$base/v1/chat/completions" "$prompt" "$GEN_TOKENS" "$tag-p$i"
  done < "$PROMPTS"
}

run_cfg() { # run_cfg <name> <llama-server args...>
  local name="$1"; shift
  if [ -n "${RUN_FILTER:-}" ]; then
    case ",$RUN_FILTER," in
      *",$name,"*) ;;
      *) log "cfg $name: SKIP (not in RUN_FILTER)"; return 0 ;;
    esac
  fi
  local srv_log="logs/tune_window.$STAMP.$name.server.log"
  log "== cfg $name: $*"
  if [ ! -x "$BIN_SERVER" ]; then log "cfg $name: SKIP (no $BIN_SERVER)"; return 1; fi
  # hard gate: never start a config unless the full-offload budget is free
  local g=0
  while [ "$(free_mib)" -lt "$REQUIRED_FREE" ] && [ "$g" -lt 180 ]; do sleep 2; g=$((g+2)); done
  if [ "$(free_mib)" -lt "$REQUIRED_FREE" ]; then
    log "cfg $name: SKIP (free=$(free_mib) MiB < $REQUIRED_FREE; a VRAM holder reappeared)"
    return 1
  fi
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

ensure_ref_server() {
  if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; then log "reference: already up"; return 0; fi
  log "reference: starting detached (cold load takes minutes)"
  (cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/the reference server.window.log" 2>&1 </dev/null &)
  sleep 8
  ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN && log "reference: process alive" \
    || log "WARN: the reference engine not up - check ~/repo/sophia/the reference server.window.log"
}

restore() {
  log "=== restore phase ==="
  local svc
  for svc in "${STOPPED_SERVICES[@]:-}"; do
    [ -n "$svc" ] || continue
    log "restore: restarting $svc"
    systemctl --user start "$svc" >/dev/null 2>&1 || log "WARN: failed to restart $svc"
  done
  if [ "$KEEP_DOWN" = 1 ]; then
    log "restore: KEEP_DOWN=1 - the reference engine left down"
  else
    ensure_ref_server
  fi
  log "restore: done"
}
trap restore EXIT
trap 'log "INT/TERM received"; exit 130' INT TERM

log "start (pid $$), log=$LOG, gate: free >= ${REQUIRED_FREE} MiB"
log "grace sleep ${GRACE}s"
sleep "$GRACE"

# ---- phase A: the live reference server reference -----------------------------------------
if [ "$PROBE_REF" = 1 ] && ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN && curl -sf -m 3 "$REF_URL/v1/models" >/dev/null 2>&1; then
  log "phase A: probing the live reference server at $REF_URL"
  PARITY_MODEL=qwen4-dflash probe_all "ref" "$REF_URL" "qwen4-dflash"
else
  log "phase A: the reference engine not reachable; skipping live reference"
fi

# ---- phase B: stop the reference server, free VRAM ----------------------------------------
log "phase B: stopping the reference server"
stop_ref_server
log "the reference engine stopped; free=$(free_mib) MiB"

if [ "$(free_mib)" -lt "$REQUIRED_FREE" ]; then
  for svc in sdxs-api.service sdxs-studio.service wangp.service; do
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

# ---- phase C: njn config matrix ----------------------------------------------
log "phase C: njn config matrix (server :$PORT, same prompts, temp 0, 256 tok)"
KV8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
# 2026-12-17 suffix-graft matrix (reference lever 2): df2 baseline vs AIMD draft
# control vs ngram-chain vs chain+corpus. CORPUS=<path> env enables the corpus
# configs (skipped otherwise). mtp champion configs kept at the end as reference.
DF2_ARGS=(--model-draft "$DRAFT" --spec-draft-n-max 4 --spec-draft-p-min 0.10)
run_cfg "df2-base"          --spec-type draft-dflash2 "${DF2_ARGS[@]}" $KV8
run_cfg "df2-aimd"          --spec-type draft-dflash2 "${DF2_ARGS[@]}" --spec-draft-aimd $KV8
run_cfg "chain"             --spec-type ngram-map-k,draft-dflash2 "${DF2_ARGS[@]}" $KV8
if [ -n "${CORPUS:-}" ]; then
  run_cfg "chain-corpus"        --spec-type ngram-map-k,draft-dflash2 "${DF2_ARGS[@]}" --spec-corpus "$CORPUS" $KV8
  for md in ${SPEC_CORPUS_MIN_DRAFTS:-}; do
    run_cfg "chain-corpus-md$md" --spec-type ngram-map-k,draft-dflash2 "${DF2_ARGS[@]}" --spec-corpus "$CORPUS" --spec-corpus-min-draft "$md" $KV8
  done
  run_cfg "chain-corpus-aimd"   --spec-type ngram-map-k,draft-dflash2 "${DF2_ARGS[@]}" --spec-corpus "$CORPUS" --spec-draft-aimd $KV8
else
  log "CORPUS unset: skipping chain-corpus configs"
fi
# Validation set: reference vs combined cache2g+ttft pack. 2026-12-17 result:
# combo +4% at 256 tok, wash at 512 (-1.3%) -> not baked; kept for re-checks.
# Set GEN_TOKENS=512 for the full-output-length confirmation.
run_cfg "mtp-d3-p10"    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.10 $KV8
run_cfg "mtp-combo"     --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.10 --moe-cache-mib 2048 -b 4096 -ub 1024 --poll 100 --poll-draft 1 $KV8

# DFlash2 block-size sweep (2026-12-17): the fork only ever tested n-max 4;
# the reference drafts ~7-token blocks. Gate: DF2_SWEEP=1. The warmup config absorbs
# the position-1 penalty so every sweep config lands in a saturated slot.
if [ -n "${DF2_SWEEP:-}" ]; then
  run_cfg "df2-warm" --spec-type draft-dflash2 --model-draft "$DRAFT" --spec-draft-n-max 4 --spec-draft-p-min 0.10 $KV8
  DF2_NMAX_LIST="${DF2_NMAX:-4 6 7 8 10 12}"
  for n in $DF2_NMAX_LIST; do
    run_cfg "df2-n$n" --spec-type draft-dflash2 --model-draft "$DRAFT" --spec-draft-n-max "$n" --spec-draft-p-min 0.10 $KV8
  done
fi

# combo+graft probe: does the suffix graft help the mtp-combo champion? (MTP_GRAB=1 to run)
if [ -n "${MTP_GRAB:-}" ]; then
  MTPC_ARGS=(--spec-draft-n-max 3 --spec-draft-p-min 0.10 --moe-cache-mib 2048 -b 4096 -ub 1024 --poll 100 --poll-draft 1)
  run_cfg "mtpc-anchor"  --spec-type draft-mtp "${MTPC_ARGS[@]}" $KV8
  run_cfg "mtpc-ngram"   --spec-type ngram-map-k,draft-mtp "${MTPC_ARGS[@]}" $KV8
  if [ -n "${CORPUS:-}" ]; then
    run_cfg "mtpc-ncorpus" --spec-type ngram-map-k,draft-mtp "${MTPC_ARGS[@]}" --spec-corpus "$CORPUS" $KV8
  fi
fi

# reversal-order confirmation + plain floor (MTP_GRAB2=1 to run)
if [ -n "${MTP_GRAB2:-}" ]; then
  MTPC_ARGS=(--spec-draft-n-max 3 --spec-draft-p-min 0.10 --moe-cache-mib 2048 -b 4096 -ub 1024 --poll 100 --poll-draft 1)
  run_cfg "mtpc2-ncorpus" --spec-type ngram-map-k,draft-mtp "${MTPC_ARGS[@]}" --spec-corpus "$CORPUS" $KV8
  run_cfg "mtpc2-anchor" --spec-type draft-mtp "${MTPC_ARGS[@]}" $KV8
  run_cfg "mtpc2-plain"  $KV8
fi

# ---- phase D: restore (trap) + summary --------------------------------------
log "=== SUMMARY (median decode tok/s over 5 prompts) ==="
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