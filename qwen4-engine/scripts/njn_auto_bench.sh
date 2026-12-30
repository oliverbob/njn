#!/usr/bin/env bash
# njn_auto_bench.sh — detached "free the card, bench njn, recover seppia" loop.
#
# WHY THIS EXISTS
#   The reference seppia server (:8003, ~/repo/sophia/build/sm89/seppia) holds
#   ~19.5 GiB of VRAM AND is the LLM backend the agent session runs on. There is
#   no systemd/cron watchdog: if seppia dies, nothing restarts it. So anything
#   that benches njn on a dedicated card MUST (a) stop seppia to free VRAM and
#   (b) bring seppia back afterward — and must survive the agent session it just
#   interrupted. This script is launched detached (setsid nohup) for exactly that.
#
#   Sequence:  stop seppia (+ optional other GPU jobs) -> wait for a free card
#              -> run the njn bench -> ALWAYS recover seppia (EXIT trap) -> log.
#
#   The recovery trap is the safety net: even if the bench crashes or the session
#   is killed mid-run, seppia comes back so the :8003 backend is restored.
#
# USAGE
#   ./njn_auto_bench.sh                 # full cycle, ctx 8192 (fits VRAM freed by seppia alone)
#   ./njn_auto_bench.sh --dry-run       # print the plan, change nothing
#   ./njn_auto_bench.sh --smoke         # stop+recover seppia only (no bench) — validates recovery
#   ./njn_auto_bench.sh --seppia-only   # don't evict other GPU jobs (wan2gp/sdxs)
#   CTX=32768 EVICT_OTHERS=1 ./njn_auto_bench.sh
#
#   Launch detached so it outlives the session:
#     setsid nohup ./njn_auto_bench.sh >logs/auto_bench.nohup 2>&1 &
#
# LOGS
#   qwen4-engine/logs/auto_bench.<stamp>.log   (this script + bench output)
#   ~/repo/sophia/seppia.recover.<stamp>.log   (seppia restart output)
set -uo pipefail

SOPHIA="${SOPHIA:-/home/oliverbob/repo/sophia}"
QWEN="${QWEN:-/home/oliverbob/repo/njn/qwen4-engine}"
SEPPIA_BIN="$SOPHIA/build/sm89/seppia"
MODEL_REL="./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
SUFFIX_CORPUS="${SUFFIX_CORPUS:-$HOME/.cache/seppia/agent.suffix.bin}"
DRAFTER_REL="./Qwen4-35B-A3B/DFlash2"
PORT=8003
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOCK="${NJN_LOCK:-/tmp/njn_seppia_bench.lock}"
RESCUE_SH="$SCRIPT_DIR/seppia_rescue.sh"

STAMP="$(date +%Y%m%d-%H%M%S)"
LOGDIR="$SOPHIA/../njn/qwen4-engine/logs"
LOGDIR="${NJN_LOGDIR:-/home/oliverbob/repo/njn/qwen4-engine/logs}"
mkdir -p "$LOGDIR"
LOG="$LOGDIR/auto_bench.$STAMP.log"
REF_LOG="$SOPHIA/seppia.recover.$STAMP.log"

CTX="${CTX:-8192}"
EVICT_OTHERS="${EVICT_OTHERS:-1}"   # 1 = also stop wan2gp/sdxs to get a truly free card
DRY=0; SMOKE=0; SEPPIA_ONLY=0

log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# ---- arg parsing -------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --seppia-only) SEPPIA_ONLY=1; EVICT_OTHERS=0 ;;
    --no-evict) EVICT_OTHERS=0 ;;
    -h|--help) sed -n '2,30p' "$0"; exit 0 ;;
    *) log "unknown arg: $1"; exit 2 ;;
  esac
  shift
done
[ "$SEPPIA_ONLY" = 1 ] && EVICT_OTHERS=0

# ---- seppia recovery (EXIT trap: ALWAYS runs, even on error/kill) ------------
RECOVERED=0
recover_seppia(){
  [ "$RECOVERED" = 1 ] && return 0
  RECOVERED=1
  if [ "$DRY" = 1 ]; then log "RECOVER(dry): would start seppia serve ... (detached)"; return 0; fi
  # don't double-start if something already owns the port
  if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
    log "RECOVER: :$PORT already listening; leaving as-is"; return 0
  fi
  log "RECOVER: starting seppia (detached; log $REF_LOG)"
  (
    cd "$SOPHIA" || exit 1
    setsid nohup "$SOPHIA/build/sm89/seppia" serve "$MODEL_REL" \
      --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
      --vram-budget 18gb --host 0.0.0.0 --port "$PORT" --model-id qwen4-dflash \
      --drafter-path "$DRAFTER_REL" \
      --suffix-corpus "$SUFFIX_CORPUS" \
      --kv-host-budget 4gb --kv-disk auto \
      >>"$REF_LOG" 2>&1 &
  )
  log "RECOVER: waiting for :$PORT to listen (cold load can take minutes)..."
  for i in $(seq 1 450); do
    if ss -ltn 2>/dev/null | grep -q ":$PORT "; then
      log "RECOVER: seppia LISTENING on :$PORT after ~$((i*2))s — recovered"
      rm -f "$LOCK"
      return 0
    fi
    sleep 2
  done
  log "RECOVER: WARNING — not listening after 900s; check $REF_LOG"
  rm -f "$LOCK"
  return 1
}
trap recover_seppia EXIT
# also recover on signals (so an abort via pkill still brings seppia back)
trap 'recover_seppia; exit 130' INT TERM HUP

gpu_used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
gpu_util(){ nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }

stop_seppia(){
  local pids
  pids="$(pgrep -f 'seppia serve' 2>/dev/null | tr '\n' ' ')"
  if [ -z "${pids// /}" ]; then log "STOP: seppia not running"; return 0; fi
  log "STOP: SIGTERM seppia pid(s): $pids"
  # shellcheck disable=SC2086
  kill $pids 2>/dev/null || true
  for _ in $(seq 1 30); do
    pgrep -f 'seppia serve' >/dev/null 2>&1 || { log "STOP: seppia exited"; return 0; }
    sleep 1
  done
  log "STOP: still alive after 30s; SIGKILL"
  pkill -9 -f 'seppia serve' 2>/dev/null || true
  sleep 2
}

evict_other_gpu_jobs(){
  # wan2gp (Wan video) + sdxs studio hold ~2 GiB and can pin util; the card must be
  # dedicated for clean njn numbers. These are user apps — stopped, NOT restarted.
  # Capture their cmdlines first so they can be restarted by hand if needed.
  local pats="wgp.py studio:app"
  for p in $pats; do
    local pids; pids="$(pgrep -f "$p" 2>/dev/null | tr '\n' ' ')"
    [ -z "${pids// /}" ] && continue
    log "EVICT: stopping '$p' pid(s): $pids"
    for pid in $pids; do
      local cl; cl="$(tr '\0' ' ' < /proc/$pid/cmdline 2>/dev/null)"
      log "EVICT:   cmdline[$pid]: $cl"
    done
    # shellcheck disable=SC2086
    kill $pids 2>/dev/null || true
  done
  sleep 3
}

wait_gpu_free(){
  local need_free="${1:-2000}"
  for i in $(seq 1 90); do
    local used util
    used="$(gpu_used)"; util="$(gpu_util)"
    log "GPU: used=${used}MiB util=${util}%"
    if [ "${used:-99999}" -lt "$need_free" ] && [ "${util:-99}" -le 15 ]; then
      log "GPU: card free (used<${need_free}, util<=15)"; return 0
    fi
    sleep 2
  done
  log "GPU: WARNING — not free after 180s; bench gate may reject"
  return 1
}

# ---- main ---------------------------------------------------------------------
log "=== njn_auto_bench start (stamp $STAMP) ==="
log "plan: ctx=$CTX evict_others=$EVICT_OTHERS smoke=$SMOKE dry=$DRY"
log "bench: rerun_plain_mtp.sh $CTX  (plain + mtp d1/d2/d3, 512 tok, warmup1+runs3)"

if [ "$DRY" = 1 ]; then
  log "DRY RUN — nothing touched. Would: stop seppia; evict others=$EVICT_OTHERS; wait card free; bench; recover seppia."
  log "seppia restart cmd: cd $SOPHIA && setsid nohup $SOPHIA/build/sm89/seppia serve $MODEL_REL --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 --vram-budget 18gb --host 0.0.0.0 --port $PORT --model-id qwen4-dflash --drafter-path $DRAFTER_REL --suffix-corpus $SUFFIX_CORPUS --kv-host-budget 4gb --kv-disk auto &"
  log "=== dry run end ==="
  exit 0
fi

# Grace window: let the launching session finish its turn (the agent runs ON
# seppia, so once seppia stops the session blinks). Abort within this window:
#   pkill -f njn_auto_bench
GRACE="${GRACE_SECS:-45}"
if [ "$GRACE" -gt 0 ] 2>/dev/null; then
  log "GRACE: ${GRACE}s before touching seppia (abort: pkill -f njn_auto_bench)"
  sleep "$GRACE"
fi

# Claim ownership of seppia so the always-on systemd keepalive
# (seppia-keepalive.service) stands down while this bench holds it. The keepalive
# IS the SIGKILL/OOM safety net now (it watches this lock), so no per-run rescue
# process is needed — one recovery path, easy to reason about.
echo "$$" >"$LOCK"
log "lock: claimed seppia ownership ($LOCK); systemd keepalive will stand down"

stop_seppia
if [ "$EVICT_OTHERS" = 1 ]; then evict_other_gpu_jobs; fi
wait_gpu_free 2500

if [ "$SMOKE" = 1 ]; then
  log "SMOKE: skipping bench; trap will recover seppia now"
else
  log "BENCH: running rerun_plain_mtp.sh $CTX"
  if bash "/home/oliverbob/repo/njn/qwen4-engine/scripts/rerun_plain_mtp.sh" "$CTX" >>"$LOG" 2>&1; then
    log "BENCH: completed rc=0"
  else
    log "BENCH: completed rc=$? (see $LOG)"
  fi
fi

log "=== njn_auto_bench done; trap will recover seppia ==="