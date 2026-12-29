#!/usr/bin/env bash
# test_and_recover.sh - "test and recover" routine for GPU work on this box.
#
#   stop the reference server  ->  run a GPU test with the card free  ->  ALWAYS restarts the reference server
#
# the reference server is the server that runs the agent session; stopping it frees the
# ~17GB of VRAM the benchmark needs. Recovery is guaranteed by an EXIT trap, so
# the reference engine comes back even if the test crashes, is killed, or the script errors.
#
# Usage:
#   ./test_and_recover.sh [--dry-run] [--smoke] [--test "CMD ..."] [--no-wait-gpu]
#
#   --dry-run   print the plan (stop cmd, test cmd, recover cmd); change nothing
#   --smoke     stop + restart only (no test) - validates recovery quickly
#   --test CMD  override the test command (default: rerun_plain_mtp.sh 8192 32768)
#   --no-wait-gpu  don't wait for VRAM to drop before testing
#
# Logs: qwen4-engine/logs/test_and_recover.<stamp>.log  (and the the reference engine restart log)
set -uo pipefail

SOPHIA="${SOPHIA:-/home/oliverbob/repo/sophia}"
QWEN="${QWEN:-/home/oliverbob/repo/njn/qwen4-engine}"
REF_BIN="$SOPHIA/build/sm89/the reference engine"
MODEL_REL="./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
STAMP="$(date +%Y%m%d-%H%M%S)"
LOG="$QWEN/logs/test_and_recover.$STAMP.log"
REF_LOG="$SOPHIA/the reference server.recover.$STAMP.log"
mkdir -p "$QWEN/logs"

RECOVERED=0
DRY=0; SMOKE=0; WAIT_GPU=1
TEST_CMD="$QWEN/scripts/rerun_plain_mtp.sh 8192 32768"

log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# ---- the exact the reference server command (from the user), launched detached -------
start_ref_server(){
  [ "$RECOVERED" = 1 ] && return 0
  RECOVERED=1
  if [ "$DRY" = 1 ]; then log "RECOVER(dry): would starts the reference server serve ... (detached)"; return 0; fi
  log "RECOVER: starting the reference server (detached, log: $REF_LOG)"
  if [ ! -x "$REF_BIN" ]; then log "RECOVER: ERROR the reference engine binary not found/executable: $REF_BIN"; return 1; fi
  (
    cd "$SOPHIA" || exit 1
    setsid nohup "$REF_BIN" serve "$MODEL_REL" \
      --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
      --vram-budget 16gb \
      --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \
      --drafter-path ./Qwen4-35B-A3B/DFlash2 \
      --suffix-corpus "$REF_SUFFIX_CORPUS" \
      --kv-host-budget 4gb --kv-disk auto \
      >> "$REF_LOG" 2>&1 &
  )
  log "RECOVER: waiting for :8003 to listen (model load can take a bit) ..."
  # 900s: observed cold loads (16gb vram budget + drafter + kv-disk) exceed 5 min.
  for i in $(seq 1 450); do
    if ss -ltn 2>/dev/null | grep -q ':8003 '; then
      log "RECOVER: the reference server is LISTENING on :8003 (after ~$((i*2))s) - recovered"
      return 0
    fi
    sleep 2
  done
  log "RECOVER: WARNING - not listening on :8003 after 900s; check $REF_LOG"
  return 1
}
trap start_ref_server EXIT

# ---- arg parsing -------------------------------------------------------------
while [ $# -gt 0 ]; do
  case "$1" in
    --dry-run) DRY=1 ;;
    --smoke) SMOKE=1 ;;
    --no-wait-gpu) WAIT_GPU=0 ;;
    --test) shift; TEST_CMD="$1" ;;
    -h|--help) sed -n '2,20p' "$0"; exit 0 ;;
    *) log "unknown arg: $1"; exit 2 ;;
  esac
  shift
done

log "=== test_and_recover start (stamp $STAMP) ==="
log "plan: stop the reference server -> [test] -> recover the reference server"
log "test cmd: $TEST_CMD"

if [ "$DRY" = 1 ]; then
  log "DRY RUN - no processes touched. Recovery cmd would be:"
  log "  cd $SOPHIA && setsid nohup $REF_BIN serve $MODEL_REL --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 --vram-budget 16gb --host 0.0.0.0 --port 8003 --model-id qwen4-dflash --drafter-path ./Qwen4-35B-A3B/DFlash2 --suffix-corpus "$REF_SUFFIX_CORPUS" --kv-host-budget 4gb --kv-disk auto &"
  log "=== dry run end ==="
  exit 0
fi

# ---- 1. stop the reference server ----------------------------------------------------------
log "STOP: running '$SOPHIA/run.sh stop' ..."
( cd "$SOPHIA" && ./run.sh stop ) >>"$LOG" 2>&1 || log "STOP: run.sh stop rc=$? (continuing)"
# fallback: make sure no the reference server is left
if pgrep -f "the reference server" >/dev/null 2>&1; then
  log "STOP: the reference engine still running; pkill -f 'the reference server'"
  pkill -f "the reference server" 2>/dev/null || true
  sleep 2
fi

# ---- 2. wait for VRAM to free -----------------------------------------------
# Only waits for the reference engine's own ~17-18 GB to drain; the strict "does the model
# fit" check lives in rerun_plain_mtp.sh's gate (free-MiB based).
if [ "$WAIT_GPU" = 1 ]; then
  for i in $(seq 1 60); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' ')
    log "GPU: ${used:-?} MiB used"
    [ "${used:-99999}" -lt 8000 ] && { log "GPU: reference-server VRAM released (${used} MiB still held by other jobs)"; break; }
    sleep 2
  done
fi

# ---- 3. run the test (unless smoke) ----------------------------------------
if [ "$SMOKE" = 1 ]; then
  log "SMOKE: skipping test; recovering the reference engine now"
else
  log "TEST: running: $TEST_CMD"
  if bash -c "$TEST_CMD" >>"$LOG" 2>&1; then
    log "TEST: completed rc=0"
  else
    log "TEST: completed rc=$? (see $LOG)"
  fi
fi

log "=== test_and_recover done; trap will recover the reference server ==="
# trap on EXIT runs start_ref_server
