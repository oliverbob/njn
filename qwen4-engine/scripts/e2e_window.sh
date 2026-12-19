#!/usr/bin/env bash
# e2e_window.sh - autonomous E2E benchmark window (mission: njn parity with the reference server).
#
# Stops the reference server, runs a KV-parity / spec-mode matrix with llama-cli on the real
# model + the 8k prompt, then restarts the reference server detached. Fully self-contained:
# safe to launch detached and walk away.
#
# Launch:  cd <repo>/qwen4-engine && setsid nohup bash scripts/e2e_window.sh >/dev/null 2>&1 </dev/null &
# Log:     logs/e2e_window.<stamp>.log
#
# Matrix (all: -c 8192, -n 256, temp 0, seed 3407, prompts/long_8k.txt):
#   1. df2 + f16 KV              (baseline re-measure)
#   2. df2 + f8 KV + int8 draft  (reference-parity: kv=fp8, draft=int8)
#   3. mtp3 + f8 KV              (alternate spec mode)
#   4. plain + f8 KV             (no-spec reference)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="logs/e2e_window.$STAMP.log"
exec >>"$LOG" 2>&1
echo "[window] $(date -Is) start (pid $$), log=$LOG"

echo "[window] grace sleep 30s (let the launching agent turn finish)"
sleep 30

echo "[window] stopping the reference server"
(cd "$HOME/repo/sophia" && ./run.sh stop) || echo "[window] WARN: run.sh stop reported failure"
for _ in $(seq 1 90); do
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  [ "${used:-99999}" -lt 4000 ] && break
  sleep 2
done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[window] after stop: used=${used:-?} MiB free=${free:-?} MiB"

if [ "${free:-0}" -lt 21000 ]; then
  echo "[window] ABORT bench: not enough free VRAM (${free:-?} < 21000); restarting the reference server and exiting"
else
  BIN="$PWD/llama.cpp/build/bin/llama-cli"
  M="$PWD/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
  DRAFT="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
  P="$PWD/prompts/long_8k.txt"
  KV16="-ctk f16 -ctv f16"
  KV8="-ctk f8_e4m3 -ctv f8_e4m3 -ctkd q8_0 -ctvd q8_0"

  run() {
    local name="$1"; shift
    echo "[window] == $name"
    timeout 900 "$BIN" -m "$M" -ngl 999 -t 8 -c 8192 -n 256 \
      --temp 0 --seed 3407 -p "$(cat "$P")" --single-turn --no-display-prompt \
      "$@" 2>&1 | grep -aE "eval time|prompt eval|tokens per second|error|failed|invalid|unsupported" | tail -6
    echo "[window] == $name finished $(date -Is)"
  }

  run "df2 kv=f16 (baseline)"        --spec-type draft-dflash2 -md "$DRAFT" --spec-draft-n-max 8 $KV16
  run "df2 kv=f8 int8-draft (parity)" --spec-type draft-dflash2 -md "$DRAFT" --spec-draft-n-max 8 $KV8
  run "mtp3 kv=f8"                    --spec-type draft-mtp --spec-draft-n-max 3 $KV8
  run "plain kv=f8"                   $KV8
fi

echo "[window] restarting the reference engine (detached; cold load can take minutes)"
(cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/the reference server.window.log" 2>&1 </dev/null &)
sleep 8
if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; then
  echo "[window] the reference engine process alive (model load may still take minutes)"
else
  echo "[window] NOTE: the reference engine not up yet - check ~/repo/sophia/the reference server.window.log"
fi
echo "[window] $(date -Is) complete"