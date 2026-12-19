#!/usr/bin/env bash
# hybrid_smoke.sh - correctness smoke for the hybrid drafter chain
# (draft-mtp,draft-dflash2). The bug it guards: the MTP head's context (ctx_mtp)
# went unmanaged, so request 1 died mid-round (M-RoPE position collision) and
# every later request collided with the stale KV (X=62, Y=0). This checks:
#   1. the server loads and stays up with the hybrid chain,
#   2. several SEQUENTIAL requests on the same slot each generate fully
#      (the cross-request staleness case),
#   3. no M-RoPE / position errors in the server log.
# Run it under seppia_autorecover.sh (it stops the reference server itself;
# the wrapper restores everything afterwards).
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
PORT=8085
BIN="$ROOT/llama.cpp/build/bin/llama-server"
M="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
DRAFT="$ROOT/../models/DFlash2-qwen4.gguf"
KVQ8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"
SRV_LOG="logs/hybrid_smoke.server.log"

log() { echo "[smoke] $(date +%H:%M:%S) $*"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

# ---- stop the reference server (autorecover restores it after we exit) ----
log "stopping the reference server"
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || log "WARN: run.sh stop reported failure"
for _ in $(seq 1 90); do
    f=$(free_mib); [ "$f" -ge 21000 ] && break; sleep 2
done
log "free VRAM: $(free_mib) MiB"

# ---- start the hybrid server ----
log "starting llama-server with draft-mtp,draft-dflash2"
./llama.cpp/build/bin/llama-server -m ../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
    --host 127.0.0.1 --port 8085 -np 1 -ngl 999 -t 8 -c 8192 --jinja \
    --spec-type draft-mtp,draft-dflash2 --model-draft ../models/DFlash2-qwen4.gguf \
    --spec-draft-n-max 3 --spec-draft-p-min 0.10 $KVQ8 >"$SRV_LOG" 2>&1 &
SRV=$!

cleanup() { kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; }
trap cleanup EXIT

i=0
until curl -sf -m 2 http://127.0.0.1:8085/health >/dev/null 2>&1; do
    if ! kill -0 "$SRV" 2>/dev/null; then
        log "FAIL: server died during load; tail:"; tail -5 "$SRV_LOG"; exit 1
    fi
    sleep 2; i=$((i+2))
    [ "$i" -ge 300 ] && { log "FAIL: load timeout"; tail -5 "$SRV_LOG"; exit 1; }
done
log "server ready after ${i}s"

# ---- sequential requests on the same slot ----
fail=0
for n in 1 2 3 4; do
    resp=$(curl -s -m 120 http://127.0.0.1:8085/v1/chat/completions \
        -H 'Content-Type: application/json' \
        -d "{\"model\":\"smoke\",\"messages\":[{\"role\":\"user\",\"content\":\"Count from 1 to 20, one number per line. Nothing else.\"}],\"max_tokens\":96,\"temperature\":0}")
    ct=$(echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); print(d.get("usage",{}).get("completion_tokens",-1))' 2>/dev/null)
    txt=$(echo "$resp" | python3 -c 'import json,sys; d=json.load(sys.stdin); print((d["choices"][0]["message"]["content"] or "")[:40].replace("\n"," "))' 2>/dev/null)
    if [ "${ct:-0}" -ge 32 ]; then
        log "req $n: OK (${ct} completion tokens; starts: '$txt')"
    else
        log "req $n: FAIL (completion_tokens=${ct:-?}; starts: '$txt')"
        fail=1
    fi
done

# ---- the server log must be clean of position errors ----
if grep -q "inconsistent sequence positions" "$SRV_LOG"; then
    log "FAIL: server log has position collisions:"; grep -m2 "inconsistent sequence positions" "$SRV_LOG"
    fail=1
else
    log "server log clean (no position collisions)"
fi

# spec activity should be visible (drafting actually happened)
if grep -qiE "spec|draft" "$SRV_LOG"; then log "server log shows spec/draft activity"; fi

if [ "$fail" -eq 0 ]; then log "SMOKE PASS"; else log "SMOKE FAIL"; fi
exit "$fail"