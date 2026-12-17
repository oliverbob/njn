#!/usr/bin/env bash
# ffn_moe_decode_ab.sh - decode A/B: native vs fused-scalar vs fused-TC.
# Tests the fusion hypothesis with EXISTING code (no new kernel yet):
#   native      : no env (MMVQ/MMQ path)
#   fused-scalar: LLAMA_FFN_MOE=1, MIN_TOKENS=1 (fuse at decode), TC_MIN huge (scalar matvec path)
#   fused-TC    : LLAMA_FFN_MOE=1, MIN_TOKENS=1, TC_MIN=1 (tensor-core path)
# Question: at decode (n_tokens=1), is the fused scalar path competitive with
# native MMVQ? If yes, kernel v2 = optimize it; if no, fusion alone is not enough.
# Self-healing: EXIT trap restores the reference engine + services.
# local reference-server config (gitignored; template: ref_env.sh.example)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/ffn_moe_decode_ab.$STAMP.log"
exec >>"$LOG" 2>&1

GRACE=${GRACE:-20}
SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-bench"
PP=${PP:-64}
NGEN=${NGEN:-256}
REPS=${REPS:-3}

ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }

restore() {
    echo "[ab] $(date -Is) restore phase"
    if ! ref_up; then
        for i in $(seq 1 60); do
            awk '/MemAvailable/{exit ($2 >= 8000000)?0:1}' /proc/meminfo && break
            sleep 5
        done
        (cd "$REF_DIR" && setsid nohup "$REF_BIN" serve \
            ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
            --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
            --vram-budget 18gb --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \
            --drafter-path ./Qwen4-35B-A3B/DFlash2 \
            --suffix-corpus "$REF_SUFFIX_CORPUS" \
            --kv-host-budget 4gb --kv-disk auto \
            > the reference server.manual.log 2>&1 < /dev/null &)
        for i in $(seq 1 120); do
            sleep 5
            curl -sf -m 3 http://127.0.0.1:8003/v1/models >/dev/null 2>&1 && {
                echo "[ab] restore: the reference engine healthy after $((i*5))s"; break; }
        done
        ref_up && echo "[ab] restore: the reference engine alive" || echo "[ab] WARN the reference engine not healthy"
    else
        echo "[ab] restore: the reference engine already up"
    fi
    for s in ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service; do
        systemctl --user start "$s" 2>/dev/null && echo "[ab] restore: started $s"
    done
    echo "[ab] $(date -Is) restore done"
}
trap restore EXIT
trap 'echo "[ab] INT/TERM"; exit 130' INT TERM

echo "[ab] $(date -Is) start, pp=$PP ngen=$NGEN reps=$REPS"
sleep 20

for s in ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service; do
    systemctl --user stop "$s" 2>/dev/null && echo "[ab] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || echo "[ab] WARN run.sh stop failed"
for i in $(seq 1 90); do ref_up || break; sleep 2; done
echo "[ab] the reference engine stopped; gpu free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1) MiB"
sleep 5

run_ab() {  # $1 = name, rest = env assignments before the bench
    local name="$1"; shift
    local out="logs/ffn_moe_decode_ab.$STAMP.$name.log"
    echo "[ab] $(date -Is) running $name ($*)"
    env "$@" "$BIN" -m "$MODEL" -ngl 999 -t 8 -p "$PP" -n "$NGEN" -r "$REPS" >"$out" 2>&1
    echo "[ab] $name rc=$?"
    grep -E '\| *tg[0-9]|\| *pp[0-9]' "$out" | sed "s/^/    [$name] /"
}

MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-bench"

set +e
run_ab native           X=1
run_ab fused_scalar     LLAMA_FFN_MOE=1 LLAMA_FFN_MOE_MIN_TOKENS=1 LLAMA_MOE_TC_MIN=1000000
run_ab fused_tc         LLAMA_FFN_MOE=1 LLAMA_FFN_MOE_MIN_TOKENS=1 LLAMA_MOE_TC_MIN=1
set -e

echo "[ab] $(date -Is) window complete (restore via trap)"