#!/usr/bin/env bash
# ffn_moe_v5.sh - V5 throughput window: fused MoE vs native llama.cpp.
# Stops the reference server, runs llama-bench (native vs LLAMA_FFN_MOE=1) on pp+tg, restores.
# Questions: (1) does the fused TC path beat native MMQ on prefill (pp)?
#            (2) is decode (tg) unchanged (the n_tokens gate keeps it native)?
# Self-healing: EXIT trap restores the reference engine + services.
#
# Launch:  cd <repo>/qwen4-engine && bash scripts/ffn_moe_v5.sh
# Logs:    logs/ffn_moe_v5.<stamp>.log (+ .native / .fused bench captures)
# Abort:   pkill -f ffn_moe_v5.sh   (trap still restores)
# local reference-server config (gitignored; template: ref_env.sh.example)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/ffn_moe_v5.$STAMP.log"
LOGDIR="logs/ffn_moe_v5.$STAMP"
exec >>"$LOG" 2>&1

GRACE=${GRACE:-20}
SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-bench"
PP=${PP:-"512 2048"}
NGEN=${NGEN:-128}
REPS=${REPS:-3}

ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }

restore() {
    echo "[v5] $(date -Is) restore phase"
    if ! ref_up; then
        for i in $(seq 1 60); do
            awk '/MemAvailable/{exit ($2 >= 8000000)?0:1}' /proc/meminfo && break
            echo "[v5] restore: waiting for RAM ($i/60)"
            sleep 5
        done
        echo "[v5] restore: starting the reference engine (manual cmd)"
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
                echo "[v5] restore: the reference engine healthy after $((i*5))s"; break; }
        done
        ref_up && echo "[v5] restore: the reference engine alive" || echo "[v5] WARN: the reference engine not healthy"
    else
        echo "[v5] restore: the reference engine already up"
    fi
    for s in "${SVCS[@]}"; do
        systemctl --user start "$s" 2>/dev/null && echo "[v5] restore: started $s"
    done
    echo "[v5] $(date -Is) restore done"
}
trap restore EXIT
trap 'echo "[v5] INT/TERM"; exit 130' INT TERM

echo "[v5] $(date -Is) start (pid $$), grace ${GRACE:-20}s, pp=$PP ngen=$NGEN reps=$REPS"
sleep "${GRACE:-20}"

for s in "${SVCS[@]}"; do
    systemctl --user stop "$s" 2>/dev/null && echo "[v5] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || echo "[v5] WARN: run.sh stop failed"
for i in $(seq 1 90); do ref_up || break; sleep 2; done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[v5] the reference engine stopped; gpu free=${free:-?} MiB"
sleep 5

run_bench() {  # $1 = pp size, $2 = mode (native|fused)
    local pp="$1" mode="$2"
    local out="$LOGDIR.$mode.pp$pp.log"
    echo "[v5] $(date -Is) llama-bench $mode pp=$pp -> $out"
    if [ "$mode" = "fused" ]; then
        LLAMA_FFN_MOE=1 "$BIN" -m "$MODEL" -ngl 999 -t 8 -p "$pp" -n "$NGEN" -r "$REPS" >"$out" 2>&1
    else
        "$BIN" -m "$MODEL" -ngl 999 -t 8 -p "$pp" -n "$NGEN" -r "$REPS" >"$out" 2>&1
    fi
    echo "[v5] $mode pp=$pp rc=$?"
}

set +e
for mode in native fused; do
    for pp in $PP; do
        run_bench "$pp" "$mode"
    done
done
set -e

for mode in native fused; do
    for pp in $PP; do
        echo "=================== $mode pp=$pp ==================="
        grep -E '\| *pp[0-9]|\| *tg[0-9]|model|size' "$LOGDIR.$mode.pp$pp.log" 2>/dev/null | tail -8
    done
done
echo "[v5] $(date -Is) window complete (restore via trap)"