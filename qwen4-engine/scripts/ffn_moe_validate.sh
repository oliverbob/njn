#!/usr/bin/env bash
# ffn_moe_validate.sh - V2 equivalence window for the fused MoE expert chain.
# Stops the reference engine + VRAM holders, runs llama-cli twice on a fixed greedy prompt
# (fused LLAMA_FFN_MOE=1 vs baseline), captures both outputs, restores the reference server.
# Self-healing: EXIT trap always restores the reference engine + services.
#
# Launch:  cd <repo>/qwen4-engine && bash scripts/ffn_moe_validate.sh
# Logs:    logs/ffn_moe_validate.<stamp>.log  (+ fused/baseline captures)
# Abort:   pkill -f ffn_moe_validate.sh   (trap still restores)
# local reference-server config (gitignored; template: ref_env.sh.example)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/ffn_moe_validate.$STAMP.log"
FUSED="logs/ffn_moe_validate.$STAMP.fused.log"
BASE="logs/ffn_moe_validate.$STAMP.baseline.log"
exec >>"$LOG" 2>&1

GRACE=${GRACE:-20}
SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
MODEL="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-cli"
PROMPT="${PROMPT:-Explain in detail how a transformer neural network works: attention, the feed-forward expert layers, and how the model is trained. Be thorough and technical.}"
Ntokens=${Ntokens:-160}

ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }

restore() {
    echo "[validate] $(date -Is) restore phase"
    if ! ref_up; then
        for i in $(seq 1 60); do
            awk '/MemAvailable/{exit ($2 >= 8000000)?0:1}' /proc/meminfo && break
            echo "[validate] restore: waiting for RAM ($i/60)"
            sleep 5
        done
        echo "[validate] restore: starting the reference engine (manual cmd)"
        (cd "$REF_DIR" && setsid nohup "$REF_BIN" serve \
            ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
            --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
            --vram-budget 18gb --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \
            --drafter-path ./Qwen4-35B-A3B/DFlash2 \
            --suffix-corpus "$REF_SUFFIX_CORPUS" \
            --kv-host-budget 4gb --kv-disk auto \
            > seppia.manual.log 2>&1 < /dev/null &)
        for i in $(seq 1 120); do
            sleep 5
            curl -sf -m 3 http://127.0.0.1:8003/v1/models >/dev/null 2>&1 && {
                echo "[validate] restore: the reference engine healthy after $((i*5))s"; break; }
        done
        ref_up && echo "[validate] restore: the reference engine alive" \
                  || echo "[validate] WARN: the reference engine not healthy"
    else
        echo "[validate] restore: the reference engine already up"
    fi
    for s in "${SVCS[@]}"; do
        systemctl --user start "$s" 2>/dev/null && echo "[validate] restore: started $s"
    done
    echo "[validate] $(date -Is) restore done"
}
trap restore EXIT
trap 'echo "[validate] INT/TERM"; exit 130' INT TERM

echo "[validate] $(date -Is) start (pid $$), grace ${GRACE}s"
sleep "$GRACE"

for s in "${SVCS[@]}"; do
    systemctl --user stop "$s" 2>/dev/null && echo "[validate] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 \
    || echo "[validate] WARN: run.sh stop failed"
for i in $(seq 1 90); do
    ref_up || break
    sleep 2
done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[validate] the reference engine stopped; gpu free=${free:-?} MiB"
sleep 5
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

run_cli() {  # $1 = log file, $2 = "fused"|"base"
    local out="$1" mode="$2"
    echo "[validate] $(date -Is) running llama-cli ($mode) -> $out"
    if [ "$mode" = "fused" ]; then
        LLAMA_FFN_MOE=1 "$BIN" -m "$MODEL" -ngl 999 -t 8 -c 4096 \
            --seed 3407 --temp 0 --no-warmup --single-turn \
            -p "$PROMPT" -n "$Ntokens" >"$out" 2>&1
    else
        "$BIN" -m "$MODEL" -ngl 999 -t 8 -c 4096 \
            --seed 3407 --temp 0 --no-warmup --single-turn \
            -p "$PROMPT" -n "$Ntokens" >"$out" 2>&1
    fi
    echo "[validate] $mode rc=$?"
}

set +e
run_cli "$FUSED" fused
run_cli "$BASE" base
set -e

echo "=== engagement check (fused log) ==="
grep -c 'ffn_moe: fused expert chain ACTIVE' "$FUSED" || true
echo "=== fused output tail ==="
tail -c 1200 "$FUSED"
echo
echo "=== baseline output tail ==="
tail -c 1200 "$BASE"

# optional V5 throughput gate (MOE_FUSED_INTEGRATION.md §4): pp512 A/B + tg
# regression check, both orderings to bound position drift. Runs before the
# EXIT-trap restore, so seppia stays stopped for the whole phase.
if [ "${RUN_BENCH:-0}" = "1" ]; then
    BENCH="$ROOT/llama.cpp/build/bin/llama-bench"
    bench_run() { # $1 = mode (fused|base), $2 = tag
        local out="$ROOT/logs/ffn_moe_validate.$STAMP.bench-$2.log"
        echo "[validate] $(date -Is) llama-bench $1 ($2)"
        if [ "$1" = "fused" ]; then
            LLAMA_FFN_MOE=1 "$ROOT/llama.cpp/build/bin/llama-bench" -m "$MODEL" \
                -ngl 999 -t 8 -p 512 -n 128 -r 2 --no-warmup -o jsonl >"$out" 2>&1
        else
            "$ROOT/llama.cpp/build/bin/llama-bench" -m "$MODEL" \
                -ngl 999 -t 8 -p 512 -n 128 -r 2 --no-warmup -o jsonl >"$out" 2>&1
        fi
    }
    set +e
    bench_run base  b1; bench_run fused f1
    bench_run fused f2; bench_run base  b2
    set -e
    echo "=== V5 bench summary (pp512 / tg128, avg ns per run) ==="
    for tag in b1 f1 f2 b2; do
        f="$ROOT/logs/ffn_moe_validate.$STAMP.bench-$tag.log"
        echo "-- $tag"
        grep -E '"test": "(pp512|tg128)"' "$f" 2>/dev/null \
            | sed -E 's/.*"test": "([^"]+)".*"avg_ns": ([0-9.]+).*/  \1  \2 ns/'
    done
fi

echo "[validate] $(date -Is) window complete (restore via trap)"