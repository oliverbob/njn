#!/usr/bin/env bash
# ffn_moe_profile.sh - decode bottleneck profile for the kernel-v2 decision.
# Stops seppia, runs a plain (non-spec) decode under nsys, reports the
# per-kernel GPU-time breakdown so we can see: (a) the MoE share, (b) whether
# MoE is launch-bound (many tiny kernels -> fusion wins) or memory-bound
# (few long DRAM-heavy kernels -> caching/bandwidth wins).
# Self-healing: EXIT trap restores seppia + services.
#
# Launch:  cd <repo>/qwen4-engine && bash scripts/ffn_moe_profile.sh
# Logs:    logs/ffn_moe_profile.<stamp>.log  (+ .nsys-rep, kern summary)
# Abort:   pkill -f ffn_moe_profile.sh
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/ffn_moe_profile.$STAMP.log"
REP="logs/ffn_moe_profile.$STAMP"
exec >>"$LOG" 2>&1

GRACE=${GRACE:-20}
SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-cli"
NTOK=${NTOK:-256}

seppia_up() { pgrep -x seppia >/dev/null 2>&1; }

restore() {
    echo "[prof] $(date -Is) restore phase"
    if ! seppia_up; then
        for i in $(seq 1 60); do
            awk '/MemAvailable/{exit ($2 >= 8000000)?0:1}' /proc/meminfo && break
            sleep 5
        done
        (cd "$HOME/repo/sophia" && setsid nohup ./build/sm89/seppia serve \
            ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
            --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
            --vram-budget 18gb --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \
            --drafter-path ./Qwen4-35B-A3B/DFlash2 \
            --suffix-corpus /home/oliverbob/.cache/seppia/agent.suffix.bin \
            --kv-host-budget 4gb --kv-disk auto \
            > seppia.manual.log 2>&1 < /dev/null &)
        for i in $(seq 1 120); do
            sleep 5
            curl -sf -m 3 http://127.0.0.1:8003/v1/models >/dev/null 2>&1 && {
                echo "[prof] restore: seppia healthy after $((i*5))s"; break; }
        done
        seppia_up && echo "[prof] restore: seppia alive" || echo "[prof] WARN seppia not healthy"
    else
        echo "[prof] restore: seppia already up"
    fi
    for s in ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service; do
        systemctl --user start "$s" 2>/dev/null && echo "[prof] restore: started $s"
    done
    echo "[prof] $(date -Is) restore done"
}
trap restore EXIT
trap 'echo "[prof] INT/TERM"; exit 130' INT TERM

echo "[prof] $(date -Is) start (pid $$), NTOK=$NTOK"
sleep 20

for s in ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service; do
    systemctl --user stop "$s" 2>/dev/null && echo "[prof] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || echo "[prof] WARN run.sh stop failed"
for i in $(seq 1 90); do seppia_up || break; sleep 2; done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[prof] seppia stopped; gpu free=${free:-?} MiB"
sleep 5

echo "[prof] $(date -Is) nsys profile decode ($NTOK tokens)"
nsys profile -o "$REP" --force-overwrite=true -t cuda \
    "$BIN" -m "$MODEL" -ngl 999 -t 8 -c 2048 --seed 1 --no-warmup --single-turn \
    -p "Hello, world." -n "$NTOK" >"$REP.cli.log" 2>&1
echo "[prof] nsys rc=$?"

echo "[prof] $(date -Is) kernel summary (top by total time)"
nsys stats --force-export=true --report cuda_gpu_kern_sum "$REP".nsys-rep 2>/dev/null | head -45
echo "[prof] window complete (restore via trap)"