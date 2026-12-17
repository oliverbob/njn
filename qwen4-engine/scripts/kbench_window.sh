#!/usr/bin/env bash
# kbench_window.sh - kernel bench window (milestone 3 part 2 measurement).
#
# NOTE: the launching agent is served BY seppia. Stopping seppia drops the
# agent session; this script is therefore meant to run fully detached and is
# self-healing: it stops seppia + VRAM holders, runs the test_moe TC bench,
# then restores seppia (exact manual command) and the services. Nothing is
# left paused. The agent re-engages once seppia is healthy again.
#
# Stops seppia, runs the test_moe TC bench (scalar / tc-all / tc-dn), restores.
# Self-healing: the EXIT trap always restores the machine.
#
# Launch:  cd <repo>/qwen4-engine && bash scripts/kbench_window.sh
# Logs:    logs/kbench_window.<stamp>.log
# Abort:   pkill -f kbench_window.sh   (trap still restores)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/kbench_window.$STAMP.log"
exec >>"$LOG" 2>&1

GRACE=${GRACE:-20}          # seconds before touching seppia
SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)

seppia_up() { pgrep -x seppia >/dev/null 2>&1; }

restore() {
    echo "[kbench] $(date -Is) restore phase"
    # seppia first (needs ~19 GiB VRAM; start services after so they don't
    # contend for it during the cold load)
    if ! seppia_up; then
        # RAM precheck: seppia pins ~27.4 GiB host (moe-cache + PLE)
        for i in $(seq 1 60); do
            awk '/MemAvailable/{exit ($2 >= 8000000)?0:1}' /proc/meminfo && break
            echo "[kbench] restore: waiting for RAM ($i/60)"
            sleep 5
        done
        echo "[kbench] restore: starting seppia (manual cmd)"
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
                echo "[kbench] restore: seppia healthy after $((i*5))s"; break; }
        done
        seppia_up && echo "[kbench] restore: seppia process alive" \
                  || echo "[kbench] WARN: seppia not healthy - check ~/repo/sophia/seppia.manual.log"
    else
        echo "[kbench] restore: seppia already up"
    fi
    for s in "${SVCS[@]}"; do
        systemctl --user start "$s" 2>/dev/null && echo "[kbench] restore: started $s"
    done
    echo "[kbench] $(date -Is) restore done"
}
trap restore EXIT
trap 'echo "[kbench] INT/TERM received"; exit 130' INT TERM

echo "[kbench] $(date -Is) start (pid $$), grace ${GRACE}s"
sleep "$GRACE"

# ---- stop VRAM holders -------------------------------------------------------
for s in "${SVCS[@]}"; do
    systemctl --user stop "$s" 2>/dev/null && echo "[kbench] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 \
    || echo "[kbench] WARN: run.sh stop reported failure"
for i in $(seq 1 90); do
    seppia_up || break
    sleep 2
done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[kbench] seppia stopped; gpu free=${free:-?} MiB"
sleep 5
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader

# ---- the benchmark ----------------------------------------------------------
cd "$ROOT/kernels/moe" 2>/dev/null || cd "$HOME/repo/njn/qwen4-engine/kernels/moe"
echo "[kbench] $(date -Is) running test_moe bench"
timeout 1200 ./test_moe bench weights
echo "[kbench] $(date -Is) bench rc=$?"
echo "[kbench] window complete (restore runs via trap)"