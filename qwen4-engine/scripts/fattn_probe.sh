#!/usr/bin/env bash
# fattn_probe.sh - which attention kernels run in the CHAMPION config, and
# what share of decode time they own? Runs the champion spec setup (MTP d3 +
# q8_0 KV + moe-cache 2048) under nsys on the 8k prompt, then prints the
# per-kernel GPU-time breakdown. Purpose: decide whether an L2 evict-first
# hint on the decode KV loads is worth measuring (attention share) and which
# kernel to patch (vec vs mma vs tile, plus any q8_0->f16 convert kernels).
# Self-healing: EXIT trap restores the reference engine + services.
#
# Launch:  cd <repo>/qwen4-engine && bash scripts/fattn_probe.sh
# Logs:    logs/fattn_probe.<stamp>.log (+ .nsys-rep, .cli.log)
# Abort:   pkill -f fattn_probe.sh
# local reference-server config (gitignored; template: ref_env.sh.example)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/fattn_probe.$STAMP.log"
REP="logs/fattn_probe.$STAMP"
exec >>"$LOG" 2>&1

SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
MODEL="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-cli"
NTOK=${NTOK:-256}
PROMPT="$ROOT/prompts/long_8k.txt"

ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }

restore() {
    echo "[probe] $(date -Is) restore phase"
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
                echo "[probe] restore: the reference engine healthy after $((i*5))s"; break; }
        done
        ref_up && echo "[probe] restore: the reference engine alive" || echo "[probe] WARN the reference engine not healthy"
    else
        echo "[probe] restore: the reference engine already up"
    fi
    for s in ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service; do
        systemctl --user start "$s" 2>/dev/null && echo "[probe] restore: started $s"
    done
    echo "[probe] $(date -Is) restore done"
}
trap restore EXIT
trap 'echo "[probe] INT/TERM"; exit 130' INT TERM

echo "[probe] $(date -Is) start (pid $$), NTOK=$NTOK"
sleep 20

for s in ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service; do
    systemctl --user stop "$s" 2>/dev/null && echo "[probe] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || echo "[probe] WARN run.sh stop failed"
for i in $(seq 1 90); do ref_up || break; sleep 2; done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[probe] the reference engine stopped; gpu free=${free:-?} MiB"
sleep 5

echo "[probe] $(date -Is) nsys profile champion spec config ($NTOK tokens)"
nsys profile -o "$REP" --force-overwrite=true -t cuda --cuda-graph-trace=node \
    "$BIN" -m "$MODEL" -ngl 999 -t 8 -c 16384 -b 4096 -ub 1024 \
    --seed 1 --no-warmup --single-turn \
    -p "$(cat "$PROMPT")" -n "$NTOK" \
    --spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.10 \
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0 \
    --moe-cache-mib 2048 >"$REP.cli.log" 2>&1
echo "[probe] nsys rc=$?"

echo "[probe] $(date -Is) kernel summary (top by total time)"
nsys stats --force-export=true --report cuda_gpu_kern_sum "$REP".nsys-rep 2>/dev/null | head -60

echo "[probe] cli log tail (gen rate + spec stats)"
tail -25 "$REP.cli.log"
echo "[probe] window complete (restore via trap)"
