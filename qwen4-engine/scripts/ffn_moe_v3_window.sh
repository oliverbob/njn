#!/usr/bin/env bash
# ffn_moe_v3_window.sh - V3 perplexity gate: fused MoE on vs off, fixed sample.
# Spec (MOE_FUSED_INTEGRATION.md §4): perplexity on a fixed text sample, on/off
# within 0.5%. Decides whether the fused op ships given the V2 greedy divergence
# (char 143-174 near-tie flips, all arms coherent).
#
# Sample: prompts/long_8k.txt (~8k tokens). Fused op fires on every prefill
# ubatch (>= 64 tokens), so the arm genuinely exercises the fused path.
#
# Self-healing: EXIT trap restores the reference engine + services.
# Launch:  cd <repo>/qwen4-engine && bash scripts/ffn_moe_v3_window.sh
# Logs:    logs/ffn_moe_v3.<stamp>.log (+ .off / .on perplexity captures)
set -u
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
cd "$_HERE/.." || exit 1
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
STAMP_DIR="logs/ffn_moe_v3.$STAMP"
LOG="$STAMP_DIR.log"
OFF_LOG="$STAMP_DIR.off"
ON_LOG="$STAMP_DIR.on"
LOCK="/tmp/njn_seppia_bench.lock"
LOCK_OWNED=0
SAMPLE="${SAMPLE:-prompts/long_8k.txt}"
CTX="${CTX:-8192}"

SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
MODEL="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin/llama-perplexity"

ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }

restore() {
    echo "[v3] $(date -Is) restore phase"
    if ! ref_up; then
        echo "[v3] restore: starting the reference engine (manual cmd)"
        (cd "$HOME/repo/sophia" && setsid nohup "$HOME/repo/sophia/build/sm89/seppia" serve \
            ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
            --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
            --vram-budget 18gb --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \
            --drafter-path ./Qwen4-35B-A3B/DFlash2 \
            --suffix-corpus "$HOME/.cache/seppia/agent.suffix.bin" \
            --kv-host-budget 4gb --kv-disk auto \
            > seppia.manual.log 2>&1 < /dev/null &)
        for i in $(seq 1 120); do
            sleep 5
            curl -sf -m 3 http://127.0.0.1:8003/v1/models >/dev/null 2>&1 && {
                echo "[v3] restore: the reference engine healthy after $((i*5))s"; break; }
        done
        ref_up && echo "[v3] restore: the reference engine alive" \
                  || echo "[v3] WARN: the reference engine not healthy"
    else
        echo "[v3] restore: the reference engine already up"
    fi
    for s in "${SVCS[@]}"; do
        systemctl --user start "$s" 2>/dev/null && echo "[v3] restore: started $s"
    done
    echo "[v3] $(date -Is) restore done"
}
trap '[ "$LOCK_OWNED" = 1 ] && rm -f "$LOCK"' EXIT
trap 'restore; exit 130' INT TERM

echo "[v3] $(date -Is) start (pid $$), sample=$SAMPLE ctx=$CTX" | tee -a "$LOG"

if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "[v3] ABORT: bench lock held by $(cat "$LOCK")" | tee -a "$LOG"
    exit 1
fi
echo $$ > "$LOCK"
LOCK_OWNED=1

exec >> "$LOG" 2>&1

for s in "${SVCS[@]}"; do
    systemctl --user stop "$s" 2>/dev/null && echo "[v3] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || echo "[v3] WARN: run.sh stop failed"
for i in $(seq 1 90); do ref_up || break; sleep 2; done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[v3] reference engine stopped; gpu free=${free:-?} MiB"
if [ "${free:-0}" -lt 21500 ]; then
    echo "[v3] ABORT: not enough free VRAM for full offload"
    restore
    exit 1
fi

PPL_ARGS=(-m "$MODEL" -f "$SAMPLE" -c "$CTX" -b 512 -ub 512 -ngl 999 -t 8)

echo "[v3] $(date -Is) perplexity OFF -> $OFF_LOG"
"$BIN" "${PPL_ARGS[@]}" >"$OFF_LOG" 2>&1
echo "[v3] off rc=$?"

echo "[v3] $(date -Is) perplexity ON (LLAMA_FFN_MOE=1) -> $ON_LOG"
LLAMA_FFN_MOE=1 "$BIN" "${PPL_ARGS[@]}" >"$ON_LOG" 2>&1
echo "[v3] on rc=$?"

echo "=== gate check (within 0.5%) ==="
python3 - "$OFF_LOG" "$ON_LOG" <<'EOF'
import re, sys
def ppl(path):
    txt = open(path, encoding='utf-8', errors='replace').read()
    vals = [float(m) for m in re.finditer(r'Final [Ee]stimate[^0-9]*([0-9.]+)', txt) for _ in [0] for m in [m.group(1)]]
    if vals:
        return vals[-1]
    # fallback: last "ppl" style line
    m = list(re.finditer(r'([0-9]+\.[0-9]+)\s*(?:\|\s*final)?\s*$', txt, re.M))
    return float(m[-1].group(1)) if m else None
off = ppl(sys.argv[1]); on = ppl(sys.argv[2])
print("off:", off, " on:", on)
if off is None or on is None:
    print("PARSE FAIL: inspect the logs")
    sys.exit(2)
d = abs(on - off) / off * 100
print(f"delta: {d:.3f}%  ->  {'PASS' if d < 0.5 else 'FAIL'} (gate 0.5%)")
EOF
rc=$?
echo "[v3] $(date -Is) window complete (restore via trap)"
exit $rc