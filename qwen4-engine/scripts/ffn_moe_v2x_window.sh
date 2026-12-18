#!/usr/bin/env bash
# ffn_moe_v2x_window.sh - V2 isolation arm + V5 throughput window, one lock.
#
# The 2026-12-18 validate run (ffn_moe_validate.20261218-191508) showed the fused
# TC path diverging from baseline at ~char 174 of a 320-token greedy gen. This
# window decides whether that is TC-fp16 precision or a porting bug:
#   1. scalar arm: LLAMA_FFN_MOE=1 + LLAMA_MOE_TC_MIN=1000000 (forces the fp32
#      scalar kernels, no tensor cores) on the identical prompt/seed/length.
#      scalar == baseline  -> porting correct, divergence is TC precision (V3
#      perplexity gate decides policy)
#      scalar != baseline  -> bug in shared code (bucketize/indexing/weights)
#   2. then chains ffn_moe_v5.sh (native vs fused, pp512/pp2048, 3 reps) for the
#      throughput gate that the validate run could not resolve (noise).
#
# Self-healing: seppia/services restored by ffn_moe_v5.sh's trap when it runs;
# this script's EXIT trap is the fallback if it dies before that.
#
# Launch:  cd <repo>/qwen4-engine && bash scripts/ffn_moe_v2x_window.sh
# Logs:    logs/ffn_moe_v2x.<stamp>.log  (+ .scalar cli log, .diff report)
# Abort:   pkill -f ffn_moe_v2x_window.sh   (trap still restores)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
STAMP_DIR="logs/ffn_moe_v2x.$STAMP"
LOG="$STAMP_DIR.log"
SCALAR_LOG="$STAMP_DIR.scalar.log"
DIFF_LOG="$STAMP_DIR.diff"
LOCK="/tmp/njn_seppia_bench.lock"
LOCK_OWNED=0

# identical prompt/seed/length as the 191508 validate run
PROMPT="${PROMPT:-Explain in detail how a transformer neural network works: attention, the feed-forward expert layers, and how the model is trained. Be thorough and technical. In particular, cover: query, key, and value projections and how attention scores are computed and scaled; why multi-head attention helps; how mixture-of-experts layers route each token to a subset of feed-forward experts and how the router is trained; the role of residual connections and normalization in very deep networks; and how backpropagation with an optimizer such as AdamW updates the weights during pretraining and fine-tuning. Structure the answer with clear sections.}"
NTOKENS="${Ntokens:-320}"
PREV_BASE="${PREV_BASE:-$ROOT/logs/ffn_moe_validate.20261218-191508.baseline.log}"
PREV_TC="${PREV_TC:-logs/ffn_moe_validate.20261218-191508.fused.log}"

SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
MODEL="$PWD/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
BIN="$PWD/llama.cpp/build/bin/llama-cli"

ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }

V5_DONE=0
fallback_restore() {
    # only acts if ffn_moe_v5.sh did not run (it owns restore otherwise)
    [ "$V5_DONE" = 1 ] && return 0
    if ! ref_up; then
        echo "[v2x] $(date -Is) fallback: starting the reference engine"
        (cd "$HOME/repo/sophia" && setsid nohup "$HOME/repo/sophia/build/sm89/seppia" serve \
            ./Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf \
            --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
            --vram-budget 18gb --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \
            --drafter-path ./Qwen4-35B-A3B/DFlash2 \
            --suffix-corpus "$HOME/.cache/seppia/agent.suffix.bin" \
            --kv-host-budget 4gb --kv-disk auto \
            > seppia.manual.log 2>&1 < /dev/null &)
    fi
    for s in "${SVCS[@]}"; do systemctl --user start "$s" 2>/dev/null; done
}
trap '[ "$LOCK_OWNED" = 1 ] && rm -f "$LOCK"' EXIT
trap 'fallback_restore; exit 130' INT TERM

echo "[v2x] $(date -Is) start (pid $$)" | tee -a "$LOG"

# ---- bench lock (keepalive stands down) ----
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "[v2x] ABORT: bench lock held by $(cat "$LOCK")" | tee -a "$LOG"
    exit 1
fi
echo $$ > "$LOCK"
LOCK_OWNED=1

exec >> "$LOG" 2>&1

# ---- stop reference engine + VRAM holders ----
for s in "${SVCS[@]}"; do
    systemctl --user stop "$s" 2>/dev/null && echo "[v2x] stopped $s"
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || echo "[v2x] WARN: run.sh stop failed"
for i in $(seq 1 90); do ref_up || break; sleep 2; done
free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[v2x] reference engine stopped; gpu free=${free:-?} MiB"
free_mib="${free:-0}"
if [ "$free_mib" -lt 21500 ]; then
    echo "[v2x] ABORT: only ${free_mib} MiB free (< 21500), not enough for full offload"
    fallback_restore
    exit 1
fi

# ---- scalar isolation arm ----
echo "[v2x] $(date -Is) scalar arm: LLAMA_FFN_MOE=1 LLAMA_MOE_TC_MIN=1000000 -n $NTOKENS"
LLAMA_FFN_MOE=1 LLAMA_MOE_TC_MIN=1000000 "$BIN" -m "$MODEL" -ngl 999 -t 8 -c 4096 \
    --seed 3407 --temp 0 --no-warmup --single-turn \
    -p "$PROMPT" -n "$NTOKENS" > "$SCALAR_LOG" 2>&1
rc=$?
echo "[v2x] scalar arm rc=$rc"
grep -c "fused expert chain ACTIVE" "$SCALAR_LOG" | xargs -I{} echo "[v2x] engagement lines: {}"
if [ "$rc" -ne 0 ]; then
    echo "[v2x] scalar arm FAILED; skipping diff + v5"
    fallback_restore
    exit 1
fi

# ---- diff: scalar vs baseline vs fused-TC ----
python3 - "$SCALAR_LOG" "$PREV_BASE" "$PREV_TC" <<'EOF' > "$DIFF_LOG" 2>&1
import re, sys
def gen(path):
    try:
        t = open(path, encoding='utf-8', errors='replace').read()
    except OSError as e:
        return None
    m = re.search(r'\[Start thinking\](.*?)\[ Prompt:', t, re.S)
    return m.group(1) if m else None
def first_diff(a, b):
    i = 0
    while i < min(len(a), len(b)) and a[i] == b[i]:
        i += 1
    return i
scalar = gen(sys.argv[1]); base = gen(sys.argv[1+1]); tc = gen(sys.argv[1+2])
print("scalar len:", len(scalar) if scalar is not None else "MISSING")
print("baseline len:", len(base) if base is not None else "MISSING")
print("fused-TC len:", len(tc) if tc is not None else "MISSING")
if scalar is not None and base is not None:
    i = first_diff(scalar, base)
    print("scalar vs baseline: identical" if i == min(len(scalar), len(base)) and len(scalar) == len(base)
          else f"scalar vs baseline: FIRST DIVERGENCE at char {i}")
    if i < min(len(scalar), len(base)):
        print("  scalar:", repr(scalar[max(0,i-60):i+60]))
        print("  base  :", repr(base[max(0,i-60):i+60]))
if scalar is not None and tc is not None:
    i = first_diff(scalar, tc)
    print("scalar vs fused-TC:", "identical" if i == min(len(scalar), len(tc)) and len(scalar) == len(tc)
          else f"FIRST DIVERGENCE at char {i}")
EOF
cat "$DIFF_LOG"
echo "[v2x] diff written to $DIFF_LOG"

# ---- V5 throughput window (owns the seppia/services restore) ----
echo "[v2x] $(date -Is) chaining ffn_moe_v5.sh"
V5_DONE=1
PP="${PP:-512 2048}" NGEN="${NGEN:-128}" REPS="${REPS:-3}" GRACE="${GRACE:-5}" \
    bash scripts/ffn_moe_v5.sh
rc=$?
echo "[v2x] $(date -Is) v5 rc=$rc; window complete"
exit $rc