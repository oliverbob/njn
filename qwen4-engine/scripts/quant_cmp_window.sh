#!/usr/bin/env bash
# quant_cmp_window.sh - IQ4_XS vs IQ3_XXS: decode/prefill speed + 8-prompt coding quality gen.
# One dedicated GPU window: bench (reversed order), then per-quant llama-server runs the
# 8 code.jsonl prompts at temp 0; outputs land in logs/quant_cmp.<stamp>.* for judging.
# Self-healing: EXIT trap restores services + reference engine.
# Launch:  cd <repo>/qwen4-engine && setsid nohup bash scripts/quant_cmp_window.sh >/dev/null 2>&1 </dev/null &
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP="${STAMP:-$(date +%Y%m%d-%H%M%S)}"
OUT="logs/quant_cmp.$STAMP"
mkdir -p "$OUT"
LOG="$OUT.log"
exec >>"$LOG" 2>&1
echo "[cmp] $(date -Is) start (pid $$)"

SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
LOCK="/tmp/njn_seppia_bench.lock"
M4="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
M3="$HOME/repo/sophia/Qwen4-35B-A3B/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
BIN="$ROOT/llama.cpp/build/bin"
JSONL="$ROOT/prompts/code.jsonl"
PORT=8091

ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }
restore() {
    echo "[cmp] $(date -Is) restore phase"
    if ! ref_up; then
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
                echo "[cmp] restore: reference healthy after $((i*5))s"; break; }
        done
    else
        echo "[cmp] restore: reference already up"
    fi
    for s in "${SVCS[@]}"; do systemctl --user start "$s" 2>/dev/null && echo "[cmp] restore: started $s"; done
}
trap restore EXIT
trap 'echo "[cmp] INT/TERM"; exit 130' INT TERM

# ---- lock + stop ----
if [ -f "$LOCK" ] && kill -0 "$(cat "$LOCK" 2>/dev/null)" 2>/dev/null; then
    echo "[cmp] ABORT: lock held by $(cat "$LOCK")"; exit 1
fi
echo $$ > "$LOCK"
for s in "${SVCS[@]}"; do systemctl --user stop "$s" 2>/dev/null && echo "[cmp] stopped $s"; done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1
for i in $(seq 1 90); do ref_up || break; sleep 2; done
FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[cmp] gpu free=${FREE} MiB"
[ "${FREE:-0}" -lt 21500 ] && { echo "[cmp] ABORT: not enough free VRAM"; exit 1; }

# ---- speed: reversed-order pp/tg bench, both quants ----
bench_one() { # $1 = quant tag, $2 = model path, $3 = pass tag
    echo "[cmp] $(date -Is) bench iq$1"
    "$BIN/llama-bench" -m "$2" -ngl 999 -t 8 -p 2048 -n 128 -r 3 \
        --no-warmup -fa 1 -o jsonl > "$OUT.bench.iq$1.$3" 2>&1
    grep -oE '"test": "[^"]+"|"avg_ts": [0-9.]+' "$OUT.bench.iq$1.$3" | paste - - | sed "s/^/iq$1.$3 /"
}
bench_one 4 "$M4" a; bench_one 3 "$M3" a
bench_one 3 "$M3" b; bench_one 4 "$M4" b

# ---- quality: per-quant server, 8 coding prompts, temp 0 ----
gen_one() { # $1 = quant tag, $2 = model path
    if [ -n "$(ls "$OUT".gen.iq$1.*.json 2>/dev/null | head -1)" ]; then
        echo "[cmp] iq$1 gen outputs exist, skipping"; return 0
    fi
    echo "[cmp] $(date -Is) gen iq$1"
    "$BIN/llama-server" -m "$2" --host 127.0.0.1 --port "$PORT" -np 1 -ngl 999 -t 8 -c 4096 \
        -fa 1 --seed 3407 > "$OUT.server.iq$1.log" 2>&1 &
    local spid=$! i=0
    until curl -sf -m 2 "http://127.0.0.1:$PORT/health" >/dev/null 2>&1; do
        kill -0 $spid 2>/dev/null || { echo "[cmp] iq$1 server died"; return 1; }
        sleep 2; i=$((i+2)); [ $i -gt 180 ] && { echo "[cmp] iq$1 server timeout"; kill $spid; return 1; }
    done
    local n=0
    while IFS= read -r line; do
        n=$((n+1))
        python3 - "$line" <<'PY' > "$OUT.req.$1.$n.json"
import json, sys
print(json.dumps({"prompt": json.loads(sys.argv[1])["prompt"], "temperature": 0,
                  "seed": 3407, "max_tokens": 512, "stream": False}))
PY
        curl -sf -m 300 "http://127.0.0.1:$PORT/completion" -H 'Content-Type: application/json' \
            -d @"$OUT.req.$1.$n.json" > "$OUT.gen.iq$1.$n.json" 2>&1
    done < "$JSONL"
    kill $spid 2>/dev/null; wait $spid 2>/dev/null
    echo "[cmp] iq$1 generated $n outputs"
}
gen_one 4 "$M4"
gen_one 3 "$M3"

echo "[cmp] $(date -Is) window complete"
python3 - "$OUT" <<'PY'
import json, glob, sys, os
out = sys.argv[1]
for q in ("4", "3"):
    for f in sorted(glob.glob(f"{out}.gen.iq{q}.*.json")):
        try:
            d = json.load(open(f))
            txt = d.get("content", "")
            print(f"{q} {os.path.basename(f)}: {len(txt)} chars, timing={d.get('timing', {}).get('predicted_n', '?')}")
        except Exception as e:
            print(f"{q} {os.path.basename(f)}: PARSE FAIL {e}")
PY