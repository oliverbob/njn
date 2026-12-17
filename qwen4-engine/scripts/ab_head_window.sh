#!/usr/bin/env bash
# ab_head_window.sh - position-matched A/B: original Q6_K output head vs the
# Q4_K-repacked head (scripts/repack-head). ABBA design in one dedicated
# window (orig, q4k, q4k, orig) cancels first-order drift; champion spec
# config; agent suite; 256-token gens. Self-healing: EXIT trap restores
# services + the reference server.
#
# Launch:  cd <repo>/qwen4-engine && bash scripts/ab_head_window.sh
# Logs:    logs/ab_head_window.<stamp>.log + .summary (+ per-cfg server logs)
# Abort:   pkill -f ab_head_window.sh
# local reference-server config (gitignored; template: ref_env.sh.example)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p logs
LOG="logs/ab_head_window.$STAMP.log"
SUMMARY="logs/ab_head_window.$STAMP.summary"
exec >>"$LOG" 2>&1

MODEL_A="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL_B="$ROOT/models/UD-IQ4_XS-Q4KHEAD/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL_B="$ROOT/models/UD-IQ4_XS-Q4KHEAD/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PORT=8085
GEN_TOKENS="${GEN_TOKENS:-256}"
PROMPTS="${PROMPTS:-$ROOT/prompts/agent_prompts.txt}"
REQUIRED_FREE=21950
PROBE="$ROOT/scripts/parity_probe.py"
BIN_SERVER="$ROOT/llama.cpp/build/bin/llama-server"
CHAMPION_ARGS=(--spec-type draft-mtp --spec-draft-n-max 3 --spec-draft-p-min 0.10
    --moe-cache-mib 2048 -b 4096 -ub 1024 --poll 100 --poll-draft 1
    -ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0)

SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
STOPPED=()

log() { echo "[ab-head] $(date +%H:%M:%S) $*"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }
ref_up() { ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; }

run_suite() { # run_suite <label> <model-path>
    local label="$1" model="$2"
    local srv_log="logs/ab_head_window.$STAMP.$label.server.log"
    log "== suite $label: $model"
    if [ ! -f "$model" ]; then log "suite $label: SKIP (missing $model)"; return 1; fi
    local g=0
    while [ "$(free_mib)" -lt "$REQUIRED_FREE" ] && [ "$g" -lt 180 ]; do sleep 2; g=$((g+2)); done
    if [ "$(free_mib)" -lt "$REQUIRED_FREE" ]; then log "suite $label: SKIP (free=$(free_mib) MiB)"; return 1; fi
    "$BIN_SERVER" -m "$model" --host 127.0.0.1 --port 8085 -np 1 \
        -ngl 999 -t 8 -c 8192 --jinja "${CHAMPION_ARGS[@]}" >"$srv_log" 2>&1 &
    local pid=$! i=0
    until curl -sf -m 2 "http://127.0.0.1:8085/health" >/dev/null 2>&1; do
        if ! kill -0 "$pid" 2>/dev/null; then
            log "suite $label: server died during load; tail:"; tail -5 "$srv_log"; return 1
        fi
        sleep 2; i=$((i+2))
        if [ "$i" -ge 300 ]; then log "suite $label: load timeout"; kill "$pid" 2>/dev/null; return 1; fi
    done
    log "suite $label: server ready after ${i}s; probing"
    local prompt n=0
    while IFS= read -r prompt || [ -n "$prompt" ]; do
        [ -n "$prompt" ] || continue
        n=$((n+1))
        PARITY_MODEL="$label" PARITY_SUMMARY="$SUMMARY" \
            python3 "$PROBE" "http://127.0.0.1:8085/v1/chat/completions" "$prompt" "$GEN_TOKENS" "$label-p$n"
    done < "$PROMPTS"
    kill "$pid" 2>/dev/null; wait "$pid" 2>/dev/null
    local j=0
    while [ "$(free_mib)" -lt 20000 ] && [ "$j" -lt 60 ]; do sleep 2; j=$((j+2)); done
    log "suite $label: done ($n probes)"
}

restore() {
    log "=== restore phase ==="
    local s
    for s in "${STOPPED[@]:-}"; do
        [ -n "$s" ] || continue
        systemctl --user start "$s" 2>/dev/null && log "restore: started $s"
    done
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
        local i
        for i in $(seq 1 120); do
            sleep 5
            curl -sf -m 3 http://127.0.0.1:8003/v1/models >/dev/null 2>&1 && { log "restore: the reference engine healthy after $((i*5))s"; break; }
        done
        ref_up && log "restore: the reference engine alive" || log "restore: WARN the reference engine not healthy"
    else
        log "restore: the reference engine already up"
    fi
    log "restore: done"
}
trap restore EXIT
trap 'log "INT/TERM"; exit 130' INT TERM

log "start (pid $$), GEN_TOKENS=$GEN_TOKENS, prompts=$PROMPTS"
sleep "${GRACE:-20}"

for s in "${SVCS[@]}"; do
    systemctl --user stop "$s" 2>/dev/null && { STOPPED+=("$s"); log "stopped $s"; }
done
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || log "WARN run.sh stop failed"
for i in $(seq 1 90); do ref_up || break; sleep 2; done
log "the reference engine stopped; gpu free=$(free_mib) MiB"
sleep 5

# GPU smoke gate: the repacked model must load and generate (catches a broken
# repack before spending 25 min on suites). Coherence is eyeballed in the log.
log "smoke: GPU gen with Q4K head"
timeout 900 "$ROOT/llama.cpp/build/bin/llama-cli" -m "$MODEL_B" \
    -ngl 999 -t 8 -c 2048 -p "Explain in two sentences why the sky appears blue." \
    -n 96 --seed 1 > "logs/ab_head_window.$STAMP.smoke.log" 2>&1
rc=$?
SMOKE_LOG="logs/ab_head_window.$STAMP.smoke.log"
log "smoke rc=$rc; output tail:"
tail -4 "$SMOKE_LOG"
if [ "$rc" -ne 0 ]; then log "smoke FAILED; aborting window (restore via trap)"; exit 1; fi
# quality gate: the 2026-12-17 Q4KHEAD repack passed rc=0 while generating
# only '/' chars - require real prose in the generation before suites run
gen_alpha=$(sed -n '/^> Explain in two sentences/,/^\[ Prompt:/p' "$SMOKE_LOG" | sed '1d;$d' | tr -cd 'A-Za-z' | wc -c)
if [ "$gen_alpha" -lt 80 ]; then log "smoke FAILED quality gate: $gen_alpha alpha chars in generation (<80); aborting"; exit 1; fi
log "smoke quality gate: $gen_alpha alpha chars OK"

# ABBA: cancels first-order drift within the window
run_suite "orig1"  "$MODEL_A"
run_suite "q4k1"   "$MODEL_B"
run_suite "q4k2"   "$MODEL_B"
run_suite "orig2"  "$MODEL_A"

log "=== summary ==="
python3 - "$SUMMARY" <<'EOF'
import json, sys, statistics as st
from collections import defaultdict
rows = defaultdict(list)
with open(sys.argv[1]) as f:
    for line in f:
        line = line.strip()
        if not line: continue
        try: r = json.loads(line)
        except Exception: continue
        lab = r.get("label", "")
        grp = lab.split("-")[0].rstrip("0123456789")  # "orig1-p3" -> "orig"
        if "decode_tok_s" in r: rows[grp].append(r["decode_tok_s"])
for grp in ("orig", "q4k"):
    v = rows.get(grp, [])
    if v:
        print(f"{grp}: n={len(v)} median={st.median(v):.1f} mean={st.mean(v):.1f} min={min(v):.1f} max={max(v):.1f}")
o, q = rows.get("orig", []), rows.get("q4k", [])
if o and q:
    d = 100 * (st.median(q) / st.median(o) - 1)
    print(f"q4k vs orig median delta: {d:+.1f}%")
    # per-prompt paired diff (prompt index within suite)
    if len(o) == len(q):
        diffs = [100 * (b / a - 1) for a, b in zip(o, q)]
        print(f"paired diffs: median={st.median(diffs):+.1f}% mean={st.mean(diffs):+.1f}% wins_q4k={sum(1 for d in diffs if d > 0)}/{len(diffs)}")
EOF
log "window complete (restore via trap)"
