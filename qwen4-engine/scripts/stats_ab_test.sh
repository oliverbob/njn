#!/usr/bin/env bash
# stats_ab_test.sh — one-shot GPU-window A/B test of the convert-scratch
# (pre-quantized MMVQ consumer) mechanism on the njn engine.
#
# Sequence:
#   1. stop the reference server on :8003 (SIGTERM -> SIGKILL fallback)
#   2. arm ON :  njn df2 serve, GGML_CUDA_CONVERT_SCRATCH=1, QUANT_STATS=1
#                warmup + parity suite + agent suite benchmark
#   3. arm OFF:  same, GGML_CUDA_CONVERT_SCRATCH=0
#   4. recover the reference server on :8003 (always, even on failure)
#
# Runs fully detached (setsid nohup) so it survives the backend it replaces.
# All output lands in qwen4-engine/logs/stats_ab.<ts>/.
set -u

ENG="$HOME/repo/njn/qwen4-engine"
TS="$(date +%Y%m%d-%H%M%S)"
OUT="$ENG/logs/stats_ab.$TS"
mkdir -p "$OUT"
# self-log: everything the orchestrator prints also lands in $OUT/orchestrator.log
exec > >(tee -a "$OUT/orchestrator.log") 2>&1

BACKEND="http://127.0.0.1:8082"
SUMMARY="$OUT/summary.txt"
RECOVERED=0

log() { echo "[$(date '+%F %T')] $*"; }

vram_used_mib() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' '; }
vram_free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

port_pids() { # $1=port -> pids listening (may be empty)
    ss -ltnp "sport = :$1" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2 | sort -u
}

stop_ref() {
    # MANAGE_REF=0: an outer wrapper (night_window.sh) owns the reference lifecycle
    [ "${MANAGE_REF:-1}" = 0 ] && { log "ref: MANAGE_REF=0 - leaving reference to the wrapper"; return 0; }
    local pids p
    pids="$(port_pids 8003)"
    if [ -z "$pids" ]; then
        log "ref: nothing listening on :8003"
        return 0
    fi
    log "ref: stopping pids [$pids] (SIGTERM)"
    for p in $pids; do kill -TERM "$p" 2>/dev/null; done
    for _ in $(seq 1 30); do
        [ -z "$(port_pids 8003)" ] && break
        sleep 1
    done
    pids="$(port_pids 8003)"
    if [ -n "$pids" ]; then
        log "ref: SIGTERM ignored after 30s -> SIGKILL [$pids]"
        for p in $pids; do kill -KILL "$p" 2>/dev/null; done
        sleep 2
    fi
    # wait for VRAM to drain (njn gate needs ~21 GiB free)
    for _ in $(seq 1 60); do
        [ "$(vram_used_mib)" -lt 4000 ] && break
        sleep 2
    done
    log "ref: stopped; GPU used=$(vram_used_mib) MiB free=$(vram_free_mib) MiB"
}

recover_ref() {
    [ "${MANAGE_REF:-1}" = 0 ] && { log "recover: MANAGE_REF=0 - wrapper restores the reference"; return 0; }
    [ "$RECOVERED" = 1 ] && return 0
    if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; then
        log "recover: something is already listening on :8003 — not starting a second server"
        RECOVERED=1
        return 0
    fi
    RECOVERED=1
    log "recover: starting reference server (detached)"
    # EXTRA_ARGS replicates the live server's launch flags (--vram-budget 18gb
    # is not a run.sh default); everything else matches run.sh defaults.
    ( cd "$HOME/repo/sophia" && EXTRA_ARGS="--vram-budget 18gb" \
      setsid nohup ./run.sh >> "$OUT/recover-ref.log" 2>&1 </dev/null & )
    for i in $(seq 1 300); do
        if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; then
            log "recover: reference server UP on :8003 after ~$((i*5))s"
            return 0
        fi
        sleep 5
    done
    log "recover: ERROR — reference server not up after 25 min; see $OUT/recover-ref.log"
    return 1
}

trap 'log "unexpected exit"; recover_ref' EXIT

serve_log_for() { # $1=arm -> path of the llama-server log for that arm
    local f="$OUT/serve-$1.out"
    local p
    p="$(grep -oE 'server log: .*' "$f" 2>/dev/null | tail -1 | sed 's/server log: //')"
    if [ -n "$p" ] && [ -f "$p" ]; then echo "$p"; return; fi
    ls -t "$ENG"/logs/fullvram.df2.*.log 2>/dev/null | head -1
}

run_arm() { # $1=arm label, $2=GGML_CUDA_CONVERT_SCRATCH value
    local arm="$1" scratch="$2"
    log "arm[$arm]: launching njn df2 serve (CONVERT_SCRATCH=$scratch, QUANT_STATS=1)"
    (
        cd "$ENG" || exit 1
        GGML_CUDA_GRAPH_OPT=1 GGML_CUDA_QUANT_STATS=1 GGML_CUDA_CONVERT_SCRATCH="$scratch" \
        setsid nohup ./scripts/fullvram_serve.sh df2 > "$OUT/serve-$arm.out" 2>&1 </dev/null &
    )
    # wait for engine health (model load can take minutes)
    local ok=0 i
    for i in $(seq 1 240); do
        if curl -sf -m 3 "$BACKEND/health" >/dev/null 2>&1; then ok=1; break; fi
        # early abort: VRAM gate refused ("NOT enough free") or serve script died
        if grep -q "NOT enough free" "$OUT/serve-$arm.out" 2>/dev/null; then
            log "arm[$arm]: VRAM gate refused (reference server did not release memory?)"
            break
        fi
        if [ "$i" -gt 3 ] && ! pgrep -f "fullvram_serve.sh df2" >/dev/null 2>&1 \
           && ! pgrep -f "llama-server" >/dev/null 2>&1; then
            log "arm[$arm]: serve process gone before becoming healthy"
            break
        fi
        sleep 5
    done
    if [ "$ok" != 1 ]; then
        log "arm[$arm]: FAILED to become healthy — see $OUT/serve-$arm.out"
        "$ENG/scripts/fullvram_serve.sh" stop >> "$OUT/teardown-$arm.log" 2>&1
        return 1
    fi
    log "arm[$arm]: healthy after ~$((i*5))s; warming up"
    # warmup: first request pays graph capture / draft init
    head -1 "$ENG/prompts/parity_prompts.txt" > "$OUT/warmup_prompt.txt"
    PARITY_MODEL=parity python3 "$ENG/scripts/parity_probe.py" \
        "$BACKEND/v1/chat/completions" "$(cat "$OUT/warmup_prompt.txt")" 64 "warmup" \
        > "$OUT/warmup-$arm.jsonl" 2>&1
    log "arm[$arm]: warmup done: $(cat "$OUT/warmup-$arm.jsonl" | tail -1)"
    # benchmark suites
    local suite prompt n=0
    for suite in parity agent; do
        case "$suite" in
            parity) prompt_file="$ENG/prompts/parity_prompts.txt" ;;
            agent)  prompt_file="$ENG/prompts/agent_prompts.txt" ;;
        esac
        n=0
        while IFS= read -r prompt || [ -n "$prompt" ]; do
            [ -n "$prompt" ] || continue
            n=$((n+1))
            PARITY_MODEL=parity python3 "$ENG/scripts/parity_probe.py" \
                "$BACKEND/v1/chat/completions" "$prompt" 256 "$suite-$n" \
                >> "$OUT/bench-$arm-$suite.jsonl" 2>&1
        done < "$prompt_file"
        log "arm[$arm]: suite $suite done ($n prompts) -> bench-$arm-$suite.jsonl"
    done
    # quant stats
    local sl
    sl="$(serve_log_for "$arm")"
    if [ -n "$sl" ] && [ -f "$sl" ]; then
        grep "quant_stats:" "$sl" > "$OUT/stats-$arm.txt" 2>/dev/null
        log "arm[$arm]: $(wc -l < "$OUT/stats-$arm.txt") quant_stats lines; last: $(tail -1 "$OUT/stats-$arm.txt")"
        cp "$sl" "$OUT/server-$arm.log"
    else
        log "arm[$arm]: WARNING could not locate server log for quant_stats"
    fi
    # teardown
    log "arm[$arm]: stopping njn stack"
    "$ENG/scripts/fullvram_serve.sh" stop >> "$OUT/teardown-$arm.log" 2>&1
    for _ in $(seq 1 60); do
        [ "$(vram_used_mib)" -lt 4000 ] && break
        sleep 2
    done
    log "arm[$arm]: done; GPU free=$(vram_free_mib) MiB"
    return 0
}

# ---------- preflight (BEFORE touching the live server) ----------
log "preflight: out=$OUT"
fail=0
if ! strings "$ENG/llama.cpp/build/bin/libggml-cuda.so.1.2.0" 2>/dev/null | grep -q "quant_stats: onsite" && \
   ! strings "$ENG/llama.cpp/build/bin/llama-server" 2>/dev/null | grep -q quant_stats; then
    log "preflight: FAIL — njn binary has no quant_stats support (stale build)"; fail=1
fi
[ -f "$ENG/prompts/parity_prompts.txt" ] || { log "preflight: FAIL — parity_prompts.txt missing"; fail=1; }
[ -f "$ENG/prompts/agent_prompts.txt" ]  || { log "preflight: FAIL — agent_prompts.txt missing"; fail=1; }
[ -f "$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf" ] \
    || { log "preflight: FAIL — dflash2 draft model missing"; fail=1; }
if [ "$fail" = 1 ]; then
    echo "ABORTED: preflight failed; reference server NOT touched" > "$SUMMARY"
    exit 2
fi
{
    echo "=== pre-state ==="
    date
    nvidia-smi --query-gpu=memory.used,memory.free --format=csv,noheader
    echo "ref server pids on :8003: $(port_pids 8003 | tr '\n' ' ')"
    echo "fork HEAD: $(git -C "$ENG/llama.cpp" rev-parse --short HEAD)  dirty-files: $(git -C "$ENG/llama.cpp" status --short | wc -l)"
} > "$OUT/presume.txt" 2>&1
log "preflight OK"

# ---------- run ----------
# Grace period: this script's kill of :8003 takes the interactive session's
# backend down with it. ABORT_SECS lets a human change their mind (kill the
# script) before anything is touched.
ABORT_SECS="${ABORT_SECS:-30}"
log "starting in ${ABORT_SECS}s — kill this script (pkill -f stats_ab_test) to abort"
sleep "$ABORT_SECS"
stop_ref
rc_on=1; rc_off=1
# ARM_ORDER controls arm sequence (default on,off). Use off,on for the
# position-controlled reversal, or off,on,on,off for ABBA (appends samples).
ARM_ORDER="${ARM_ORDER:-on,off}"
for arm in ${ARM_ORDER//,/ }; do
    case "$arm" in
        on)  run_arm on 1;  rc_on=$? ;;
        off) run_arm off 0; rc_off=$? ;;
        *)   log "ARM_ORDER: unknown arm '$arm', skipped" ;;
    esac
done
recover_ref

# ---------- summary ----------
python3 - "$OUT" "$rc_on" "$rc_off" <<'EOF' > "$SUMMARY" 2>&1
import json, os, statistics, sys
out, rc_on, rc_off = sys.argv[1], sys.argv[2], sys.argv[3]
print(f"# convert-scratch A/B summary ({out})")
print(f"arm-on rc={rc_on}  arm-off rc={rc_off}\n")
for arm in ("on", "off"):
    print(f"## arm {arm}")
    for suite in ("parity", "agent"):
        p = os.path.join(out, f"bench-{arm}-{suite}.jsonl")
        if not os.path.exists(p):
            print(f"  {suite}: no data"); continue
        decs, ttfts, errs = [], [], 0
        for line in open(p):
            line = line.strip()
            if not line.startswith("{"): continue
            try: r = json.loads(line)
            except Exception: continue
            if r.get("error"): errs += 1; continue
            if r.get("decode_tok_s"): decs.append(r["decode_tok_s"])
            if r.get("ttft_ms"): ttfts.append(r["ttft_ms"])
        if decs:
            print(f"  {suite}: n={len(decs)} (errs={errs})  decode median={statistics.median(decs):.1f} "
                  f"mean={statistics.mean(decs):.1f} tok/s  ttft median={statistics.median(ttfts):.0f} ms")
        else:
            print(f"  {suite}: no decode data (errs={errs})")
    sp = os.path.join(out, f"stats-{arm}.txt")
    if os.path.exists(sp):
        lines = [l.strip() for l in open(sp) if l.strip()]
        print(f"  quant_stats: {len(lines)} samples; first='{lines[0] if lines else ''}' last='{lines[-1] if lines else ''}'")
    else:
        print("  quant_stats: none captured")
    print()
EOF
cat "$SUMMARY"
log "ALL DONE"