#!/usr/bin/env bash
# engine_floor_window.sh - attribute the engine-floor gap on OUR harness.
#
# RESEARCH_REVIEW puts 75-80% of the 2.03x seppia gap in the engine floor
# (~1.7x plain-vs-plain), but that number rides on published anchors. This
# window measures seppia-plain on OUR suite and captures nsys CUDA traces of
# BOTH engines decoding the identical agent suite, so the floor can be
# decomposed per kernel class (MoE matvec / dense matvec / attention+GDN /
# output head) with achieved GB/s vs roofline on our side.
#
# Phases:
#   A: probe live seppia (dflash2) as the same-day anchor
#   B: stop seppia + VRAM-holding services (VRAM-gated)
#   C: C1 njn-plain + nsys  ->  C2 seppia-plain (drafter=none) + nsys
#      ->  C3 njn-plain again (position bracket, no nsys)
#   D (trap): restore services + standard seppia; hardened health check:
#      5-min poll per attempt, one retry, explicit final state in the log.
#
# Launch:  cd <repo>/qwen4-engine && setsid nohup bash scripts/engine_floor_window.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/engine_floor_window.<stamp>.log / .summary / engine_floor.<stamp>.<phase>.nsys-rep
# Abort:   pkill -f engine_floor_window.sh   (trap still restores)
set -u
cd "$(dirname "$0")/.."
ROOT="$PWD"
STAMP=$(date +%Y%m%d-%H%M%S)
LOG="logs/engine_floor_window.$STAMP.log"
SUMMARY="logs/engine_floor_window.$STAMP.summary"
mkdir -p logs
exec >>"$LOG" 2>&1

GRACE="${GRACE:-30}"
GEN_TOKENS="${GEN_TOKENS:-256}"
PROMPTS="${PROMPTS:-$ROOT/prompts/agent_prompts.txt}"
REQUIRED_FREE=21950          # MiB free needed for full-offload llama-server
PORT=8085
SEPPIA_URL="http://127.0.0.1:8003"
PROBE="$ROOT/scripts/parity_probe.py"
BIN_SERVER="$ROOT/llama.cpp/build/bin/llama-server"
M="$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
KV8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"   # window-7 plain-floor config
# Seppia-side test binary. Default = sophia build (historical). For the REAL
# upstream seppia: SEPP_DIR=$HOME/repo/seppia RUN_DF2=1 bash scripts/engine_floor_window.sh
# The restore phase ALWAYS brings back the sophia service (run.sh) regardless.
SEPP_DIR="${SEPP_DIR:-$HOME/repo/sophia}"
SEPP_BIN="${SEPP_BIN:-$SEPP_DIR/build/sm89/seppia}"
SEPP_MODEL="${SEPP_MODEL:-$SEPP_DIR/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
# Optional separate binary for C2b (e.g. a v0.7.0 worktree build) while C2
# stays on the main tree's HEAD; defaults to SEPP_BIN.
SEPP_DIR2="${SEPP_DIR2:-$SEPP_DIR}"
SEPP_BIN2="${SEPP_BIN2:-$SEPP_BIN}"
# Optional phase C2b: full dflash2-config anchor (end-to-end tok/s, untraced).
RUN_DF2="${RUN_DF2:-0}"
SEPP_DRAFTER="${SEPP_DRAFTER:-$HOME/repo/sophia/Qwen4-35B-A3B/DFlash2}"

SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
STOPPED=()
TRACED_PID="" TRACED_CHILD=""
# OURSEP: non-empty while a server THIS window started is alive (C2/C2b).
# restore() must kill it before the "seppia already up" check, or an orphan
# test server would block the autorestart of the user's live service.
OURSEP=""

log() { echo "[efloor] $(date +%H:%M:%S) $*"; }
free_mib() { nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' '; }

probe_all() { # <label-tag> <base-url>
    local tag="$1" base="$2" prompt i=0
    while IFS= read -r prompt || [ -n "$prompt" ]; do
        [ -n "$prompt" ] || continue
        i=$((i+1))
        PARITY_MODEL=parity PARITY_SUMMARY="$SUMMARY" \
            python3 "$PROBE" "$base/v1/chat/completions" "$prompt" "$GEN_TOKENS" "$tag-p$i"
    done < "$PROMPTS"
}

gate_free() { # <need_mib> <max_wait_s>
    local need="$1" max="$2" g=0
    while [ "$(free_mib)" -lt "$need" ] && [ "$g" -lt "$max" ]; do sleep 2; g=$((g+2)); done
    [ "$(free_mib)" -ge "$need" ]
}

wait_health() { # <url> <timeout_s>
    local url="$1" tmo="$2"
    while [ "$tmo" -gt 0 ]; do
        curl -sf -m 3 "$url" >/dev/null 2>&1 && return 0
        sleep 2; tmo=$((tmo-2))
    done
    return 1
}

run_traced() { # <rep-out> <server-log> <cmd...>
    local rep="$1" slog="$2"; shift 2
    nsys profile -t cuda --cuda-graph-trace=node --force-overwrite=true -o "$rep" "$@" >"$slog" 2>&1 &
    TRACED_PID=$!
    sleep 3
    TRACED_CHILD=$(pgrep -P "$TRACED_PID" 2>/dev/null | head -1)
    log "traced: nsys=$TRACED_PID child=${TRACED_CHILD:-none} rep=$rep"
}

stop_traced() { # <rep-out>
    local rep="$1" w=0
    if [ -n "$TRACED_CHILD" ] && kill -0 "$TRACED_CHILD" 2>/dev/null; then
        kill -TERM "$TRACED_CHILD" 2>/dev/null
    elif [ -n "$TRACED_PID" ]; then
        kill -TERM "$TRACED_PID" 2>/dev/null
    fi
    # wait for nsys to finalize the report on its own
    while [ "$w" -lt 60 ] && [ -n "$TRACED_PID" ] && kill -0 "$TRACED_PID" 2>/dev/null; do
        sleep 1; w=$((w+1))
    done
    # nsys still alive: graceful stop first (flushes the report), KILL only as last resort
    if [ -n "$TRACED_PID" ] && kill -0 "$TRACED_PID" 2>/dev/null; then
        log "stop_traced: nsys alive after ${w}s, sending TERM to nsys"
        kill -TERM "$TRACED_PID" 2>/dev/null
        local w2=0
        # window 9 KILLed nsys 30s after TERM and lost the report flush; a
        # 340MB trace needs minutes to finalize, so wait much longer
        while [ "$w2" -lt 240 ] && kill -0 "$TRACED_PID" 2>/dev/null; do sleep 1; w2=$((w2+1)); done
        kill -0 "$TRACED_PID" 2>/dev/null && { log "stop_traced: KILL nsys"; kill -KILL "$TRACED_PID" 2>/dev/null; }
    fi
    if [ -f "$rep.nsys-rep" ]; then
        log "stop_traced: report OK $(du -h "$rep.nsys-rep" | cut -f1)"
    else
        log "stop_traced: WARN no report at $rep.nsys-rep"
    fi
    TRACED_PID=""; TRACED_CHILD=""
}

restore() {
    log "=== restore phase ==="
    local svc
    for svc in "${STOPPED[@]:-}"; do
        [ -n "$svc" ] || continue
        systemctl --user start "$svc" 2>/dev/null && log "restore: started $svc"
    done
    # If THIS window started a test seppia (C2/C2b) and died before stopping it,
    # kill it first - otherwise the pgrep check below would treat the orphan as
    # "already up" and the user's live service would never come back.
    if [ -n "$OURSEP" ]; then
        log "restore: killing orphan test seppia (window-started)"
        pkill -TERM -x seppia 2>/dev/null
        for i in $(seq 1 15); do pgrep -x seppia >/dev/null 2>&1 || break; sleep 2; done
        pgrep -x seppia >/dev/null 2>&1 && { log "restore: TERM ignored; KILL"; pkill -KILL -x seppia 2>/dev/null; sleep 3; }
        for i in $(seq 1 30); do [ "$(free_mib)" -lt 8000 ] && break; sleep 2; done
        OURSEP=""
    fi
    if pgrep -x seppia >/dev/null 2>&1; then
        log "restore: seppia already up"
    else
        log "restore: starting standard seppia (dflash2)"
        (cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/seppia.window.log" 2>&1 </dev/null &)
        local ok=0 attempt i
        for attempt in 1 2; do
            for i in $(seq 1 30); do   # 30 x 10s = 5 min per attempt
                sleep 10
                if curl -sf -m 3 "$SEPPIA_URL/health" >/dev/null 2>&1; then ok=1; break; fi
            done
            [ "$ok" = 1 ] && break
            log "restore: attempt $attempt: seppia unhealthy after 300s"
            if [ "$attempt" = 1 ]; then
                pkill -TERM -x seppia 2>/dev/null; sleep 5
                (cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/seppia.window.log" 2>&1 </dev/null &)
            fi
        done
        if [ "$ok" = 1 ]; then log "restore: seppia HEALTHY"; else
            log "restore: FINAL STATE UNHEALTHY - manual intervention needed (see ~/repo/sophia/seppia.window.log)"
        fi
    fi
    log "restore: done; vram used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
}
trap restore EXIT
trap 'log "INT/TERM"; exit 130' INT TERM

log "start (pid $$), suite=$PROMPTS, gen=$GEN_TOKENS, gate=${REQUIRED_FREE}MiB"
sleep "$GRACE"

# ---- phase A: live seppia anchor (dflash2) -----------------------------------
if pgrep -x seppia >/dev/null 2>&1 && curl -sf -m 3 "$SEPPIA_URL/v1/models" >/dev/null 2>&1; then
    log "phase A: probing live seppia (dflash2) at $SEPPIA_URL"
    probe_all seppialive "$SEPPIA_URL"
else
    log "phase A: seppia not reachable; skipping live anchor"
fi

# ---- phase B: stop seppia + VRAM holders -------------------------------------
log "phase B: stopping seppia"
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || log "WARN run.sh stop failed"
for i in $(seq 1 90); do pgrep -x seppia >/dev/null 2>&1 || break; sleep 2; done
log "seppia stopped; free=$(free_mib) MiB"
for svc in "${SVCS[@]}"; do
    if systemctl --user is-active --quiet "$svc" 2>/dev/null; then
        if systemctl --user stop "$svc" 2>/dev/null; then STOPPED+=("$svc"); log "stopped $svc"; fi
        sleep 2
    fi
done
if ! gate_free "$REQUIRED_FREE" 120; then
    log "ABORT: VRAM short (free=$(free_mib) MiB); restoring"
    exit 3
fi
log "phase B done; free=$(free_mib) MiB"

# ---- phase C1: njn plain under nsys ------------------------------------------
log "C1: njn-plain (KV8, no spec) under nsys"
REP1="$ROOT/logs/engine_floor.$STAMP.njn1"
run_traced "$REP1" "$ROOT/logs/engine_floor.$STAMP.njn1.server.log" \
    "$BIN_SERVER" -m "$M" --host 127.0.0.1 --port "$PORT" -np 1 \
    -ngl 999 -t 8 -c 8192 --jinja $KV8
if wait_health "http://127.0.0.1:$PORT/health" 300; then
    log "C1: server ready; probing"
    probe_all njn1 "http://127.0.0.1:$PORT"
else
    log "C1: server never healthy; tail:"; tail -5 "$ROOT/logs/engine_floor.$STAMP.njn1.server.log"
fi
stop_traced "$REP1"
gate_free 20000 60 || log "C1: WARN VRAM not drained (free=$(free_mib))"

# ---- phase C2: seppia plain under nsys ---------------------------------------
log "C2: seppia-plain (drafter=none, seal2 KV) under nsys"
REP2="$ROOT/logs/engine_floor.$STAMP.seppiaph"
export SEPPIA_HOST_PIN_LIMIT_MB=24576
# NOTE: no --suffix-corpus here: seppia refuses it with --drafter none
# (window 9 C2 died on exactly that; the plain anchor must be drafter-free)
OURSEP=1
run_traced "$REP2" "$ROOT/logs/engine_floor.$STAMP.seppiaph.server.log" \
    "$SEPP_BIN" serve "$SEPP_MODEL" --drafter none --quant kv=seal2 \
    --embed-host --ctx 1048576 --vram-budget 16gb \
    --host 0.0.0.0 --port 8003 \
    --model-id qwen4-dflash \
    --kv-host-budget 4gb --kv-disk auto
if wait_health "$SEPPIA_URL/health" 600; then
    log "C2: seppia-plain ready; probing"
    probe_all seppiaph "$SEPPIA_URL"
else
    log "C2: seppia-plain never healthy; tail:"
    tail -8 "$ROOT/logs/engine_floor.$STAMP.seppiaph.server.log"
fi
stop_traced "$REP2"
for i in $(seq 1 90); do [ "$(free_mib)" -ge 20000 ] && break; sleep 2; done
OURSEP=""
log "C2 done; free=$(free_mib) MiB"

# ---- phase C2b (opt-in, RUN_DF2=1): seppia FULL dflash2 config, untraced -----
# Measures the real target end-to-end (drafter + seal2 + suffix corpus), the
# config seppia actually ships. No nsys: the drafter's many small launches would
# bloat the report; C2 already carries the kernel-class decomposition.
if [ "$RUN_DF2" = 1 ]; then
    log "C2b: seppia dflash2 full config (untraced) bin=$SEPP_BIN2"
    export SEPPIA_HOST_PIN_LIMIT_MB=24576
    OURSEP=1
    ( cd "$SEPP_DIR2" && setsid nohup "$SEPP_BIN2" serve "$SEPP_MODEL" \
        --drafter dflash2 --drafter-path "$SEPP_DRAFTER" \
        --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
        --vram-budget 16gb --host 0.0.0.0 --port 8003 \
        --model-id qwen4-dflash \
        --suffix-corpus "$HOME/.cache/seppia/agent.suffix.bin" \
        --kv-host-budget 4gb --kv-disk auto \
        >>"$ROOT/logs/engine_floor.$STAMP.seppiaphdf2.server.log" 2>&1 & )
    if wait_health "$SEPPIA_URL/health" 900; then
        log "C2b: seppia-df2 ready; probing"
        probe_all seppiaphdf2 "$SEPPIA_URL"
    else
        log "C2b: seppia-df2 never healthy; tail:"
        tail -8 "$ROOT/logs/engine_floor.$STAMP.seppiaphdf2.server.log"
    fi
    pkill -TERM -x seppia 2>/dev/null
    for i in $(seq 1 15); do pgrep -x seppia >/dev/null 2>&1 || break; sleep 2; done
    for i in $(seq 1 90); do [ "$(free_mib)" -ge 20000 ] && break; sleep 2; done
    OURSEP=""
    log "C2b done; free=$(free_mib) MiB"
fi

# ---- phase C3: njn plain bracket (no nsys) -----------------------------------
log "C3: njn-plain position bracket (no nsys)"
if gate_free "$REQUIRED_FREE" 120; then
    "$BIN_SERVER" -m "$M" --host 127.0.0.1 --port "$PORT" -np 1 \
        -ngl 999 -t 8 -c 8192 --jinja $KV8 >"$ROOT/logs/engine_floor.$STAMP.njn2.server.log" 2>&1 &
    P2=$!
    if wait_health "http://127.0.0.1:$PORT/health" 300; then
        probe_all njn2 "http://127.0.0.1:$PORT"
    else
        log "C3: server never healthy; tail:"; tail -5 "$ROOT/logs/engine_floor.$STAMP.njn2.server.log"
    fi
    kill -TERM "$P2" 2>/dev/null; wait "$P2" 2>/dev/null
else
    log "C3: skipped (VRAM short, free=$(free_mib))"
fi

# ---- summary ------------------------------------------------------------------
log "=== summary ==="
python3 - "$SUMMARY" <<'EOF'
import json, sys, re, statistics as st
rows = {}
for ln in open(sys.argv[1]):
    try: r = json.loads(ln)
    except Exception: continue
    lab = r.get("label", "")
    if "decode_tok_s" not in r: continue
    grp = re.sub(r"-p\d+$", "", lab)
    rows.setdefault(grp, {"dec": [], "ttft": []})
    rows[grp]["dec"].append(r["decode_tok_s"])
    rows[grp]["ttft"].append(r.get("ttft_ms", 0) or 0)
for grp in ("seppialive", "njn1", "seppiaph", "seppiaphdf2", "njn2"):
    if grp not in rows: continue
    d = rows[grp]["dec"]; t = rows[grp]["ttft"]
    print(f"{grp:12s} n={len(d):2d} decode med={st.median(d):7.1f} mean={st.mean(d):7.1f} min={min(d):6.1f} | ttft med={st.median(t):6.1f}ms")
if "njn1" in rows and "seppiaph" in rows:
    a = st.median(rows["njn1"]["dec"]); b = st.median(rows["seppiaph"]["dec"])
    print(f"seppia-plain / njn-plain median ratio: {b/a:.2f}x")
if "njn1" in rows and "seppiaphdf2" in rows:
    a = st.median(rows["njn1"]["dec"]); b = st.median(rows["seppiaphdf2"]["dec"])
    print(f"seppia-DF2 / njn-plain median ratio: {b/a:.2f}x  <- parity target")
EOF
log "window complete (restore via trap)"
