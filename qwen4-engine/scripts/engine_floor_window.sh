#!/usr/bin/env bash
# engine_floor_window.sh - attribute the engine-floor gap on OUR harness.
#
# RESEARCH_REVIEW puts 75-80% of the 2.03x the reference engine gap in the engine floor
# (~1.7x plain-vs-plain), but that number rides on published anchors. This
# window measures reference-plain on OUR suite and captures nsys CUDA traces of
# BOTH engines decoding the identical agent suite, so the floor can be
# decomposed per kernel class (MoE matvec / dense matvec / attention+GDN /
# output head) with achieved GB/s vs roofline on our side.
#
# Phases:
#   A: probe the live reference server (dflash2) as the same-day anchor
#   B: stop the reference server + VRAM-holding services (VRAM-gated)
#   C: C1 njn-plain + nsys  ->  C2 reference-plain (drafter=none) + nsys
#      ->  C3 njn-plain again (position bracket, no nsys)
#   D (trap): restore services + standard the reference engine; hardened health check:
#      5-min poll per attempt, one retry, explicit final state in the log.
#
# Launch:  cd <repo>/qwen4-engine && setsid nohup bash scripts/engine_floor_window.sh >/dev/null 2>&1 </dev/null &
# Logs:    logs/engine_floor_window.<stamp>.log / .summary / engine_floor.<stamp>.<phase>.nsys-rep
# Abort:   pkill -f engine_floor_window.sh   (trap still restores)
# local reference-server config (gitignored; template: ref_env.sh.example)
_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$_HERE/ref_env.sh" ] && . "$_HERE/ref_env.sh"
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
REF_URL="http://127.0.0.1:8003"
PROBE="$ROOT/scripts/parity_probe.py"
BIN_SERVER="$ROOT/llama.cpp/build/bin/llama-server"
M="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
KV8="-ctk q8_0 -ctv q8_0 -ctkd q8_0 -ctvd q8_0"   # window-7 plain-floor config
# Reference-server binary/config come from scripts/ref_env.sh (local, gitignored;
# template: ref_env.sh.example). One-off override: REF_DIR=... REF_BIN=... \
#   RUN_DF2=1 bash scripts/engine_floor_window.sh
# The restore phase ALWAYS brings back the sophia service (run.sh) regardless.
REF_DIR="${REF_DIR:-$HOME/repo/sophia}"
REF_MODEL="${REF_MODEL:-$REF_DIR/Qwen4-35B-A3B/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
# Optional separate binary for C2b (e.g. a v0.7.0 worktree build) while C2
# stays on the main tree's HEAD; defaults to REF_BIN.
REF_DIR2="${REF_DIR2:-$REF_DIR}"
REF_BIN2="${REF_BIN2:-$REF_BIN}"
# Optional phase C2b: full dflash2-config anchor (end-to-end tok/s, untraced).
RUN_DF2="${RUN_DF2:-0}"
SEPP_DRAFTER="${SEPP_DRAFTER:-$HOME/repo/sophia/Qwen4-35B-A3B/DFlash2}"

SVCS=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
STOPPED=()
TRACED_PID="" TRACED_CHILD=""
# OURSEP: non-empty while a server THIS window started is alive (C2/C2b).
# restore() must kill it before the "the reference engine already up" check, or an orphan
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
    # If THIS window started a test reference server (C2/C2b) and died before stopping it,
    # kill it first - otherwise the pgrep check below would treat the orphan as
    # "already up" and the user's live service would never come back.
    if [ -n "$OURSEP" ]; then
        log "restore: killing orphan test the reference engine (window-started)"
        for p in $(ss -ltnp "sport = :8003" 2>/dev/null | grep -oE "pid=[0-9]+" | cut -d= -f2 | sort -u); do kill -TERM "$p" 2>/dev/null; done
        for i in $(seq 1 15); do ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN || break; sleep 2; done
        ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN && { log "restore: TERM ignored; KILL"; for p in $(ss -ltnp "sport = :8003" 2>/dev/null | grep -oE "pid=[0-9]+" | cut -d= -f2 | sort -u); do kill -KILL "$p" 2>/dev/null; done; sleep 3; }
        for i in $(seq 1 30); do [ "$(free_mib)" -lt 8000 ] && break; sleep 2; done
        OURSEP=""
    fi
    if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN; then
        log "restore: the reference engine already up"
    else
        log "restore: starting standard the reference engine (dflash2)"
        (cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/the reference server.window.log" 2>&1 </dev/null &)
        local ok=0 attempt i
        for attempt in 1 2; do
            for i in $(seq 1 30); do   # 30 x 10s = 5 min per attempt
                sleep 10
                if curl -sf -m 3 "$REF_URL/health" >/dev/null 2>&1; then ok=1; break; fi
            done
            [ "$ok" = 1 ] && break
            log "restore: attempt $attempt: the reference engine unhealthy after 300s"
            if [ "$attempt" = 1 ]; then
                for p in $(ss -ltnp "sport = :8003" 2>/dev/null | grep -oE "pid=[0-9]+" | cut -d= -f2 | sort -u); do kill -TERM "$p" 2>/dev/null; done; sleep 5
                (cd "$HOME/repo/sophia" && setsid nohup ./run.sh >> "$HOME/repo/sophia/the reference server.window.log" 2>&1 </dev/null &)
            fi
        done
        if [ "$ok" = 1 ]; then log "restore: the reference engine HEALTHY"; else
            log "restore: FINAL STATE UNHEALTHY - manual intervention needed (see ~/repo/sophia/the reference server.window.log)"
        fi
    fi
    log "restore: done; vram used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB"
}
trap restore EXIT
trap 'log "INT/TERM"; exit 130' INT TERM

log "start (pid $$), suite=$PROMPTS, gen=$GEN_TOKENS, gate=${REQUIRED_FREE}MiB"
sleep "$GRACE"

# ---- phase A: the live reference server anchor (dflash2) -----------------------------------
if ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN && curl -sf -m 3 "$REF_URL/v1/models" >/dev/null 2>&1; then
    log "phase A: probing the live reference server (dflash2) at $REF_URL"
    probe_all reflive "$REF_URL"
else
    log "phase A: the reference engine not reachable; skipping live anchor"
fi

# ---- phase B: stop the reference server + VRAM holders -------------------------------------
log "phase B: stopping the reference server"
(cd "$HOME/repo/sophia" && ./run.sh stop) >/dev/null 2>&1 || log "WARN run.sh stop failed"
for i in $(seq 1 90); do ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN || break; sleep 2; done
log "the reference engine stopped; free=$(free_mib) MiB"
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

# ---- phase C2: the reference engine plain under nsys ---------------------------------------
log "C2: reference-plain (drafter=none, seal2 KV) under nsys"
REP2="$ROOT/logs/engine_floor.$STAMP.ref"
# host-pin budget: exported by ref_env.sh
# NOTE: no --suffix-corpus here: the reference engine refuses it with --drafter none
# (window 9 C2 died on exactly that; the plain anchor must be drafter-free)
OURSEP=1
run_traced "$REP2" "$ROOT/logs/engine_floor.$STAMP.ref.server.log" \
    "$REF_BIN" serve "$REF_MODEL" --drafter none --quant kv=seal2 \
    --embed-host --ctx 1048576 --vram-budget 16gb \
    --host 0.0.0.0 --port 8003 \
    --model-id qwen4-dflash \
    --kv-host-budget 4gb --kv-disk auto
if wait_health "$REF_URL/health" 600; then
    log "C2: reference-plain ready; probing"
    probe_all ref "$REF_URL"
else
    log "C2: reference-plain never healthy; tail:"
    tail -8 "$ROOT/logs/engine_floor.$STAMP.ref.server.log"
fi
stop_traced "$REP2"
for i in $(seq 1 90); do [ "$(free_mib)" -ge 20000 ] && break; sleep 2; done
OURSEP=""
log "C2 done; free=$(free_mib) MiB"

# ---- phase C2b (opt-in, RUN_DF2=1): the reference engine FULL dflash2 config, untraced -----
# Measures the real target end-to-end (drafter + seal2 + suffix corpus), the
# config the reference engine actually ships. No nsys: the drafter's many small launches would
# bloat the report; C2 already carries the kernel-class decomposition.
if [ "$RUN_DF2" = 1 ]; then
    log "C2b: the reference engine dflash2 full config (untraced) bin=$REF_BIN2"
    # host-pin budget: exported by ref_env.sh
    OURSEP=1
    ( cd "$REF_DIR2" && setsid nohup "$REF_BIN2" serve "$REF_MODEL" \
        --drafter dflash2 --drafter-path "$SEPP_DRAFTER" \
        --quant kv=seal2,draft=int8 --embed-host --ctx 1048576 \
        --vram-budget 16gb --host 0.0.0.0 --port 8003 \
        --model-id qwen4-dflash \
        --suffix-corpus "$REF_SUFFIX_CORPUS" \
        --kv-host-budget 4gb --kv-disk auto \
        >>"$ROOT/logs/engine_floor.$STAMP.refdf2.server.log" 2>&1 & )
    if wait_health "$REF_URL/health" 900; then
        log "C2b: reference-df2 ready; probing"
        probe_all refdf2 "$REF_URL"
    else
        log "C2b: reference-df2 never healthy; tail:"
        tail -8 "$ROOT/logs/engine_floor.$STAMP.refdf2.server.log"
    fi
    for p in $(ss -ltnp "sport = :8003" 2>/dev/null | grep -oE "pid=[0-9]+" | cut -d= -f2 | sort -u); do kill -TERM "$p" 2>/dev/null; done
    for i in $(seq 1 15); do ss -ltn "sport = :8003" 2>/dev/null | grep -q LISTEN || break; sleep 2; done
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
for grp in ("reflive", "njn1", "ref", "refdf2", "njn2"):
    if grp not in rows: continue
    d = rows[grp]["dec"]; t = rows[grp]["ttft"]
    print(f"{grp:12s} n={len(d):2d} decode med={st.median(d):7.1f} mean={st.mean(d):7.1f} min={min(d):6.1f} | ttft med={st.median(t):6.1f}ms")
if "njn1" in rows and "ref" in rows:
    a = st.median(rows["njn1"]["dec"]); b = st.median(rows["ref"]["dec"])
    print(f"reference-plain / njn-plain median ratio: {b/a:.2f}x")
if "njn1" in rows and "refdf2" in rows:
    a = st.median(rows["njn1"]["dec"]); b = st.median(rows["refdf2"]["dec"])
    print(f"reference-DF2 / njn-plain median ratio: {b/a:.2f}x  <- parity target")
EOF
log "window complete (restore via trap)"
