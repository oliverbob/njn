#!/usr/bin/env bash
# seppia_run.sh — run a seppia engine tree as the backend on :8003, the port
# the sophia clients expect (SEPPIA_PORT overrides).
#
#   ./seppia_run.sh                 # foreground, port ${SEPPIA_PORT:-8003}
#   BUILD=1 ./seppia_run.sh         # cmake+build engines/seppia first (preset sm89)
#   SLOTS=8 ./seppia_run.sh         # 8 concurrent connections on one
#                                   # VRAM-resident model (--max-batch 8, when
#                                   # the binary supports it; upstream v0.8.0+)
#
# Engine selection — the repo tree only (SEPPIA_BIN overrides):
#   engines/seppia/build/sm89/seppia    (BUILD=1 builds it)
#
# Env: SEPPIA_PORT, SEPPIA_BIN, SEPPIA_MODEL, SEPPIA_DRAFTER, SEPPIA_SUFFIX,
#      SEPPIA_VRAM (budget, default 18gb), SEPPIA_CTX (default 1048576),
#      SEPPIA_SLOTS (default ${SLOTS:-1}; 1 = single stream = historical default)
set -eu
cd "$(dirname "$0")"
ROOT="$PWD"
SEPPIA_DIR="$ROOT/engines/seppia"

if [ "${BUILD:-0}" = 1 ]; then
    cmake -S "$SEPPIA_DIR" -B "$SEPPIA_DIR/build/sm89" --preset sm89
    cmake --build "$SEPPIA_DIR/build/sm89" -j
fi

# ---- engine selection --------------------------------------------------------
# SEPPIA_BIN (env) wins; otherwise first existing build:
# vendored -> pulled upstream (v0.8.0+) -> sophia reference.
SEPPIA_BIN="${SEPPIA_BIN:-$SEPPIA_DIR/build/sm89/seppia}"
if [ ! -x "$SEPPIA_BIN" ]; then
    echo "[seppia_run] repo seppia not built: $SEPPIA_BIN" >&2
    echo "[seppia_run] build it: BUILD=1 $0, or set SEPPIA_BIN" >&2
    exit 1
fi
echo "[seppia_run] engine: $SEPPIA_BIN"

MODEL="${SEPPIA_MODEL:-$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf}"
DRAFTER="${SEPPIA_DRAFTER:-$ROOT/models/DFlash2}"
SUFFIX="${SEPPIA_SUFFIX:-$HOME/.cache/seppia/agent.suffix.bin}"
PORT="${SEPPIA_PORT:-8003}"

# ---- concurrency ("threads") --------------------------------------------------
# 1 = single stream (default; historical behavior). N = up to N simultaneous
# connections sharing the one VRAM-resident model, passed as --max-batch when
# the binary knows the flag (upstream v0.8.0+). Older builds (e.g. the sophia
# reference) have no such flag and stay single-stream regardless.
SLOTS_N="${SEPPIA_SLOTS-${SLOTS:-1}}"
case "$SLOTS_N" in
    ''|*[!0-9]*|0) SLOTS_N=1 ;;
esac
MAXBATCH=()
if "$SEPPIA_BIN" serve --help 2>&1 | grep -q -- --max-batch; then
    MAXBATCH=(--max-batch "$SLOTS_N")
    echo "[seppia_run] concurrency: --max-batch $SLOTS_N"
elif [ "$SLOTS_N" != 1 ]; then
    echo "[seppia_run] NOTE: $SEPPIA_BIN has no --max-batch; requested $SLOTS_N slots but serving single-stream"
fi

# ---- VRAM headroom for image generation -------------------------------------
# .env's SOPHIA_IMAGE_HEADROOM_GB (GB) stays free on the GPU for local image
# editing; derive the engine budget from it unless SEPPIA_VRAM was set
# explicitly, so `./run.sh --seppia` never eats the headroom the image editor
# needs. 2GB margin covers everything else resident on the box.
if [ -z "${SEPPIA_VRAM:-}" ]; then
    _dir="$(cd "$(dirname "$0")" && pwd)"
    if [ -z "${SOPHIA_IMAGE_HEADROOM_GB:-}" ] && [ -f "$_dir/.env" ]; then
        SOPHIA_IMAGE_HEADROOM_GB="$(grep -m1 '^SOPHIA_IMAGE_HEADROOM_GB=' "$_dir/.env" | cut -d= -f2-)"
    fi
    _tot_mib="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -dc '0-9')"
    _head_gb="$(printf '%s' "${SOPHIA_IMAGE_HEADROOM_GB:-4}" | tr -dc '0-9')"
    if [ -n "$_tot_mib" ] && [ -n "${_head_gb:-}" ]; then
        _budget_mib=$(( _tot_mib - _head_gb * 1024 - 2 * 1024 ))
        if [ "$_budget_mib" -gt 0 ]; then
            SEPPIA_VRAM="$(( _budget_mib / 1024 ))gb"
            echo "[seppia_run] vram budget derived: ${SEPPIA_VRAM} (total ${_tot_mib}MiB - image headroom ${_head_gb}GiB - 2GiB margin)"
        fi
    fi
fi
export SEPPIA_VRAM

exec "$SEPPIA_BIN" serve "$MODEL" \
    --drafter dflash2 --quant kv=seal2,draft=int8 --embed-host \
    --ctx "${SEPPIA_CTX:-1048576}" --vram-budget "${SEPPIA_VRAM:-18gb}" \
    --host 0.0.0.0 --port "$PORT" --model-id qwen4-dflash \
    --drafter-path "$DRAFTER" --suffix-corpus "$SUFFIX" \
    --kv-host-budget 4gb --kv-disk auto \
    ${MAXBATCH[@]+"${MAXBATCH[@]}"}