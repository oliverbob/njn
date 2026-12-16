#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
source "$ROOT/scripts/env.sh"
# args: name model ctx mode draft_max moe_cache_mib
NAME="$1"; MODEL="$2"; CTX="$3"; MODE="$4"; DRAFT_MAX="${5:-0}"; MOE_CACHE="${6:-0}"
OUT="$LOGDIR/${NAME}.log"
PROMPT_FILE="$ROOT/prompts/short_chat.txt"
PROMPT=$(cat "$PROMPT_FILE")
CMD=( "$BIN/llama-cli" -m "$MODEL" -ngl "$NGL" -t "$THREADS" -c "$CTX" -n "$TOKENS" --temp "$TEMP" --seed "$SEED" -p "$PROMPT" --no-warmup --single-turn )
if [ "$MOE_CACHE" != "0" ]; then CMD+=( --moe-cache-mib "$MOE_CACHE" ); fi
case "$MODE" in
  plain) ;;
  mtp) CMD+=( --spec-type draft-mtp --spec-draft-n-max "$DRAFT_MAX" );;
  dflash2) CMD+=( --spec-type draft-dflash2 --spec-draft "$DRAFTER/model.safetensors" --spec-draft-n-max "$DRAFT_MAX" );;
  *) echo "unknown mode $MODE" >&2; exit 2;;
esac
echo "== CMD ==" | tee "$OUT"
printf '%q ' "${CMD[@]}" | tee -a "$OUT"
echo | tee -a "$OUT"
echo "== RUN ==" | tee -a "$OUT"
"${CMD[@]}" >>"$OUT" 2>&1
echo "exit=$?" | tee -a "$OUT"
