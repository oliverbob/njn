#!/usr/bin/env bash
# smoke_infer.sh - VRAM gate + run scripts/smoke_infer.py (real-model
# inference smoke test on UD-IQ4_XS).
#
# Two modes:
#   full offload (default):  needs ~21.6-22 GiB free (weights+compute bound
#                            measured 2026-12-16, see RESULTS.md)
#   --cpu-moe:               MoE experts (+ any -ot overrides) live in system
#                            RAM; GPU only needs dense+emb+KV (~3-4 GiB free)
#                            -> can coexist with other GPU tenants (e.g. the reference server)
# Override either with SMOKE_FREE_NEEDED=<MiB>.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

mode=full
case " $* " in *" --cpu-moe "*) mode=cpumoe ;; esac
if [ "$mode" = cpumoe ]; then need=${SMOKE_FREE_NEEDED:-4500}; else need=${SMOKE_FREE_NEEDED:-21600}; fi

used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
total=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
free=$(( total - used ))
util=$(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits | head -1 | tr -d ' ')
echo "[gate] mode=$mode GPU used=${used} MiB free=${free} MiB util=${util}% (need free>=${need} MiB)"
if [ "$free" -lt "$need" ]; then
  echo "[gate] FAIL: need free>=${need} MiB (have ${free}). VRAM holders:" >&2
  nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader >&2 || true
  exit 3
fi
# util is informational only: other jobs slow the run but don't invalidate it.
echo "[gate] ok (util=${util}% noted; timings may be contended)"

exec python3 "$ROOT/scripts/smoke_infer.py" "$@"
