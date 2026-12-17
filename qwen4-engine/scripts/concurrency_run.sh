#!/usr/bin/env bash
# concurrency_run.sh - stop the VRAM holders, run the concurrency A/B, ALWAYS
# restore the holders (EXIT trap) and the reference server (via test_and_recover's trap).
set -uo pipefail
SVC=(ginto-recovery.timer wangp.service sdxs-api.service sdxs-studio.service)
restore(){ for s in "${SVC[@]}"; do systemctl --user start "$s" 2>/dev/null; done; }
trap restore EXIT
cd "$(dirname "$0")/.."
for s in "${SVC[@]}"; do systemctl --user stop "$s" 2>/dev/null; done
bash scripts/test_and_recover.sh --test "bash scripts/concurrency_ab.sh"