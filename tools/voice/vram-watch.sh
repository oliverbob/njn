#!/bin/sh
# VRAM partition watchdog: logs free memory; warns when the reserve is gone.
while :; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1 | tr -d ' ')
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    ts=$(date -u +%FT%TZ)
    if [ -n "$free" ] && [ "$free" -lt 700 ]; then
        echo "$ts WARN free=${free}MiB used=${used}MiB — partition squeezed"
    else
        echo "$ts info free=${free}MiB used=${used}MiB"
    fi
    sleep 20
done
