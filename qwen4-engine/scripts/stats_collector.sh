#!/usr/bin/env bash
# stats_collector.sh OUT_JSON PORT [DRAFTER_KIND] [HAS_VISION]
#
# Keeps the sophia web HUD telemetry fresh. The UI (web/index.html pollStats)
# polls same-origin /v1/stats every second; agentd serves it (merging this file
# with its agent info). Refreshed here from nvidia-smi + /proc + the server's
# own /props & /slots. Schema matches what applyStats() reads. HAS_VISION=1
# makes the UI show its image-attach chip (an mmproj is loaded).
set -u
OUT="${1:?usage: stats_collector.sh OUT_JSON PORT [DRAFTER_KIND] [HAS_VISION]}"
PORT="${2:?}"
KIND="${3:-none}"
if [ "${4:-0}" = 1 ]; then VISION=true; else VISION=false; fi
DIR="$(cd "$(dirname "$OUT")" 2>/dev/null && pwd)" || DIR="$(dirname "$OUT")"
mkdir -p "$DIR"

cpu_name="$(awk -F': ' '/^model name/{print $2; exit}' /proc/cpuinfo)"
prev_total=0; prev_idle=0; cpu_pct=0

mem_kb() { awk -v k="$1:" '$1==k {print $2; exit}' /proc/meminfo; }

while :; do
  # --- CPU% over the loop interval ---
  read -r _cu u n s i w irq sirq st _rest < /proc/stat || true
  total=$((u + n + s + i + w + irq + sirq + st)); idle=$((i + w))
  if [ "$prev_total" -gt 0 ] && [ $((total - prev_total)) -gt 0 ]; then
    cpu_pct=$(( (100 * ((total - prev_total) - (idle - prev_idle))) / (total - prev_total) ))
  fi
  prev_total=$total; prev_idle=$idle

  # --- GPU (first device) ---
  gpu_json="$(nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu \
    --format=csv,noheader,nounits 2>/dev/null | head -1 | awk -F', *' '
    { gsub(/"/, "", $1);
      printf "{\"name\":\"%s\",\"vram_used_bytes\":%d,\"vram_total_bytes\":%d,\"util_pct\":%s,\"power_w\":%s,\"power_limit_w\":%s,\"temp_c\":%s}",
        $1, $2*1048576, $3*1048576,
        ($4==""?"null":$4), ($5==""?"null":$5), ($6==""?"null":$6), ($7==""?"null":$7) }')"
  [ -n "$gpu_json" ] || gpu_json=null

  # --- system RAM / swap ---
  mem_tot=$(( $(mem_kb MemTotal) * 1024 )); mem_avail=$(( $(mem_kb MemAvailable) * 1024 ))
  swap_tot=$(( $(mem_kb SwapTotal) * 1024 )); swap_free=$(( $(mem_kb SwapFree) * 1024 ))

  # --- KV window + queue from the engine ---
  kv_max="$(curl -sf --max-time 2 "http://127.0.0.1:${PORT}/props" 2>/dev/null | tr ',' '\n' | grep -m1 '"n_ctx"' | grep -o '[0-9]\+' || true)"
  kv_run="$(curl -sf --max-time 2 "http://127.0.0.1:${PORT}/slots" 2>/dev/null | grep -o '"is_processing":true' | wc -l || true)"

  tmp="$DIR/.stats.$$"
  printf '{"model":"qwen4-35b-a3b","has_vision":%s,"gpu":%s,"system":{"cpu_name":"%s","cpu_pct":%s,"ram_used_bytes":%s,"ram_total_bytes":%s,"swap_used_bytes":%s,"swap_total_bytes":%s},"kv":{"max_tokens":%s,"used_tokens":0,"format":"q8_0"},"queue":{"running":%s,"waiting":0},"drafter":{"kind":"%s"},"precision":"UD-IQ4_XS"}\n' \
    "$VISION" \
    "$gpu_json" "$cpu_name" "${cpu_pct:-0}" \
    "$((mem_tot - mem_avail))" "$mem_tot" \
    "$((swap_tot - swap_free))" "$swap_tot" \
    "${kv_max:-0}" "${kv_run:-0}" "$KIND" > "$tmp"
  mv -f "$tmp" "$OUT"
  sleep 1
done
