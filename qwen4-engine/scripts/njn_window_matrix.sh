#!/usr/bin/env bash
# njn_window_matrix.sh — Lane A measurement matrix (v2: exact replicate of the
# documented December harnesses so numbers are comparable to RESULTS.md).
# Runs INSIDE gpu_window.sh (seppia already stopped; recovery guaranteed there).
set -u
cd /home/oliverbob/repo/njn/qwen4-engine
MODEL=../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
DRAFTER="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"
STAMP=$(date +%Y%m%d-%H%M%S)
OUT="logs/window.$STAMP"
mkdir -p "$OUT"

# VRAM sampler (background) — includes SM clock for post-hoc diagnosis
( while true; do
    echo "$(date +%s) $(nvidia-smi --query-gpu=memory.used,memory.free,utilization.gpu,clocks.sm --format=csv,noheader,nounits)"
    sleep 2
  done ) > "$OUT/vram.csv" 2>/dev/null &
SAMPLER=$!
trap 'kill $SAMPLER 2>/dev/null' EXIT

# Page-cache pre-warm: seppia just released ~23 GiB RAM; pull the GGUF fully
# into cache so decode never faults weights from NVMe mid-measurement.
echo "[window] pre-warming page cache..."
cat "$MODEL" "$DRAFTER" > /dev/null 2>&1 || true

# llama-bench table parse: tgNNN row -> mean t/s
parse_bench() { sed -nE 's/.*tg[0-9]+ *\| *([0-9.]+) *±.*/\1/p' "$1" | awk '{s+=$1;n++} END {if(n) printf "%.2f", s/n}' ; }
# llama-cli compact line parse: Generation: N t/s
parse_cli() { grep -oE "Generation: [0-9.]+ t/s" "$1" | grep -oE "[0-9.]+" | tail -1; }

emit() { echo "$1: ${2:-FAILED} t/s" | tee -a "$OUT/summary.txt"; }

echo "[window] $(date -Is) matrix start (v2 replicate)" | tee "$OUT/summary.txt"

BENCH="llama.cpp/build/bin/llama-bench"
CLI="llama.cpp/build/bin/llama-cli"
MODEL=../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf
DRAFTER="$HOME/repo/sophia/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf"

# 1. plain (RESULTS.md baseline command; expect ~148-151 tg)
$BENCH -m "$MODEL" -p 8192 -n 512 -ngl 999 -t 8 -b 2048 -ub 512 -fa 1 \
  --load-mode mmap -r 5 --no-warmup > "$OUT/1_plain.log" 2>&1
emit "plain" "$(parse_bench "$OUT/1_plain.log")"

# 2. plain + multi-stream graph opt (window-11 measured +9.7%)
GGML_CUDA_GRAPH_OPT=1 $BENCH -m "$MODEL" -p 8192 -n 512 -ngl 999 -t 8 -b 2048 -ub 512 -fa 1 \
  --load-mode mmap -r 5 --no-warmup > "$OUT/2_plain_graphopt.log" 2>&1
emit "plain+graphopt" "$(parse_bench "$OUT/2_plain_graphopt.log")"

# 3. dflash2 (RESULTS.md exact command; expect ~218.7)
$CLI -m "$MODEL" -ngl 999 -t 8 -c 8192 -n 128 --temp 0 --seed 3407 \
  -p "Write a Python function to reverse a string." --single-turn --no-display-prompt \
  --spec-type draft-dflash2 --spec-draft-n-max 8 -md "$DRAFTER" -v \
  > "$OUT/3_dflash2.log" 2>&1
emit "dflash2" "$(parse_cli "$OUT/3_dflash2.log")"

# 4. dflash2 + graph opt (open question: does concurrency help the spec path?)
GGML_CUDA_GRAPH_OPT=1 $CLI -m "$MODEL" -ngl 999 -t 8 -c 8192 -n 128 --temp 0 --seed 3407 \
  -p "Write a Python function to reverse a string." --single-turn --no-display-prompt \
  --spec-type draft-dflash2 --spec-draft-n-max 8 -md "$DRAFTER" -v \
  > "$OUT/4_dflash2_graphopt.log" 2>&1
emit "dflash2+graphopt" "$(parse_cli "$OUT/4_dflash2_graphopt.log")"

echo "[window] $(date -Is) matrix done" | tee -a "$OUT/summary.txt"
echo "--- peak VRAM used (MiB) ---" | tee -a "$OUT/summary.txt"
awk -F'[ ,]' '{if($2>max)max=$2} END{print max}' "$OUT/vram.csv" | tee -a "$OUT/summary.txt"
cat "$OUT/summary.txt"
