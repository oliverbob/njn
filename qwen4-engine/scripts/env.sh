#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="$ROOT/llama.cpp/build/bin"
MODEL_IQ4="$ROOT/../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
MODEL_IQ3="$ROOT/../models/UD-IQ3_XXS/Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf"
DRAFTER="$ROOT/../models/DFlash2"
LOGDIR="$ROOT/logs"
RESDIR="$ROOT/results"
PROMPTDIR="$ROOT/prompts"
NGL=999
THREADS=8
SEED=3407
TEMP=0
TOKENS=512
WARMUP=1
RUNS=3
