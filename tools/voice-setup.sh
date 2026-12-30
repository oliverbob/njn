#!/usr/bin/env bash
# tools/voice-setup.sh — provision sophia's speech I/O.
#
# Speech-to-text (STT): installs the backend chosen in .env
# (SOPHIA_STT_BACKEND), or the one given on the command line:
#
#   whisper        OpenAI whisper CLI (PyTorch) — the historical default
#   ctranslate2    whisper-ctranslate2 — same CLI flags, CTranslate2
#                  runtime, ~4x faster on CPU (no GPU needed)
#   whisper-cpp    whisper.cpp built from source — fastest CPU inference
#
# Text-to-speech (TTS): provisions the NeuTTS Mini 1 server the web UI's
# voice call speaks through (tools/voice/tts-server.py).
#
# Usage:
#   ./tools/voice-setup.sh                  install the STT backend from .env
#   ./tools/voice-setup.sh stt [backend]   install a specific STT backend
#   ./tools/voice-setup.sh tts             provision NeuTTS Mini 1 + models
#   ./tools/voice-setup.sh status          show what is installed
#   ./tools/voice-setup.sh check <backend> exit 0 when that backend is ready
#
# ./run.sh voice forwards here. STT lands under
# ${SOPHIA_STT_DIR:-~/.local/share/sophia/stt} (venv, whisper.cpp build,
# pre-downloaded models); TTS stays inside tools/voice/. Nothing touches
# system directories, and re-running is cheap — every step skips when
# already done.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
STT_DIR="${SOPHIA_STT_DIR:-$HOME/.local/share/sophia/stt}"
VENV="$STT_DIR/venv"
WCPP_SRC="$STT_DIR/src/whisper.cpp"
MODELS="$STT_DIR/models"
VOICE_DIR="$ROOT/tools/voice"
TTS_PORT="${SOPHIA_TTS_PORT:-8199}"

# ── .env reading (grep-style: .env may hold secrets, never source it) ──────
env_val() { # env_val NAME [DEFAULT]
  local name="$1" def="${2-}" v=""
  if [ -f "$ROOT/.env" ]; then
    v="$(sed -n "s/^[[:space:]]*\(export[[:space:]]\{1,\}\)\{0,1\}${name}=//p" "$ROOT/.env" | tail -n1)"
    v="${v%$'\r'}"
    case "$v" in
      '"'*'"') v="${v:1:${#v}-2}" ;;
      "'"*"'") v="${v:1:${#v}-2}" ;;
    esac
  fi
  if [ -n "$v" ]; then printf '%s\n' "$v"; else printf '%s\n' "$def"; fi
}

MODEL="$(env_val SOPHIA_WHISPER_MODEL base)"
BACKEND_WANT="$(env_val SOPHIA_STT_BACKEND auto)"

# ── what is installed? ──────────────────────────────────────────────────────
find_bin() { # find_bin <backend> → prints the binary path; exit 1 if absent
  local p=""
  case "$1" in
    whisper)
      p="$(command -v whisper 2>/dev/null || true)"
      if [ -n "$p" ]; then printf '%s\n' "$p"; return 0; fi
      if [ -x "$VENV/bin/whisper" ]; then printf '%s\n' "$VENV/bin/whisper"; return 0; fi
      ;;
    ctranslate2)
      p="$(command -v whisper-ctranslate2 2>/dev/null || true)"
      if [ -n "$p" ]; then printf '%s\n' "$p"; return 0; fi
      if [ -x "$VENV/bin/whisper-ctranslate2" ]; then printf '%s\n' "$VENV/bin/whisper-ctranslate2"; return 0; fi
      ;;
    whisper-cpp)
      local b
      for b in whisper-cli whisper-cpp; do
        p="$(command -v "$b" 2>/dev/null || true)"
        if [ -n "$p" ]; then printf '%s\n' "$p"; return 0; fi
        if [ -x "$WCPP_SRC/build/bin/$b" ]; then printf '%s\n' "$WCPP_SRC/build/bin/$b"; return 0; fi
      done
      ;;
  esac
  return 1
}

ggml_model() { # SOPHIA_WHISPER_MODEL → whisper.cpp ggml model name
  local m="$1"
  if [ "$m" = "turbo" ]; then printf 'large-v3-turbo\n'; else printf '%s\n' "$m"; fi
}

check_backend() { # exit 0 only when the backend binary AND its model are ready
  local b="$1"
  find_bin "$b" >/dev/null 2>&1 || return 1
  case "$b" in
    whisper-cpp)
      [ -f "$MODELS/whisper-cpp/ggml-$(ggml_model "$MODEL").bin" ] || return 1
      ;;
    ctranslate2)
      [ -f "$MODELS/ctranslate2/$MODEL/model.bin" ] || return 1
      ;;
  esac
  return 0
}

# ── installers ──────────────────────────────────────────────────────────────
venv_up() {
  if [ -x "$VENV/bin/python" ]; then return 0; fi
  mkdir -p "$STT_DIR"
  if command -v uv >/dev/null 2>&1; then
    uv venv --python 3.12 "$VENV" 2>/dev/null || uv venv "$VENV"
  else
    python3 -m venv "$VENV"
  fi
}

py_install() { # py_install pkg... → into $VENV
  if command -v uv >/dev/null 2>&1; then
    uv pip install --python "$VENV/bin/python" "$@"
  else
    "$VENV/bin/pip" install "$@"
  fi
}

install_whisper() {
  if command -v whisper >/dev/null 2>&1; then
    echo "[voice-setup] whisper already on PATH: $(command -v whisper)"
  else
    venv_up
    if ! "$VENV/bin/python" -c "import whisper" 2>/dev/null; then
      echo "[voice-setup] installing openai-whisper (CPU-only torch)"
      if command -v uv >/dev/null 2>&1; then
        uv pip install --python "$VENV/bin/python" torch --index-url https://download.pytorch.org/whl/cpu
        uv pip install --python "$VENV/bin/python" openai-whisper
      else
        "$VENV/bin/pip" install torch --index-url https://download.pytorch.org/whl/cpu
        "$VENV/bin/pip" install openai-whisper
      fi
    fi
    # Pre-fetch the weights so the first utterance never waits on a download.
    echo "[voice-setup] pre-fetching whisper '$MODEL' weights (~140 MB for base)"
    "$VENV/bin/python" -c "import whisper; whisper.load_model('$MODEL')"
  fi
  echo "[voice-setup] whisper ready: $(command -v whisper || echo "$VENV/bin/whisper")"
}

install_ctranslate2() {
  venv_up
  if ! "$VENV/bin/python" -c "import whisper_ctranslate2" 2>/dev/null; then
    echo "[voice-setup] installing whisper-ctranslate2"
    py_install whisper-ctranslate2 huggingface_hub
  fi
  local dir="$MODELS/ctranslate2/$MODEL"
  if [ ! -f "$dir/model.bin" ]; then
    echo "[voice-setup] downloading CTranslate2 model '$MODEL'"
    mkdir -p "$dir"
    "$VENV/bin/python" -c "
from faster_whisper import download_model
download_model('$MODEL', output_dir='$dir')
"
  fi
  echo "[voice-setup] ctranslate2 ready: $VENV/bin/whisper-ctranslate2 (model: $MODEL)"
}

install_whisper_cpp() {
  mkdir -p "$STT_DIR/src"
  if [ ! -d "$WCPP_SRC/.git" ]; then
    echo "[voice-setup] cloning whisper.cpp"
    git clone --depth 1 https://github.com/ggml-org/whisper.cpp "$WCPP_SRC"
  fi
  # GPU offload when the CUDA toolkit is present: a GGML_CUDA=ON build uses
  # the GPU at run time. The stamp records that the existing build has it, so
  # a CPU-only build gets rebuilt once when the toolkit shows up.
  local cuda=()
  local stamp="$WCPP_SRC/build/.cuda-stamp"
  if command -v nvcc >/dev/null 2>&1; then
    cuda=(-DGGML_CUDA=ON)
  fi
  if [ ! -x "$WCPP_SRC/build/bin/whisper-cli" ] \
     || { [ "${#cuda[@]}" -gt 0 ] && [ ! -f "$WCPP_SRC/build/.cuda-stamp" ]; }; then
    echo "[voice-setup] building whisper.cpp (a few minutes, once)${cuda:+ with GPU offload}"
    cmake -S "$WCPP_SRC" -B "$WCPP_SRC/build" \
      -DCMAKE_BUILD_TYPE=Release -DWHISPER_BUILD_TESTS=OFF "${cuda[@]}"
    cmake --build "$WCPP_SRC/build" -j "$(nproc)" --target whisper-cli \
      || cmake --build "$WCPP_SRC/build" -j "$(nproc)"
    [ "${#cuda[@]}" -gt 0 ] && touch "$WCPP_SRC/build/.cuda-stamp"
  fi
  local m; m="$(ggml_model "$MODEL")"
  mkdir -p "$MODELS/whisper-cpp"
  if [ ! -f "$MODELS/whisper-cpp/ggml-$m.bin" ]; then
    echo "[voice-setup] downloading ggml model '$m'"
    bash "$WCPP_SRC/models/download-ggml-model.sh" "$m" "$MODELS/whisper-cpp"
  fi
  echo "[voice-setup] whisper-cpp ready: $WCPP_SRC/build/bin/whisper-cli (model: ggml-$m.bin)"
}

install_tts() {
  local venv="$VOICE_DIR/.venv"
  if [ ! -x "$venv/bin/python" ]; then
    echo "[voice-setup] tts: creating tools/voice/.venv"
    mkdir -p "$VOICE_DIR"
    if command -v uv >/dev/null 2>&1; then
      uv venv --python 3.12 "$venv" 2>/dev/null || uv venv "$venv"
    else
      python3 -m venv "$venv"
    fi
  fi
  if ! "$venv/bin/python" -c "import neutts" 2>/dev/null; then
    echo "[voice-setup] tts: installing neutts (NeuTTS Mini 1)"
    if command -v uv >/dev/null 2>&1; then
      uv pip install --python "$venv/bin/python" neutts
    else
      "$venv/bin/pip" install neutts
    fi
  fi
  # The model files live in tools/voice/models/neutts/ (backbone + decoder,
  # ~80 MB together). The Hugging Face repo is gated: the account behind the
  # token must have accepted the terms on the model page first.
  local dir="$VOICE_DIR/models/neutts"
  mkdir -p "$dir"
  local token="${HF_TOKEN:-}"
  if [ -z "$token" ] && [ -s "$HOME/.cache/huggingface/token" ]; then
    token="$(tr -d '[:space:]' < "$HOME/.cache/huggingface/token")"
  fi
  local f
  for f in neutts-backbone-q8_0.gguf neutts-decoder-q8_0.gguf; do
    if [ -s "$dir/$f" ]; then
      continue
    fi
    if [ -z "$token" ]; then
      echo "[voice-setup] tts: NeuTTS Mini 1 is a gated download."
      echo "  1. Accept the terms: https://huggingface.co/neuphonic/neutts-mini-1"
      echo "  2. Then either run 'hf auth login', or set HF_TOKEN to a read"
      echo "     token (https://huggingface.co/settings/tokens) and re-run"
      echo "     './run.sh voice tts'."
      exit 1
    fi
    mkdir -p "$dir"
    echo "[voice-setup] tts: downloading $f"
    curl -fL --retry 3 -H "Authorization: Bearer $token" \
      -o "$dir/$f.part" \
      "https://huggingface.co/neuphonic/neutts-mini-1/resolve/main/$f"
    mv "$dir/$f.part" "$dir/$f"
  done
  echo "[voice-setup] tts ready. Serve it with:"
  echo "    $venv/bin/python $VOICE_DIR/tts-server.py    # 127.0.0.1:$TTS_PORT"
  echo "  (./run.sh starts it automatically when SOPHIA_VOICE=1)"
}

# ── status ──────────────────────────────────────────────────────────────────
status() {
  echo "STT backend (.env SOPHIA_STT_BACKEND): $BACKEND_WANT    model: $MODEL"
  local b p
  for b in whisper ctranslate2 whisper-cpp; do
    if p="$(find_bin "$b" 2>/dev/null)"; then
      echo "  $b: installed ($p)"
    else
      echo "  $b: not installed"
    fi
  done
  if [ -f "$MODELS/whisper-cpp/ggml-$(ggml_model "$MODEL").bin" ]; then
    echo "  whisper-cpp model ggml-$(ggml_model "$MODEL").bin: present"
  fi
  if [ -f "$MODELS/ctranslate2/$MODEL/model.bin" ]; then
    echo "  ctranslate2 model '$MODEL': present"
  fi
  if [ -x "$VOICE_DIR/.venv/bin/python" ] && [ -f "$VOICE_DIR/models/neutts/neutts-backbone-q8_0.gguf" ]; then
    echo "TTS (NeuTTS Mini 1): provisioned"
  else
    echo "TTS (NeuTTS Mini 1): not provisioned (./run.sh voice tts)"
  fi
  if curl -s -m 2 "http://127.0.0.1:$TTS_PORT/health" >/dev/null 2>&1; then
    echo "TTS server: running on :$TTS_PORT"
  else
    echo "TTS server: not running"
  fi
}

# ── dispatch ────────────────────────────────────────────────────────────────
cmd="${1:-stt}"
case "$cmd" in
  status)
    status
    exit 0
    ;;
  check)
    check_backend "${2:-$BACKEND_WANT}" && exit 0 || exit 1
    ;;
  tts)
    install_tts
    exit 0
    ;;
  stt)
    backend="${2:-$BACKEND_WANT}"
    ;;
  whisper|ctranslate2|ct2|whisper-cpp|cpp)
    backend="$cmd"
    ;;
  auto)
    echo "[voice-setup] SOPHIA_STT_BACKEND=auto — nothing to install;"
    echo "              sophia probes whisper → ctranslate2 → whisper-cpp at runtime."
    exit 0
    ;;
  -h|--help|help)
    sed -n '2,30p' "${BASH_SOURCE[0]}"
    exit 0
    ;;
  *)
    echo "usage: voice-setup.sh [stt [backend]|tts|status|check <backend>]" >&2
    exit 2
    ;;
esac

case "$backend" in
  ct2) backend="ctranslate2" ;;
  cpp) backend="whisper-cpp" ;;
esac

case "$backend" in
  whisper) install_whisper ;;
  ctranslate2) install_ctranslate2 ;;
  whisper-cpp) install_whisper_cpp ;;
  auto|"")
    echo "[voice-setup] SOPHIA_STT_BACKEND=auto — nothing to install;"
    echo "              sophia probes whisper → ctranslate2 → whisper-cpp at runtime."
    ;;
  *)
    echo "unknown backend: $backend (whisper | ctranslate2 | whisper-cpp)" >&2
    exit 2
    ;;
esac

if [ "$backend" != "auto" ] && [ -n "$backend" ]; then
  echo "[voice-setup] done. Put SOPHIA_STT_BACKEND=$backend in .env to use it, then restart sophia."
fi
