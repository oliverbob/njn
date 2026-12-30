#!/usr/bin/env bash
# run.sh — free the 4090 from strata and serve Qwen4-35B-A3B.
#
# This is sophia's run.sh; the only change is the engine underneath: the
# model is loaded by qwen4-engine (our llama.cpp-based engine, served via
# qwen4-engine/scripts/fullvram_serve.sh) instead of the reference engine. Everything else
# — clients, CLI installers, harness fallback — is unchanged.
#
# Tweak the settings below (or override via environment, e.g. `DRAFTER=mtp ./run.sh`),
# then run:  ./run.sh            start (default; foreground)
#           ./run.sh stats      start with quant_stats instrumentation (see below)
#           ./run.sh stop       gracefully stop the server
#           ./run.sh restart    stop if running, then start again
#           ./run.sh install    provision this machine (build + install the Rust
#                               clients; works with or without a GPU)
#           ./run.sh voice      provision speech I/O: installs the STT backend
#                               named in .env (SOPHIA_STT_BACKEND), `voice tts`
#                               provisions the NeuTTS Mini 1 server (docs/voice.md)
#           ./run.sh autostart  install sophia as a service that survives reboot
#                               (systemd; `autostart status` / `autostart off`)
#
# Runs on any machine, with or without a GPU: without an NVIDIA GPU (or without
# local weights) run.sh falls back to harness mode — sophia-harness serves the
# sophia web UI + /v1/agent on $PORT and proxies OpenAI traffic to
# HARNESS_UPSTREAM (default: a local Ollama at 127.0.0.1:11434/v1).
#
# First run on a fresh machine auto-provisions: if the Rust clients are
# missing it builds them, and bootstraps rustup when no Rust toolchain
# exists (--no-install / SOPHIA_AUTOINSTALL=0 opts out; './run.sh install'
# remains as the explicit path).
#
# NOTE: chat sessions served by the previous run may be lost on restart.
set -uo pipefail
cd "$(dirname "$0")"
ROOT="$PWD"
ENG="$ROOT/qwen4-engine"
SERVE="$ENG/scripts/fullvram_serve.sh"

# .env — LIVE=true switches the harness into sandboxed serving mode: every
# user must log in, each gets a private production container (their Cloud
# drive), Local stays owner-only behind LOCAL_KEY. Sourced here so this
# script, the harness binary and sandboxd all see the same knobs.
if [ -f "$ROOT/.env" ]; then
  set -a
  . "$ROOT/.env"
  set +a
fi

# NVIDIA GPU present (driver tool installed AND working)? Everything CUDA below
# gates on this; machines without one take the harness-mode path.
have_nvidia() { command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; }

# Owner lock for the one GPU engine. While this PID is alive, the seppia
# keepalive watchdog must not respawn a competing engine during the
# stop -> load handoff. run.sh execs seppia_run.sh -> engine, so $$ stays
# alive for the lifetime of the engine and the lock self-clears on exit.
SEPPIA_OWNER_LOCK="${SEPPIA_OWNER_LOCK:-/tmp/seppia_engine.owner}"

# PIDs listening on a TCP port across ss/lsof/fuser (Linux + macOS; returns
# nothing when no tool is available or the port is free).
port_pids() {
  local port="$1" pids=""
  if command -v ss >/dev/null 2>&1; then
    pids=$(ss -ltnp "sport = :$port" 2>/dev/null | grep -oE 'pid=[0-9]+' | cut -d= -f2)
  fi
  if [ -z "$pids" ] && command -v lsof >/dev/null 2>&1; then
    pids=$(lsof -tiTCP:"$port" -sTCP:LISTEN 2>/dev/null)
  fi
  if [ -z "$pids" ] && command -v fuser >/dev/null 2>&1; then
    pids=$(fuser "$port"/tcp 2>/dev/null | tr -s ' \t' '\n')
  fi
  printf '%s\n' $pids | grep -E '^[0-9]+$' | sort -u
}

# pid alive = exists AND is not a zombie: a corpse pending reap answers
# kill -0 too, which would make a dead child look healthy forever.
pid_alive() {
  local p="$1" s
  [ -n "$p" ] || return 1
  kill -0 "$p" 2>/dev/null || return 1
  local st
  st=$(ps -o stat= -p "$p" 2>/dev/null | tr -d ' ')
  [ -n "$st" ] && [ "${st#Z}" = "$st" ]
}

# seppia engine processes targeting $PORT, even ones still loading and not yet
# listening (the keepalive watchdog can spawn one during a stop/start gap).
seppia_engine_pids() {
  local port="$1" p cmd out=""
  command -v pgrep >/dev/null 2>&1 || return 0
  for p in $(pgrep -f 'seppia serve' 2>/dev/null || true); do
    [ "$p" = "$$" ] && continue
    cmd=$(tr '\0' ' ' <"/proc/$p/cmdline" 2>/dev/null || true)
    case "$cmd" in
      *"--port $port"*|*"--port=$port"*) out="$out $p" ;;
    esac
  done
  printf '%s\n' $out | grep -E '^[0-9]+$' | sort -u
}

stop_ref_server() {
  local pids orig_pids p alive still
  pids=$( { port_pids "$PORT"; seppia_engine_pids "$PORT"; } | grep -E '^[0-9]+$' | sort -u )
  if [ -z "$pids" ]; then
    echo "[run] reference server is not running (nothing listening on :${PORT})"
    return 0
  fi
  echo "[run] stopping reference server (SIGTERM)..."
  orig_pids="$pids"
  for p in $orig_pids; do kill -TERM "$p" 2>/dev/null; done
  for _ in $(seq 1 15); do
    still=""
    for p in $orig_pids; do pid_alive "$p" && still="$still $p"; done
    [ -z "$still" ] && break
    sleep 1
  done
  if [ -n "$still" ]; then
    echo "[run] SIGTERM ignored after 15s, sending SIGKILL"
    for p in $still; do kill -KILL "$p" 2>/dev/null; done
  fi
  # Wait for the process(es) to actually exit: the socket can close before
  # destructors finish freeing VRAM and pinned host RAM.
  for _ in $(seq 1 20); do
    still=""
    for p in $orig_pids; do pid_alive "$p" && still="$still $p"; done
    [ -z "$still" ] && break
    sleep 0.5
  done
  if [ -n "$still" ]; then
    echo "[run] old engine still alive after SIGKILL:$still" >&2
    return 1
  fi
  if [ -n "$(port_pids "$PORT")" ]; then
    echo "[run] ERROR: reference server is still listening on :${PORT}" >&2
    return 1
  fi
  if have_nvidia; then
    echo "[run] reference server stopped; VRAM now $(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1) MiB used"
  else
    echo "[run] reference server stopped"
  fi
}

# Engine port: :8003 (seppia serves API + web UI there). The exposed UI is
# the harness on :2020; :8003 stays loopback-internal. Set BEFORE dispatch
# so `./run.sh stop` targets the same port the engine binds.
PORT="${PORT:-8003}"
export PORT

# --seppia: run the vendored seppia engine (engines/seppia) via seppia_run.sh
# instead of the qwen4-engine path, on the same $PORT as the default path.
# --proxy N: put the Rust harness proxy in front of the engine, exposed on
# 0.0.0.0:N and forwarding OpenAI traffic to 127.0.0.1:$PORT/v1.
# Composable with start/stats/restart.
SEPPA_MODE=0
PROXY_PORT=""
WITH_RUSTUP=0
AUTOSTART_FLAG=0
MODEL_SPEC=""
while [ $# -gt 0 ]; do
  case "$1" in
    --seppia) SEPPA_MODE=1; shift ;;
    --proxy)
      [ -n "${2:-}" ] || { echo "run.sh: --proxy needs a port" >&2; exit 2; }
      PROXY_PORT="$2"; shift 2 ;;
    --proxy=*) PROXY_PORT="${1#--proxy=}"; shift ;;
    --model)
      [ -n "${2:-}" ] || { echo "run.sh: --model needs a model name or path" >&2; exit 2; }
      MODEL_SPEC="$2"; shift 2 ;;
    --model=*) MODEL_SPEC="${1#--model=}"; shift ;;
    --with-rustup|--rust) WITH_RUSTUP=1; shift ;;
    --no-install) SOPHIA_AUTOINSTALL=0; export SOPHIA_AUTOINSTALL; shift ;;
    --autostart) AUTOSTART_FLAG=1; shift ;;
    --sophia) echo "run.sh: '--sophia' is not a flag; did you mean --seppia?" >&2; exit 2 ;;
    --*) echo "run.sh: unknown flag '$1' (try --seppia, --model NAME, --proxy N, --autostart, --with-rustup)" >&2; exit 2 ;;
    *) break ;;
  esac
done

# --seppia serves on the same $PORT as the qwen4-engine path, so free the port
# first: the reference server or a previous run may still hold it.
start_seppia() {
    if ! have_nvidia; then
        echo "[run] ERROR: --seppia needs an NVIDIA GPU (CUDA engine); none detected on this machine" >&2
        exit 1
    fi
    # Claim the engine before stopping the old one, so the keepalive watchdog
    # cannot respawn a competing copy while the new engine is loading.
    printf '%s\n' "$$" > "$SEPPIA_OWNER_LOCK" 2>/dev/null || true
    stop_ref_server || exit 1
    SEPPIA_PORT="${SEPPIA_PORT:-$PORT}"
    export SEPPIA_PORT
    start_proxy
    # LIVE mode needs its sandbox allocator (per-user production containers)
    # up before the agent can run tools — same as the harness-mode path.
    ensure_sandboxd
    exec "$ROOT/seppia_run.sh"
}

# --proxy companion: background the Rust harness proxy in front of the engine
# (0.0.0.0:$PROXY_PORT -> 127.0.0.1:$PORT/v1). pid lands in logs/proxy.pid so
# stop/restart can tear it down; the engine itself stays the foreground process.
start_proxy() {
    [ -n "$PROXY_PORT" ] || return 0
    # idempotent: a harness already on the proxy port stays (the --model
    # rewire kills it explicitly before calling start_proxy)
    if [ -n "$(port_pids "$PROXY_PORT")" ]; then
        echo "[run] proxy: :$PROXY_PORT already served — leaving it alone"
        return 0
    fi
    local hb
    hb="$(command -v sophia-harness 2>/dev/null || true)"
    [ -n "$hb" ] || hb="$HOME/.local/bin/sophia-harness"
    [ -x "$hb" ] || hb="rust/target/release/sophia-harness"
    if [ ! -x "$hb" ]; then
        echo "[run] WARNING: --proxy $PROXY_PORT requested but sophia-harness is not built; skipping" >&2
        return 0
    fi
    # Private product config (public domains, wallet URLs) lives outside the
    # repo in .overlay/env.sh; the tracked tree carries neutral defaults.
    if [ -f "$ROOT/.overlay/env.sh" ]; then . "$ROOT/.overlay/env.sh"; fi
    export SOPHIA_PUBLIC_DOMAINS="${SOPHIA_PUBLIC_DOMAINS:-}"
    export SOPHIA_EMBED_ORIGINS="${SOPHIA_EMBED_ORIGINS:-}"
    export SOPHIA_WALLET_VERIFY_URL="${SOPHIA_WALLET_VERIFY_URL:-}"
    mkdir -p logs
    # Point the harness at the resident STT server so turns transcribe over
    # HTTP instead of cold-spawning the CLI; a dead server falls back safely.
    export SOPHIA_WHISPER_SERVER="${SOPHIA_WHISPER_SERVER:-http://127.0.0.1:${SOPHIA_WHISPER_PORT:-8290}}"
    local extra=()
    [ -n "${HARNESS_MODEL:-}" ] && extra=(--model "$HARNESS_MODEL")
    nohup "$hb" --host 0.0.0.0 --port "$PROXY_PORT" \
        --upstream "http://127.0.0.1:${PORT}/v1" ${extra[@]+"${extra[@]}"} \
        > "logs/proxy.$PROXY_PORT.log" 2>&1 &
    echo $! > logs/proxy.pid
    echo "[run] proxy: 0.0.0.0:$PROXY_PORT -> 127.0.0.1:$PORT (logs/proxy.$PROXY_PORT.log, pid $(cat logs/proxy.pid))"
    sleep 1
    if ! (exec 3<>"/dev/tcp/127.0.0.1/$PROXY_PORT") 2>/dev/null; then
        echo "[run] ERROR: proxy on :$PROXY_PORT did not come up; log tail:" >&2
        tail -5 "logs/proxy.$PROXY_PORT.log" >&2
    fi
}
stop_proxy() {
    if [ -f logs/proxy.pid ]; then
        kill "$(cat logs/proxy.pid)" 2>/dev/null || true
        rm -f logs/proxy.pid
    fi
}

# LIVE mode: keep the sandbox allocator (per-user production containers) up.
# It validates session tokens against the harness on $PORT, so start it only
# where the harness serves (harness mode), and point it there explicitly.
ensure_sandboxd() {
    [ "${LIVE:-}" = "true" ] || return 0
    command -v python3 >/dev/null 2>&1 || {
        echo "[run] LIVE=true but python3 is missing — sandboxd not started" >&2
        return 0
    }
    ensure_dockerd
    ensure_local_container
    # One supervisor loop keeps docker + sandboxd converged — after a reboot,
    # after a crash, whenever the stack starts (tools/sandboxd_keepalive.sh).
    if [ -f drive/sandboxd-keepalive.pid ] && pid_alive "$(cat drive/sandboxd-keepalive.pid)"; then
        return 0
    fi
    mkdir -p drive
    # session tokens are issued/verified by the RUST HARNESS (--proxy port),
    # not by the engine on $PORT — fall back to $PORT only without a proxy
    SOPHIA_AUTH_URL="${SOPHIA_AUTH_URL:-http://127.0.0.1:${PROXY_PORT:-$PORT}}" \
        nohup bash "$ROOT/tools/sandboxd_keepalive.sh" loop >> "$ROOT/drive/sandboxd-keepalive.log" 2>&1 &
    echo $! > drive/sandboxd-keepalive.pid
    echo "[run] sandbox keepalive: per-user production sandboxes on :${SANDBOX_PORT:-8091} (pid $(cat drive/sandboxd-keepalive.pid), log drive/sandboxd-keepalive.log)"
}

# LIVE mode: the production docker daemon must be up before sandboxd can
# allocate containers. boot.sh is mount-aware (data drive first, so dockerd
# never lands on the boot disk) and idempotent. Containers are created with
# --restart unless-stopped, so they survive daemon and machine restarts.
ensure_dockerd() {
    [ "${LIVE:-}" = "true" ] || return 0
    local sock="$ROOT/drive/docker/runtime/production/docker.sock"
    if [ -S "$sock" ] && DOCKER_HOST="unix://$sock" "$ROOT/drive/docker/bin/docker" info >/dev/null 2>&1; then
        return 0
    fi
    echo "[run] production docker daemon down — starting via drive/docker/boot.sh"
    "$ROOT/drive/docker/boot.sh" production \
        || echo "[run] WARNING: dockerd did not come up; sandbox ops will fail" >&2
}

# The Local drive is backed by one dedicated `ubuntu` container (the owner's
# box): its rootfs is what the Local tab browses, and the repo's drive/local
# is bind-mounted inside it as /workspace so host and container share that
# tree. Created idempotently — a fresh install boots with the Local drive
# already backed. sandboxd falls back to the plain directory when the
# container is not running.
docker_prod() {
    DOCKER_HOST="unix://$ROOT/drive/docker/runtime/production/docker.sock" \
        "$ROOT/drive/docker/bin/docker" "$@"
}

ensure_local_container() {
    local sock="$ROOT/drive/docker/runtime/production/docker.sock"
    if [ ! -S "$sock" ]; then
        echo "[run] local ubuntu container: production docker daemon down — skipping" >&2
        return 0
    fi
    if ! docker_prod inspect ubuntu >/dev/null 2>&1; then
        if ! docker_prod image inspect ubuntu:24.04 >/dev/null 2>&1; then
            docker_prod pull ubuntu:24.04 >/dev/null 2>&1 || {
                echo "[run] WARNING: ubuntu:24.04 pull failed; local container not created" >&2
                return 0
            }
        fi
        if docker_prod run -d --name ubuntu --restart unless-stopped \
                -v "$ROOT/drive/local:/workspace" ubuntu:24.04 sleep infinity >/dev/null; then
            echo "[run] local container: ubuntu created (drive/local -> /workspace)"
        else
            echo "[run] WARNING: could not create the ubuntu local container" >&2
        fi
        return 0
    fi
    if [ "$(docker_prod inspect -f '{{.State.Running}}' ubuntu 2>/dev/null)" != "true" ]; then
        docker_prod start ubuntu >/dev/null 2>&1 && echo "[run] local container: ubuntu started"
    fi
}

# `run.sh stop` — self-contained: tear down the proxy and whatever serves the
# public port (engine, agentd, or harness). Does not depend on the engine tree
# being present, so it works on client-only machines too.
stop_stack() {
    stop_proxy
    # stop the supervisor first, or it just respawns what we kill below
    if [ -f drive/sandboxd-keepalive.pid ]; then
        kill "$(cat drive/sandboxd-keepalive.pid)" 2>/dev/null || true
        rm -f drive/sandboxd-keepalive.pid
    fi
    if [ "${LIVE:-}" = "true" ] && [ -f drive/sandboxd.pid ]; then
        kill "$(cat drive/sandboxd.pid)" 2>/dev/null || true
        rm -f drive/sandboxd.pid
        echo "[run] sandboxd stopped"
    fi
    local pids p
    pids=$(port_pids "$PORT")
    # also the engine's internal backend port when the full GPU stack is up,
    # and the vision sidecar port when one was paired with the main model
    pids="$pids $(port_pids "${BACKEND_PORT:-8082}") $(port_pids "${SIDECAR_PORT:-8084}")"
    pids=$(printf '%s\n' $pids | grep -E '^[0-9]+$' | sort -u)
    if [ -z "$pids" ]; then
        echo "[run] nothing listening on :${PORT}"
        return 0
    fi
    for p in $pids; do
        echo "[run] stopping pid $p ($(ps -o comm= -p "$p" 2>/dev/null || echo '?'))"
        kill "$p" 2>/dev/null || true
    done
    sleep 2
    for p in $pids; do
        kill -0 "$p" 2>/dev/null && { echo "[run] force killing $p"; kill -9 "$p" 2>/dev/null || true; }
    done
    echo "[run] :${PORT} is free"
}

# `run.sh install` — provision this machine for harness/web use. No GPU or model
# weights required: builds the Rust clients (sophia-rs + sophia-harness) and
# installs them into ~/.local/bin. With --with-rustup (or
# SOPHIA_INSTALL_RUSTUP=1) bootstraps the Rust toolchain itself when cargo is
# missing, so a bare machine can go from clone to running web UI in one command.
install_cmd() {
    echo "[install] provisioning sophia clients (no GPU needed)"
    command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"
    if ! command -v cargo >/dev/null 2>&1; then
        if [ "$WITH_RUSTUP" = 1 ] || [ "${SOPHIA_INSTALL_RUSTUP:-0}" = 1 ]; then
            echo "[install] cargo not found — installing Rust via rustup (minimal profile)"
            curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal || {
                echo "[install] ERROR: rustup install failed" >&2
                return 1
            }
            export PATH="$HOME/.cargo/bin:$PATH"
        else
            echo "[install] ERROR: no Rust toolchain (cargo) found." >&2
            echo "[install]   re-run with --with-rustup to auto-install it, or install manually:" >&2
            echo "[install]     curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh" >&2
            return 1
        fi
    fi
    echo "[install] building sophia-rs + sophia-harness + sophia-browserd + sophia-blender (release)..."
    (cd rust && cargo build --release -p sophia-cli -p sophia-harness -p sophia-browserd -p sophia-blender) || {
        echo "[install] ERROR: cargo build failed" >&2
        return 1
    }
    mkdir -p "$HOME/.local/bin"
    cp -f rust/target/release/sophia-rs rust/target/release/sophia-harness rust/target/release/sophia-browserd rust/target/release/sophia-blender "$HOME/.local/bin/"
    if [ -f "$ROOT/tools/sophia" ]; then
      ln -sf "$ROOT/tools/sophia" "$HOME/.local/bin/sophia"
      # aliases: njn (package/download management) + njn-sophia — same
      # dispatcher, three names (sophia / njn-sophia / njn)
      for a in njn njn-sophia; do
        [ -f "$ROOT/tools/$a" ] && ln -sf "$ROOT/tools/$a" "$HOME/.local/bin/$a"
      done
    fi
    # the api-keys database belongs to the harness: provision it here so it
    # exists right after install (the harness also creates it on first use).
    if command -v python3 >/dev/null 2>&1 && [ -f "$ROOT/tools/apikey.py" ]; then
        if python3 "$ROOT/tools/apikey.py" init >/dev/null 2>&1; then
            echo "[install] api-keys database ready: ~/.config/sophia/api-keys.db (harness-owned, never tracked)"
        else
            echo "[install] NOTE: api-keys database not provisioned — the harness creates it on first use"
        fi
    fi
    if [ -w /usr/local/bin ] && [ ! -e /usr/local/bin/sophia-rs ]; then
        ln -s "$HOME/.local/bin/sophia-rs" /usr/local/bin/sophia-rs 2>/dev/null || true
        ln -s "$HOME/.local/bin/sophia-harness" /usr/local/bin/sophia-harness 2>/dev/null || true
    fi
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) ;;
        *)
            # Terminal tabs are NON-LOGIN shells: they read ~/.bashrc /
            # ~/.zshrc, never ~/.profile — so without this, 'sophia' is
            # invisible in a normal terminal even though it is installed.
            # Append a guarded, idempotent block to the user's shell rc.
            rc=""
            case "${SHELL:-}" in
                *zsh) rc="$HOME/.zshrc" ;;
                *)    rc="$HOME/.bashrc" ;;
            esac
            if ! grep -qF 'sophia: ensure ~/.local/bin' "$rc" 2>/dev/null; then
                {
                    echo ''
                    echo '# sophia: ensure ~/.local/bin is on PATH (non-login shells skip ~/.profile)'
                    echo 'case ":$PATH:" in'
                    echo '  *":$HOME/.local/bin:"*) ;;'
                    echo '  *) PATH="$HOME/.local/bin:$PATH"; export PATH ;;'
                    echo 'esac'
                } >> "$rc" 2>/dev/null \
                    && echo "[install] added ~/.local/bin to PATH in ~/${rc##*/} — open a NEW terminal (or: source ~/${rc##*/})"
            fi
            ;;
    esac
    if command -v python3 >/dev/null 2>&1; then
        echo "[install] python3 found (agentd gateway available for GPU-mode serving)"
    else
        echo "[install] NOTE: no python3 — harness mode does not need it; agentd (GPU mode) does"
    fi
    if [ -f web/index.html ]; then
        echo "[install] web UI found at web/index.html"
    else
        echo "[install] WARNING: web/index.html missing — harness will start without a UI" >&2
    fi
    echo "[install] done. Start with: ./run.sh   then open http://127.0.0.1:${PORT}/"
    echo "[install] harness proxies to: \${HARNESS_UPSTREAM:-http://127.0.0.1:11434/v1} (override to point at any OpenAI-compatible server)"
}

# Ensure the Rust client (sophia-rs) and the Rust harness proxy are built and
# installed so the Rust track is available from a shell after this script
# runs. The C++ client is retired: rust/ is the only implementation.
# First run on a fresh machine auto-provisions: bootstraps rustup when no
# Rust toolchain exists (opt out: --no-install / SOPHIA_AUTOINSTALL=0), then
# builds and installs both binaries into ~/.local/bin.
ensure_rust_cli() {
  # the `sophia` command: TUI launcher, installed even when the binaries
  # already exist (it lives in the repo; ~/.local/bin/sophia symlinks it).
  # Aliases njn + njn-sophia point at the same dispatcher.
  if [ -f "$ROOT/tools/sophia" ]; then
    mkdir -p "$HOME/.local/bin"
    ln -sf "$ROOT/tools/sophia" "$HOME/.local/bin/sophia"
    for a in njn njn-sophia; do
      [ -f "$ROOT/tools/$a" ] && ln -sf "$ROOT/tools/$a" "$HOME/.local/bin/$a"
    done
  fi
  if command -v sophia-rs >/dev/null 2>&1 && command -v sophia-harness >/dev/null 2>&1 && command -v sophia-browserd >/dev/null 2>&1; then
    return 0
  fi
  command -v cargo >/dev/null 2>&1 || export PATH="$HOME/.cargo/bin:$PATH"
  if ! command -v cargo >/dev/null 2>&1; then
    if [ "${SOPHIA_AUTOINSTALL:-1}" != 1 ]; then
      echo "[run] NOTE: cargo not found — skipping Rust client install (--no-install set)"
      return 0
    fi
    if ! command -v curl >/dev/null 2>&1; then
      echo "[run] WARNING: cargo not found and curl missing — cannot bootstrap rustup; skipping Rust client install" >&2
      return 0
    fi
    echo "[run] first run: no Rust toolchain found — installing rustup (minimal profile)..."
    if ! curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --default-toolchain stable; then
      echo "[run] WARNING: rustup bootstrap failed — skipping Rust client install" >&2
      return 0
    fi
    export PATH="$HOME/.cargo/bin:$PATH"
  fi
  echo "[run] building Rust clients (first build can take a few minutes)..."
  if ! (cd rust && cargo build --release -p sophia-cli -p sophia-harness -p sophia-browserd); then
    echo "[run] ERROR: Rust client build failed — refusing to run a stale binary" >&2
    exit 1
  fi
  mkdir -p "$HOME/.local/bin"
  cp -f rust/target/release/sophia-rs "$HOME/.local/bin/sophia-rs"
  cp -f rust/target/release/sophia-harness "$HOME/.local/bin/sophia-harness"
  cp -f rust/target/release/sophia-browserd "$HOME/.local/bin/sophia-browserd"
  if [ -w /usr/local/bin ] && [ ! -e /usr/local/bin/sophia-rs ]; then
    ln -s "$HOME/.local/bin/sophia-rs" /usr/local/bin/sophia-rs 2>/dev/null
  fi
  echo "[run] installed sophia-rs + sophia-harness + sophia-browserd (Rust clients) into ~/.local/bin"
}

# Voice I/O provisioning (tools/voice-setup.sh, docs/voice.md):
#   * an STT backend named in .env that is not installed yet gets installed
#     once, here — the "pick it in .env and it downloads for you" path;
#     SOPHIA_AUTOINSTALL=0 opts out (same knob as the Rust clients);
#   * with SOPHIA_VOICE=1 the NeuTTS Mini 1 server is started when it is down.
ensure_voice() {
  local be="${SOPHIA_STT_BACKEND:-auto}"
  case "$be" in
    ""|auto) ;;
    *)
      if ! bash "$ROOT/tools/voice-setup.sh" check "$be" >/dev/null 2>&1; then
        echo "[run] SOPHIA_STT_BACKEND=$be is not installed yet — running tools/voice-setup.sh (once)"
        bash "$ROOT/tools/voice-setup.sh" stt "$be" \
          || echo "[run] STT install failed — voice input stays dark until './run.sh voice' succeeds"
      fi
      ;;
  esac
  local voice="${SOPHIA_VOICE:-0}"
  # Resident whisper server: keeps the STT model (and its CUDA context) warm
  # between turns — a per-call spawn pays ~1s of init every utterance. The
  # harness reads SOPHIA_WHISPER_SERVER and falls back to the CLI spawn when
  # this is not answering, so a dead server never breaks a call.
  local wbin="$HOME/.local/share/sophia/stt/src/whisper.cpp/build/bin/whisper-server"
  local wport="${SOPHIA_WHISPER_PORT:-8290}"
  if [ -x "$wbin" ] && ! curl -s -m 1 -o /dev/null "http://127.0.0.1:${wport}/" 2>/dev/null; then
    local wmodel="${SOPHIA_WHISPER_MODEL:-medium}"
    echo "[run] starting resident whisper server on :${wport} (model ${wmodel})"
    mkdir -p "$ROOT/logs"
    # GPU STT: whisper.cpp was built with CUDA; ggml-medium (~1.6G of VRAM)
    # fits the headroom beside the engine, and CPU-only (-ng) ran slower than
    # realtime — that was the voice line's lag. Keep an eye on VRAM if the
    # engine's KV cache grows; drop to SOPHIA_WHISPER_MODEL=small if it bites.
    nohup "$wbin" -m "$HOME/.local/share/sophia/stt/models/whisper-cpp/ggml-${wmodel}.bin" \
      -l auto --port "$wport" -t 4 >> "$ROOT/logs/whisper-server.log" 2>&1 &
  fi
  if [ "$voice" = "1" ] || [ "$voice" = "true" ]; then
    if ! curl -s -m 2 "http://127.0.0.1:${SOPHIA_TTS_PORT:-8199}/health" >/dev/null 2>&1; then
      if [ -x "$ROOT/tools/voice/.venv/bin/python" ] && [ -f "$ROOT/tools/voice/models/neutts/neutts-backbone-q8_0.gguf" ]; then
        echo "[run] starting NeuTTS Mini 1 server on :${SOPHIA_TTS_PORT:-8199}"
        mkdir -p "$ROOT/logs"
        ( cd "$ROOT" && nohup "$ROOT/tools/voice/.venv/bin/python" "$ROOT/tools/voice/tts-server.py" \
            >> "$ROOT/logs/tts.log" 2>&1 & echo $! > "$ROOT/logs/tts.pid" )
        for _ in $(seq 1 30); do
          curl -s -m 2 "http://127.0.0.1:${SOPHIA_TTS_PORT:-8199}/health" >/dev/null 2>&1 && break
          sleep 1
        done
      else
        echo "[run] SOPHIA_VOICE=1 but NeuTTS Mini 1 is not provisioned — run './run.sh voice tts'"
      fi
    fi
  fi
}

# ─── autostart: serve as a service that survives reboot ──────────────────────
# ./run.sh autostart            install + enable + start now (default config:
#                               the standard start, --seppia --proxy 2020;
#                               pass your own flags to override, e.g.
#                               `./run.sh autostart --seppia --proxy 8080`)
# ./run.sh autostart status     show service state + recent log
# ./run.sh autostart off        stop + disable + remove the service
# ./run.sh --autostart          same as `autostart` (flag form)
#
# Linux/systemd: a user unit (~/.config/systemd/user/sophia.service) with
# `loginctl enable-linger`, so it starts at boot without anyone logging in.
# If the user bus is unavailable it falls back to a system unit via sudo.
# Windows/macOS: not automated yet (optional per project decision) — the
# command prints the manual equivalents instead of failing silently.
AUTOSTART_UNIT="sophia"
AUTOSTART_DEFAULT_ARGS="--seppia --proxy 2020"

autostart_machine_check() {
  # "checks the linux machine": report what autostart depends on before
  # touching anything, so a failed install is self-explanatory.
  echo "[autostart] machine check:"
  echo "  repo:        $ROOT"
  if command -v systemctl >/dev/null 2>&1 && [ -d /run/systemd/system ]; then
    echo "  init:        systemd ($(systemctl --version 2>/dev/null | head -1))"
  else
    echo "  init:        no systemd — automatic service install unavailable"
    return 1
  fi
  if systemctl --user daemon-reload >/dev/null 2>&1; then
    echo "  user bus:    ok (systemctl --user usable)"
  else
    echo "  user bus:    unavailable — will fall back to a system unit via sudo"
  fi
  local linger
  linger="$(loginctl show-user "$USER" -p Linger --value 2>/dev/null || echo unknown)"
  echo "  linger:      $linger (needed so the service runs at boot without a login)"
  echo "  user:        $USER @ $(hostname)"
  return 0
}

autostart_write_unit() {
  # $1 = unit file path, $2 = run.sh args string, $2nd = empty|user
  local dest="$1" args="$2" scope="${3:-user}"
  local extra=()
  [ "$scope" = system ] && extra=("User=$USER")
  # If this repo's seppia keepalive watchdog is around, freeze it while the
  # service owns the engine (same pause flag run.sh uses for GPU work) and
  # hand it back when the service stops — the two must not race for VRAM.
  local ka="$ROOT/qwen4-engine/scripts/seppia_keepalive.sh"
  local after="network-online.target"
  local pre=() post=()
  if [ -f "$ka" ]; then
    after="$after seppia-keepalive.service"
    pre=("ExecStartPre=$ROOT/qwen4-engine/scripts/seppia_keepalive.sh pause")
    post=("ExecStopPost=$ROOT/qwen4-engine/scripts/seppia_keepalive.sh resume")
  fi
  mkdir -p "$(dirname "$dest")"
  cat > "$dest" <<EOF
[Unit]
Description=sophia (njn) server — run.sh
Documentation=file://$ROOT/README.md
After=$after
Wants=network-online.target

[Service]
Type=simple
WorkingDirectory=$ROOT
Environment=PATH=$PATH
${extra[@]+"${extra[@]}"}
${pre[@]+"${pre[@]}"}
# canonical start: tear down any stale stack first (best-effort), then
# run the serving command — never a bare ./run.sh
ExecStartPre=-$ROOT/run.sh stop
ExecStart=$ROOT/run.sh $args
${post[@]+"${post[@]}"}
Restart=on-failure
RestartSec=10
TimeoutStopSec=30

[Install]
WantedBy=default.target
EOF
}

autostart_cmd() {
  local action="${1:-on}"
  # flags may follow the subcommand too: ./run.sh autostart --seppia --proxy N
  local seppa="$SEPPA_MODE" proxy="$PROXY_PORT"
  while [ $# -gt 0 ]; do
    case "$1" in
      on|off|status) action="$1"; shift ;;
      --seppia) seppa=1; shift ;;
      --proxy) [ -n "${2:-}" ] || { echo "run.sh: --proxy needs a port" >&2; exit 2; }; proxy="$2"; shift 2 ;;
      --proxy=*) proxy="${1#--proxy=}"; shift ;;
      *) echo "run.sh autostart: unknown argument '$1' (expected: on|off|status, or --seppia/--proxy N)" >&2; exit 2 ;;
    esac
  done

  case "$action" in
    on)
      autostart_machine_check || {
        echo "[autostart] this machine can't be autostarted automatically yet." >&2
        echo "[autostart]   Windows: Task Scheduler — create an 'At startup' task running" >&2
        echo "[autostart]            $ROOT\\run.sh $AUTOSTART_DEFAULT_ARGS" >&2
        echo "[autostart]   macOS:   a launchd LaunchAgent (~/Library/LaunchAgents) with" >&2
        echo "[autostart]            RunAtLoad + KeepAlive running '$ROOT/run.sh $AUTOSTART_DEFAULT_ARGS'" >&2
        exit 1
      }
      local args=()
      [ "$seppa" = 1 ] && args+=(--seppia)
      [ -n "$proxy" ] && args+=(--proxy "$proxy")
      [ "${#args[@]}" -eq 0 ] && read -r -a args <<< "$AUTOSTART_DEFAULT_ARGS"
      local unit_args="${args[*]}"
      echo "[autostart] service command: run.sh $unit_args"

      # preferred: user unit + linger. fallback: system unit via sudo.
      if systemctl --user daemon-reload >/dev/null 2>&1; then
        autostart_write_unit "$HOME/.config/systemd/user/$AUTOSTART_UNIT.service" "$unit_args" user
        if ! loginctl enable-linger "$USER" >/dev/null 2>&1; then
          sudo -n loginctl enable-linger "$USER" >/dev/null 2>&1 \
            || echo "[autostart] WARNING: could not enable linger — the service will only" \
                 "start after you log in, not at boot (run 'sudo loginctl enable-linger $USER')" >&2
        fi
        systemctl --user daemon-reload
        systemctl --user enable --now "$AUTOSTART_UNIT.service" || {
          echo "[autostart] ERROR: could not enable/start the user service" >&2; exit 1; }
        echo "[autostart] installed: systemctl --user unit '$AUTOSTART_UNIT.service' (enabled, started, linger on)"
      elif command -v sudo >/dev/null 2>&1 && sudo -n true >/dev/null 2>&1; then
        autostart_write_unit "/tmp/$AUTOSTART_UNIT.service" "$unit_args" system
        sudo install -m 0644 "/tmp/$AUTOSTART_UNIT.service" "/etc/systemd/system/$AUTOSTART_UNIT.service" \
          && rm -f "/tmp/$AUTOSTART_UNIT.service"
        sudo systemctl daemon-reload
        sudo systemctl enable --now "$AUTOSTART_UNIT.service" || {
          echo "[autostart] ERROR: could not enable/start the system service" >&2; exit 1; }
        echo "[autostart] installed: system unit '$AUTOSTART_UNIT.service' (enabled, started, runs as $USER)"
      else
        echo "[autostart] ERROR: no usable systemd user bus, and no passwordless sudo" >&2
        echo "[autostart]   for the system-unit fallback" >&2
        exit 1
      fi
      echo "[autostart] logs:  journalctl --user -u $AUTOSTART_UNIT -f   (system: sudo journalctl -u $AUTOSTART_UNIT -f)"
      echo "[autostart] stop:  ./run.sh autostart off    (or: systemctl --user disable --now $AUTOSTART_UNIT)"
      ;;
    off)
      if systemctl --user list-unit-files "$AUTOSTART_UNIT.service" >/dev/null 2>&1 \
         && [ -f "$HOME/.config/systemd/user/$AUTOSTART_UNIT.service" ]; then
        systemctl --user disable --now "$AUTOSTART_UNIT.service" 2>/dev/null || true
        rm -f "$HOME/.config/systemd/user/$AUTOSTART_UNIT.service"
        systemctl --user daemon-reload
        echo "[autostart] removed user unit '$AUTOSTART_UNIT.service' (stopped + disabled)"
      elif [ -f "/etc/systemd/system/$AUTOSTART_UNIT.service" ]; then
        sudo systemctl disable --now "$AUTOSTART_UNIT.service" 2>/dev/null \
          || { echo "[autostart] ERROR: need sudo to remove the system unit" >&2; exit 1; }
        sudo rm -f "/etc/systemd/system/$AUTOSTART_UNIT.service"
        sudo systemctl daemon-reload
        echo "[autostart] removed system unit '$AUTOSTART_UNIT.service' (stopped + disabled)"
      else
        echo "[autostart] no '$AUTOSTART_UNIT' service installed — nothing to do"
      fi
      ;;
    status)
      if [ -f "$HOME/.config/systemd/user/$AUTOSTART_UNIT.service" ]; then
        systemctl --user status "$AUTOSTART_UNIT.service" --no-pager --lines=15 || true
        echo
        echo "logs: journalctl --user -u $AUTOSTART_UNIT -f"
      elif [ -f "/etc/systemd/system/$AUTOSTART_UNIT.service" ]; then
        sudo systemctl status "$AUTOSTART_UNIT.service" --no-pager --lines=15 || true
      else
        echo "[autostart] '$AUTOSTART_UNIT' service is not installed — './run.sh autostart' to set it up"
        exit 1
      fi
      ;;
  esac
}

CMD="${1:-start}"
[ "$AUTOSTART_FLAG" = 1 ] && CMD=autostart
STATS_MODE=0
case "$CMD" in
  autostart)
    # install/manage the boot service (see autostart_cmd above)
    [ "${1:-}" = "autostart" ] && shift
    autostart_cmd "$@"
    exit $?
    ;;
  voice)
    # Speech I/O provisioning: STT backend from .env, `voice tts`, `voice status`
    shift || true
    exec bash "$ROOT/tools/voice-setup.sh" "$@"
    ;;
  install)
    for a in "$@"; do
      case "$a" in --with-rustup|--rust) WITH_RUSTUP=1 ;; esac
    done
    install_cmd
    exit $?
    ;;
  start)
    ensure_voice
    [ "$SEPPA_MODE" = 1 ] && start_seppia
    stop_ref_server || true  # Ensure clean start even if already running
    ;;
  stats)
    ensure_voice
    [ "$SEPPA_MODE" = 1 ] && start_seppia
    # Same as start, plus quantize-path instrumentation: with
    # GGML_CUDA_QUANT_STATS=1 the engine logs "quant_stats: onsite=N
    # scratch=M" lines (per captured graph run) counting q8_1 quantize
    # sites and the consumers served from the pre-quantized convert
    # scratch (GGML_CUDA_CONVERT_SCRATCH, on by default; =0 disables).
    # Lines land in qwen4-engine/logs/fullvram.<mode>.<ts>.log.
    STATS_MODE=1
    stop_ref_server || true
    ;;
  stop)
    # kill whatever serves the public port (engine/agentd/harness) and the
    # proxy companion; self-contained, no engine tree required
    stop_stack
    exit 0
    ;;
  restart)
    stop_stack
    ;;
  tui)
    # Terminal UI against this repo's server: build the clients if needed,
    # make sure something serves $PORT (a harness can start here; a GPU
    # engine must already be up), then hand the terminal to sophia-rs.
    ensure_rust_cli
    SR=""
    for cand in "$(command -v sophia-rs 2>/dev/null)" "$HOME/.local/bin/sophia-rs" "$ROOT/rust/target/release/sophia-rs"; do
      if [ -n "$cand" ] && [ -x "$cand" ]; then SR="$cand"; break; fi
    done
    [ -n "$SR" ] || { echo "run.sh: ERROR: sophia-rs not built — run './run.sh install --with-rustup'" >&2; exit 1; }
    if [ -z "$(port_pids "$PORT")" ]; then
      if [ -f "$ROOT/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ] && have_nvidia; then
        echo "run.sh: :$PORT is free but this machine serves the GPU engine — start it first: ./run.sh start" >&2
        exit 1
      fi
      HB=""
      for cand in "$(command -v sophia-harness 2>/dev/null)" "$HOME/.local/bin/sophia-harness" "$ROOT/rust/target/release/sophia-harness"; do
        if [ -n "$cand" ] && [ -x "$cand" ]; then HB="$cand"; break; fi
      done
      [ -n "$HB" ] || { echo "run.sh: ERROR: sophia-harness not built — run './run.sh install'" >&2; exit 1; }
      echo "[run] nothing on :$PORT — starting harness in background (log: logs/harness.tui.log)"
      mkdir -p logs
      export NJN_WEB_DIR="$ROOT/web"
      UP_ARGS=()
      [ -n "${HARNESS_UPSTREAM:-}" ] && UP_ARGS=(--upstream "$HARNESS_UPSTREAM")
      nohup "$HB" --host 127.0.0.1 --port "$PORT" ${UP_ARGS[@]+"${UP_ARGS[@]}"} \
        > logs/harness.tui.log 2>&1 &
      echo $! > logs/harness.tui.pid
      for _ in $(seq 1 10); do
        [ -n "$(port_pids "$PORT")" ] && break
        sleep 1
      done
    fi
    export SOPHIA_URL="http://127.0.0.1:${PORT}"
    exec "$SR"
    ;;
  -h|--help|help)
    echo "usage: ./run.sh [--model NAME|PATH] [--seppia] [--proxy N] [--autostart] [install|start|stats|stop|restart|autostart|tui|voice]   (tunables live in the settings block below)"
    echo "  --model = which model to serve: qwen4 (default) | dory (NVIDIA Dory 2.0 4B,"
    echo "            text-only — auto-pairs a Qwen3-VL vision sidecar for image understanding)"
    echo "            | inkling2-mini (Thinking Machines Inkling 2 Mini) | qwen3vl (vision)"
    echo "            | /path/to/model.gguf or a directory of .gguf files. Missing registry"
    echo "            models download from Hugging Face on first use. Standing default via"
    echo "            NJN_MODEL=<name> in .env (no flag needed). Text-only mains route image"
    echo "            attachments through the sidecar (agentd SOPHIA_VISION_URL pairing)."
    echo "  install = provision this machine explicitly (build + install sophia-rs/"
    echo "            sophia-harness + sophia-browserd into ~/.local/bin; --with-rustup bootstraps Rust)."
    echo "            Usually unneeded: the first plain run auto-provisions the same"
    echo "            way (opt out with --no-install / SOPHIA_AUTOINSTALL=0)."
    echo "  voice   = provision speech I/O: installs the STT backend named in .env"
    echo "            (SOPHIA_STT_BACKEND: whisper | ctranslate2 | whisper-cpp);"
    echo "            'voice tts' provisions the NeuTTS Mini 1 server. See docs/voice.md."
    echo "  autostart = install sophia as a systemd service that survives reboot"
    echo "              (user unit + linger; default config: --seppia --proxy 2020,"
    echo "              override with flags). 'autostart status' shows state;"
    echo "              'autostart off' stops + disables + removes it."
    echo "  --seppia = run the repo seppia engine (engines/seppia) via seppia_run.sh"
    echo "             (repo build engines/seppia/build/sm89/seppia only; BUILD=1"
    echo "              builds it; SEPPIA_BIN overrides; serves on $PORT)"
    echo "  --proxy N = front the engine with the Rust harness proxy on 0.0.0.0:N,"
    echo "             forwarding to 127.0.0.1:$PORT/v1 (pid in logs/proxy.pid;"
    echo "             stop/restart tear it down; log in logs/proxy.N.log)"
    echo "  tui = launch the sophia-rs terminal UI against :$PORT — auto-starts the"
    echo "        harness here when nothing serves the port; its model list is the"
    echo "        upstream's plus everything in models/. The same thing is available"
    echo "        from any shell afterwards via the installed 'sophia' command"
    echo "  SLOTS=N  = N concurrent connections on one VRAM-resident model (default 4 = multi-user"
    echo "             chat, ~8K ctx per connection at CTX=32768; SLOTS=1 for single-session"
    echo "             long-context; qwen4-engine: --parallel N; seppia: --max-batch N on v0.8.0+;"
    echo "             VMM grow-on-demand KV auto-disables for SLOTS>1; restart to change)"
    echo "  stats = start with quant_stats instrumentation (onsite/scratch counters in the server log)"
    echo "clients: sophia-rs = Rust TUI/CLI (rust/) · sophia-harness = Rust proxy for weightless mode"
    echo "         sophia-browserd = lazy managed-Chromium sidecar (rust/); driven by sophia install/use"
    echo "  no GPU / no weights: run.sh serves sophia-harness instead — web UI + OpenAI proxy on"
    echo "            \$PORT (default upstream http://127.0.0.1:11434/v1; override: HARNESS_UPSTREAM)"
    exit 0
    ;;
  *)
    echo "run.sh: unknown command '$CMD' (expected start|stats|stop|restart|install|autostart|tui|voice)" >&2
    exit 1
    ;;
esac

# stats mode: export the engine's quantize-path counters so fullvram_serve.sh
# -> llama-server logs "quant_stats: onsite=N scratch=M" per captured graph run.
if [ "$STATS_MODE" = 1 ]; then
  export GGML_CUDA_QUANT_STATS=1
fi

# ─── settings ────────────────────────────────────────────────────────────────

# Context window. qwen4-engine keeps the KV cache in VRAM (-ngl 999), so this
# is VRAM-bounded: 32k measured fine on the 4090, 128k OOMs. The 1M-context
# window only exists on the seppia engine (host-parked KV via --kv-host-budget
# / --kv-disk + seal2); the opencode "njn" provider entry now declares the
# seppia 1M limits and expects the seppia backend on :8003 — when benchmarking
# qwen4-engine itself, keep sessions under this CTX. Override per-run: CTX=N ./run.sh
CTX="${CTX:-32768}"
export CTX

# Concurrent connections ("threads"): N = up to N simultaneous connections
# sharing the one VRAM-resident model (continuous batching interleaves one
# connection's prefill with another's decode). Default 4 = recommended
# multi-user config, verified 2026-12-19 (df2 mode, 4x256tok concurrent:
# 212-288 tok/s aggregate, 53-143 per user, 4/4 complete). Each connection
# gets CTX/N tokens (32768/4 = 8K), and the grow-on-demand VMM KV is
# auto-disabled for SLOTS>1 (parallel-slot illegal-access crash — see the
# note in fullvram_serve.sh and logs/iso_slots.20261219-010635.summary).
# Set SLOTS=1 for single-session long-context use (full 32K on one
# connection); SLOTS=2 gives 16K per connection.
SLOTS_EXPLICIT=0; [ -n "${SLOTS:-}" ] && SLOTS_EXPLICIT=1
SLOTS="${SLOTS:-4}"
export SLOTS
# Alt engines (dory / inkling2-mini / qwen3vl / custom .gguf) run on plain
# llama-server, which splits CTX statically across slots (CTX/N each). The web
# UI + agentd is effectively one client, and its agent prompt (system + skills
# + history) routinely exceeds 8K — so alt models default to ONE full-context
# slot unless SLOTS was set explicitly. (qwen4/seppia keep the 4-slot default:
# grow-on-demand / host-parked KV handles big prompts there.)
ALT_SLOTS="$SLOTS"; [ "$SLOTS_EXPLICIT" = 0 ] && ALT_SLOTS=1
export ALT_SLOTS
case "${THREADS:-}" in
  ''|off|single|0|1|*[!0-9]*) ;;
  *) [ "$THREADS" -gt 1 ] && \
     echo "[run] note: THREADS=$THREADS = CPU threads; concurrent connections are SLOTS (currently $SLOTS)" ;;
esac

# Speculative drafter: dflash2 | mtp (native, zero download) | none | auto
# Mapped to the engine's serve modes: dflash2/auto -> df2, mtp -> mtp3,
# none -> plain (see fullvram_serve.sh).
DRAFTER="${DRAFTER:-dflash2}"

# Port: :8003 — seppia serves the API and the web UI on it (loopback-internal);
# the exposed UI is sophia-harness on :2020 proxying to it.
PORT="${PORT:-8003}"
export PORT

# Bind address (used by the harness fallback below; the engine itself binds
# 127.0.0.1 via fullvram_serve.sh).
HOST="${HOST:-127.0.0.1}"  # loopback: the tunnel (and nothing else) reaches the harness

# Engine tuning passes through as environment to fullvram_serve.sh:
# KVFLAGS, AIMD, CHAIN, CORPUS, COMBO, SPEC_EXTRA, GGML_CUDA_GRAPH_OPT,
# THREADS (off|single|N, CPU threads; off = 1), SLOTS (concurrent connections
# sharing one VRAM-resident model).

# ─── settings end ────────────────────────────────────────────────────────────

# ─── model selection ─────────────────────────────────────────────────────────
# --model <name|path> picks what gets served; NJN_MODEL in .env is the standing
# default (no flag needed); unset -> qwen4, the historical default.
#
#   qwen4          Qwen4-35B-A3B UD-IQ4_XS — the tuned fullvram_serve.sh path
#   dory           NVIDIA Nemotron Labs Dory 2.0 4B BF16 (looped; text-only)
#   inkling2-mini  Thinking Machines Inkling 2 Mini UD-Q4_K_XL (text-only here)
#                  (aliases: inkling2, inkling)
#   qwen3vl        Qwen3-VL-4B-Instruct Q8_0 + mmproj — native vision; also the
#                  sidecar paired with text-only mains (alias: vision)
#
# A spec that is an existing .gguf path (or a directory holding one) is served
# as-is on the dory-capable build (qwen4exp + inkling2 + dory2 in one binary).
# Registry models missing from models/ download from their HF repo on first
# use. Text-only mains auto-pair with the Qwen3-VL sidecar: agentd routes image
# parts through it (SOPHIA_VISION_URL) and injects the description as text.
MODEL_SPEC="${MODEL_SPEC:-${NJN_MODEL:-qwen4}}"
MODELS_DIR="$ROOT/models"
ENGINE_KIND=fullvram            # fullvram | alt
ALT_ALIAS=""
ALT_EXTRA_ARGS=""
ALT_MMPROJ=""
SIDE_GGUF=""
SIDE_MMPROJ=""
SIDE_ALIAS="vision-sidecar"
MODEL_REPO=""                   # HF repo for auto-download
MODEL_SUBDIR=""                 # models/ subdir the download lands in
MODEL_FILES=()                  # files to fetch from MODEL_REPO

model_fetch() { # <repo> <destdir> <file>... — hf CLI, python fallback
  local repo="$1" dest="$2"; shift 2
  mkdir -p "$dest"
  if command -v hf >/dev/null 2>&1; then
    local f
    for f in "$@"; do
      echo "[run] downloading $repo :: $f -> ${dest#"$ROOT/"}"
      hf download "$repo" "$f" --local-dir "$dest" || return 1
    done
  else
    python3 - "$repo" "$dest" "$@" <<'PY' || return 1
import sys
from huggingface_hub import hf_hub_download
repo, dest = sys.argv[1], sys.argv[2]
for f in sys.argv[3:]:
    hf_hub_download(repo, f, local_dir=dest)
PY
  fi
}

resolve_model() { # <spec> — sets MODEL + ENGINE_KIND + alt/sidecar vars
  local spec="$1"
  case "$spec" in
    qwen4)
      MODEL="$MODELS_DIR/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" ;;
    dory)
      # Q4_K_M (maternion imatrix quant, KLD-verified) — 2.8 GB vs 8.2 GB
      # BF16; on a 4090 the smaller footprint cuts memory traffic and lifts tok/s
      MODEL="$MODELS_DIR/dory/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
      MODEL_REPO=maternion/Nemotron-Labs-Dory2.0-4B-GGUF
      MODEL_FILES=(NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf)
      ENGINE_KIND=alt; ALT_ALIAS=dory
      # flags per the Dory2.0 GGUF README (per-loop KV, f16 cache); loops
      # raised 2 -> 4 for quality (user request 2026-12-30)
      ALT_EXTRA_ARGS="--ctx-size ${CTX} --parallel ${ALT_SLOTS} --batch-size 512 --ubatch-size 512 --cache-type-k f16 --cache-type-v f16 --flash-attn on --no-context-shift --jinja --reasoning on --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 --repeat-penalty 1 --override-kv dory2.num_loops=int:4,dory2.recurrent_kv_cache_mode=str:per_loop"
      MODEL_SUBDIR=dory
      SIDE_NEEDED=1 ;;
    inkling2|inkling2-mini|inkling)
      MODEL="$MODELS_DIR/inkling2-mini/Inkling-2-Mini-UD-Q4_K_XL.gguf"
      ENGINE_KIND=alt; ALT_ALIAS=inkling2-mini
      ALT_EXTRA_ARGS="--ctx-size ${CTX} --parallel ${ALT_SLOTS} --jinja --cache-type-k f16 --cache-type-v f16"
      MODEL_REPO=unsloth/Inkling-2-Mini-GGUF
      MODEL_SUBDIR=inkling2-mini
      MODEL_FILES=(Inkling-2-Mini-UD-Q4_K_XL.gguf)
      SIDE_NEEDED=1 ;;
    qwen3vl|qwen3-vl|vision)
      MODEL="$MODELS_DIR/qwen3vl-4b/Qwen3VL-4B-Instruct-Q8_0.gguf"
      ENGINE_KIND=alt; ALT_ALIAS=qwen3vl-4b
      ALT_MMPROJ="$MODELS_DIR/qwen3vl-4b/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
      ALT_EXTRA_ARGS="--ctx-size ${CTX} --parallel ${ALT_SLOTS} --jinja"
      MODEL_REPO=Qwen/Qwen3-VL-4B-Instruct-GGUF
      MODEL_SUBDIR=qwen3vl-4b
      MODEL_FILES=(Qwen3VL-4B-Instruct-Q8_0.gguf mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf) ;;
    *)
      # path spec: existing .gguf file, or a directory holding one
      if [ -f "$spec" ]; then
        MODEL="$spec"
      elif [ -d "$spec" ]; then
        local found
        found=$(find "$spec" -maxdepth 1 -name '*.gguf' | sort | head -1)
        [ -n "$found" ] || { echo "run.sh: --model directory '$spec' holds no .gguf" >&2; return 2; }
        MODEL="$found"
      else
        echo "run.sh: unknown model '$spec' (expected qwen4 | dory | inkling2-mini | qwen3vl, or a path to a .gguf / directory)" >&2
        return 2
      fi
      ENGINE_KIND=alt
      ALT_ALIAS=$(basename "$MODEL" .gguf | tr -c 'a-zA-Z0-9_.-' '-' | sed 's/--*/-/g;s/^-//;s/-$//')
      ALT_EXTRA_ARGS="--ctx-size ${CTX} --parallel ${ALT_SLOTS}" ;;
  esac
  # text-only main -> pair the Qwen3-VL vision sidecar (download if missing)
  if [ "${SIDE_NEEDED:-0}" = 1 ]; then
    SIDE_GGUF="$MODELS_DIR/qwen3vl-4b/Qwen3VL-4B-Instruct-Q8_0.gguf"
    SIDE_MMPROJ="$MODELS_DIR/qwen3vl-4b/mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf"
    if [ ! -f "$SIDE_GGUF" ]; then
      echo "[run] text-only model: provisioning the Qwen3-VL vision sidecar (image pairing)"
      if model_fetch Qwen/Qwen3-VL-4B-Instruct-GGUF "$MODELS_DIR/qwen3vl-4b" \
           Qwen3VL-4B-Instruct-Q8_0.gguf mmproj-Qwen3VL-4B-Instruct-Q8_0.gguf; then
        :
      else
        echo "[run] WARNING: sidecar download failed — serving without image pairing" >&2
        SIDE_GGUF=""; SIDE_MMPROJ=""
      fi
    fi
  fi
}

SIDE_NEEDED=0
resolve_model "$MODEL_SPEC" || exit 2
# registry model missing locally? download it (part of --model's contract)
if [ ! -f "$MODEL" ] && [ -n "$MODEL_REPO" ]; then
  echo "[run] model '$MODEL_SPEC' not found locally — downloading from $MODEL_REPO"
  if ! model_fetch "$MODEL_REPO" "$MODELS_DIR/$MODEL_SUBDIR" "${MODEL_FILES[@]}"; then
    echo "run.sh: ERROR: download of $MODEL_REPO failed" >&2
    exit 1
  fi
fi
echo "[run] model: $MODEL_SPEC -> $MODEL (engine: $ENGINE_KIND${ALT_ALIAS:+, alias: $ALT_ALIAS})"

# ── --model rewiring: the identity follows the engine, everywhere ───────────
# A --model run must not only swap the engine. It also (a) makes the harness
# report the ACTIVE model on both frontends (TUI + web read /v1/models), and
# (b) registers/refreshes opencode's "model2" alias under the njn provider —
# image-capable, vision borrowed from the sophia sidecar. All of it is a side
# effect of this run; nothing is hand-edited.
if [ -n "$MODEL_SPEC" ]; then
  case "$ENGINE_KIND" in
    alt)   MODEL_DISPLAY="$ALT_ALIAS" ;;
    qwen4) MODEL_DISPLAY="qwen4" ;;
    *)     MODEL_DISPLAY="$(basename "$MODEL")" ;;
  esac
  MODEL_DISPLAY="${MODEL_DISPLAY%.gguf}"
  export SOPHIA_SHOW_MODELS="$MODEL_DISPLAY"
  [ "$ENGINE_KIND" = alt ] && export HARNESS_MODEL="$ALT_ALIAS"
  echo "[run] harness identity: $MODEL_DISPLAY on TUI + web; opencode alias model2 refreshed"
  python3 - <<'PY' || echo "[run] WARNING: opencode alias registration failed" >&2
import json, os, os.path, shutil, sys
p = os.path.expanduser("~/.config/opencode/opencode.json")
if not os.path.exists(p):
    sys.exit(0)                      # opencode not configured here: nothing to do
d = json.load(open(p))
prov = (d.get("providers") or {}).get("njn")
if prov is None:
    sys.exit(0)                      # no njn provider: nothing to do
entry = prov.setdefault("models", {}).setdefault("model2", {})
entry.update({
    "name": "model2",
    "type": "chat",
    "capabilities": {
        "tools": True,
        # image-capable: vision is borrowed from the sophia sidecar, so a
        # text-only main model still accepts images end to end
        "input": ["text", "image"],
        "output": ["text"],
        "reasoning": {"supported": True, "effort": ["low", "medium", "high"], "toggle": True},
    },
    "compatibility": {"reasoningField": "reasoning_content"},
    "limit": {"context": 65536, "input": 57344, "output": 8192},
})
bak = p + ".pre-model2"
if not os.path.exists(bak):
    shutil.copy(p, bak)
tmp = p + ".tmp"
json.dump(d, open(tmp, "w"), indent=2)
os.replace(tmp, p)
print("[run] opencode: njn/model2 registered (image-capable via vision sidecar)")
PY
  # rewire the exposed harness so cli + web pick up the new identity now
  [ -n "$PROXY_PORT" ] || PROXY_PORT=2020
  busy="$(port_pids "$PROXY_PORT")"
  if [ -n "$busy" ]; then
    echo "[run] replacing harness on :$PROXY_PORT to apply the new identity"
    kill $busy 2>/dev/null || true
    sleep 1
  fi
  start_proxy
fi

# df2-mode drafter (Q8_0 gguf) used by fullvram_serve.sh: repo-local copy in the
# gitignored models/ dir (sophia tree only as fallback).
DRAFTER_LOCAL="$ROOT/models/DFlash2-qwen4.gguf"
DRAFTER_PATH="${DRAFTER_PATH:-$([ -f "$DRAFTER_LOCAL" ] && echo "$DRAFTER_LOCAL" || echo "${SOPHIA:-$HOME/repo/sophia}/Qwen4-35B-A3B/MTP/dflash-Qwen4-35B-A3B-Q8_0.gguf")}"

ensure_rust_cli

echo "[run] strata stopping disabled — proceeding directly to server start"
# VRAM readiness: only block if something LARGE is still holding VRAM (a
# transient job that may exit soon). Persistent small holders (desktop apps,
# studio/wan services) must NOT stall startup — the engine's serve script
# handles contention via its own VRAM gate. Baseline-relative so we never burn
# the full timeout on services that will never exit. GPU-less machines skip the
# whole gate (the engine path is unreachable there anyway — see below).
if have_nvidia; then
  VRAM_WAIT_CEILING_MB="${VRAM_WAIT_CEILING_MB:-8000}"
  VRAM_WAIT_SECS="${VRAM_WAIT_SECS:-30}"
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
  used=${used:-99999}
  if [ "$used" -ge "$VRAM_WAIT_CEILING_MB" ]; then
    echo "[run] VRAM busy (${used} MiB) — waiting up to ${VRAM_WAIT_SECS:-30}s for it to free..."
    for _ in $(seq 1 "${VRAM_WAIT_SECS:-30}"); do
      used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
      used=${used:-99999}
      [ "$used" -lt "$VRAM_WAIT_CEILING_MB" ] && break
      sleep 1
    done
  fi
  echo "[run] VRAM now ${used} MiB used"
  if [ "$used" -ge "${VRAM_WAIT_CEILING_MB}" ]; then
    echo "[run] WARNING: other processes still hold VRAM:"
    nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader
  fi
else
  echo "[run] no NVIDIA GPU detected — skipping VRAM gate"
fi

# Harness mode (web UI + OpenAI proxy, no local model): taken when there are no
# local weights, or when weights exist but this machine has no NVIDIA GPU
# (qwen4-engine is CUDA-only — serving it here would just crash).
NEED_HARNESS=0
HARNESS_WHY=""
if [ ! -f "$MODEL" ]; then
  NEED_HARNESS=1; HARNESS_WHY="no local weights found for '$MODEL_SPEC'"
elif ! have_nvidia; then
  NEED_HARNESS=1
  HARNESS_WHY="no NVIDIA GPU detected (the engine needs CUDA); weights at $MODEL stay unused"
fi
if [ "$NEED_HARNESS" = 1 ]; then
  echo "[run] ${HARNESS_WHY:-no local weights found} — starting harness mode (OpenAI-compatible proxy + web UI)"
  if [ ! -f "$ROOT/.env" ]; then
    echo "[run] no .env present — open local mode: the web UI needs no login"
    echo "[run]       (login is opt-in: copy .env.example to .env and set LIVE=true,"
    echo "[run]        or use the /live setup console on a running server)"
  fi
  HB="rust/target/release/sophia-harness"
  for cand in "$(command -v sophia-harness 2>/dev/null)" "$HOME/.local/bin/sophia-harness" "$HB"; do
    if [ -n "$cand" ] && [ -x "$cand" ]; then HB="$cand"; break; fi
  done
  [ -x "$HB" ] || { echo "run.sh: ERROR: no sophia-harness binary — auto-provision was disabled or failed; run './run.sh install' (or cargo build -p sophia-harness)" >&2; exit 1; }
  export NJN_WEB_DIR="$ROOT/web"
  echo "[run] web UI:   http://${HOST}:${PORT}/ (served from $ROOT/web)"
  SAVED_UP=$(sed -n 's/.*"upstream"[[:space:]]*:[[:space:]]*"\([^"]*\)".*/\1/p' "$HOME/.config/sophia/harness-upstream.json" 2>/dev/null | head -1)
  if [ -n "${HARNESS_UPSTREAM:-}" ]; then
    echo "[run] upstream: $HARNESS_UPSTREAM (HARNESS_UPSTREAM override)"
  elif [ -n "$SAVED_UP" ]; then
    echo "[run] upstream: $SAVED_UP (saved config ~/.config/sophia/harness-upstream.json — change it via the UI's upstream setting or delete the file)"
  else
    echo "[run] upstream: none set — inference routes to a local OpenAI-compatible server if one answers"
  fi
  echo "[run] TUI:      'sophia' in any shell (or ./run.sh tui) — starts the server if needed, model list = upstream + models/"
  HB_ARGS=(--host "$HOST" --port "${PORT:-8003}")
  [ -n "${HARNESS_UPSTREAM:-}" ] && HB_ARGS+=(--upstream "$HARNESS_UPSTREAM")
  [ -n "${HARNESS_MODEL:-}" ] && HB_ARGS+=(--model "$HARNESS_MODEL")
  ensure_sandboxd
  exec "$HB" "${HB_ARGS[@]}"
fi
# weights present: engine serves on $PORT; optionally front it with the proxy
start_proxy
# LIVE mode: bring the sandbox allocator up with the engine (same as the
# harness-mode path below — without it the agent has no sandbox to run in).
ensure_sandboxd
if [ "$ENGINE_KIND" = alt ]; then
  # dory-capable build path: alt_serve.sh owns the lifecycle (engine + optional
  # vision sidecar + agentd). The qwen4 shard/drafter checks below don't apply.
  export ALT_GGUF="$MODEL" ALT_ALIAS ALT_EXTRA_ARGS ALT_MMPROJ
  export SIDE_GGUF SIDE_MMPROJ SIDE_ALIAS
  exec "$ROOT/qwen4-engine/scripts/alt_serve.sh"
fi
if [ ! -f "$(dirname "$MODEL")/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" ]; then
  echo "run.sh: ERROR: shard 2 must sit next to shard 1 in $(dirname "$MODEL")" >&2
  exit 1
fi
case "$DRAFTER" in
  dflash2|auto)
    if [ ! -f "$DRAFTER_PATH" ]; then
      echo "run.sh: ERROR: DFlash2 drafter weights missing at $DRAFTER_PATH" >&2
      exit 1
    fi ;;
esac

# ─── engine start (qwen4-engine) ─────────────────────────────────────────────

# Map the DRAFTER setting to the engine's serve mode (fullvram_serve.sh):
# it stops the reference server, gates on free VRAM, and serves UD-IQ4_XS full-VRAM.
case "$DRAFTER" in
  dflash2|auto) ENGINE_MODE=df2 ;;
  mtp)          ENGINE_MODE=mtp3 ;;
  hybrid)       ENGINE_MODE=hybrid ;;
  none)         ENGINE_MODE=plain ;;
  *)
    echo "run.sh: unknown DRAFTER '$DRAFTER' (expected dflash2|mtp|hybrid|none|auto)" >&2
    exit 1 ;;
esac

# ─── drive provisioning ──────────────────────────────────────────────────────
# Idempotent and non-destructive: creates missing drive skeletons, never
# removes or overwrites anything the user has configured. Works wherever this
# bash script runs (Linux, macOS, git-bash/WSL on Windows); steps that need a
# tool (incus) are skipped with a note when it is absent.
# Ensure a container is reachable via plain SSH (key auth + ssh alias).
# Non-destructive: never overwrites keys, sshd_config, or existing config
# entries; only appends or refreshes its own managed alias block.
provision_container_ssh() {
  local ct="$1"
  command -v incus >/dev/null 2>&1 || return 0
  command -v ssh-keygen >/dev/null 2>&1 || return 0
  local key="$HOME/.ssh/id_ed25519"
  [ -f "$key" ] || ssh-keygen -t ed25519 -N "" -f "$HOME/.ssh/id_ed25519" -q
  incus file push "$ROOT/tools/ensure_container_ssh.sh" \
    "$ct/usr/local/bin/ensure_container_ssh.sh" >/dev/null 2>&1 || return 0
  incus file push "$key.pub" "$ct/tmp/sophia_host_key.pub" >/dev/null 2>&1 || return 0
  incus exec "$ct" -- sh -c '
    mkdir -p /root/.ssh && touch /root/.ssh/authorized_keys
    grep -qxf /tmp/sophia_host_key.pub /root/.ssh/authorized_keys 2>/dev/null \
      || cat /tmp/sophia_host_key.pub >> /root/.ssh/authorized_keys
    sh /usr/local/bin/ensure_container_ssh.sh
  ' >/dev/null 2>&1 || true
  local ip
  ip=$(incus exec "$ct" -- hostname -I 2>/dev/null | awk "{print \$1}")
  [ -n "$ip" ] || return 0
  sed -i "/^# sophia-managed:$ct\$/,/^# \/sophia-managed:$ct\$/d" "$HOME/.ssh/config" 2>/dev/null
  if [ -s "$HOME/.ssh/config" ] && [ -n "$(tail -c1 "$HOME/.ssh/config")" ]; then
    echo >> "$HOME/.ssh/config"
  fi
  {
    echo "# sophia-managed:$ct"
    echo "Host $ct"
    echo "  HostName $ip"
    echo "  User root"
    echo "# /sophia-managed:$ct"
  } >> "$HOME/.ssh/config"
}

# Live-mount the container's www dir on the host so local tools (and the
# agent) can write files directly; also fixes the subvolume ownership so the
# container's mapped root uid can write it.
provision_www_mount() {
  local ct="$1"
  command -v incus >/dev/null 2>&1 || return 0
  command -v sshfs >/dev/null 2>&1 || { echo "[run] sshfs missing; skipping www mount"; return 0; }
  local mnt="$HOME/.sophia-mnt/www"
  mkdir -p "$mnt"
  if grep -q " $mnt " /proc/mounts 2>/dev/null; then return 0; fi
  local map cur
  map=$(incus exec "$ct" -- cat /proc/self/uid_map 2>/dev/null | head -1 | awk "{print \$2}")
  if [ -n "$map" ] && [ -d /var/www ]; then
    cur=$(stat -c %u /var/www 2>/dev/null)
    if [ "$cur" != "$map" ]; then
      sudo -n chown "$map:$map" /var/www 2>/dev/null || echo "[run] could not fix /var/www ownership (needs sudo)"
    fi
  fi
  local ip
  ip=$(incus exec "$ct" -- hostname -I 2>/dev/null | awk "{print \$1}")
  [ -n "$ip" ] || return 0
  sshfs -o uid=$(id -u),gid=$(id -g),StrictHostKeyChecking=accept-new,BatchMode=yes,reconnectServerPoll=10 \
    root@"$ip":/var/www "$mnt" >/dev/null 2>&1 || echo "[run] www mount failed"
}

provision_drives() {
  local prof d
  for prof in default local production; do
    d="$ROOT/drive/docker/$prof"
    if [ ! -d "$d" ]; then
      mkdir -p "$d" && echo "[run] created drive skeleton $d"
    fi
    if [ ! -f "$d/config.env" ]; then
      echo "DATA_ROOT=$ROOT/state/$prof/docker" > "$d/config.env"
      echo "[run] wrote $d/config.env"
    fi
  done
  if command -v incus >/dev/null 2>&1; then
    local ct="${SOPHIA_WWW_CONTAINER:-sophia-test2}"
    if incus info "$ct" >/dev/null 2>&1; then
      incus file push "$ROOT/tools/ensure_www_server.sh" \
        "$ct/usr/local/bin/ensure_www_server.sh" >/dev/null 2>&1 || true
      incus exec "$ct" -- sh /usr/local/bin/ensure_www_server.sh >/dev/null 2>&1 || true
      provision_container_ssh "$ct"
      provision_www_mount "$ct"
    else
      echo "[run] incus container '$ct' not found; skipping www web server"
    fi
  else
    echo "[run] incus not found; skipping www web server"
  fi
}
provision_drives

echo "[run] starting qwen4-engine serve (mode=$ENGINE_MODE, port=$PORT)..."
exec "$SERVE" "$ENGINE_MODE"
