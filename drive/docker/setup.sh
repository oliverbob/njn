#!/bin/sh
# setup.sh — install + start the portable rootless Docker in this directory.
#
# Idempotent: safe to re-run. Steps:
#   1. binaries  — copy from the system if present, else fetch the Docker
#                  static bundle (pinned DOCKER_VERSION) into ./bin
#   2. helpers   — rootlesskit / slirp4netns / dockerd-rootless.sh fallback
#   3. prereqs   — subuid/subgid entries, setuid map helpers, user namespaces
#   4. daemon    — start ./start.sh unless a live socket already answers
#   5. base image— load ./images/<base>.tar if present, else pull BASE_IMAGE
#                  and save it to ./images/<base>.tar for offline reuse
#   6. verify    — docker run --rm $BASE_IMAGE echo ok
#
# Env overrides: BASE_IMAGE (default ubuntu:24.04), DOCKER_VERSION (default
# 29.10.2). Nothing is written outside this directory except the read-only
# checks in /etc/subuid|subgid.
set -eu

DIR=$(cd "$(dirname "$0")" && pwd)
cd "$DIR"
BASE_IMAGE="${BASE_IMAGE:-ubuntu:24.04}"
BASE_TAR="${BASE_TAR:-images/$(printf '%s' "$BASE_IMAGE" | tr ':/' '-').tar}"
DOCKER_VERSION="${DOCKER_VERSION:-29.10.2}"

PROFILE="${SOPHIA_DOCKER_PROFILE:-production}"
export DOCKER_HOST="unix://$DIR/runtime/$PROFILE/docker.sock"
export XDG_RUNTIME_DIR="$DIR/runtime/$PROFILE"
export XDG_DATA_HOME="$DIR/state/$PROFILE"
export PATH="$DIR/bin:$PATH"
export DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR="$XDG_RUNTIME_DIR/rootlesskit"

say() { printf '[setup] %s\n' "$*"; }
have() { command -v "$1" >/dev/null 2>&1; }

mkdir -p bin state runtime images
chmod 700 runtime

# ── 1. core binaries ───────────────────────────────────────────────────────
CORE="dockerd docker containerd containerd-shim-runc-v2 runc ctr docker-proxy docker-init"
missing=""
for b in $CORE; do [ -x "bin/$b" ] || missing="$missing $b"; done
if [ -n "$missing" ]; then
    say "installing binaries:$missing"
    for b in $missing; do
        have "$b" && cp "$(command -v "$b")" "bin/$b"
    done
    missing=""
    for b in $CORE; do [ -x "bin/$b" ] || missing="$missing $b"; done
    if [ -n "$missing" ]; then
        say "still missing:$missing — fetching static bundle $DOCKER_VERSION"
        tmp=$(mktemp -d)
        curl -fsSL "https://download.docker.com/linux/static/stable/x86_64/docker-$DOCKER_VERSION.tgz" \
            | tar -xz -C "$tmp"
        for b in $missing; do
            [ -f "$tmp/docker/$b" ] && cp "$tmp/docker/$b" "bin/$b"
        done
        rm -rf "$tmp"
    fi
fi
chmod +x bin/* 2>/dev/null || true
for b in $CORE; do
    [ -x "bin/$b" ] || { say "ERROR: could not install bin/$b"; exit 1; }
done

# ── 2. rootless helpers ───────────────────────────────────────────────────
for b in rootlesskit slirp4netns; do
    if [ ! -x "bin/$b" ]; then
        if have "$b"; then cp "$(command -v "$b")" "bin/$b"; else
            say "NOTE: $b not found on system — rootless networking may fail;" \
                "install it (e.g. pacman/apt: $b) and re-run"
        fi
    fi
done
if [ ! -x bin/dockerd-rootless.sh ]; then
    say "writing minimal dockerd-rootless.sh fallback"
    cat > bin/dockerd-rootless.sh <<'EOF'
#!/bin/sh
# Minimal stand-in for upstream dockerd-rootless.sh: enter a user+net namespace
# via rootlesskit and run dockerd inside it.
set -eu
HERE=$(cd "$(dirname "$0")" && pwd)
: "${DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR:=$HERE/../runtime/rootlesskit}"
exec rootlesskit \
    --state-dir="$DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR" \
    --net=slirp4netns --mtu=65520 \
    --slirp4netns-sandbox=auto --slirp4netns-seccomp=auto \
    --disable-host-loopback --port-driver=builtin \
    --copy-up=/etc --copy-up=/run \
    --propagation=rslave --detach-netns \
    "$HERE/dockerd" "$@"
EOF
    chmod +x bin/dockerd-rootless.sh
fi
for h in newuidmap newgidmap; do
    have "$h" || { say "ERROR: $h missing (setuid helper from uidmap package)"; exit 1; }
done

# ── 3. subuid/subgid ──────────────────────────────────────────────────────
u=$(id -un)
grep -q "^$u:" /etc/subuid 2>/dev/null || {
    say "ERROR: no subuid entry for $u — sudo usermod --add-subuids 100000-165535 $u"; exit 1; }
grep -q "^$u:" /etc/subgid 2>/dev/null || {
    say "ERROR: no subgid entry for $u — sudo usermod --add-subgids 100000-165535 $u"; exit 1; }

# ── 4. daemon ─────────────────────────────────────────────────────────────
if [ -S "$DOCKER_HOST" ] && ! docker info >/dev/null 2>&1; then
    say "stale socket at $DOCKER_HOST — removing"
    rm -f "$DOCKER_HOST"
fi
if ! docker info >/dev/null 2>&1; then
    say "starting dockerd"
    ./start.sh
fi
docker info >/dev/null 2>&1 || { say "ERROR: dockerd not answering"; exit 1; }
say "daemon up: $(docker version --format '{{.Server.Version}}')"

# ── 5. base image ─────────────────────────────────────────────────────────
if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
    if [ -f "$BASE_TAR" ]; then
        say "loading base image from $BASE_TAR"
        docker load -i "$BASE_TAR" || true
    fi
    if ! docker image inspect "$BASE_IMAGE" >/dev/null 2>&1; then
        say "pulling $BASE_IMAGE"
        docker pull "$BASE_IMAGE"
        say "caching $BASE_TAR for offline machines"
        docker save -o "$BASE_TAR" "$BASE_IMAGE"
    fi
fi

# ── 6. verify ─────────────────────────────────────────────────────────────
say "verifying: docker run --rm $BASE_IMAGE echo ok"
docker run --rm "$BASE_IMAGE" echo "docker ok from $DIR"

say "done. Use it with:  . $DIR/env.sh   (sets DOCKER_HOST + PATH)"