#!/bin/sh
# Start the portable rootless Docker daemon for this directory.
#
# Profile (first arg, or SOPHIA_DOCKER_PROFILE; default production):
#   production  data root /srv/data/sophiadock (nvme1n1, beside wwwbak/)
#   local       data root state/local/docker (repo tree, gitignored)
# Each profile gets its own runtime dir (socket, pid, logs) under runtime/<profile>.
set -eu

DIR=$(cd "$(dirname "$0")" && pwd)
PROFILE="${1:-${SOPHIA_DOCKER_PROFILE:-production}}"
CFG="$DIR/$PROFILE/config.env"
[ -f "$CFG" ] || { echo "start.sh: no profile config at $CFG" >&2; exit 1; }
# shellcheck disable=SC1090
. "$CFG"   # defines DATA_ROOT (may reference $DIR)

export XDG_RUNTIME_DIR="$DIR/runtime/$PROFILE"
export XDG_DATA_HOME="$DIR/state/$PROFILE"
export DOCKERD_ROOTLESS_ROOTLESSKIT_STATE_DIR="$XDG_RUNTIME_DIR/rootlesskit"
export PATH="$DIR/bin:$PATH"

mkdir -p "$XDG_RUNTIME_DIR" "$XDG_DATA_HOME" "$(dirname "$DATA_ROOT")"
chmod 700 "$XDG_RUNTIME_DIR"

# dockerd's rootless data root defaults to $XDG_DATA_HOME/docker; link that to
# the profile's DATA_ROOT so the real storage lives wherever the config says.
if [ "$DATA_ROOT" != "$XDG_DATA_HOME/docker" ] && [ ! -e "$XDG_DATA_HOME/docker" ]; then
    ln -s "$DATA_ROOT" "$XDG_DATA_HOME/docker"
fi

if [ -S "$XDG_RUNTIME_DIR/docker.sock" ]; then
    PIDF="$XDG_RUNTIME_DIR/dockerd.pid"
    if [ -f "$PIDF" ] 2>/dev/null && kill -0 "$(cat "$PIDF" 2>/dev/null)" 2>/dev/null; then
        echo "dockerd ($PROFILE) already running: $XDG_RUNTIME_DIR/docker.sock" >&2
        exit 1
    fi
    echo "start.sh: stale socket/pid for $PROFILE — cleaning" >&2
    rm -f "$XDG_RUNTIME_DIR/docker.sock" "$PIDF"
fi

nohup "$DIR/bin/dockerd-rootless.sh" >"$XDG_RUNTIME_DIR/dockerd.log" 2>&1 &
echo $! > "$XDG_RUNTIME_DIR/dockerd.pid"

i=0
while [ $i -lt 60 ]; do
    if [ -S "$XDG_RUNTIME_DIR/docker.sock" ]; then
        echo "dockerd ($PROFILE) up: $XDG_RUNTIME_DIR/docker.sock (pid $(cat "$XDG_RUNTIME_DIR/dockerd.pid"))"
        echo "log: $XDG_RUNTIME_DIR/dockerd.log"
        exit 0
    fi
    sleep 0.5
    i=$((i + 1))
done

echo "dockerd did not come up in time; see log:" >&2
tail -20 "$XDG_RUNTIME_DIR/dockerd.log" >&2 || true
exit 1