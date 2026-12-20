#!/bin/sh
# boot.sh — bring the portable production docker up at boot (or by hand).
#
# Order matters: the data drive (DATA_ROOT in <profile>/config.env) must be
# mounted BEFORE dockerd starts — otherwise dockerd happily creates its data
# root on the boot disk and fills it. This script:
#   1. mounts the data drive when config.env declares MOUNT_DEVICE +
#      MOUNT_POINT (otherwise just verifies the drive is mounted and fails
#      loudly — fstab is the preferred production mechanism);
#   2. starts dockerd via start.sh (no-op when it is already running).
#
# Containers with a restart policy (sandboxd creates them with
# --restart unless-stopped) come back on their own once dockerd is up.
#
# Usage: boot.sh [profile]        (default: production / SOPHIA_DOCKER_PROFILE)
set -eu

DIR=$(cd "$(dirname "$0")" && pwd)
PROFILE="${1:-${SOPHIA_DOCKER_PROFILE:-production}}"
CFG="$DIR/$PROFILE/config.env"
[ -f "$CFG" ] || { echo "boot.sh: no profile config at $CFG" >&2; exit 1; }
# shellcheck disable=SC1090
. "$CFG"   # defines DATA_ROOT (may reference $DIR); optionally MOUNT_DEVICE/MOUNT_POINT

# deepest mountpoint at or above a path (space-containing paths not supported)
mount_of() {
    p="$1"
    while [ "$p" != "/" ]; do
        if grep -qE " $p " /proc/mounts 2>/dev/null; then printf '%s\n' "$p"; return; fi
        p=$(dirname "$p")
    done
    printf '%s\n' "/"
}

# ── 1. the data drive ───────────────────────────────────────────────────────
if [ -n "${MOUNT_DEVICE:-}" ] && [ -n "${MOUNT_POINT:-}" ]; then
    if ! grep -qE " $MOUNT_POINT " /proc/mounts 2>/dev/null; then
        mkdir -p "$MOUNT_POINT"
        if ! mount "$MOUNT_DEVICE" "$MOUNT_POINT"; then
            echo "boot.sh: mount $MOUNT_DEVICE -> $MOUNT_POINT failed (needs root?)" >&2
            echo "  prefer an fstab entry; boot.sh will pick the mount up on next boot" >&2
            exit 1
        fi
        echo "boot.sh: mounted $MOUNT_DEVICE on $MOUNT_POINT"
    fi
fi

MP=$(mount_of "$DATA_ROOT")
if [ "${DATA_ON_ROOTFS:-0}" != 1 ] && [ "$MP" = "/" ]; then
    echo "boot.sh: DATA_ROOT ($DATA_ROOT) sits on the boot filesystem — the data" >&2
    echo "  drive is NOT mounted. Add it to fstab (or set MOUNT_DEVICE +" >&2
    echo "  MOUNT_POINT in $CFG), or set DATA_ON_ROOTFS=1 if this is intended." >&2
    exit 1
fi

# ── 2. dockerd ──────────────────────────────────────────────────────────────
SOCK="$DIR/runtime/$PROFILE/docker.sock"
if [ -S "$SOCK" ] && DOCKER_HOST="unix://$SOCK" "$DIR/bin/docker" info >/dev/null 2>&1; then
    echo "boot.sh: dockerd ($PROFILE) already up"
    exit 0
fi
exec "$DIR/start.sh" "$PROFILE"