#!/bin/sh
# install-boot.sh — make the production docker survive reboots.
#
# Writes a systemd USER service (~/.config/systemd/user/sophia-docker.service)
# that runs boot.sh at boot, and enables lingering so it runs without anyone
# logging in. Idempotent; re-run after moving the repo or changing the profile.
#
#   ./install-boot.sh [profile]        (default: production)
#
# No systemd? Run boot.sh from your init system or a cron @reboot entry:
#   @reboot /path/to/drive/docker/boot.sh production
set -eu

DIR=$(cd "$(dirname "$0")" && pwd)
PROFILE="${1:-${SOPHIA_DOCKER_PROFILE:-production}}"
REPO=$(cd "$DIR/../.." && pwd)
CFG="$DIR/$PROFILE/config.env"
[ -f "$CFG" ] || { echo "install-boot.sh: no config at $CFG" >&2; exit 1; }
# shellcheck disable=SC1090
. "$CFG"   # DATA_ROOT

# deepest mountpoint at/above DATA_ROOT — what systemd should wait for
MP="$DATA_ROOT"
while [ "$MP" != "/" ] && ! grep -qE " $MP " /proc/mounts; do MP=$(dirname "$MP"); done

UNIT_DIR="$HOME/.config/systemd/user"
mkdir -p "$UNIT_DIR"
if [ "$MP" != "/" ]; then
    sed -e "s|@REPO@|$(cd "$DIR/../.." && pwd)|g" -e "s|@PROFILE@|$PROFILE|g" \
        -e "s|@MOUNT@|$MP|g" "$DIR/sophia-docker.service.in" > "$UNIT_DIR/sophia-docker.service"
else
    # DATA_ROOT is on the boot filesystem — nothing to wait for
    sed -e "s|@REPO@|$(cd "$DIR/../.." && pwd)|g" -e "s|@PROFILE@|$PROFILE|g" \
        -e "/RequiresMountsFor=/d" "$DIR/sophia-docker.service.in" > "$UNIT_DIR/sophia-docker.service"
fi

command -v systemctl >/dev/null 2>&1 || {
    echo "install-boot.sh: systemctl not found — run boot.sh from your init/cron @reboot instead" >&2
    exit 1
}
systemctl --user daemon-reload
systemctl --user enable --now sophia-docker.service

# linger: start the service at boot, before any login
if command -v loginctl >/dev/null 2>&1; then
    if ! loginctl show-user "${USER:-$(id -un)}" -p Linger 2>/dev/null | grep -q 'Linger=yes'; then
        echo "install-boot.sh: enabling linger for ${USER:-$(id -un)} (service must run without a login)"
        loginctl enable-linger "${USER:-$(id -un)}" 2>/dev/null ||
            echo "  enable-linger failed — ask an admin: sudo loginctl enable-linger ${USER:-$(id -un)}" >&2
    fi
fi

systemctl --user --no-pager --status sophia-docker.service 2>&1 | head -4 || true
echo "install-boot.sh: done — production docker now comes up at boot"