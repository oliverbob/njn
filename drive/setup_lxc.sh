#!/usr/bin/env bash
set -Eeuo pipefail

# Build a persistent Tiny Core Linux LXD base with a small server toolset.
# Run with: ~/Documents/lxc/setup_lxc.sh

readonly IMAGE_ALIAS="tinycore-vps"
readonly INSTANCE="sqb"
readonly STACK_MARKER="tinycore-vps-stack-v1"
readonly TINYCORE_RELEASE="16.x"
readonly SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

say() { printf '\n==> %s\n' "$*"; }
die() { printf 'Error: %s\n' "$*" >&2; exit 1; }

# Run as root directly, or use the privilege tool available on the host.
ROOT_CMD=()
if ((EUID != 0)); then
  if command -v sudo >/dev/null; then
    ROOT_CMD=(sudo)
    sudo -v
  elif command -v doas >/dev/null; then
    ROOT_CMD=(doas)
  else
    die "Run as root or install sudo/doas so packages and LXD can be configured."
  fi
fi
as_root() { "${ROOT_CMD[@]}" "$@"; }

[[ "$(uname -m)" == "x86_64" ]] || die "Tiny Core CorePure64 setup currently supports x86_64 hosts only."

[[ -r /etc/os-release ]] || die "Cannot identify this Linux distribution (/etc/os-release is missing)."
# shellcheck disable=SC1091
. /etc/os-release
distro_id="${ID,,}"
distro_like="${ID_LIKE,,}"
if [[ " $distro_id $distro_like " == *" arch "* ]]; then
  distro_family=arch
elif [[ " $distro_id $distro_like " == *" debian "* ]]; then
  distro_family=debian
elif [[ " $distro_id $distro_like " == *" fedora "* ]]; then
  distro_family=fedora
elif [[ "$distro_id" == alpine ]]; then
  distro_family=alpine
elif [[ "$distro_id" == gentoo ]]; then
  distro_family=gentoo
elif [[ "$distro_id" == *opensuse* || " $distro_like " == *" suse "* ]]; then
  distro_family=suse
else
  distro_family=other
fi
say "Detected ${PRETTY_NAME:-$distro_id}"
[[ -x /snap/bin/lxd ]] && export PATH="/snap/bin:$PATH"

install_packages() {
  case "$distro_family" in
    arch)
      as_root pacman -S --needed --noconfirm "$@"
      ;;
    debian)
      as_root apt-get update
      as_root apt-get install -y "$@"
      ;;
    fedora)
      as_root dnf install -y "$@"
      ;;
    alpine)
      as_root apk add "$@"
      ;;
    suse)
      as_root zypper --non-interactive install "$@"
      ;;
    gentoo)
      as_root emerge --ask "$@"
      ;;
    *)
      die "Cannot install packages for ${PRETTY_NAME:-$distro_id}; install these manually: $*"
      ;;
  esac
}

install_snap_lxd() {
  if ! command -v snap >/dev/null; then
    case "$distro_family" in
      debian|fedora)
        say "Installing snapd from the distribution's configured package repositories"
        install_packages snapd
        as_root systemctl enable --now snapd.socket
        if [[ "$distro_family" == fedora && ! -e /snap ]]; then
          as_root ln -s /var/lib/snapd/snap /snap
        fi
        ;;
      *)
        die "Snap is not installed. To avoid adding an unverified repository, install snapd from your distribution's trusted source and rerun."
        ;;
    esac
  fi

  [[ -x /snap/bin/lxd ]] && export PATH="/snap/bin:$PATH"
  if ! as_root snap list lxd >/dev/null 2>&1; then
    say "Installing Canonical's LXD snap from the stable channel"
    as_root snap install lxd --channel=6/stable
  fi
}

install_lxd() {
  case "$distro_family" in
    arch)
      # The Arch LXD package provides both the daemon (`lxd`) and its CLI (`lxc`).
      say "Installing LXD from Arch repositories"
      install_packages lxd
      ;;
    debian)
      # Debian and Ubuntu use Canonical's official LXD snap.
      install_snap_lxd
      ;;
    fedora)
      # Use the official LXD snap; do not enable third-party COPR repositories.
      install_snap_lxd
      ;;
    alpine)
      say "Installing LXD from Alpine repositories"
      install_packages lxd
      ;;
    gentoo)
      say "Installing LXD from Gentoo's configured package repositories"
      install_packages app-containers/lxd
      ;;
    *)
      if command -v snap >/dev/null; then
        install_snap_lxd
      else
        die "No trusted LXD package source is configured for ${PRETTY_NAME:-$distro_id}. Install LXD from its official distribution instructions, then rerun."
      fi
      ;;
  esac
  # Snap binaries may not be on PATH until a new login shell starts.
  [[ -x /snap/bin/lxd ]] && export PATH="/snap/bin:$PATH"
}
if ! command -v lxd >/dev/null || ! command -v lxc >/dev/null; then
  install_lxd
fi
command -v lxd >/dev/null || die "LXD installation finished, but the lxd command is not on PATH."
command -v lxc >/dev/null || die "LXD installation finished, but the lxc command is not on PATH."

# LXD's `lxd` group grants full administrative control over the daemon. Add
# only the user who invoked this script (never a guessed or unrelated account).
# A script cannot update its parent shell's supplementary groups, so tell the
# user how to activate the membership immediately after adding/checking it.
if getent group lxd >/dev/null; then
  lxd_user="${SUDO_USER:-${USER:-}}"
  if [[ -n "$lxd_user" && "$lxd_user" != root ]] && id -nG "$lxd_user" | tr ' ' '\n' | grep -Fxq lxd; then
    say "User '${lxd_user}' is already in the 'lxd' group"
  elif [[ -n "$lxd_user" && "$lxd_user" != root ]]; then
    say "Adding '${lxd_user}' to the 'lxd' group (this grants full LXD administrative access)"
    if command -v gpasswd >/dev/null; then
      as_root gpasswd -a "$lxd_user" lxd
    elif command -v usermod >/dev/null; then
      as_root usermod -aG lxd "$lxd_user"
    else
      die "Cannot add '${lxd_user}' to 'lxd': neither gpasswd nor usermod is available."
    fi
    lxd_group_refresh=1
  fi
fi

missing_tools=()
for tool in curl gzip cpio tar; do
  command -v "$tool" >/dev/null || missing_tools+=("$tool")
done
if ((${#missing_tools[@]})); then
  install_packages "${missing_tools[@]}"
fi

# Snap manages its own daemon unit; distro packages use lxd.socket or lxd.service.
if command -v snap >/dev/null && as_root snap list lxd >/dev/null 2>&1; then
  as_root snap start lxd
elif command -v systemctl >/dev/null; then
  if systemctl list-unit-files lxd.socket --no-legend 2>/dev/null | grep -q '^lxd\.socket'; then
    as_root systemctl enable --now lxd.socket
  elif systemctl list-unit-files lxd.service --no-legend 2>/dev/null | grep -q '^lxd\.service'; then
    as_root systemctl enable --now lxd.service
  elif ! as_root lxc info >/dev/null 2>&1; then
    die "LXD is installed, but neither lxd.socket nor lxd.service is available to systemd."
  fi
elif command -v rc-service >/dev/null && [[ "$distro_family" == alpine ]]; then
  as_root rc-update add lxd default
  as_root rc-service lxd start
elif ! as_root lxc info >/dev/null 2>&1; then
  die "Cannot start the LXD daemon with this system's service manager."
fi

if ! as_root lxc info >/dev/null 2>&1; then
  say "Initializing LXD with its automatic local storage/network defaults"
  as_root lxd init --auto
fi

if ! as_root lxc image info "local:${IMAGE_ALIAS}" >/dev/null 2>&1; then
  build_dir="$(mktemp -d "${SCRIPT_DIR}/.tinycore-build.XXXXXX")"
  trap 'as_root rm -rf -- "$build_dir"' EXIT
  rootfs="${build_dir}/rootfs"
  mkdir -p "$rootfs"
  archive="${build_dir}/rootfs64.gz"
  selected_version=""

  say "Downloading Tiny Core Linux CorePure64 root filesystem from HTTPS mirrors"
  # Both are listed by the Tiny Core project. Require HTTPS and reject HTTP redirects.
  mirrors=(
    "https://tinycorelinux.mirror-services.net/tinycorelinux"
    "https://distro.ibiblio.org/tinycorelinux"
  )
  for mirror in "${mirrors[@]}"; do
    url="${mirror}/${TINYCORE_RELEASE}/x86_64/release/distribution_files/rootfs64.gz"
    if curl --proto '=https' --proto-redir '=https' --fail --location --silent --show-error \
      --connect-timeout 10 --max-time 180 "$url" --output "$archive"; then
      selected_version="$TINYCORE_RELEASE"
      break
    fi
  done
  [[ -n "$selected_version" ]] || die "Could not download rootfs64.gz from the Tiny Core project's HTTPS mirrors (tried ${TINYCORE_RELEASE}). Check the network and rerun."

  say "Extracting Tiny Core root filesystem"
  as_root sh -c 'cd "$1" && gzip -dc "$2" | cpio -idm --quiet' sh "$rootfs" "$archive"
  [[ -x "${rootfs}/bin/sh" ]] || die "Tiny Core archive did not contain /bin/sh."

  # Keep Tiny Core extensions on the persistent LXD root filesystem, reload its
  # onboot list after each restart, and run its local boot hook.
  as_root rm -f -- "${rootfs}/sbin/init"
  as_root tee "${rootfs}/sbin/init" >/dev/null <<'INIT'
#!/bin/sh
trap 'exit 0' TERM INT HUP
mkdir -p /var/lib/tce/optional /etc/sysconfig /home/tc
chown tc:staff /home/tc
if [ -L /etc/sysconfig/tcedir ]; then rm -f /etc/sysconfig/tcedir; fi
[ ! -e /etc/sysconfig/tcedir ] || exit 1
ln -s /var/lib/tce /etc/sysconfig/tcedir
chown tc:staff /var/lib/tce /var/lib/tce/optional
export TCE_DIR=/var/lib/tce
if [ -x /etc/init.d/dhcp.sh ]; then
  /etc/init.d/dhcp.sh
fi
if [ -x /opt/load-tce-onboot.sh ]; then
  su - tc -c /opt/load-tce-onboot.sh
fi
if [ -x /opt/bootlocal.sh ]; then
  /bin/sh /opt/bootlocal.sh
fi
while :; do
  sleep 3600 &
  wait "$!"
done
INIT
  as_root chmod 0755 "${rootfs}/sbin/init"

  creation_date="$(date -u +%s)"
  cat >"${build_dir}/metadata.yaml" <<META
architecture: x86_64
creation_date: ${creation_date}
properties:
  os: Tiny Core Linux
  release: ${selected_version}
  variant: CorePure64
  description: Tiny Core Linux CorePure64 root filesystem for LXD containers
META

  image_file="${build_dir}/tinycore-lxd-image.tar.gz"
  say "Packing and importing the Tiny Core LXD image"
  as_root tar --numeric-owner --xattrs --acls -C "$build_dir" -czf "$image_file" metadata.yaml rootfs
  as_root lxc image import "$image_file" --alias "$IMAGE_ALIAS"
  as_root rm -rf -- "$build_dir"
  trap - EXIT
else
  say "LXD image '${IMAGE_ALIAS}' already exists; keeping it"
fi

# Replace the previous minimal sqb instance once. Its data is removed as
# explicitly requested; subsequent runs keep the provisioned container.
instance_names="$(as_root lxc list --format csv -c n 2>/dev/null || true)"
if printf '%s\n' "$instance_names" | grep -Fxq "$INSTANCE"; then
  existing_marker="$(as_root lxc config get "$INSTANCE" user.sqb.profile 2>/dev/null || true)"
  if [[ "$existing_marker" != "$STACK_MARKER" ]]; then
    say "Removing the previous '${INSTANCE}' container before rebuilding it"
    as_root lxc delete "$INSTANCE" --force
  fi
fi
status="$(as_root lxc list "$INSTANCE" --format csv -c s 2>/dev/null || true)"
show_instance_log() {
  say "LXD startup log for '${INSTANCE}'"
  as_root lxc info "$INSTANCE" --show-log || true
}

# Tiny Core only needs the POSIX UID/GID range. Use 65,536 IDs instead of
# LXD's 1-billion-ID fallback, and grant that range to root for non-snap LXD.
idmap_size=65536
idmap_base=1000000
idmap_config_args=(--config "security.idmap.size=${idmap_size}")
idmap_config_values=("security.idmap.size=${idmap_size}")
prepare_idmap() {
  local idmap_changed=0

  if command -v snap >/dev/null && as_root snap list lxd >/dev/null 2>&1; then
    # Snap LXD does not use the host's /etc/subuid or /etc/subgid files.
    return
  fi

  if command -v newuidmap >/dev/null && command -v newgidmap >/dev/null; then
    ensure_subid_range() {
      local file="$1"
      local range_end=$((idmap_base + idmap_size))

      if [[ -f "$file" ]] && as_root awk -F: -v base="$idmap_base" -v end="$range_end" \
        '($1 == "root" || $1 == "0") && $2 <= base && ($2 + $3) >= end { covered=1 } END { exit !covered }' \
        "$file" 2>/dev/null; then
        return
      fi

      if [[ -f "$file" ]] && as_root awk -F: -v base="$idmap_base" -v end="$range_end" \
        '$2 < end && ($2 + $3) > base { overlap=1 } END { exit !overlap }' "$file" 2>/dev/null; then
        die "${file} already allocates IDs overlapping ${idmap_base}-${range_end}; resolve that allocation before rerunning."
      fi

      say "Adding ${idmap_size} subordinate IDs for root in ${file}"
      printf 'root:%s:%s\n' "$idmap_base" "$idmap_size" | as_root tee -a "$file" >/dev/null
      idmap_changed=1
    }

    ensure_subid_range /etc/subuid
    ensure_subid_range /etc/subgid
    idmap_config_args+=(--config "security.idmap.base=${idmap_base}")
    idmap_config_values+=("security.idmap.base=${idmap_base}")

    if ((idmap_changed)); then
      running_instances="$(as_root lxc list --format csv -c s | awk '$1 == "RUNNING" { print; exit }')"
      if [[ -n "$running_instances" ]]; then
        die "Subordinate-ID ranges were added. Stop running LXD instances and restart the LXD daemon, then rerun this script."
      fi
      if command -v systemctl >/dev/null && systemctl list-unit-files lxd.service --no-legend 2>/dev/null | grep -q '^lxd\.service'; then
        say "Restarting the LXD daemon to load the new subordinate-ID ranges"
        as_root systemctl restart lxd.service
      elif command -v rc-service >/dev/null && rc-service lxd status >/dev/null 2>&1; then
        say "Restarting LXD to load the new subordinate-ID ranges"
        as_root rc-service lxd restart
      else
        die "Subordinate-ID ranges were added; restart the LXD daemon, then rerun this script."
      fi
    fi
  elif command -v newuidmap >/dev/null || command -v newgidmap >/dev/null; then
    die "Only one of newuidmap/newgidmap is installed. Repair the shadow/subordinate-ID setup before starting containers."
  fi
}

if [[ "$status" != "RUNNING" ]]; then
  prepare_idmap
fi

# Provide a managed NAT bridge for package downloads and container networking.
network_name="${LXC_NETWORK:-lxdbr0}"
if ! as_root lxc network show "$network_name" >/dev/null 2>&1; then
  say "Creating managed NAT bridge '${network_name}' for the container"
  as_root lxc network create "$network_name" ipv4.address=auto ipv4.nat=true ipv6.address=none
fi
network_address="$(as_root lxc network get "$network_name" ipv4.address 2>/dev/null || true)"
network_gateway="${network_address%%/*}"
[[ -n "$network_gateway" && "$network_gateway" != none ]] || \
  die "LXD network '${network_name}' has no IPv4 address for DHCP/DNS. Inspect it with: lxc network show ${network_name}"

if [[ -z "$status" ]]; then
  # A container needs a root disk device. Normally this comes from the
  # default profile, but some LXD projects have a profile without one.
  # Prefer the profile's configured pool; if it has no root pool, infer one
  # only when the server has exactly one storage pool. Set LXC_STORAGE_POOL
  # to choose explicitly when more than one pool is available.
  storage_pool="${LXC_STORAGE_POOL:-}"
  if [[ -z "$storage_pool" ]]; then
    storage_pool="$(as_root lxc profile device get default root pool 2>/dev/null || true)"
  fi
  if [[ -z "$storage_pool" ]]; then
    storage_pool_list="$(as_root lxc storage list --format csv -c n)" || die "Could not list LXD storage pools."
    mapfile -t storage_pools < <(printf '%s\n' "$storage_pool_list" | sed '/^[[:space:]]*$/d')
    if ((${#storage_pools[@]} == 1)); then
      storage_pool="${storage_pools[0]}"
    elif ((${#storage_pools[@]} == 0)); then
      storage_pool="default"
      say "No LXD storage pools are configured; creating a local directory-backed '${storage_pool}' pool"
      as_root lxc storage create "$storage_pool" dir
    else
      die "The default profile has no root disk and multiple storage pools exist. Rerun with LXC_STORAGE_POOL=<pool-name>. Available pools: ${storage_pools[*]}"
    fi
  fi
  as_root lxc storage show "$storage_pool" >/dev/null || die "LXD storage pool '${storage_pool}' does not exist. Set LXC_STORAGE_POOL to an existing pool."

  say "Creating container '${INSTANCE}' from '${IMAGE_ALIAS}' using storage pool '${storage_pool}'"
  if ! as_root lxc launch "local:${IMAGE_ALIAS}" "$INSTANCE" --storage "$storage_pool" "${idmap_config_args[@]}"; then
    show_instance_log
    die "LXD could not start '${INSTANCE}'. Review the startup log above."
  fi
  as_root lxc config set "$INSTANCE" user.sqb.profile "$STACK_MARKER"
elif [[ "$status" != "RUNNING" ]]; then
  say "Starting existing container '${INSTANCE}'"
  as_root lxc config set "$INSTANCE" "${idmap_config_values[@]}"
  if ! as_root lxc start "$INSTANCE"; then
    show_instance_log
    die "LXD could not start '${INSTANCE}'. Review the startup log above."
  fi
else
  say "Container '${INSTANCE}' is already running"
fi

device_names="$(as_root lxc config device list "$INSTANCE" 2>/dev/null || true)"
configured_network=""
if printf '%s\n' "$device_names" | grep -Fxq eth0; then
  configured_network="$(as_root lxc config device get "$INSTANCE" eth0 network 2>/dev/null || true)"
fi
if [[ "$configured_network" != "$network_name" ]]; then
  if printf '%s\n' "$device_names" | grep -Fxq eth0; then
    say "Replacing '${INSTANCE}' eth0 device network '${configured_network:-unset}' with '${network_name}'"
    as_root lxc config device remove "$INSTANCE" eth0
  else
    say "Attaching '${INSTANCE}' to network '${network_name}'"
  fi
  as_root lxc network attach "$network_name" "$INSTANCE" eth0 eth0
fi

if [[ "$(as_root lxc config get "$INSTANCE" user.sqb.profile 2>/dev/null || true)" != "$STACK_MARKER" ]]; then
  die "Container '${INSTANCE}' is not marked as the Tiny Core VPS base; refusing to modify it."
fi

say "Installing persistent Tiny Core extensions and official Caddy/Composer distributions"
if ! as_root lxc exec "$INSTANCE" --env "LXD_DNS_SERVER=${network_gateway}" -- /bin/sh -s <<'PROVISION'
set -eu
mkdir -p /var/lib/tce/optional /etc/sysconfig /opt /home/tc
chown tc:staff /home/tc
if [ -L /etc/sysconfig/tcedir ]; then rm -f /etc/sysconfig/tcedir; fi
[ ! -e /etc/sysconfig/tcedir ] || exit 1
ln -s /var/lib/tce /etc/sysconfig/tcedir
chown tc:staff /var/lib/tce /var/lib/tce/optional
export TCE_DIR=/var/lib/tce

# Update PID 1 in this existing instance as well as in newly built images.
cat > /sbin/init <<'CONTAINERINIT'
#!/bin/sh
trap 'exit 0' TERM INT HUP
mkdir -p /var/lib/tce/optional /etc/sysconfig /home/tc
chown tc:staff /home/tc /var/lib/tce /var/lib/tce/optional
if [ -L /etc/sysconfig/tcedir ]; then rm -f /etc/sysconfig/tcedir; fi
[ ! -e /etc/sysconfig/tcedir ] || exit 1
ln -s /var/lib/tce /etc/sysconfig/tcedir
ifconfig eth0 up 2>/dev/null || true
if [ -x /etc/init.d/dhcp.sh ]; then /etc/init.d/dhcp.sh || true; fi
if [ -x /opt/load-tce-onboot.sh ]; then su - tc -c /opt/load-tce-onboot.sh; fi
if [ -x /opt/bootlocal.sh ]; then /bin/sh /opt/bootlocal.sh; fi
while :; do sleep 3600 & wait "$!"; done
CONTAINERINIT
chmod 0755 /sbin/init

printf '%s\n' 'https://distro.ibiblio.org/tinycorelinux/16.x/x86_64/tcz' > /opt/tcemirror

# The custom minimal init bypasses Tiny Core's normal DHCP startup. The LXD
# NIC may have been attached after the instance started. First call Tiny
# Core's helper, then make a foreground DHCP request so failures are visible.
ifconfig eth0 up
if [ -x /etc/init.d/dhcp.sh ]; then
  /etc/init.d/dhcp.sh || true
fi
if command -v udhcpc >/dev/null 2>&1; then
  udhcpc -f -n -q -i eth0 || true
else
  echo 'udhcpc is missing from this Tiny Core root filesystem.' >&2
fi
network_ready=0
for attempt in 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30; do
  if ifconfig eth0 2>/dev/null | grep -Eq 'inet addr:|inet '; then
    network_ready=1
    break
  fi
  sleep 1
done
[ "$network_ready" = 1 ] || {
  echo 'Tiny Core did not receive a DHCP address on eth0.' >&2
  echo '--- interface ---' >&2
  ifconfig -a >&2 || true
  echo '--- routes ---' >&2
  route -n >&2 || true
  echo '--- DHCP helpers ---' >&2
  ls -l /etc/init.d/dhcp.sh /usr/share/udhcpc/default.script /etc/udhcpc/default.script >&2 2>/dev/null || true
  echo '--- DHCP helper contents ---' >&2
  cat /etc/init.d/dhcp.sh >&2 2>/dev/null || true
  echo '--- udhcpc foreground retry ---' >&2
  if command -v udhcpc >/dev/null 2>&1; then udhcpc -f -n -q -i eth0 >&2 || true; fi
  echo '--- end DHCP diagnostics ---' >&2
  exit 1
}

# Tiny Core's udhcpc hook normally writes resolv.conf. If it did not, use the
# managed LXD bridge's gateway as DNS; LXD's bridge dnsmasq serves that address.
if [ ! -s /etc/resolv.conf ]; then
  if [ -n "${LXD_DNS_SERVER:-}" ]; then
    printf 'nameserver %s\n' "$LXD_DNS_SERVER" > /etc/resolv.conf
  else
    echo 'A DHCP address was assigned, but DNS configuration is missing.' >&2
    echo '--- interface ---' >&2
    ifconfig -a >&2 || true
    echo '--- routes ---' >&2
    route -n >&2 || true
    echo '--- resolver ---' >&2
    cat /etc/resolv.conf >&2 2>/dev/null || true
    exit 1
  fi
fi

if ! su - tc -c 'export TCE_DIR=/var/lib/tce; export TCEDIR=/var/lib/tce; tce-load -wi curl git net-tools mariadb postgresql-16 php-8'; then
  echo 'Tiny Core extension installation failed. Network state follows for diagnosis:' >&2
  ifconfig -a >&2 || true
  route -n >&2 || true
  cat /etc/resolv.conf >&2 || true
  exit 1
fi

cat > /opt/load-tce-onboot.sh <<'LOADONBOOT'
#!/bin/sh
set -e
export TCE_DIR=/var/lib/tce
export TCEDIR=/var/lib/tce
if [ -r /etc/sysconfig/tcedir/onboot.lst ]; then
  while IFS= read -r extension; do
    [ -n "$extension" ] && /usr/bin/tce-load -i "$extension"
  done < /etc/sysconfig/tcedir/onboot.lst
fi
LOADONBOOT
chmod 0755 /opt/load-tce-onboot.sh

# Official Caddy Linux binary distribution.
mkdir -p /usr/local/bin
curl --fail --location --silent --show-error \
  'https://caddyserver.com/api/download?os=linux&arch=amd64' \
  -o /usr/local/bin/caddy
chmod 0755 /usr/local/bin/caddy

# Verify the Composer installer against its official SHA-384 signature.
curl --fail --location --silent --show-error \
  https://getcomposer.org/installer -o /tmp/composer-setup.php
expected="$(curl --fail --location --silent --show-error https://composer.github.io/installer.sig)"
actual="$(php -r 'echo hash_file("sha384", "/tmp/composer-setup.php");')"
if [ -z "$expected" ] || [ "$expected" != "$actual" ]; then
  rm -f /tmp/composer-setup.php
  echo 'Composer installer checksum verification failed' >&2
  exit 1
fi
php /tmp/composer-setup.php --install-dir=/usr/local/bin --filename=composer
rm -f /tmp/composer-setup.php

cat > /opt/bootlocal.sh <<'BOOTLOCAL'
#!/bin/sh
# Tiny Core loads installed extensions from its persistent onboot list.
# Configure and start database/web services separately for each cloned user.
exit 0
BOOTLOCAL
chmod 0755 /opt/bootlocal.sh
PROVISION
then
  say "LXD bridge configuration for '${network_name}'"
  as_root lxc network show "$network_name" || true
  say "LXD live network status for '${network_name}'"
  as_root lxc network info "$network_name" || true
  printf 'ipv4.dhcp: '
  as_root lxc network get "$network_name" ipv4.dhcp || true
  say "Expanded network devices for '${INSTANCE}'"
  as_root lxc config show "$INSTANCE" --expanded || true
  die "Tiny Core stack installation failed. The container was kept for inspection: lxc exec ${INSTANCE} -- /bin/sh"
fi

# Publish a reusable clean base image; the running sqb container remains usable.
as_root lxc stop "$INSTANCE" --timeout 60
if as_root lxc image info local:sqb-base >/dev/null 2>&1; then
  as_root lxc image delete local:sqb-base
fi
as_root lxc publish "$INSTANCE" --alias sqb-base
as_root lxc start "$INSTANCE"

say "Ready. Open a shell with: lxc exec ${INSTANCE} -- /bin/sh"
say "Create a fresh per-user container with: lxc launch local:sqb-base USERNAME --storage ${storage_pool} --network ${network_name}"
say "Installed: MariaDB (MySQL-compatible), PostgreSQL 16, PHP 8, Caddy, Composer, Git, net-tools, and curl."
say "The managed container network is '${network_name}'. Set LXC_NETWORK to select another bridge."
if [[ "${lxd_group_refresh:-0}" == 1 ]]; then
  say "For immediate LXD access, run: newgrp lxd; then try: lxc list"
  say "Alternatively, log out and back in to refresh group membership."
elif getent group lxd >/dev/null && [[ -n "${SUDO_USER:-${USER:-}}" ]] && \
  id -nG "${SUDO_USER:-${USER:-}}" | tr ' ' '\n' | grep -Fxq lxd; then
  say "If this terminal still gets socket permission denied, run 'newgrp lxd' or log out and back in."
fi
