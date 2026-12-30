# `drive/` — Local Infrastructure & Scratch Directory

This directory holds environment setup tooling and local infrastructure for the dev host. It is **not** part of any engine source tree in this repo and is not built or installed.

## Contents

| Path | Purpose |
|---|---|
| `setup_lxc.sh` | Builds a persistent **Tiny Core Linux 16.x LXD base** with a small VPS toolset, then creates the `sqb` instance. Run with `sudo` (or via `sudo`/`doas` wrapper — the script self-elevates). |
| `lxd-local/` | **Portable, user-mode LXD installation** (unpacked `usr/` + per-user state). Does not require root or snap. |

## Portable LXD (`lxd-local/`)

Everything LXD needs lives under `lxd-local/` so no system-wide install is required:

- `usr/bin/lxd`, `usr/bin/lxc` — the daemons/CLI.
- `usr/lib/` — bundled shared libraries (set `LD_LIBRARY_PATH`).
- `state/` — all LXD state: `containers/`, `profiles/`, `images/`, `cache/`, `logs/`, `sockets/`, `backups/`, plus `env.sh`.

### Quick check: is it running?

```bash
cd <repo>/drive/lxd-local/state

# 1. Any lxd process alive?
pgrep -af lxd || echo "lxd is NOT running"

# 2. Any listening socket?
ls -la sockets/            # empty = no daemon
ss -xl | grep -i lxd       # unix sockets

# 3. Any containers?
ls containers/             # empty = no containers created

# 4. Daemon log tail
tail -f logs/lxd.log
```

### Start it (no root)

```bash
. drive/lxd-local/state/env.sh   # sets LXD_DIR, LD_LIBRARY_PATH, PATH
lxd --group users &               # or: nohup lxd > logs/lxd.out 2>&1 &
lxc list                          # verify
```

### Create the `sqb` container

`setup_lxc.sh` is designed for a **system** LXD install (snap/apt). To use the portable tree instead, point it at the local binaries and state dir before running, e.g.:

```bash
export PATH="$PWD/drive/lxd-local/usr/bin:$PATH"
export LXD_DIR="$PWD/drive/lxd-local/state"
sudo -E ./drive/setup_lxc.sh
```

(Review the script first — it installs packages and configures networking on the host.)

## Notes

- The `state/` tree was initialized on this host (dirs + `env.sh` present) but **no daemon is currently running and no containers exist**.
- Nothing in here is referenced by any CMake build in this repo; it is safe to delete without affecting any engine here.