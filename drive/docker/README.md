# `docker/` — Portable rootless Docker

Self-contained, **rootless** Docker installation (Docker CE 29.10.2 static binaries +
official `dockerd-rootless.sh`), alongside `lxd-local/`. Everything lives inside this
directory — no root, no system-wide daemon, no files outside `drive/docker/`.

## Layout

| Path | Purpose |
|---|---|
| `bin/` | `docker`, `dockerd`, `containerd`, `runc`, `docker-proxy`, `docker-init`, `ctr` + `dockerd-rootless.sh` / `dockerd-rootless-setuptool.sh` |
| `state/` | Docker data (images, containers, volumes) — `XDG_DATA_HOME` |
| `runtime/` | Socket (`docker.sock`), rootlesskit state, `dockerd.log`, pidfile — `XDG_RUNTIME_DIR` (chmod 700) |
| `start.sh` | Launches the daemon in the background, waits for the socket |
| `stop.sh` | Stops the daemon and cleans up child processes |
| `boot.sh` | Mount-aware boot: verifies the data drive is mounted, then starts the daemon (idempotent) |
| `install-boot.sh` | Installs a systemd **user** service (+ linger) so the daemon comes up at boot, unattended |
| `env.sh` | `source` to set `DOCKER_HOST` + `PATH` for this daemon |

## Boot persistence (survives restarts)

The production profile's data root (`production/config.env` → `DATA_ROOT`,
on the nvme data disk) must be mounted **before** dockerd starts — otherwise
dockerd would create its data root on the boot disk. `boot.sh` enforces that
order and fails loudly when the drive is missing (set `DATA_ON_ROOTFS=1` in
`config.env` only if the data root legitimately lives on the boot filesystem).

```sh
./install-boot.sh            # once: systemd user service + loginctl enable-linger
```

After that, every boot: drive mount (fstab/systemd) → dockerd → and all
containers come back on their own — sandboxd creates them with
`--restart unless-stopped`, so user sandboxes and production containers are
relaunched by dockerd with no further action. `run.sh` also calls
`boot.sh` (via `ensure_dockerd`) before starting sandboxd in LIVE mode.

## Usage

```sh
./start.sh                      # start the daemon
. ./env.sh                      # point the docker CLI at it
docker run --rm hello-world
./stop.sh
```

Or one-off:

```sh
DOCKER_HOST=$PWD/runtime/docker.sock ./bin/docker ps
```

## Sandboxes (per-user OS environments)

`tools/sandboxd.py` (repo root) turns this docker into a multi-tenant sandbox
allocator: each sandbox is one container pinned to a unique IPv4 from a
bijectively-mapped pool (default `100.64.0.0/10`, ~4.19M addresses; set
`SANDBOX_POOL` to an isolated overlay prefix for the full 2^32 index space).
Tenants are isolated via the `X-Sophia-Tenant` header; the sophia web UI's
**Sandboxes** sheet (header button) manages them: create (ubuntu:24.04 or
alpine:3.20), start/stop, exec, logs, remove — each box reachable at its own
IP inside the `sophia-sandbox` bridge network.

```sh
python3 tools/sandboxd.py &                 # listens on 127.0.0.1:8091
curl -s localhost:8091/v1/pool              # pool stats
curl -s -X POST localhost:8091/v1/sandboxes \
     -H 'Content-Type: application/json' -d '{"tenant":"alice","image":"ubuntu:24.04"}'
```

State lives in `drive/sandboxd/state.json`; containers carry
`sandbox.managed=1` + `sandbox.tenant=<t>` labels so stray containers are
never touched.

## Storage location (expandable)

The daemon's data root is **not** inside this directory: `state/docker` is a
symlink to `/srv/data/sophiadock` on `/dev/nvme1n1` (ext4, mounted at `/srv/data`
via fstab UUID with `nofail`). That disk also holds ~132 GB of old home
backups, so docker gets a dedicated subdirectory — non-destructive. If those
backups are ever disposable, wiping the disk frees the full ~931 GB for docker.

Growing it later, in order of preference:

1. **Move the symlink** — stop docker, `mv` the data root to a bigger disk,
   `ln -s` again. Nothing else changes.
2. **LVM rebuild** — repurpose the disk as a PV so future disks can be
   `vgextend`'d and the fs grown online (`resize2fs`/`xfs_growfs`).
3. **Mergerfs pool for volumes only** — `/srv/pool` (see repo pool tooling)
   can back container *volumes*; the graph driver itself must stay on a real
   filesystem (overlay2/fuse-overlayfs do not work on fuse unions).

## Profiles: production vs local

`start.sh`/`stop.sh`/`env.sh`/`setup.sh` take a profile (first arg or
`SOPHIA_DOCKER_PROFILE`, default `production`):

| profile | config | data root | socket |
|---|---|---|---|
| `production` | `production/config.env` (gitignored) | `/srv/data/sophiadock` (nvme1n1) | `runtime/production/docker.sock` |
| `local` | `local/config.env` | `state/local/docker` (repo tree, gitignored) | `runtime/local/docker.sock` |

Each profile owns `runtime/<profile>/` (socket, pid, log) and
`state/<profile>/` (dockerd's XDG data home; `docker` inside it symlinks to
the profile's `DATA_ROOT`). Switch with:

```sh
./start.sh production        # or: SOPHIA_DOCKER_PROFILE=local ./start.sh local
. ./env.sh                   # honors SOPHIA_DOCKER_PROFILE too
```

## Notes

- Runs via `rootlesskit` + `slirp4netns` (system packages; user namespaces, subuid/subgid
  for this user, and `newuidmap`/`newgidmap` are required — all present on this host).
- Coexists with the system-wide root `dockerd`: separate socket, data dir, and network
  namespace. Published container ports bind above 1024 on the host.
- The daemon is **not** managed by systemd; it dies with a reboot. Just run `./start.sh`.
- Version pinned at 29.10.2 (static bundle from download.docker.com, plus the
  `docker-ce-rootless-extras` scripts). To upgrade: swap `bin/` with a newer static
  bundle and re-copy the rootless scripts.

## One-shot setup on any machine

```sh
./setup.sh
```

Idempotent provisioning, safe to re-run:

1. copies the Docker binaries from the system when present, else fetches the pinned
   static bundle into `bin/`;
2. checks `rootlesskit` / `slirp4netns` / `newuidmap` / `newgidmap` and the
   subuid/subgid entries (errors with the exact fix when missing);
3. starts the daemon via `start.sh` (clears a stale socket first);
4. ensures a base image: loads `images/base.tar` when present (bundled —
   `alpine:3.20`), else pulls `BASE_IMAGE` and caches the tar for offline reuse;
5. smoke-tests with `docker run --rm "$BASE_IMAGE" echo ok`.

Override with `BASE_IMAGE=... DOCKER_VERSION=... ./setup.sh`. Afterwards use it as
documented above (`. ./env.sh`), or point any client at
`DOCKER_HOST=unix://$PWD/runtime/docker.sock`.

## Images

Exactly one base image is kept: **`ubuntu:24.04`** (Noble — the real Ubuntu base
server), the default `BASE_IMAGE`. It is cached as `images/ubuntu-24.04.tar`
(31 MB, gitignored); on another machine copy it and `docker load -i`, or just
`docker pull ubuntu:24.04`. Smoke test:
`docker run --rm ubuntu:24.04 grep PRETTY /etc/os-release`.
Earlier extras (alpine `base.tar`, hello-world) were removed on purpose —
setup.sh no longer pulls them; point `BASE_IMAGE=` elsewhere only if you want
a different base.