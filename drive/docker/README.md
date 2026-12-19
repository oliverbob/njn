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
| `env.sh` | `source` to set `DOCKER_HOST` + `PATH` for this daemon |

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