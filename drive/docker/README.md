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