# Local Docker profile — how to run and configure your own Docker

This directory (`drive/docker/local/`) is the **local** profile of the portable
rootless Docker in this repo. Two ways to use it:

1. **The shared preconfigured instance** — already set up, zero config.
2. **Your own profile** — copy the pattern, get your own data root and socket.

## 1. The shared preconfigured instance

The local daemon stores everything under `drive/docker/state/local/docker`
(repo tree, gitignored) and listens on:

```
drive/docker/runtime/local/docker.sock
```

Use it from any shell on this machine:

```sh
cd <repo>/drive/docker
./start.sh local                 # start (idempotent; clears stale sockets)
. ./env.sh                       # exports DOCKER_HOST for profile "production"
SOPHIA_DOCKER_PROFILE=local . ./env.sh   # ...or for local
# or point anything manually:
export DOCKER_HOST=unix://$PWD/runtime/local/docker.sock
export PATH=$PWD/bin:$PATH      # docker CLI lives here
docker ps
```

Notes:

- Rootless: containers run as your uid; no sudo anywhere.
- Published ports bind above 1024 on the host.
- Logs: `runtime/local/dockerd.log`; stop with `./stop.sh local`.
- The instance is intentionally empty of images until you pull one; that is
  the point — it is *your* scratch space, not a mirror of production.

## 2. Your own profile (recommended per user)

Never fight over the shared instance: give yourself a profile directory.

```sh
cd <repo>/drive/docker
mkdir -p myname
cat > myname/config.env <<'EOF'
# myname profile: data root for my containers
DATA_ROOT=$DIR/state/myname/docker
EOF
SOPHIA_DOCKER_PROFILE=myname ./start.sh
SOPHIA_DOCKER_PROFILE=myname . ./env.sh
```

Everything (socket, pid, log, data root) is then namespaced under
`runtime/myname/` and `state/myname/`. `start.sh`, `stop.sh`, `env.sh` and
`setup.sh` all read the profile from `$SOPHIA_DOCKER_PROFILE` or the first
argument. Add your profile dir to `.gitignore` if you keep it out of commits.

## 3. Pointing other tools at a profile

- **docker CLI**: `DOCKER_HOST=unix:///abs/path/runtime/<profile>/docker.sock`
- **compose**: same env var, or `docker context create local --docker host=unix://...`
- **sandboxd / scripts**: they default to the `production` socket; override
  with the `DOCKER_HOST` env var shown above.

## 4. Troubleshooting

- `start.sh` refuses to start if a live daemon owns the profile's socket; a
  stale socket (daemon dead) is cleaned automatically.
- Daemon won't come up: read `runtime/<profile>/dockerd.log`.
- Bolt/lock timeouts after a hard kill: make sure no leftover `dockerd` or
  `containerd` from that profile is alive (`pgrep -af docker`), then retry.
- Never point a profile's data root at a fuse/mergerfs mount or NFS share —
  the overlay graph driver needs a real filesystem.

## 5. What is where

| thing | path |
|---|---|
| this guide | `drive/docker/local/README.md` |
| local data root | `drive/docker/state/local/docker` |
| local socket/log | `drive/docker/runtime/local/` |
| production data root | `/srv/data/sophiadock` (see `drive/docker/production/`, gitignored) |
| binaries | `drive/docker/bin/` |