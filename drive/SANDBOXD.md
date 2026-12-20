# sandboxd — the drive/filesystem service

`tools/sandboxd.py` is the loopback-only HTTP service behind every drive in the
web UI. This file is the canonical map of what serves what, who sees it, and
where the state lives. Companion notes: `drive/local/README.md`,
`drive/production/README.md`, `drive/INCUS.md`.

## Running it

- Started by `run.sh` (`ensure_sandboxd`) when `LIVE=true`; pid in
  `drive/sandboxd.pid`, log in `drive/sandboxd.log`. Port `SANDBOX_PORT`
  (default 8091), bound to loopback only.
- **Edits to `tools/sandboxd.py` need a restart** — there is no auto-reload:
  kill the pid from `drive/sandboxd.pid`, relaunch the same way. (When scripting
  the restart, keep the pkill pattern from matching your own command line, or
  you kill your shell.)
- Two consumers: the engine-port UI (`:8003`) talks to it **directly**; the
  harness-port UI (`:2020`, and the https tunnel) reaches it **through the
  harness proxy** (`/v1/fs/*`, `/v1/drive*`, `/v1/sandboxes`, `/v1/ui-state`),
  which forwards the session token and sandboxd re-validates it.

## Identity

| request | identity |
|---|---|
| valid session token (`X-Sophia-Token`, `Bearer`, `?token=`) | `(user, admin)` from the harness verify call |
| no token, loopback client | superadmin: user `"local"`, admin (`_REQ_LOCAL_SUPER`) — the pre-LIVE path, what `:8003` runs as |
| no token, not loopback | `401 login required` |

## Drives: what backs each tab, per caller

| drive | superadmin (`:8003`) | logged-in user (`:2020`) |
|---|---|---|
| `mycomputer` | home of the OS user running sandboxd | same (shared root) |
| `local` | `ubuntu` container rootfs | same `ubuntu` container rootfs, gated by `LOCAL_KEY` |
| `production` (Cloud) | directory `SOPHIA_PRODUCTION_ROOT` (default `/srv/data/sophiadock`) | the caller's own production docker container rootfs |
| `www` (Websites) | `ubuntu` container `/var/www`; response carries `host` twin = `./drive/local` | the caller's own container `/var/www` (admin → admin's box) |

Outside LIVE mode (`LIVE` unset/false) local/production/www fall back to the
incus containers (`sophia-test2` / `sophia-test3`, see `INCUS.md`).

`local` and `www` for the superadmin are the **same tree**: `./drive/local` is
bind-mounted into the `ubuntu` container as both `/workspace` and `/var/www`,
so the Local tab, the Websites pane and host-side edits never diverge.

## Containers

- `ubuntu` (`SOPHIA_LOCAL_CONTAINER`, default `ubuntu`): the local drive box.
  Mounts: `drive/local → /workspace`, `drive/local → /var/www`. Created/ensured
  by `run.sh` (`ensure_local_container`), `--restart unless-stopped`.
- `docker-<hex>` per user: production boxes from `_production(user)`, listed in
  the sandboxd state file; this is the Cloud drive for logged-in users and
  `/var/www` for their Websites pane.
- incus `sophia-test2`/`sophia-test3`: non-LIVE fallbacks only.

## UI state persistence (survives reloads, storage-blocked or not)

- Server mirror: `GET/POST /v1/ui-state?key=<user|"local">` → JSON
  `{rnav, panel}` in `~/.config/sophia/ui-state/<key>.json`. The page pushes it
  (debounced) on every panel/nav change and pulls it at parse time and after
  auth, applying it over the localStorage restore.
- localStorage keys: `sophia.rnav` (nav fold), `sophia.ui` (panel/tab/bottom/
  expanded/sel/webopen), `sophia.hostpanel`, `sophia.drw`/`sophia.hrw` (panel
  widths), `sophia.theme`, `sophia.token`, `sophia.termh`.
- Boot probe toast policy: silent when localStorage works; on http origins
  silent whenever the mirror is reachable; warns only when **both** channels
  are down (or https + dead storage + no mirror), naming the real failure.

## Engine-port UI differences (`:8003`)

- `SB_ENGINE_ORIGIN` (session fetch answers `not_found_error`) hides the
  Sandboxes nav button and force-closes the sheet: this box serves drives only.
- No harness in front, so the UI talks to sandboxd straight on loopback.

## Reading fs responses

- `root` strings: `docker:<ct>` / `docker:<ct>:<base>`, `incus:<ct>`, or an
  absolute host path; `host` (only for the ubuntu-backed www) is the host-side
  twin. `drWorkspaceOf()` maps these to `{kind: host|ct|docker, ct, path}` for
  chat-workspace directives and terminals.
- The app script runs in an isolated scope; `window.__sophia` exposes
  `{drRoots, drHostRoots, drWorkspaceOf, hostWorkspace}` for headless checks.

## Debugging cheatsheet

- Restart: `kill $(cat drive/sandboxd.pid)` then relaunch with
  `SOPHIA_AUTH_URL=http://127.0.0.1:2020` (harness verify endpoint).
- CDP probes: attach the debugger **before** navigating, or boot-time exceptions
  are missed; `Runtime.evaluate` cannot see IIFE-scoped app globals (use
  `window.__sophia`).
- Smoke: `curl 'http://127.0.0.1:8091/v1/fs/list?drive=www&path='` — expect
  `root: docker:ubuntu:/var/www` plus a `host` twin when the ubuntu container
  backs it.
