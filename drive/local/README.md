# drive/local — the Local drive

The whole drive/identity model lives in `../SANDBOXD.md`; the short version
for this directory below.

The **Local** tab of the sophia drive browser (sandboxd `/v1/fs/*`,
`drive=local`) browses the root filesystem of the dedicated `ubuntu`
container — the owner of this PC's only running ubuntu box:

| piece | where |
|---|---|
| Local tab tree | `ubuntu` container rootfs (`/bin`, `/etc`, `/home`, …) |
| this directory | bind-mounted into the container as `/workspace` **and** as `/var/www` — one tree: the Local tab, the Websites pane and the hosting workspace are all this directory |
| provisioning | `./run.sh` (ensure_local_container); `--restart unless-stopped` keeps it up |
| fallback | container not running → the Local tab serves this directory directly |
| override | `SOPHIA_LOCAL_CONTAINER` (name of the backing container), unset = `ubuntu` |

Gating in LIVE mode: the token-less loopback superadmin and admins pass the
local-drive gate; other logged-in users need `LOCAL_KEY`
(`X-Sophia-Local-Key`; mint/rotate from the admin console).

The **Cloud** tab is a different backing per caller — see
`../production/README.md`.
