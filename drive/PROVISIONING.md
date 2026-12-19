# Provisioning pipeline

Scripts live in `drive/incus-scripts/`. They are idempotent-ish and safe to re-run; the
final state they produce is documented in `INCUS.md`.

## The scripts

| Script | Role |
|---|---|
| `install-incus-stack.sh` | In-instance installer: apt update, git/curl/gnupg/ca-certificates, Caddy repo + keyring, caddy/php/mysql-server/php-fpm, `systemctl enable --now` on the services |
| `finish-chain4.sh` | **The working end-to-end chain**: (re)launch `ubuntu-base` from the image, fix guest DNS, run the installer, delete the old bare image to free the alias, `incus publish ubuntu-base --alias ubuntu-server-base --force`, verify |
| `finish-chain.sh`, `finish-chain2.sh`, `finish-chain3.sh` | Earlier iterations, kept for history. Each died on one of the pitfalls below; the next script fixes it |
| `nettest.py` | Egress probe: TCP-connect matrix (gateway ports, host LAN, 1.1.1.1) run inside the instance |

## Pitfalls these scripts encode (learned the hard way)

1. **Deb822 one-line sources**: suite and component are space-separated —
   `deb [signed-by=…] <uri> any-version main`. Writing `any-version/main` yields
   `E: Malformed entry 1 in list file … (Component)` and every later apt step fails.
2. **`incus publish` on a running instance needs `--force`** (it stops, publishes, restarts).
   Without it the publish silently produces nothing and downstream steps bake an empty image.
3. **Publishing onto an existing alias errors** (`Aliases already exists`). Free the alias by
   deleting the old image first; find its fingerprint from `incus image list` (the table's
   box-drawing borders shift column numbers — match the hex fingerprint with a regex, not a
   column index).
4. **apt lock leftovers**: a killed installer leaves `/var/cache/apt/archives/lock` held; the
   chain pkills stray `apt-get` and removes the lock files before installing.
5. **Guest DNS**: the cloud rootfs's `systemd-resolved` has no upstream (incus DHCP offers no
   DNS server), so apt fails with `Temporary failure resolving` until resolved is disabled and
   a static `/etc/resolv.conf` is written (see `INCUS.md`).
6. **Never delete the instance a chain depends on before the bake succeeds.** An earlier
   iteration did `incus delete --force ubuntu-base` after a failed publish and destroyed the
   only installed copy. The current chain publishes from the live instance instead.

## Running it

```bash
bash drive/incus-scripts/finish-chain4.sh
```

(Requires incus-admin group membership; no sudo. Expect several quiet minutes while
mysql-server initializes its schema.)

## Verifying the result

```bash
incus exec ubuntu-base -- sh -c 'php -v | head -1; mysql --version; caddy version | head -1;
  git --version; systemctl is-active mysql caddy php8.5-fpm'
incus launch ubuntu-server-base bakecheck && sleep 8 && \
  incus exec bakecheck -- sh -c 'php -v | head -1; systemctl is-active mysql caddy php8.5-fpm'
incus delete --force bakecheck
```

A throwaway instance launched from the baked image must show the stack **and** the services
active on boot — that is the proof the bake captured everything.