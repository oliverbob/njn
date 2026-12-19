# Incus stack on this host

Container stack running under a **containerized incus daemon**: `drive/incus/Dockerfile`
(alpine + incus) with its state bind-mounted at `drive/incus/state/` (runtime state, git-ignored).
The daemon serves instances through the usual incus CLI/API (user is in the `incus-admin`
group; no sudo needed for instance work).

## Instances

| Name | Image | State |
|---|---|---|
| `ubuntu-base` | `ubuntu-server-base` (baked) | RUNNING |

`ubuntu-base` carries the full stack: **PHP 8.5 (cli + fpm), MySQL 8.4, Caddy 2.11.9,
git, curl**; services `mysql`, `caddy`, `php8.5-fpm` enabled and active (ports 3306, 80,
2019). eth0 gets its address via DHCP on `incusbr0`.

Login: `incus exec ubuntu-base -- bash` (system containers authenticate by socket group,
not by password).

## Images

| Alias | Fingerprint | Contents |
|---|---|---|
| `ubuntu-server-base` | `91d65c…` | bare resolute rootfs **plus** the whole stack, enabled-service symlinks, and the static DNS posture below |

Any `incus launch ubuntu-server-base <name>` starts with the stack preinstalled and its
services active on boot. The earlier bare image (`4cc2a1…`) was deleted when the alias was
moved to the baked image.

## Networks

- `incusbr0` — 10.88.0.1/24, NAT on (primary instance bridge)
- `incusbr1` — 10.99.0.1/24, NAT on (secondary; used while debugging egress)

Created with `incus network create <name> ipv4.address=<cidr> ipv4.nat=true`.

## DNS posture inside instances

The cloud rootfs ships `systemd-resolved` with **no upstream** (incus DHCP does not offer a
DNS server here), so name resolution fails out of the box. The baked image therefore has
resolved disabled and a static `/etc/resolv.conf`:

```
nameserver 10.88.0.1
nameserver 1.1.1.1
```

The rootfs ships `/etc/resolv.conf` as a symlink to a nonexistent stub file, so redirecting
into it fails silently with ENOENT. Every provisioning step therefore `rm -f`s the symlink
before writing the static file (`finish-chain*.sh`, `install-incus-stack.sh`); an instance
launched from an image baked before this fix needs the same two commands by hand.
Rebaked 2026-12-14 (`91d65c…`) so instances launched from the alias carry the static file
out of the box; verified with a throwaway launch (real file, `getent hosts github.com` ok).

## Related docs

- `UFW-EGRESS.md` — why container egress was blackholed and the firewall fix
- `PROVISIONING.md` — the provisioning scripts, their order, and the pitfalls they encode