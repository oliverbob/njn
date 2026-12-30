# UFW was blackholing container egress

## Symptom

From inside an incus instance, **every TCP connection timed out** — to the bridge gateway IP,
to the host's LAN IP, to 1.1.1.1. UDP/53 to the gateway and ICMP appeared to work, so the
box looked selectively broken. Host→instance TCP was fine (a closed port on the instance
answered with RST), which ruled out the instance side entirely.

## Root cause

`sudo nft list ruleset` showed UFW managing `ip filter` with:

- `chain FORWARD { … policy drop; … }` and an **empty** `ufw-user-forward`
- `chain INPUT { … policy drop; … }` with `ufw-user-input` listing only a handful of ports
  (ssh, 8888, 7364, …), none of them the incus bridges

Incus installs its own accept chains (`in.incusbr0`, `fwd.incusbr0`, … in the `inet incus`
table), but they sit at the same hook priority as UFW's chains and lose the ordering race, so
they are never consulted. Net effect: every forwarded packet (container → internet) and every
packet to the host from the bridges fell through to the default drop. Conntrack was **not**
the culprit (252 entries of a 65k table).

On hosts where UFW is disabled, or where `ufw route allow` rules exist for the bridge
subnets, containers get egress exactly as expected. This host had neither.

## Fix (persistent, survives reboots)

```bash
WAN=$(ip route show default | awk '{print $5; exit}')
sudo ufw allow in on incusbr0
sudo ufw allow in on incusbr1
sudo ufw route allow in on incusbr0 out on "$WAN"
sudo ufw route allow in on incusbr1 out on "$WAN"
```

- `ufw allow in on <bridge>` — container → host traffic (DNS, DHCP, local services)
- `ufw route allow in on <bridge> out on <wan>` — container → internet forwarding

Return traffic is already covered by UFW's conntrack ESTABLISHED/RELATED rules.

## Verification

`drive/incus-scripts/nettest.py` from inside the instance:

```
10.99.0.1:22 OPEN
10.99.0.1:53 OPEN
10.99.0.1:80 FAIL ConnectionRefusedError   # RST = path works, nothing listening
192.168.1.2:22 OPEN
1.1.1.1:53 OPEN
```

A `ConnectionRefused` (RST) is the *success* signature for a closed port; a timeout is the
failure signature. Before the fix every probe timed out.

## Diagnosis trail (for the next person)

1. Instance-side checks ruled the guest out (its stack answered RST to the host).
2. Conntrack count read from `/proc/net/netfilter/nf_conntrack_count` — not full.
3. `sudo nft list ruleset > /tmp/nft.txt` exposed the default-drop chains and the empty
   user-forward chain — the smoking gun.
4. Note: a bare `nft list ruleset` warns that `ip filter` is managed by iptables-nft; fix
   through UFW's own rule system, not by editing nft chains directly.