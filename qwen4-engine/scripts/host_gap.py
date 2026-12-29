#!/usr/bin/env python3
"""host_gap.py - host-side overhead in an nsys sqlite trace.

Isolates decode-active regions (kernel gaps < IDLE), then reports:
  span vs union-busy (the host-gap fraction), inter-kernel gap stats,
  launches per output token, mean kernel duration.

Launch-bound engines show a large gap fraction and high launches/token;
fused/graphed engines show few, long kernels and a small gap fraction.

Usage: python3 host_gap.py <trace.sqlite> [tokens]
"""
import sqlite3
import sys

IDLE_NS = 5_000_000  # >5 ms between kernels = not actively decoding


def main():
    db = sys.argv[1]
    ntok = int(sys.argv[2]) if len(sys.argv) > 2 else 5120
    con = sqlite3.connect(db)
    rows = con.execute(
        "SELECT start, end FROM CUPTI_ACTIVITY_KIND_KERNEL ORDER BY start"
    ).fetchall()
    con.close()
    if not rows:
        print("no kernels")
        return

    # split into regions on idle gaps; keep multi-hundred-ms decode bursts
    bounds = []  # (start_idx, end_idx) inclusive
    lo = 0
    for i in range(1, len(rows)):
        if rows[i][0] - rows[i - 1][1] > IDLE_NS:
            bounds.append((lo, i - 1))
            lo = i
    bounds.append((lo, len(rows) - 1))
    regions = [(a, b) for a, b in bounds if rows[b][1] - rows[a][0] > 500_000_000]

    union = 0
    for a, b in regions:
        cs, ce = rows[a]
        for i in range(a + 1, b + 1):
            s, e = rows[i]
            if s - ce > IDLE_NS:
                union += ce - cs
                cs, ce = s, e
            else:
                ce = max(ce, e)
        union += ce - cs
    span = sum(rows[b][1] - rows[a][0] for a, b in regions)

    # inter-kernel gaps inside decode regions (launch cadence)
    gi = []
    for a, b in regions:
        for i in range(a + 1, b + 1):
            gi.append(rows[i][0] - rows[i - 1][1])
    gi.sort()

    def pct(p):
        return gi[int(len(gi) * p)] if gi else 0

    n = len(rows)
    tot = sum(e - s for s, e in rows)
    print(f"== {db}")
    print(f"regions>0.5s: {len(regions)}  span={span/1e9:.1f}s")
    print(f"kernels: {n}  per token: {n/5120:.0f}")
    print(f"sum kernel time: {tot/1e9:.2f}s  union busy: {union/1e9:.2f}s")
    print(f"host gap fraction (1 - union/span): {1 - union/span:.2%}")
    print(f"inter-kernel gap us: med={pct(0.5)/1e3:.1f} p90={pct(0.9)/1e3:.1f} p99={pct(0.99)/1e3:.1f}")
    print(f"mean kernel us: {tot/n/1e3:.1f}")


if __name__ == "__main__":
    main()