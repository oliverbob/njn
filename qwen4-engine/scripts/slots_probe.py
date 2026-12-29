#!/usr/bin/env python3
# slots_probe.py URL N — fire N concurrent 256-token T=0 completions at an
# OpenAI-compatible endpoint; print per-request tok/s + aggregate.
# Used by slots_smoke.sh to verify multi-connection serving (SLOTS>1).
import json, os, sys, time, threading, urllib.request

url = sys.argv[1]
n = int(sys.argv[2]) if len(sys.argv) > 2 else 1
MODEL = os.environ.get("SLOTS_MODEL", "qwen4-fullvram-df2")
prompts = [l.strip() for l in open(
    "/home/oliverbob/repo/njn/qwen4-engine/prompts/parity_prompts.txt"
) if l.strip()][:max(n, 1)]

res = {}

def fire(i, p):
    payload = {"model": MODEL,
               "messages": [{"role": "user", "content": p}],
               "max_tokens": 256, "temperature": 0}
    req = urllib.request.Request(url, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            j = json.loads(r.read())
        dt = time.time() - t0
        u = j.get("usage") or {}
        nt = (j.get("completion_tokens") or u.get("completion_tokens") or 0)
        res[i] = (nt, dt, round(nt / dt, 1) if dt > 0 and nt else 0.0, None)
    except Exception as e:
        res[i] = (0, time.time() - t0, 0.0, repr(e)[:120])

prompts = [l.strip() for l in open(
    "/home/oliverbob/repo/njn/qwen4-engine/prompts/parity_prompts.txt"
) if l.strip()][:max(n, 1)]
ts = [threading.Thread(target=fire, args=(i, p)) for i, p in enumerate(prompts)]
for t in ts: t.start()
for t in ts: t.join()

for i in sorted(res):
    nt, dt, r, err = res[i]
    print("req%d: tokens=%d wall=%.1fs tok/s=%s%s"
          % (i + 1, nt, dt, r, (" ERR=" + err) if err else ""))
tot = sum(v[0] for v in res.values())
wall = max((v[1] for v in res.values()), default=0.0)
print("aggregate: tokens=%d wall=%.1fs agg_tok/s=%.1f"
      % (tot, wall, tot / wall if wall > 0 else 0.0))
ok = sum(1 for v in res.values() if v[0] >= 256 and not v[3])
print("complete: %d/%d" % (ok, len(prompts)))