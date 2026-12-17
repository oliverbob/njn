#!/usr/bin/env python3
# parity_probe.py - TTFT + decode tok/s against an OpenAI-compatible chat
# endpoint over SSE. Used by parity_window.sh to measure njn and the reference server on
# identical prompts. Prints one JSON line, appends it to $PARITY_SUMMARY.
#
# usage: parity_probe.py URL PROMPT MAX_TOKENS [LABEL]
import json, os, sys, time, urllib.request

url = sys.argv[1]
prompt = sys.argv[2]
max_tokens = int(sys.argv[3])
label = sys.argv[4] if len(sys.argv) > 4 else ""

payload = {
    "model": os.environ.get("PARITY_MODEL", "parity"),
    "messages": [{"role": "user", "content": prompt}],
    "max_tokens": max_tokens,
    "temperature": 0,
    "stream": True,
    "stream_options": {"include_usage": True},
}
req = urllib.request.Request(
    url, data=json.dumps(payload).encode(),
    headers={"Content-Type": "application/json"},
)

t0 = time.time()
try:
    resp = urllib.request.urlopen(req, timeout=180)
except Exception as e:
    print(json.dumps({"label": label, "error": repr(e),
                      "total_s": round(time.time() - t0, 2)}))
    sys.exit(1)

t_first = None
t_last = None
n_delta = 0
n_reason = 0
n_content = 0
usage = None
try:
    for raw in resp:
        line = raw.decode("utf-8", "replace").strip()
        if not line.startswith("data:"):
            continue
        data = line[len("data:"):].strip()
        if data == "[DONE]":
            break
        try:
            j = json.loads(data)
        except json.JSONDecodeError:
            continue
        if j.get("usage"):
            usage = j["usage"]
        for ch in j.get("choices", []):
            d = ch.get("delta") or {}
            has_delta = False
            if d.get("reasoning_content"):
                n_reason += 1
                has_delta = True
            if d.get("content"):
                n_content += 1
                has_delta = True
            if has_delta:
                now = time.time()
                if t_first is None:
                    t_first = now
                t_last = now
                n_delta += 1
except Exception as e:
    print(json.dumps({"label": label, "error": "stream: " + repr(e),
                      "deltas": n_delta}))
    sys.exit(1)

n_tokens = usage.get("completion_tokens") if usage else n_delta
decode = None
if n_tokens and n_tokens > 1 and t_first and t_last and t_last > t_first:
    decode = round((n_tokens - 1) / (t_last - t_first), 1)

rec = {
    "label": label,
    "ttft_ms": round((t_first - t0) * 1000, 1) if t_first else None,
    "decode_tok_s": decode,
    "n_tokens": n_tokens,
    "deltas": n_delta,
    "reason_deltas": n_reason,
    "content_deltas": n_content,
    "prompt_tokens": usage.get("prompt_tokens") if usage else None,
    "total_s": round(time.time() - t0, 2),
}
line = json.dumps(rec)
print(line)
summary_path = os.environ.get("PARITY_SUMMARY")
if summary_path:
    with open(summary_path, "a") as f:
        f.write(line + "\n")