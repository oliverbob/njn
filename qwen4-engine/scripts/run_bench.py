#!/usr/bin/env python3
"""Benchmark one config of Qwen4-35B-A3B via llama-server.

Uses llama-server (not llama-cli) because its /completion response carries exact
token counts (timings.prompt_n / predicted_n) and per-phase timings, which
llama-cli's compact output does not print. The model is loaded once per
invocation; warmup + N completion requests are then issued against it.

ignore_eos=true so every run generates exactly --n-predict tokens (a run that
comes up short is a failure, not a silent pass). Exits nonzero if any run is
short or the server fails.

CLI and output JSON shape are kept compatible with rerun_plain_mtp.sh / bench.sh.
"""
import argparse, json, socket, subprocess, sys, time, statistics
from pathlib import Path
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT/"llama.cpp/build/bin"
SERVER = ROOT/"llama.cpp/build/bin/llama-server"
LOGDIR = ROOT/"logs"
RESDIR = ROOT/"results"


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_health(port, proc, timeout=300):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(1)
    return False


def post_completion(port, payload, timeout=900):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def median(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def run_case(name, model, prompt_file, ctx, mode, draft_n=0, drafter=None,
             moe_cache=0, warmup=1, runs=3, seed=3407, temp=0, n_predict=512,
             threads=8, ngl=999, extra=None):
    LOGDIR.mkdir(parents=True, exist_ok=True)
    RESDIR.mkdir(parents=True, exist_ok=True)
    prompt = Path(prompt_file).read_text()
    port = find_free_port()

    cmd = [str(SERVER), "-m", str(model), "-ngl", str(ngl), "-t", str(threads),
           "-c", str(ctx), "--host", "127.0.0.1", "--port", str(port), "--no-webui"]
    if mode == "mtp":
        cmd += ["--spec-type", "draft-mtp", "--spec-draft-n-max", str(draft_n)]
    elif mode == "dflash2":
        if not drafter:
            raise ValueError("drafter required for dflash2")
        cmd += ["--spec-type", "draft-dflash2", "--model-draft", str(drafter),
                "--spec-draft-n-max", str(draft_n)]
    elif mode != "plain":
        raise ValueError(mode)
    if moe_cache and moe_cache > 0:
        cmd += ["--moe-cache-mib", str(moe_cache)]
    if extra:
        cmd += extra

    server_log = LOGDIR/f"{name}.server.log"
    rows = []
    logf = open(server_log, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    t0 = time.time()
    healthy = wait_health(port, proc)
    load_s = time.time() - t0
    rows = []
    try:
        if not healthy:
            raise RuntimeError(f"server not healthy after {load_s:.0f}s (see {server_log})")
        for i in range(warmup + runs):
            kind = "warmup" if i < warmup else f"run{i-warmup+1}"
            payload = {
                "prompt": prompt, "n_predict": n_predict, "temperature": temp,
                "seed": seed, "ignore_eos": True, "cache_prompt": False, "stream": False,
            }
            rt = time.time()
            resp = post_completion(port, payload)
            wall = time.time() - rt
            tm = resp.get("timings") or {}
            pred_n = tm.get("predicted_n")
            prompt_n = tm.get("prompt_n")
            short = (pred_n is not None and pred_n < n_predict)
            met = {
                "name": name, "kind": kind, "rc": 0,
                "prompt_n": prompt_n, "predicted_n": pred_n,
                "prompt_tps": tm.get("prompt_per_second"),
                "eval_tps": tm.get("predicted_per_second"),
                "prompt_ms": tm.get("prompt_ms"), "eval_ms": tm.get("predicted_ms"),
                "ttft_ms": tm.get("prompt_ms"),
                "short": short, "wall_s": wall, "ctx": ctx, "mode": mode,
                "draft_n": draft_n, "moe_cache_mib": moe_cache,
                "server_log": str(server_log),
            }
            rows.append(met)
            print(json.dumps({k: met[k] for k in
                  ("name", "kind", "rc", "prompt_n", "predicted_n", "prompt_tps",
                   "eval_tps", "short")}, default=str), flush=True)
            if short:
                print(f"SHORT {name} {met['kind']}: predicted {pred_n} < {n_predict}",
                      file=sys.stderr)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        logf.close()

    real = [r for r in rows if r["kind"].startswith("run")]
    agg = {
        "name": name, "ctx": ctx, "mode": mode, "draft_n": draft_n,
        "moe_cache_mib": moe_cache, "runs": len(real), "n_predict": n_predict,
        "server_load_s": round(load_s, 2),
    }
    for k in ("prompt_tps", "eval_tps", "prompt_n", "predicted_n",
              "ttft_ms", "prompt_ms", "eval_ms"):
        agg["median_" + k] = median([r.get(k) for r in real])
    agg["all_rcs"] = [r["rc"] for r in rows]
    agg["all_short"] = [r["short"] for r in rows]
    return agg, rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-file", required=True)
    ap.add_argument("--ctx", type=int, required=True)
    ap.add_argument("--mode", choices=["plain", "mtp", "dflash2"], default="plain")
    ap.add_argument("--draft-n", type=int, default=0)
    ap.add_argument("--drafter")
    ap.add_argument("--moe-cache-mib", type=int, default=0)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--n-predict", type=int, default=512)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--temp", type=float, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--extra", nargs="*", default=None)
    args = ap.parse_args()

    LOGDIR.mkdir(parents=True, exist_ok=True)
    RESDIR.mkdir(parents=True, exist_ok=True)

    agg, rows = run_case(
        args.name, args.model, args.prompt_file, args.ctx, args.mode,
        args.draft_n, args.drafter, args.moe_cache_mib, args.warmup, args.runs,
        args.seed, args.temp, args.n_predict, args.threads, args.ngl, args.extra)

    Path(args.out).write_text(json.dumps({"agg": agg, "rows": rows}, indent=2))
    print(json.dumps(agg))

    bad = [r for r in rows if r.get("rc", 0) != 0 or r.get("short")]
    if bad:
        print(f"ERROR: {len(bad)}/{len(rows)} runs failed or generated "
              f"< {agg['n_predict']} tokens: " +
              ", ".join(f"{r['name']}.{r['kind']}(pred={r.get('predicted_n')})"
                        for r in bad), file=sys.stderr)
        sys.exit(1)
