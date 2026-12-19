#!/usr/bin/env python3
"""Smoke-test real inference on Qwen4-35B-A3B UD-IQ4_XS via llama-server.

Loads the model once (full GPU offload), runs two fixed prompts (short chat +
code), prints the generated text and per-phase timings, and writes
results/smoke_infer.json. Complements run_bench.py: that one measures
throughput, this one checks that generation actually works end-to-end.

Server flags mirror run_bench.py; batch/ubatch are kept small on purpose
(single short prompts) to minimize compute-buffer VRAM.
"""
import argparse, json, socket, subprocess, sys, time, urllib.request
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SERVER = ROOT / "llama.cpp/build/bin/llama-server"
LOGDIR = ROOT / "logs"
RESDIR = ROOT / "results"


def find_free_port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_health(port, proc, timeout=600):
    t0 = time.time()
    while time.time() - t0 < timeout:
        if proc.poll() is not None:
            return False, time.time() - t0
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True, time.time() - t0
        except Exception:
            pass
        time.sleep(1)
    return False, time.time() - t0


def post_completion(port, payload, timeout=600):
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}/completion",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model",
                    default=str(ROOT.parent / "models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"))
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--cpu-moe", action="store_true",
                    help="keep MoE expert weights in system RAM (coexist with "
                         "other GPU tenants; slower, no full-offload VRAM need)")
    ap.add_argument("--ot", nargs="*", default=[], metavar="PATTERN=DEV",
                    help="--override-tensor entries, e.g. per_layer_token_embd=CPU")
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--ubatch", type=int, default=256)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--ngl", type=int, default=999)
    ap.add_argument("--n-predict", type=int, default=192)
    ap.add_argument("--seed", type=int, default=3407)
    ap.add_argument("--out", default=str(RESDIR / "smoke_infer.json"))
    args = ap.parse_args()

    prompts = [
        ("chat", ROOT / "prompts/short_chat.txt"),
        ("code", ROOT / "prompts/code_prompt.txt"),
    ]

    LOGDIR.mkdir(parents=True, exist_ok=True)
    RESDIR.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    server_log = LOGDIR / f"smoke_infer.{stamp}.server.log"

    port = find_free_port()
    cmd = [str(SERVER), "-m", args.model, "-ngl", str(args.ngl),
           "-t", str(args.threads), "-c", str(args.ctx), "-b", str(args.batch),
           "-ub", str(args.ubatch),
           "--host", "127.0.0.1", "--port", str(port), "--no-webui"]
    if args.cpu_moe:
        cmd += ["--cpu-moe"]
    for p in args.ot:
        cmd += ["-ot", p]
    print("server cmd:", " ".join(cmd), flush=True)

    logf = open(server_log, "w")
    proc = subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT)
    healthy, load_s = wait_health(port, proc)
    print(f"server load: healthy={healthy} in {load_s:.1f}s (log: {server_log})", flush=True)

    rows = []
    ok = False
    try:
        if not healthy:
            print(f"ERROR: server not healthy after {load_s:.0f}s; tail of {server_log}:",
                  file=sys.stderr)
            print(logf.read()[-4000:] if (logf.seek(0) or True) else "", file=sys.stderr)
            sys.exit(1)
        for name, pfile in prompts:
            prompt = pfile.read_text()
            payload = {"prompt": prompt, "n_predict": args.n_predict,
                       "temperature": 0, "seed": args.seed,
                       "ignore_eos": False, "cache_prompt": False, "stream": False}
            rt = time.time()
            resp = post_completion(port, payload)
            wall = time.time() - rt
            tm = resp.get("timings") or {}
            content = resp.get("content", "")
            print(f"\n===== [{name}] prompt ({pfile.name}) =====")
            print(prompt.strip())
            print(f"----- [{name}] generated ({wall:.1f}s wall, "
                  f"prompt {tm.get('prompt_n')} tok @ {tm.get('prompt_per_second', 0):.1f} t/s, "
                  f"eval {tm.get('predicted_n')} tok @ {tm.get('predicted_per_second', 0):.1f} t/s) -----")
            print(content)
            rows.append({"name": name, "prompt_file": str(pfile),
                         "prompt_n": tm.get("prompt_n"),
                         "predicted_n": tm.get("predicted_n"),
                         "prompt_tps": tm.get("prompt_per_second"),
                         "eval_tps": tm.get("predicted_per_second"),
                         "wall_s": round(wall, 2),
                         "stopped": resp.get("stop"),
                         "truncated": resp.get("truncated"),
                         "content": content})
        ok = all(r.get("predicted_n") for r in rows)
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except Exception:
            proc.kill()
        logf.close()

    Path(args.out).write_text(json.dumps({
        "model": args.model, "ngl": args.ngl, "seed": args.seed,
        "server_load_s": round(load_s, 2), "ok": ok, "rows": rows,
    }, indent=2))
    print(f"\nwrote {args.out}; ok={ok}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
