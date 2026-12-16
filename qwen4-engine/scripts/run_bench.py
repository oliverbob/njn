#!/usr/bin/env python3
import argparse, json, os, re, subprocess, sys, time, statistics, math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = ROOT/"llama.cpp/build/bin/llama-cli"
LOGDIR = ROOT/"logs"
RESDIR = ROOT/"results"

def run_cmd(cmd, log_path, timeout=3600):
    log_path.parent.mkdir(parents=True, exist_ok=True)
    t0=time.time()
    try:
        p=subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        rc, stdout, stderr = p.returncode, p.stdout, p.stderr
    except subprocess.TimeoutExpired as e:
        rc = 124
        def dec(b):
            if isinstance(b, bytes): return b.decode(errors='replace')
            return b or ''
        stdout, stderr = dec(e.stdout), dec(e.stderr) + f"\n[run_bench] TIMEOUT after {timeout}s\n"
    wall=time.time()-t0
    log_path.write_text(f"CMD: {' '.join(cmd)}\nWALL_S: {wall:.3f}\nRC: {rc}\n\nSTDOUT:\n{stdout}\n\nSTDERR:\n{stderr}\n")
    return rc, stdout + "\n" + stderr, wall

def parse_metrics(text):
    m={}
    def grab(pat, cast=float):
        r=re.search(pat, text)
        return cast(r.group(1)) if r else None
    # llama_print_timings format
    m['prompt_tokens']=grab(r'prompt eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*tokens')
    m['prompt_ms']=grab(r'prompt eval time\s*=\s*([\d.]+)\s*ms\s*/')
    m['prompt_tps']=grab(r'prompt eval time\s*=.*?([\d.]+)\s*tokens per second')
    m['eval_tokens']=grab(r'eval time\s*=\s*[\d.]+\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)')
    m['eval_ms']=grab(r'\n\s*eval time\s*=\s*([\d.]+)\s*ms\s*/')
    m['eval_tps']=grab(r'\n\s*eval time\s*=.*?([\d.]+)\s*tokens per second')
    m['total_ms']=grab(r'total time\s*=\s*([\d.]+)\s*ms\s*/')
    m['ttft_ms']=grab(r'time to first token\s*=\s*([\d.]+)\s*ms')
    m['load_ms']=grab(r'load time\s*=\s*([\d.]+)\s*ms')
    # compact llama-cli format: [ Prompt: 210.2 t/s | Generation: 156.0 t/s ]
    if m['prompt_tps'] is None:
        m['prompt_tps']=grab(r'\[\s*Prompt:\s*([\d.]+)\s*t/s')
    if m['eval_tps'] is None:
        m['eval_tps']=grab(r'Generation:\s*([\d.]+)\s*t/s\s*\]')
    # draft/speculative stats
    m['draft_n']=grab(r'draft_n\s*=\s*(\d+)', int)
    m['draft_n_accept']=grab(r'draft_n_accept\s*=\s*(\d+)', int)
    m['draft_accept_p']=grab(r'draft_accept_p\s*=\s*([0-9.]+)')
    # accept rate variants
    r=re.search(r'accept(?:ed|ance)[^\n]*?([0-9]+\.[0-9]+)%', text, re.I)
    if m['draft_accept_p'] is None and r: m['draft_accept_p']=float(r.group(1))/100.0
    r=re.search(r'accept(?:ed|ance)\s*(?:rate|p)?\s*[:=]\s*([0-9.]+)', text, re.I)
    if m['draft_accept_p'] is None and r: m['draft_accept_p']=float(r.group(1))
    # draft tokens / accepted from llama.cpp speculative summary
    if m['draft_n'] is None: m['draft_n']=grab(r'\bn_draft\s*=\s*(\d+)', int)
    if m['draft_n_accept'] is None: m['draft_n_accept']=grab(r'\bn_accept\s*=\s*(\d+)', int)
    # derive from compact numbers if needed
    if m.get('eval_tps') and m.get('eval_tokens') and not m.get('eval_ms'):
        m['eval_ms'] = m['eval_tokens'] / m['eval_tps'] * 1000.0
    if m.get('prompt_tps') and m.get('prompt_tokens') and not m.get('prompt_ms'):
        m['prompt_ms'] = m['prompt_tokens'] / m['prompt_tps'] * 1000.0
    # TTFT approx: prompt_ms + time for first generated token; without detailed timing use prompt_ms
    if m.get('ttft_ms') is None and m.get('prompt_ms') is not None:
        m['ttft_ms'] = m['prompt_ms']  # approx (prefill-dominated)
    return m

def median(vals):
    vals=[v for v in vals if v is not None]
    return statistics.median(vals) if vals else None

def run_case(name, model, prompt_file, ctx, mode, draft_n=0, drafter=None, moe_cache=0, warmup=1, runs=3, seed=3407, temp=0, n_predict=512, threads=8, ngl=999, extra=None):
    prompt = Path(prompt_file).read_text()
    rows=[]
    for i in range(warmup + runs):
        kind = 'warmup' if i < warmup else f'run{i-warmup+1}'
        cmd=[str(BIN),'-m',str(model),'-ngl',str(ngl),'-t',str(threads),'-c',str(ctx),'-n',str(n_predict),'--temp',str(temp),'--seed',str(seed),'-p',prompt,'--single-turn','--no-display-prompt']
        if moe_cache and moe_cache>0:
            cmd += ['--moe-cache-mib', str(moe_cache)]
        if mode=='plain':
            pass
        elif mode=='mtp':
            cmd += ['--spec-type','draft-mtp','--spec-draft-n-max',str(draft_n)]
        elif mode=='dflash2':
            if not drafter: raise ValueError('drafter required')
            cmd += ['--spec-type','draft-dflash2','--spec-draft', str(drafter), '--spec-draft-n-max', str(draft_n)]
        else:
            raise ValueError(mode)
        if extra: cmd += extra
        log = LOGDIR/f"{name}.{kind}.log"
        rc,out,wall = run_cmd(cmd, log, timeout=3600)
        met=parse_metrics(out)
        met.update({'name':name,'kind':kind,'rc':rc,'wall_s':wall,'ctx':ctx,'mode':mode,'draft_n':draft_n,'moe_cache_mib':moe_cache,'log':str(log)})
        # extract VRAM peak from nvidia-smi sampled during run? we sample separately
        rows.append(met)
        print(json.dumps({'name':name,'kind':kind,'rc':rc,'eval_tps':met.get('eval_tps'),'prompt_tps':met.get('prompt_tps'),'ttft_ms':met.get('ttft_ms'),'log':str(log)}), flush=True)
        if rc != 0:
            # include last stderr lines
            tail='\n'.join(out.splitlines()[-30:])
            print(f"FAIL {name} {kind} rc={rc}\n{tail}", file=sys.stderr)
    # aggregate medians over real runs
    real=[r for r in rows if r['kind'].startswith('run')]
    agg={'name':name,'ctx':ctx,'mode':mode,'draft_n':draft_n,'moe_cache_mib':moe_cache,'runs':len(real)}
    for k in ['prompt_tps','eval_tps','ttft_ms','prompt_ms','eval_ms','total_ms','load_ms','draft_accept_p']:
        agg['median_'+k]=median([r.get(k) for r in real])
    agg['all_rcs']=[r['rc'] for r in rows]
    return agg, rows

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--name', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--prompt-file', required=True)
    ap.add_argument('--ctx', type=int, required=True)
    ap.add_argument('--mode', choices=['plain','mtp','dflash2'], default='plain')
    ap.add_argument('--draft-n', type=int, default=0)
    ap.add_argument('--drafter')
    ap.add_argument('--moe-cache-mib', type=int, default=0)
    ap.add_argument('--warmup', type=int, default=1)
    ap.add_argument('--runs', type=int, default=3)
    ap.add_argument('--n-predict', type=int, default=512)
    ap.add_argument('--threads', type=int, default=8)
    ap.add_argument('--ngl', type=int, default=999)
    ap.add_argument('--seed', type=int, default=3407)
    ap.add_argument('--temp', type=float, default=0)
    ap.add_argument('--out', required=True)
    ap.add_argument('--extra', nargs='*', default=None)
    args=ap.parse_args()
    agg, rows = run_case(args.name, args.model, args.prompt_file, args.ctx, args.mode, args.draft_n, args.drafter, args.moe_cache_mib, args.warmup, args.runs, args.seed, args.temp, args.n_predict, args.threads, args.ngl, args.extra)
    Path(args.out).write_text(json.dumps({'agg':agg,'rows':rows}, indent=2))
    print(json.dumps(agg))
    # exit nonzero if any run (warmup or timed) failed, so callers/scripts notice
    bad=[r for r in rows if r.get('rc',0)!=0]
    if bad:
        print(f"ERROR: {len(bad)}/{len(rows)} runs failed: " +
              ", ".join(f"{r['name']}.{r['kind']}(rc={r['rc']})" for r in bad),
              file=sys.stderr)
        sys.exit(1)
