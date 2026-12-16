#!/usr/bin/env python3
import subprocess, time, sys, json, signal, os
interval=float(sys.argv[1]) if len(sys.argv)>1 else 0.5
out=sys.argv[2] if len(sys.argv)>2 else None
samples=[]
def snap():
    p=subprocess.run(['nvidia-smi','--query-gpu=memory.used,memory.total,utilization.gpu,power.draw,power.limit,temperature.gpu','--format=csv,noheader,nounits'], capture_output=True,text=True)
    if p.returncode!=0: return None
    parts=[x.strip() for x in p.stdout.strip().splitlines()[0].split(',')]
    return {'t':time.time(),'mem_used_mib':int(parts[0]),'mem_total_mib':int(parts[1]),'util_gpu_pct':float(parts[2]),'power_w':float(parts[3]),'power_limit_w':float(parts[4]),'temp_c':float(parts[5])}
try:
    while True:
        s=snap()
        if s: samples.append(s); print(json.dumps(s), flush=True)
        time.sleep(interval)
except KeyboardInterrupt:
    pass
if out:
    peak=max((s['mem_used_mib'] for s in samples), default=None)
    Path=__import__('pathlib').Path
    Path(out).write_text(json.dumps({'peak_mem_used_mib':peak,'samples':samples}, indent=2))
