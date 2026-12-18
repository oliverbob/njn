#!/usr/bin/env python3
"""VRAM placement solver for the njn serve path.

Given a declared VRAM budget, synthesize the llama-server flags that fit the
engine into that budget, cheapest tradeoff first:

  1. batch trim       -b 1024 -ub 256      (~250 MiB, mild prefill cost)
  2. expert spilling  --n-cpu-moe K        (420 MiB/layer, decode cost)
  3. else: report the achievable floor

All constants are measured on this box (provenance in comments). PLE needs no
lever here: the fork's load path already keeps it host-resident (weights
buffer 18655 MiB observed == 29.83 GiB total tensors minus 11.09 GiB PLE).

Output on stdout (shell-eval-able), rc 0:
  SOLVER_NCMOE=<k>  SOLVER_EXTRA="<flags>"  SOLVER_SUMMARY="..."
rc 2: budget (+margin) does not fit in the free VRAM reported.
rc 3: budget is below the achievable floor for this ctx.

Usage: vram_solver.py --budget MIB --free MIB [--ctx N]
       vram_solver.py --show-table [--ctx N]
"""
import argparse
import math
import sys

# ---- measured constants (RTX 4090, Qwen4-35B-A3B UD-IQ4_XS, 2026-12-18) ----
WEIGHTS_MIB = 18655      # cudaMalloc at -ngl 999 (logs/fullvram.df2.20261218-123051.log)
DRAFT_MIB = 500          # dflash2 Q8_0 file is 431 MiB + workspaces
KV_KIB_PER_TOK = 25      # q8_0 KV: seppia seal2 anchor 7.5 KiB/tok x ~3.3 (q8/seal2 ratio)
COMPUTE_MIB = 508        # "CUDA0 compute buffer size of 507.5411 MiB" (13:06 crash log)
COMPUTE_TRIM_MIB = 256   # floor kept after -b 1024 -ub 256
POOLS_MIB = 2000         # VMM pools + CUDA graphs + spec-decode scratch.
                         # Calibrated on full-offload anchors: 21515 free OOMed,
                         # 21935 free served (2026-12-18) -> residual ~1650-2070.
                         # WARNING: not constant across configs. The budget-mode
                         # run of 13:19 (K=11, batch-trimmed, dflash device-buffer
                         # variant) used ~3.5 GiB MORE than this model predicts
                         # (engine ~20.5 GiB actual vs ~17.0 modeled). It still
                         # fit because 21.4 GiB happened to be free. Until the
                         # residual is decomposed (needs a -lv3 load trace), treat
                         # declared budgets as ~2 GiB optimistic at your own risk
                         # or declare budget+2000.
MOE_LAYER_MIB = 420      # GGUF scan: 16.89 GiB experts / 40 allocated layers
MOE_MAX_LAYERS = 40      # blk.40 experts exist but are unused by the loader
MARGIN_MIB = 750         # free VRAM kept unused after placement


def footprint(kv_mib, compute_mib, k):
    return WEIGHTS_MIB + DRAFT_MIB + kv_mib + compute_mib + POOLS_MIB - k * MOE_LAYER_MIB


def place(budget, ctx, free):
    """Return (rc, payload). rc 0 -> dict(k, extra, summary); 2/3 -> message."""
    if budget + MARGIN_MIB > free:
        return 2, f"budget {budget} + margin {MARGIN_MIB} exceeds free {free} MiB"
    kv = KV_KIB_PER_TOK * ctx / 1024.0
    target = budget - MARGIN_MIB
    extra = []
    compute = COMPUTE_MIB
    if footprint(kv, compute, 0) > target:
        compute = COMPUTE_TRIM_MIB
        extra.append("-b 1024 -ub 256")
    k = 0
    if footprint(kv, compute, k) > target:
        over = footprint(kv, compute, k) - target
        k = min(MOE_MAX_LAYERS, math.ceil((over + 0.0) / MOE_LAYER_MIB))
    fp = footprint(kv, compute, k)
    if fp > target:
        floor = footprint(kv, COMPUTE_TRIM_MIB, MOE_MAX_LAYERS)
        return 3, (f"budget below achievable floor (~{floor:.0f} MiB footprint, "
                   f"+{MARGIN_MIB} margin, at ctx {ctx}); lower ctx or raise budget")
    parts = [f"footprint ~{fp:.0f} MiB of {budget} budget"]
    if k:
        parts.append(f"{k} layer(s)' experts on host ({k * MOE_LAYER_MIB} MiB)")
    if compute != COMPUTE_MIB:
        parts.append("batch 1024/256")
    parts.append(f"ctx {ctx} (KV ~{kv:.0f} MiB)")
    return 0, {"k": k, "extra": " ".join(extra), "summary": ", ".join(parts)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=0)
    ap.add_argument("--free", type=int, default=0)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--show-table", action="store_true")
    a = ap.parse_args()
    if a.show_table:
        print(f"{'budget':>7} {'K':>3} {'extra':<16} {'footprint':>9}  summary")
        for b in (22000, 20000, 18000, 16000, 15000, 12000, 8000, 6000, 5000):
            rc, p = place(b, a.ctx, 100000)
            if rc == 0:
                fp = footprint(KV_KIB_PER_TOK * a.ctx / 1024.0,
                               COMPUTE_TRIM_MIB if "-b" in p["extra"] else COMPUTE_MIB,
                               p["k"])
                print(f"{b:>7} {p['k']:>3} {p['extra']:<16} {fp:>9.0f}  {p['summary']}")
            else:
                print(f"{b:>7}  -  -                -  rc={rc}: {p}")
        return 0
    if a.budget <= 0 or a.free <= 0:
        print("need --budget and --free", file=sys.stderr)
        return 1
    rc, p = place(a.budget, a.ctx, a.free)
    if rc != 0:
        print(p, file=sys.stderr)
        return rc
    print(f"SOLVER_NCMOE={p['k']}")
    print(f"SOLVER_EXTRA=\"{p['extra']}\"")
    print(f"SOLVER_SUMMARY=\"{p['summary']}\"")
    return 0


if __name__ == "__main__":
    sys.exit(main())