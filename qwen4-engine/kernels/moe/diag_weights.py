#!/usr/bin/env python3
"""Diagnose the exact expert weighting: solve moe_out[:,t] = sum_e down[:,e,t]*a[e]."""
import numpy as np
from load_ref import load, softmax

probs, _  = load('ffn_moe_probs-0')     # [256,2,1,1]
raww, _   = load('ffn_moe_weights-0')   # [1,8,2,1]
topk, _   = load('ffn_moe_topk-0')      # [8,2,1,1] (strided view - handle carefully)
down, _   = load('ffn_moe_down-0')      # [2048,8,2,1]
moe_out, _= load('ffn_moe_out-0')       # [2048,2,1,1]

n_tok = probs.shape[1]

# Reconstruct topk properly from the strided view.
# topk tensor: ne=[8,2], it's a view into argsort [256,2]. Captured bytes = 1056.
# byte layout: [0:1024) = argsort[0:256, 0] ; [1024:1056) = argsort[0:8, 1]
import struct
b = open('ref/ffn_moe_topk-0.bin','rb').read()
arr = np.frombuffer(b[48:], dtype=np.int32)  # 264 int32
topk_true = np.zeros((8, n_tok), dtype=np.int32)
topk_true[:, 0] = arr[0:8]
topk_true[:, 1] = arr[256:264]
print('topk_true[:,0] =', topk_true[:,0])
print('topk_true[:,1] =', topk_true[:,1])

for t in range(n_tok):
    pt = probs[:, t, 0, 0]
    true_top = np.argsort(-pt)[:8]
    print(f'tok {t}: topk_true sorted={sorted(topk_true[:,t].tolist())} true_top8 sorted={sorted(true_top.tolist())} match={set(topk_true[:,t].tolist())==set(true_top.tolist())}')

print()
# Solve for actual per-expert weights a[e] via least squares, per token.
for t in range(n_tok):
    A = down[:, :, t, 0]          # [2048, 8]
    y = moe_out[:, t, 0, 0]      # [2048]
    a, residuals, rank, sv = np.linalg.lstsq(A, y, rcond=None)
    # Compare to normalized raw weights
    raw = raww[0, :, t, 0]       # [8]
    wnorm = raw / raw.sum()
    print(f'tok {t}: solved a (sorted) = {np.sort(a)}')
    print(f'        wnorm  (sorted) = {np.sort(wnorm)}')
    # also try to match a against wnorm allowing permutation: check if multisets close
    print(f'        max|sort(a)-sort(wnorm)| = {np.abs(np.sort(a)-np.sort(wnorm)).max():.3e}')
    # residual of lstsq
    pred = A @ a
    print(f'        lstsq residual rel = {np.linalg.norm(pred-y)/np.linalg.norm(y):.3e}')
