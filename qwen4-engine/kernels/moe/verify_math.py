#!/usr/bin/env python3
"""Verify the full layer-0 MoE math against captured ggml tensors.

Confirms:
  1. probs = softmax(logits)
  2. top8 = top-8 experts by prob
  3. moe_out[i,t] = sum_e down[i,e,t] * wnorm[e,t]   (wnorm = normalized router weights)
  4. shared gate g[t] = shexp_gated[i,t] / shexp[i,t]  (per-token scalar)
  5. ffn_out = moe_out + shexp_gated
"""
import numpy as np
from load_ref import load, softmax

logits, _ = load('ffn_moe_logits-0')    # [256,2]
probs, _  = load('ffn_moe_probs-0')     # [256,2]
raww, _   = load('ffn_moe_weights-0')   # [1,8,2] raw gathered probs
down, _   = load('ffn_moe_down-0')      # [2048,8,2]
moe_out, _= load('ffn_moe_out-0')       # [2048,2]
shexp, _  = load('ffn_shexp-0')         # [2048,2]
shgated, _= load('ffn_shexp_gated-0')   # [2048,2]
ffn_out, _= load('ffn_out-0')           # [2048,2]

n_expert, n_tok = probs.shape[0], probs.shape[1]
print('=== shapes ===')
print('probs', probs.shape, 'down', down.shape, 'moe_out', moe_out.shape)

print('=== 1. probs = softmax(logits) ===')
print('  match:', np.allclose(probs, softmax(logits, axis=0), atol=1e-6))

print('=== 2. raw weights = probs of top-8 (token 0, unambiguous) ===')
# top-8 by prob for token 0
t = 0
ids0 = np.argsort(-probs[:, t, 0, 0])[:8]
raw0 = raww[0, :, t]
# match as sets (order may differ)
print('  token0 raw weights == probs[top8] (sorted):',
      np.allclose(np.sort(raw0), np.sort(probs[ids0, t, 0, 0]), atol=1e-6))

print('=== 3. moe_out = sum_e down[:,e,:] * wnorm[e,:] ===')
# Build normalized weights per token from raw weights (order of raww matches down's expert axis)
for t in range(n_tok):
    raw = raww[0, :, t]              # [8], in the same order as down's expert dim
    wnorm = raw / raw.sum()          # normalize (sum>0 here)
    # moe_out[:,t] = sum_e down[:,e,t] * wnorm[e]
    calc = (down[:, :, t] * wnorm[None, :]).sum(axis=1)   # [2048]
    ref = moe_out[:, t]
    err = np.abs(calc - ref).max()
    rel = err / (np.abs(ref).max() + 1e-12)
    print(f'  token {t}: max_abs_err={err:.3e}  rel={rel:.3e}  match={err < 1e-3}')

print('=== 3b. alternative: RAW (un-normalized) weights ===')
for t in range(n_tok):
    raw = raww[0, :, t]
    calc = (down[:, :, t] * raw[None, :]).sum(axis=1)
    err = np.abs(calc - moe_out[:, t]).max()
    print(f'  token {t}: max_abs_err={err:.3e}  match={err < 1e-3}')

print('=== 4. shared-expert gate g[t] = shexp_gated/shexp ===')
# g[t] should be constant across the 2048 dim
for t in range(n_tok):
    ratio = shgated[:, t] / shexp[:, t]
    print(f'  token {t}: g mean={ratio.mean():.6f} std={ratio.std():.3e} (std~0 => per-token scalar)')

print('=== 5. ffn_out = moe_out + shexp_gated ===')
err = np.abs(ffn_out - (moe_out + shgated)).max()
print(f'  max_abs_err={err:.3e}  match={err < 1e-3}')
