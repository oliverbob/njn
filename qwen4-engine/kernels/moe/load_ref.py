#!/usr/bin/env python3
"""Loader + routing-math verifier for captured ggml tensors from capture_ref.cpp.

ggml memory layout: for ne=[n0,n1,n2,n3] and element size s bytes,
byte offset of (i0,i1,i2,i3) = i0*s + i1*(n0*s) + i2*(n0*n1*s) + ...
i.e. FIRST index is fastest-varying. We reshape with order='F'.
"""
import struct, numpy as np, os

REF = os.path.join(os.path.dirname(__file__), 'ref')

TYPE_INFO = {
    0:  (np.float32, 4),   # GGML_TYPE_F32
    26: (np.int32,   4),   # GGML_TYPE_I32
}

def load(name):
    path = os.path.join(REF, name + '.bin')
    b = open(path, 'rb').read()
    nd, typ = struct.unpack_from('<ii', b, 0)
    ne = struct.unpack_from('<4q', b, 8)
    nb_bytes = struct.unpack_from('<Q', b, 40)[0]
    dt, esz = TYPE_INFO[typ]
    data = np.frombuffer(b[48:48 + nb_bytes], dtype=dt)
    neff = 1
    for v in ne[:nd]:
        neff *= v
    return data[:neff].reshape(ne[:nd], order='F'), ne[:nd]

def softmax(x, axis):
    m = np.max(x, axis=axis, keepdims=True)
    e = np.exp(x - m)
    return e / np.sum(e, axis=axis, keepdims=True)

if __name__ == '__main__':
    logits, _ = load('ffn_moe_logits-0')   # [256, 2]
    probs, _   = load('ffn_moe_probs-0')   # [256, 2]
    topk, _    = load('ffn_moe_topk-0')    # [8, 2]
    weights, _ = load('ffn_moe_weights-0') # [1, 8, 2]

    n_expert = logits.shape[0]
    n_tok = logits.shape[1]
    print(f'n_expert={n_expert} n_tok={n_tok}')

    # 1) probs == softmax(logits) over expert axis?
    print('probs == softmax(logits)?', np.allclose(probs, softmax(logits, axis=0), atol=1e-6))

    # 2) topk == argmax-8 of probs per token?
    for t in range(n_tok):
        true_top = np.argsort(-probs[:, t].squeeze())[:8]
        cap_top = topk[:, t].squeeze()
        match = set(cap_top.tolist()) == set(true_top.tolist())
        print(f'tok {t}: captured={sorted(cap_top.tolist())} true={sorted(true_top.tolist())} match={match}')

    # 3) captured weights == RAW gathered probs[topk] (pre-normalization)?
    for t in range(n_tok):
        ids = topk[:, t].squeeze()
        raw = probs[ids, t, 0, 0]
        cw = weights[0, :, t].squeeze()
        print(f'tok {t}: weights==raw_probs[topk]? {np.allclose(cw, raw, atol=1e-6)}')
        print(f'        raw[:4]={raw[:4]}')
        print(f'        cap[:4]={cw[:4]}')
        # normalized version (what actually scales expert outputs):
        s = raw.sum()
        print(f'        sum(raw)={s:.6f}  normalized[:4]={(raw/s)[:4]}')
