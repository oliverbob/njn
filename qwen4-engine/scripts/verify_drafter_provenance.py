#!/usr/bin/env python3
"""Prove dflash-Qwen4-35B-A3B-Q8_0.gguf is the Q8_0 conversion of DFlash2/model.safetensors.

gguf-py provides metadata only; tensor bytes are read from the memmap at
data_offset/n_bytes, dequantized, and compared to the BF16 source (rel-L2).
"""
import json, struct, sys, re, itertools
import numpy as np
sys.path.insert(0, '/home/oliverbob/repo/njn/qwen4-engine/llama.cpp/gguf-py')
from gguf import GGUFReader

GGUF = '/home/oliverbob/repo/njn/qwen4-engine/models/DFlash2-qwen4.gguf'
ST   = '/home/oliverbob/repo/sophia/Qwen4-35B-A3B/DFlash2/model.safetensors'

r = GGUFReader(GGUF)

def dequant(t):
    raw = np.frombuffer(np.asarray(r.data[t.data_offset:t.data_offset + t.n_bytes]), dtype=np.uint8)
    ty = int(t.tensor_type)
    if ty == 8:  # Q8_0: 34B block = f16 scale + 32 i8
        blocks = raw.reshape(-1, 34)
        sc = blocks[:, :2].copy()
        sc[:, 1] &= 0x7F
        scales = np.frombuffer(sc.tobytes(), dtype='<f2').astype(np.float32)
        q = blocks[:, 2:].view(np.int8).astype(np.float32)
        x = (scales[:, None] * q).reshape(-1)
    elif ty == 0:
        x = np.frombuffer(raw, dtype='<f4').astype(np.float32)
    elif ty == 1:
        x = np.frombuffer(raw, dtype='<f2').astype(np.float32)
    else:
        raise ValueError(f'unhandled type {ty} for {t.name}')
    return x.reshape(tuple(int(d) for d in t.shape))

gg = {t.name: dequant(t) for t in r.tensors}

with open(ST, 'rb') as fh:
    n = struct.unpack('<Q', fh.read(8))[0]
    hdr = json.loads(fh.read(n))
    blob = fh.read()
st = {}
for k, v in hdr.items():
    if k == '__metadata__':
        continue
    a, b = v['data_offsets']
    u16 = np.frombuffer(blob[a:b], dtype=np.uint16)
    st[k] = (u16.astype(np.uint32) << 16).view(np.float32)

def flat_error(a, b):
    """rel-L2 of the flat memory sequences; HF->GGUF conversion keeps byte order
    and transposes the declared shape, so flat comparison is the right check."""
    af, bf = a.reshape(-1), b.reshape(-1)
    if af.size != bf.size:
        return None
    den = np.linalg.norm(af)
    if den == 0:
        return 0.0
    return float(np.linalg.norm(af - bf) / den)

gg_by_layer, st_by_layer = {}, {}
for k in gg:
    m = re.match(r'blk\.(\d+)\.(.*)', k)
    if m:
        gg_by_layer.setdefault(int(m.group(1)), []).append((m.group(2), k))
for k in st:
    m = re.match(r'layers\.(\d+)\.(.*)', k)
    if m:
        st_by_layer.setdefault(int(m.group(1)), []).append((m.group(2), k))

results = []
for li in sorted(st_by_layer):
    used = set()
    for suffix, stk in sorted(st_by_layer[li]):
        best = None
        for gsuffix, gk in gg_by_layer.get(li, []):
            if gk in used:
                continue
            e = flat_error(st[stk], gg[gk])
            if e is not None and (best is None or e < best[0]):
                best = (e, gk)
        if best is not None:
            used.add(best[1])
            results.append((f'layers.{li}.{suffix}', best[1], best[0]))
        else:
            results.append((f'layers.{li}.?', 'UNMATCHED', None))

for s, g in [('fc.weight', 'fc.weight'),
             ('candidate_selector.hidden_projection.weight', 'selector_hidden.weight'),
             ('candidate_selector.predecessor_codebook', 'selector_predecessor.weight'),
             ('candidate_selector.successor_codebook', 'selector_successor.weight')]:
    results.append((s, g, flat_error(st[s], gg[g])))

norm_s = ['hidden_norm.weight', 'norm.weight']
norm_g = ['enc.output_norm.weight', 'output_norm.weight']
best = min(itertools.permutations(norm_g),
           key=lambda perm: sum(flat_error(st[s], gg[g]) for s, g in zip(norm_s, perm)))
for s, g in zip(norm_s, best):
    results.append((s, g, flat_error(st[s], gg[g])))

rels = [x[2] for x in results if x[2] is not None]
unm = [x[0] for x in results if x[2] is None]
print(f'paired {len(rels)}/{len(results)}  unmatched: {unm}')
if rels:
    rs = sorted(rels)
    print(f'rel-L2 vs BF16:  min {rs[0]:.5f}  median {rs[len(rs)//2]:.5f}  max {rs[-1]:.5f}')
    print('worst 5:')
    for x in sorted([x for x in results if x[2] is not None], key=lambda x: -x[2])[:5]:
        print(f'  {x[0]} -> {x[1]}: {x[2]:.5f}')