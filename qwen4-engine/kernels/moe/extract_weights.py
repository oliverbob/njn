#!/usr/bin/env python3
"""Extract layer-0 MoE tensors from the UD-IQ4_XS GGUF to raw .bin + meta.json.

The raw bytes are exactly the quantized block data as stored in the GGUF, so the
C++/CUDA reference can dequantize them with ggml's dequantize_row_* (ground truth)
or with our own decoder.
"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../llama.cpp/gguf-py'))
import numpy as np
from gguf import GGUFReader

GGUF = sys.argv[1] if len(sys.argv) > 1 else '../models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
OUT  = sys.argv[2] if len(sys.argv) > 2 else 'kernels/moe/weights'
os.makedirs(OUT, exist_ok=True)

WANT = [
    'blk.0.ffn_gate_inp.weight',
    'blk.0.ffn_gate_inp_shexp.weight',
    'blk.0.ffn_gate_exps.weight',
    'blk.0.ffn_up_exps.weight',
    'blk.0.ffn_down_exps.weight',
    'blk.0.ffn_gate_shexp.weight',
    'blk.0.ffn_up_shexp.weight',
    'blk.0.ffn_down_shexp.weight',
]

r = GGUFReader(GGUF)
meta = {'gguf': GGUF, 'tensors': {}}
for t in r.tensors:
    if t.name not in WANT:
        continue
    raw = np.asarray(t.data).tobytes()
    assert len(raw) == t.n_bytes, f"{t.name}: {len(raw)} != {t.n_bytes}"
    safe = t.name.replace('.', '_')
    with open(os.path.join(OUT, safe + '.bin'), 'wb') as f:
        f.write(raw)
    meta['tensors'][t.name] = {
        'file': safe + '.bin',
        'type': t.tensor_type.name,
        'type_id': int(t.tensor_type),
        'shape': [int(x) for x in t.shape],
        'n_bytes': int(t.n_bytes),
        'data_offset': int(t.data_offset),
    }
    print(f"{t.name}: type={t.tensor_type.name} shape={[int(x) for x in t.shape]} bytes={t.n_bytes}")

with open(os.path.join(OUT, 'meta.json'), 'w') as f:
    json.dump(meta, f, indent=2)
print('wrote', os.path.join(OUT, 'meta.json'))
