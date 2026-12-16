#!/usr/bin/env python3
"""Discover the byte layout of the 3D IQ4_XS expert tensors by matching the
captured ffn_moe_gate against gate_exps[:,:,e] @ x, using ggml's real
dequantize_row_iq4_xs (via ctypes) as ground truth.

Also identifies which captured 'hc_mixed-0' occurrence is the FFN input by
checking gate_inp @ x == ffn_moe_logits.
"""
import ctypes, json, os, struct
import numpy as np
from load_ref import load

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '../..'))
LIB = os.path.join(ROOT, 'llama.cpp/build/bin/libggml-base.so')
W   = os.path.join(HERE, 'weights')
REF = os.path.join(HERE, 'ref')

lib = ctypes.CDLL(LIB)
# void dequantize_row_iq4_xs(const block_iq4_xs *x, float *y, int64_t k)
lib.dequantize_row_iq4_xs.restype = None
lib.dequantize_row_iq4_xs.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]

def deq_iq4xs(buf, k):
    """buf: bytes (k/256 * 136). returns np.float32[k] via ggml's dequant (ground truth)."""
    out = np.zeros(k, dtype=np.float32)
    nblocks = k // 256
    inbuf = (ctypes.c_uint8 * (k // 256 * 136)).from_buffer_copy(bytes(buf))
    lib.dequantize_row_iq4_xs(ctypes.byref(inbuf),
                              out.ctypes.data_as(ctypes.c_void_p), ctypes.c_int64(k))
    return out

meta = json.load(open(os.path.join(W, 'meta.json')))
gate = np.fromfile(os.path.join(W, meta['tensors']['blk.0.ffn_gate_exps.weight']['file']), dtype=np.uint8)
ginp_flat = np.fromfile(os.path.join(W, meta['tensors']['blk.0.ffn_gate_inp.weight']['file']), dtype=np.float32)
# gate_inp is F32 ne=[2048(in), 256(expert)]; ggml first-dim-fastest -> W[in, expert]
ginp = ginp_flat.reshape((2048, 256), order='F')   # [in, expert]
print('gate_inp', ginp.shape)

# captured tensors
logits, _ = load('ffn_moe_logits-0')   # [256,2]
gate_cap, _ = load('ffn_moe_gate-0')   # [512,8,2]
topk_bin = open(os.path.join(REF, 'ffn_moe_topk-0.bin'), 'rb').read()
arr = np.frombuffer(topk_bin[48:], dtype=np.int32)
topk = np.zeros((8, 2), dtype=np.int32); topk[:, 0] = arr[0:8]; topk[:, 1] = arr[256:264]

# find the FFN-input hc_mixed occurrence: gate_inp @ x == logits
cands = []
for suf in ['', '__1', '__2', '__3']:
    p = os.path.join(REF, f'hc_mixed-0{suf}.bin')
    if not os.path.exists(p):
        continue
    b = open(p, 'rb').read()
    nd, typ = struct.unpack_from('<ii', b, 0)
    ne = struct.unpack_from('<4q', b, 8)
    nb = struct.unpack_from('<Q', b, 40)[0]
    x = np.frombuffer(b[48:48+nb], dtype=np.float32)
    neff = 1
    for v in ne[:nd]: neff *= v
    x = x[:neff].reshape(ne[0], ne[1], order='F')  # [2048, ntok]
    # logits[e, t] = sum_i ginp[i, e] * x[i, t]  =>  ginp.T @ x
    pred = ginp.T @ x     # [256, ntok]
    err = np.abs(pred - logits.squeeze()[:, :x.shape[1]]).max()
    cands.append((suf or '(first)', x.shape, err))
    print(f'hc_mixed-0{suf}: shape={x.shape} max|ginp.T@x - logits|={err:.4e}')

best = min(cands, key=lambda c: c[2])
print('FFN input candidate:', best[0], 'err', best[2])
if best[2] > 1e-2:
    raise SystemExit('could not identify FFN input; capture may be missing')

# load the chosen x
suf = '' if best[0] == '(first)' else best[0]
b = open(os.path.join(REF, f'hc_mixed-0{suf}.bin'), 'rb').read()
nd, typ = struct.unpack_from('<ii', b, 0); ne = struct.unpack_from('<4q', b, 8)
nb = struct.unpack_from('<Q', b, 40)[0]
x = np.frombuffer(b[48:48+nb], dtype=np.float32)[:np.prod(ne[:nd])].reshape(ne[0], ne[1], order='F')
print('x shape', x.shape)

# Now test layout hypotheses for expert e = topk[0, 0], slot 0, token 0.
e = int(topk[0, 0])
tok = 0
gate_cap = gate_cap.squeeze()          # (512, 8, 2)
target = gate_cap[:, 0, tok]           # [512] expected gate output for expert e, token tok
print(f'testing expert e={e}, token={tok}, target shape {target.shape}')

IN, OUT, EXP = 2048, 512, 256
BLK = 136            # bytes per 256-elem IQ4_XS block
NBLK = IN // 256     # 8 blocks per column
COL = NBLK * BLK     # 1088 bytes per (out,expert) column
E = int(topk[0, 0])  # expert used by slot 0

def deq_block(off):
    return deq_iq4xs(bytes(gate[off:off+BLK]), 256)

def col_from_offsets(offsets):
    """offsets: list of 8 block byte-offsets forming one IN-length column."""
    col = np.zeros(IN, dtype=np.float32)
    for b_, off in enumerate(offsets):
        col[b_*256:(b_+1)*256] = deq_block(off)
    return col

# Hypotheses for where the 8 blocks of column (out=o, expert=E) live.
# Each returns the list of 8 block offsets.
def h1(o):  # [expert][out][col]: expert-major, then out, column contiguous
    base = (E*OUT + o)*COL
    return [base + b*BLK for b in range(NBLK)]
def h2(o):  # [out][expert][col]: out-major, then expert, column contiguous
    base = (o*EXP + E)*COL
    return [base + b*BLK for b in range(NBLK)]
def h3(o):  # [blkrow][out][expert]: block-row outer, out, expert inner
    return [(b*OUT*EXP + o*EXP + E)*BLK for b in range(NBLK)]
def h4(o):  # [blkrow][expert][out]: block-row outer, expert, out inner
    return [(b*EXP*OUT + E*OUT + o)*BLK for b in range(NBLK)]
def h5(o):  # [out][blkrow][expert]: out outer, then block-row, expert inner (E fixed)
    return [(o*NBLK + b)*BLK for b in range(NBLK)]  # ignores expert -> sanity only

xtok = x[:, tok]
target_v = target
for name, fn in [('H1 [exp][out][col]', h1), ('H2 [out][exp][col]', h2),
                 ('H3 [blk][out][exp]', h3), ('H4 [blk][exp][out]', h4)]:
    pred = np.zeros(OUT, dtype=np.float32)
    for o in range(OUT):
        col = col_from_offsets(fn(o))
        pred[o] = np.dot(col, xtok)
    err = np.abs(pred - target_v).max()
    rel = err / (np.abs(target_v).max() + 1e-9)
    print(f'{name}: max_abs_err={err:.4e} rel={rel:.4e} match={err < 1e-2}')
