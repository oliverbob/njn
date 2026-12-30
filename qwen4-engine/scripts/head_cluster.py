#!/usr/bin/env python3
"""Offline stage-1 centroid table for a coarse-fine LM head.

Input is a raw Q6_K tensor dump produced by scripts/dump_gguf_tensor.cpp
(<bin> + <meta.json> with ne/type/size), not a GGUF: the head tensor is
extracted once with the dumper, then this script is rerunnable offline.

Runs k-means over vocab rows (the head's output vectors), writes:
  centroids.f16  (C, D) fp16
  cids.u16       (V,)   cluster id per vocab row
  head_cluster.meta.json

Stage-1 of the coarse-fine head then scores every vocab row as
dot(h, centroid[cid[row]]) -- reads ~C*D*2 bytes (L2-resident) instead of
the whole head -- and stage-2 runs the exact Q6_K GEMV on top-K survivors.

Usage: python3 head_cluster.py TENSOR.bin TENSOR.meta.json OUTDIR [--centroids C] [--iters N]
"""
import argparse, json, os
import numpy as np


def dequant_q6_k(buf):
    """buf: (N, 8, 210) uint8 view of Q6_K blocks -> (N, 2048) float32.

    Transcribed from ggml-quants.c dequantize_row_q6_K: per 256-weight
    block, two 128-weight chunks; per chunk ql[64], qh[32], sc[8]; lane
    l in 0..31 feeds four interleaved 32-col groups with scales sc[l//16+2k].
    """
    d = buf[:, :, 208:210].copy().view(np.float16).reshape(buf.shape[0], 8).astype(np.float32)  # (N,8)
    ql = buf[:, :, 0:128]                                             # (N,8,128)
    qh = buf[:, :, 128:192]                                          # (N,8,64)
    sc = buf[:, :, 192:208].view(np.int8).astype(np.int32)          # (N,8,16)
    N = buf.shape[0]
    out = np.empty((buf.shape[0], 2048), np.float32)
    l = np.arange(32)
    isg = l // 16                                                    # (32,) in {0,1}
    for c in range(8):
        for ch in range(2):
            q1 = ((ql[:, c, ch * 64 + l] & 0xF) | (((qh[:, c, ch * 32 + l] >> 0) & 3) << 4)).astype(np.int32) - 32
            q2 = ((ql[:, c, ch * 64 + 32 + l] & 0xF) | (((qh[:, c, ch * 32 + l] >> 2) & 3) << 4)).astype(np.int32) - 32
            q3 = ((ql[:, c, ch * 64 + l] >> 4) | (((qh[:, c, ch * 32 + l] >> 4) & 3) << 4)).astype(np.int32) - 32
            q4 = ((ql[:, c, ch * 64 + 32 + l] >> 4) | (((qh[:, c, ch * 32 + l] >> 6) & 3) << 4)).astype(np.int32) - 32
            base = c * 256 + ch * 128
            for k, q in enumerate((q1, q2, q3, q4)):
                sc_k = sc[:, c, ch * 8 + isg + 2 * k]
                col0 = c * 256 + ch * 128 + k * 32
                out[:, col0:col0 + 32] = d[:, c, None] * sc_k * q
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin")
    ap.add_argument("meta")
    ap.add_argument("outdir")
    ap.add_argument("--centroids", type=int, default=1024)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--seed", type=int, default=3407)
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    meta = json.load(open(args.meta))
    ne0, ne1 = meta["ne"]
    assert meta["type"] == 14, f"expected Q6_K (14), got {meta['type']}"
    V = ne1
    X = dequant_q6_k(np.frombuffer(open(args.bin, "rb").read(), np.uint8).reshape(V, 8, 210))
    print(f"dequantized {X.shape} float32 ({X.nbytes / 1e9:.2f} GB)")

    rng = np.random.default_rng(args.seed)
    C = args.centroids
    cent = X[rng.choice(V, args.centroids, replace=False)].copy()
    for it in range(args.iters):
        cid = np.empty(V, np.int32)
        for i in range(0, V, 32768):
            cid[i:i + 32768] = (X[i:i + 32768] @ cent.T).argmax(1)
        order = np.argsort(cid, kind="stable")
        cs = cid[order]
        bounds = np.searchsorted(cid[order], np.arange(C + 1))
        starts = np.minimum(bounds[:-1], V - 1)  # empty trailing cluster: clip
        new = np.add.reduceat(X[order], starts, axis=0)
        cnt = np.diff(bounds).astype(np.float32)
        live = cnt > 0
        new[live] /= cnt[live, None]
        dead = ~live
        if dead_any := dead.any():
            new[dead] = X[rng.choice(V, int(dead.sum()), replace=False)]
        delta = float(np.abs(new - cent).max())
        cent = new
        print(f"iter {it}: dead={int(dead.sum())} max-delta={delta:.4f}")

    samp = rng.choice(V, 4096, replace=False)
    xs = X[samp]
    cn = (cent * cent).sum(1)
    xn = (xs * xs).sum(1)
    d2 = xs @ cent.T
    d2 *= -2.0
    d2 += xn[:, None] + cn[None, :]
    np.maximum(d2, 0, out=d2)
    j = np.argmin(d2, 1)
    rel = np.sqrt(d2[np.arange(len(samp)), j]) / (np.sqrt(xn) + 1e-9)
    print(f"sample rel-recon-to-nearest-centroid: mean={float(np.sqrt(d2[np.arange(len(samp)), j]).mean()):.4f}")

    np.save(os.path.join(args.outdir, "centroids.f16"), cent.astype(np.float16))
    np.save(os.path.join(args.outdir, "cids.u16"), cid.astype(np.uint16))
    with open(os.path.join(args.outdir, "head_cluster.meta.json"), "w") as f:
        json.dump({"tensor": meta["name"], "V": V, "D": int(ne0), "C": C,
                   "iters": args.iters, "seed": args.seed,
                   "rel_recon_mean": float(np.sqrt(d2[np.arange(len(samp)), j]).mean())}, f, indent=1)
    print("wrote centroids.f16 cids.u16 head_cluster.meta.json")


if __name__ == "__main__":
    main()