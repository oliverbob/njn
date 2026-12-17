#!/usr/bin/env python3
"""engine_floor_analyze.py - digest the engine_floor_window nsys traces.

Modes:
  dump     <rep.nsys-rep>            per-engine totals + top kernels + memcpy summary
  classify <repA> <repB> [...]       cross-engine class table (time per output token)

The window produces traces for: njn plain (KV8, no spec) and seppia plain
(drafter=none, seal2 KV), both on the identical 20-prompt x 256-tok agent
suite. Output tokens are constant (20*256), so kernel-time-per-token and
class-time-per-token are directly comparable across engines.
"""
import re
import sqlite3
import subprocess
import sys
from collections import defaultdict

PEAK_GBPS = 1005.0  # 4090 GDDR6X peak; deep-dive calibrated (925 GB/s = 92%)

# ---- our-side classes (llama.cpp fork kernel names) -------------------------
# (name, regex, bytes-per-call at decode T=1 or None)
NJN_CLASSES = [
    # decode runs the *_vec_ (GEMV) variants; prefill/batch the plain mul_mat_q
    ("moe-expert-gateup", r"mul_mat_(?:vec_)?q<\(ggml_type\)23", 8 * 2 * 2048 * 512 * 136 / 256),
    ("moe-expert-down",   r"mul_mat_(?:vec_)?q<\(ggml_type\)12,", None),
    ("dense-q8",          r"mul_mat_(?:vec_)?q<\(ggml_type\)8,", None),
    ("attn-q5k",          r"mul_mat_(?:vec_)?q<\(ggml_type\)13,", None),
    ("q6k-head-hc",       r"mul_mat_(?:vec_)?q<\(ggml_type\)14,", None),
    ("gdn-ssm",           r"gdn_single|gated_delta_net|ssm_conv", None),
    ("attn-flash",        r"flash_attn|top_k_rows|lightning_indexer", None),
    ("quantize-overhead", r"quantize_mmq_q8_1|quantize_q8_1", None),
    ("moe-routing",       r"topk_moe|top_k_radix|moe_weighted_reduction|mm_ids_helper", None),
    ("hyperconn-misc",    r"dsv4_hc|k_bin_bcast|rms_norm|scale_f32|unary_op|cpy_|cat_|pad_f32", None),
    ("gemm-fp",           r"cutlass|ampere_|mul_mat_vec_f|mul_mat_f", None),
]
# seppia classes: refine after first dump of actual kernel names
SEPPIA_CLASSES = [
    ("moe",       r"moe|expert|wgemm|wgrad", None),
    ("dense-tc",  r"s8tc|dense|tc_|int8", None),
    ("attn-gdn",  r"gdn|gqa|attn|qsa|delta", None),
    ("kv-codec",  r"seal|kv_|codec", None),
    ("quantize",  r"quant|dequant", None),
    ("other",     r".", None),
]

def export_sqlite(rep):
    out = rep.rsplit(".nsys-rep", 1)[0] + ".sqlite"
    import os
    if not os.path.exists(out):
        subprocess.run(["nsys", "export", "--type", "sqlite",
                        "--force-overwrite=true", "--output", out, rep],
                       check=True, capture_output=True)
    return out

def kernels(db):
    con = sqlite3.connect(db)
    rows = con.execute("""
        SELECT k.start, k.end,
               COALESCE(sd.value, sh.value, '?') AS name
        FROM CUPTI_ACTIVITY_KIND_KERNEL k
        LEFT JOIN StringIds sd ON k.demangledName = sd.id
        LEFT JOIN StringIds sh ON k.shortName = sh.id
    """).fetchall()
    con.close()
    return rows

def memcpy_summary(db):
    con = sqlite3.connect(db)
    try:
        rows = con.execute("""
            SELECT COALESCE(s.value,'?'), COUNT(*), SUM(m.bytes), SUM(m.end-m.start)
            FROM CUPTI_ACTIVITY_KIND_MEMCPY m
            LEFT JOIN StringIds s ON m.demangledName = s.id
            GROUP BY 1 ORDER BY 3 DESC LIMIT 8
        """).fetchall()
    except sqlite3.OperationalError:
        rows = con.execute("""
            SELECT COUNT(*), SUM(bytes), SUM(end-start) FROM CUPTI_ACTIVITY_KIND_MEMCPY
        """).fetchall()
    con.close()
    return rows

def totals(rows):
    total = sum(e - s for s, e, _ in rows)
    return total

def top_kernels(rows, k=15):
    agg = defaultdict(lambda: [0, 0])
    for s, e, n in rows:
        a = agg[n]
        a[0] += 1
        a[1] += e - s
    return sorted(agg.items(), key=lambda kv: -kv[1][1])[:k] if False else \
           sorted(agg.items(), key=lambda kv: -kv[1][1])[:k]

def classify(rows, classes):
    per = defaultdict(lambda: [0, 0])  # class -> [count, ns]
    unc = defaultdict(lambda: [0, 0])
    for s, e, n in rows:
        for cname, pat, _ in classes:
            if re.search(pat, n):
                per[cname][0] += 1
                per[cname][1] += e - s
                break
        else:
            unc[n[:60]][0] += 1
            unc[n[:60]][1] += e - s
    return per, unc

def cmd_dump(rep):
    db = export_sqlite(rep)
    rows = kernels(db)
    total = totals(rows)
    print(f"== {rep}")
    print(f"kernel instances: {len(rows)}, total kernel time: {total/1e9:.3f} s")
    print("-- memcpy/memset summary --")
    for r in memcpy_summary(db):
        print("  ", r)
    print("-- top kernels --")
    for name, (cnt, ns) in top_kernels(rows):
        print(f"  {ns/1e6:10.1f} ms  n={cnt:6d}  avg={ns/cnt/1e3:8.1f} us  {name[:90]}")

def cmd_classify(reps, n_tokens=20 * 256):
    data = {}
    for rep in reps:
        db = export_sqlite(rep)
        rows = kernels(db)
        classes = SEPPIA_CLASSES if "seppia" in rep else NJN_CLASSES
        per, unc = classify(rows, classes)
        data[rep] = (per, unc, totals(rows), len(rows))
    hdr = f"{'class':18s}" + "".join(f"{rep.split('.')[-2]:>16s}" for rep in reps)
    print("kernel time per output token (ns/token), 5120 tokens per trace")
    print(hdr)
    allc = []
    for per, _, _, _ in data.values():
        for c in per:
            if c not in allc:
                allc.append(c)
    for c in sorted(allc):
        line = f"{c:18s}"
        for rep in reps:
            per = data[rep][0]
            cnt, ns = per.get(c, [0, 0])
            line += f"{ns/n_tokens:16.1f}"
        print(line)
    line = f"{'TOTAL':18s}"
    for rep in reps:
        line += f"{data[rep][2]/n_tokens:16.1f}"
    print(line)
    print()
    for rep in reps:
        per, unc, tot, nk = data[rep]
        print(f"== {rep}: unclassified {sum(v[1] for _, v in [(0, v) for v in unc.values()])/tot*100:.1f}% of kernel time")
        for name, (cnt, ns) in sorted(unc.items(), key=lambda kv: -kv[1][1])[:8]:
            print(f"   {ns/1e6:9.1f} ms n={cnt:6d}  {name}")

if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "classify":
        cmd_classify(sys.argv[2:])
    elif len(sys.argv) == 3 and sys.argv[1] == "dump":
        cmd_dump(sys.argv[2])
    else:
        print(__doc__)
        sys.exit(1)
