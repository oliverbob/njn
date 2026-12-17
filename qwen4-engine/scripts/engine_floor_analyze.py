#!/usr/bin/env python3
"""engine_floor_analyze.py - digest the engine_floor_window nsys traces.

Modes:
  dump     <rep.nsys-rep>            per-engine totals + top kernels + memcpy summary
  classify <repA> <repB> [...]       cross-engine class table (time per output token)

The window produces traces for: njn plain (KV8, no spec) and the reference server plain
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
# the reference engine classes v2: keyed to the REAL upstream kernel names
# (the reference engine @ 661ae11, extracted from src/kernels/**). Order matters:
# first match wins. Verify unclassified % stays low after each trace.
REF_CLASSES = [
    # spec/verify control kernels (host-driven accept/reject plumbing)
    ("spec-control",  r"chain_(?:advance|undo)|set_step_inputs|width_select|verify_(?:publish|select|save|rollback|accept|coupled)|tap_kernel|update_token_counts", None),
    # sampling / logits post-processing (no njn counterpart class; kept visible)
    ("sampling",      r"softmax_|kth_pass|mass_pass|select_gumbel|trunc_|uniform_kernel|greedy_accept|rel_logits|sample_slots|residual_(?:fallback|kernel|sparse)", None),
    # pruned head cascade (pass1 -> seed -> refine -> verify/finalize) + penalties
    ("head",          r"pass1_|seed_exact|refine_plane|verify_finalize|finalize_mean|argmax_|penalt|bitmask|logit_bias|apply_logit|accum_mean|dist_single|unembed|head_logits|(^|_)filter_kernel|score_rows", None),
    # MoE gate/up projections (proj_a/proj_b_gu, mx gate_up, exl3 gateup, wgemm up)
    ("moe-gateup",    r"proj_a_|proj_b_gu|gateup|wgemm|exl3_moe_prefill_gu|moe_up_|mx_decode", None),
    # MoE down + weighted combine (scatter-accumulate epilogue)
    ("moe-down",      r"moe_down|down_b_|down_conv|_down_fused|exl3_moe_dec_down|combine_vec|combine_generic|weighted_sum", None),
    # MoE weight codecs (EXL3 transforms, repack, nvfp4/mxfp8 codecs)
    ("moe-codec",     r"exl3_(?:moe_group_rot|quant_to|reconstruct|repack|rot)|repack_s8tc|nvfp4_build_worklist|dequant_chunk32|dequant_mxfp8|dequant_nvfp4", None),
    # GDN linear attention (conv1d + recurrent + gates + commits + gated norms)
    ("gdn",           r"conv1d|conv_state|recurrent|compute_gates|commit_(?:conv|rec)|gdn|rms_norm_gated|static_conv", None),
    # full attention (GQA/QSA decode+prefill, seal/kv codec, indexer, rings, KV packing)
    ("attn",          r"gqa_|qsa_|compact_|decode_m1|decode_lb|decode_tc|decode_seal|decode_paged|prefill|indexer|ring_|select_topk|seal_|kv_|compress_|pack_(?:bf16|lb|k_|window|compressed)|patch_block_tables", None),
    # MoE routing + slot machinery (router fused softmax-top8, worklist, cache slots)
    ("moe-routing",   r"router|(^|_)topk|moe.*remap|(^|_)remap_kernel|split_tiles|stage_(?:select|fill)|(^|_)fill_kernel|(^|_)seed_kernel|moe_resize|build_slot|slot_to_pos|gate_inputs|gate_apply", None),
    # activation/weight quantize machinery (the njn "quantize-overhead" analogue)
    ("quantize",      r"quantize_|(^|_)quant_|pack_bf16_to_q8_0|unpack_int8|split_q8_0", None),
    # dense projections + fused epilogues (int8 s8tc path, gemv family, mixes)
    ("dense-proj",    r"s8tc_|gemv_|small_gemm|grouped_proj|_rows_kernel|mix_kernel|mix_pair|gated_mix|(^|_)silu|swiglu|act_inplace|bf16_row1_dot|w8a8_gemm|exl3_dense_linear", None),
    # dense weight dequant (s8tc/int8/fp8 row dequants feeding the GEMVs)
    ("dense-dequant", r"dequant_s8tc|dequant_tile|dequant_8bit|dequant_rows|int8_rows|fp8_rows", None),
    # norms / elementwise / rope / embed (hyperconn-misc analogue)
    ("norm-misc",     r"row_norm|_norm_kernel|add_|cast_|_to_f32|_to_bf16|mhc_|rope|scale_|unary|cpy_|cat_|pad_|embed_", None),
    # fp/block GEMM (prefill-path; should be ~0 in decode traces)
    ("gemm-fp",       r"block_gemm|(^|_)fp8|cutlass|ampere_|pack_fp8|pack_window_fp16", None),
    # catch-all (kept explicit so unclassified % stays meaningful)
    ("other",         r".", None),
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
        classes = REF_CLASSES if "ref" in rep else NJN_CLASSES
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
