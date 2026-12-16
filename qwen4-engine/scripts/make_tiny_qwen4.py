#!/usr/bin/env python3
import os, sys, numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'llama.cpp', 'gguf-py'))
from gguf import GGUFReader, GGUFWriter
from gguf.constants import GGUFValueType

OUT = sys.argv[1] if len(sys.argv) > 1 else 'models/tiny-qwen4-moe.gguf'
SRC = sys.argv[2] if len(sys.argv) > 2 else 'models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
# small dims (must satisfy qwen4exp constraints)
n_layer=4; n_embd=64; n_head=4; n_head_kv=2; head_k=16; head_v=16
n_ff_exp=32; n_ff_shexp=32; n_expert=8; n_expert_used=2
n_vocab=256; ctx=512; hc=4; hc_lr=16
d_conv=4; d_state=8; n_group=2; dt_rank=4
head_k_dim=d_state; head_v_dim=d_state; n_k_heads=n_group; n_v_heads=dt_rank
key_dim=head_k_dim*n_k_heads; value_dim=head_v_dim*n_v_heads; conv_dim=key_dim*2+value_dim
idx_heads=2; idx_dim=16; idx_topk=32; rope_dim=16

src = GGUFReader(SRC)
w = GGUFWriter(OUT, arch='qwen4exp')

def get_val(field):
    vtype = field.types[0]
    if vtype == GGUFValueType.STRING: return str(bytes(field.parts[-1]), 'utf-8')
    if vtype in (GGUFValueType.UINT32, GGUFValueType.INT32, GGUFValueType.UINT64, GGUFValueType.INT64): return int(field.parts[-1][0])
    if vtype in (GGUFValueType.FLOAT32, GGUFValueType.FLOAT64): return float(field.parts[-1][0])
    if vtype == GGUFValueType.BOOL: return bool(field.parts[-1][0])
    return None

def get_arr(field):
    arr_type = GGUFValueType(int(field.parts[2][0]))
    if arr_type == GGUFValueType.STRING:
        vals=[]; i=4
        while i < len(field.parts):
            p=field.parts[i]
            if isinstance(p, np.ndarray) and p.dtype==np.uint64 and p.size==1:
                if i+1 < len(field.parts):
                    s=field.parts[i+1]
                    if isinstance(s, np.ndarray): s=bytes(s)
                    vals.append(str(bytes(s),'utf-8'))
                    i+=2; continue
            if isinstance(p,(bytes,bytearray)):
                vals.append(str(bytes(p),'utf-8')); i+=1; continue
            i+=1
        return vals
    return field.parts[4].tolist()

for name, field in src.fields.items():
    if name.startswith('qwen4exp.'): continue
    if name in ('general.architecture','general.file_type','general.quantization_version'): continue
    vtype = field.types[0]
    try:
        if vtype == GGUFValueType.STRING: w.add_string(name, get_val(field))
        elif vtype == GGUFValueType.UINT32: w.add_uint32(name, get_val(field))
        elif vtype == GGUFValueType.INT32: w.add_int32(name, get_val(field))
        elif vtype == GGUFValueType.UINT64: w.add_uint64(name, get_val(field))
        elif vtype == GGUFValueType.INT64: w.add_int64(name, get_val(field))
        elif vtype == GGUFValueType.FLOAT32: w.add_float32(name, get_val(field))
        elif vtype == GGUFValueType.FLOAT64: w.add_float64(name, get_val(field))
        elif vtype == GGUFValueType.BOOL: w.add_bool(name, get_val(field))
        elif vtype == GGUFValueType.ARRAY:
            arr_type = GGUFValueType(int(field.parts[2][0]))
            vals = get_arr(field)
            if name in ('tokenizer.ggml.tokens','tokenizer.ggml.token_type','tokenizer.ggml.scores'):
                vals = vals[:n_vocab]
            if name == 'tokenizer.ggml.merges': vals = []
            if arr_type == GGUFValueType.BOOL: vals = [bool(x) for x in vals]
            w.add_array(name, vals)
    except Exception as e:
        print('ERR', name, e, file=sys.stderr)

w.add_string('general.architecture','qwen4exp')
w.add_string('general.name','tiny-qwen4-moe')
w.add_uint32('general.file_type',0)
w.add_uint32('qwen4exp.block_count', n_layer)
w.add_uint32('qwen4exp.context_length', ctx)
w.add_uint32('qwen4exp.embedding_length', n_embd)
w.add_uint32('qwen4exp.attention.head_count', n_head)
w.add_uint32('qwen4exp.attention.head_count_kv', n_head_kv)
w.add_float32('qwen4exp.attention.layer_norm_rms_epsilon', 1e-6)
w.add_uint32('qwen4exp.expert_count', n_expert)
w.add_uint32('qwen4exp.expert_used_count', n_expert_used)
w.add_uint32('qwen4exp.attention.key_length', head_k)
w.add_uint32('qwen4exp.attention.value_length', head_v)
w.add_uint32('qwen4exp.expert_feed_forward_length', n_ff_exp)
w.add_uint32('qwen4exp.expert_shared_feed_forward_length', n_ff_shexp)
w.add_uint32('qwen4exp.nextn_predict_layers', 0)
w.add_uint32('qwen4exp.ssm.conv_kernel', d_conv)
w.add_uint32('qwen4exp.ssm.state_size', d_state)
w.add_uint32('qwen4exp.ssm.group_count', n_group)
w.add_uint32('qwen4exp.ssm.time_step_rank', dt_rank)
w.add_uint32('qwen4exp.ssm.inner_size', value_dim)
w.add_array('qwen4exp.attention.recurrent_layers', [((i+1)%4!=0) for i in range(n_layer)])
w.add_uint32('qwen4exp.full_attention_interval', 4)
w.add_uint32('qwen4exp.rope.dimension_count', rope_dim)
w.add_array('qwen4exp.rope.dimension_sections', [rope_dim//2, rope_dim//2, 0, 0])
w.add_float32('qwen4exp.rope.freq_base', 10000.0)
w.add_uint32('qwen4exp.hyper_connection.count', hc)
w.add_uint32('qwen4exp.hyper_connection.low_rank', hc_lr)
w.add_uint32('qwen4exp.attention.indexer.head_count', idx_heads)
w.add_uint32('qwen4exp.attention.indexer.key_length', idx_dim)
w.add_uint32('qwen4exp.attention.indexer.top_k', idx_topk)
w.add_array('qwen4exp.attention.compress_ratios', [0 if ((i+1)%4!=0) else 4 for i in range(n_layer)])

rng = np.random.default_rng(0)
def add(name, shape):
    a = rng.standard_normal(int(np.prod(shape)), dtype=np.float32).reshape(shape) * 0.02
    w.add_tensor(name, a.astype(np.float32))

add('token_embd.weight', (n_vocab, n_embd))
add('output.weight', (n_vocab, n_embd))
add('output_hc_norm.weight', (hc, n_embd))
add('output_hc_down.weight', (hc_lr, hc*n_embd))
add('output_hc_up.weight', (hc*n_embd, hc_lr))
for il in range(n_layer):
    is_recr = ((il+1)%4!=0)
    add(f'blk.{il}.hc_attn_norm.weight', (hc*n_embd,))
    add(f'blk.{il}.hc_attn_up.weight', (hc*n_embd, hc_lr))
    add(f'blk.{il}.hc_attn_down_inject.weight', (hc_lr+hc, hc*n_embd))
    add(f'blk.{il}.hc_ffn_norm.weight', (hc*n_embd,))
    add(f'blk.{il}.hc_ffn_up.weight', (hc*n_embd, hc_lr))
    add(f'blk.{il}.hc_ffn_down_inject.weight', (hc_lr+hc, hc*n_embd))
    if not is_recr:
        add(f'blk.{il}.attn_q.weight', (n_head*head_k*2, n_embd))
        add(f'blk.{il}.attn_k.weight', (n_head_kv*head_k, n_embd))
        add(f'blk.{il}.attn_v.weight', (n_head_kv*head_v, n_embd))
        add(f'blk.{il}.attn_output.weight', (n_embd, n_head*head_k))
        add(f'blk.{il}.attn_q_norm.weight', (head_k,))
        add(f'blk.{il}.attn_k_norm.weight', (head_k,))
        add(f'blk.{il}.indexer.q_proj.weight', (idx_heads*idx_dim, n_embd))
        add(f'blk.{il}.indexer.k_proj.weight', (idx_dim, n_embd))
        add(f'blk.{il}.indexer.q_norm.weight', (idx_dim,))
        add(f'blk.{il}.indexer.k_norm.weight', (idx_dim,))
    else:
        add(f'blk.{il}.attn_qkv_gate.weight', (key_dim*2 + value_dim + value_dim, n_embd))
        add(f'blk.{il}.ssm_conv1d.weight', (conv_dim, d_conv))
        add(f'blk.{il}.ssm_dt.bias', (dt_rank,))
        add(f'blk.{il}.ssm_a', (dt_rank,))
        add(f'blk.{il}.ssm_beta_alpha.weight', (n_v_heads*2, n_embd))
        add(f'blk.{il}.ssm_norm.weight', (head_v_dim,))
        add(f'blk.{il}.ssm_out.weight', (n_embd, value_dim))
    add(f'blk.{il}.ffn_gate_inp.weight', (n_expert, n_embd))
    add(f'blk.{il}.ffn_gate_inp_shexp.weight', (n_embd,))
    add(f'blk.{il}.ffn_down_exps.weight', (n_expert, n_embd, n_ff_exp))
    add(f'blk.{il}.ffn_gate_exps.weight', (n_expert, n_ff_exp, n_embd))
    add(f'blk.{il}.ffn_up_exps.weight', (n_expert, n_ff_exp, n_embd))
    add(f'blk.{il}.ffn_gate_shexp.weight', (n_ff_shexp, n_embd))
    add(f'blk.{il}.ffn_up_shexp.weight', (n_ff_shexp, n_embd))
    add(f'blk.{il}.ffn_down_shexp.weight', (n_embd, n_ff_shexp))

w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
print('wrote', OUT)
