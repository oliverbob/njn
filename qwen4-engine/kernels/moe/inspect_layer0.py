#!/usr/bin/env python3
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '../../llama.cpp/gguf-py'))
from gguf import GGUFReader
GGUF='models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf'
r=GGUFReader(GGUF)
want_prefix='blk.0.'
keys=['qwen4exp.expert_count','qwen4exp.expert_used_count','qwen4exp.expert_feed_forward_length','qwen4exp.expert_shared_feed_forward_length','qwen4exp.embedding_length','qwen4exp.expert_weights_scale','llama.expert_weights_scale']
meta={}
for k in keys:
    if k in r.fields:
        f=r.fields[k]
        v=f.parts[-1].tolist() if hasattr(f.parts[-1],'tolist') else f.parts[-1]
        meta[k]=v
# also scan any expert_weights_scale
for k,f in r.fields.items():
    if 'expert_weights_scale' in k or 'expert_weights_norm' in k or 'expert_gating' in k:
        v=f.parts[-1].tolist() if hasattr(f.parts[-1],'tolist') else str(f.parts[-1])
        meta[k]=v
tensors=[]
for t in r.tensors:
    n=t.name
    if not n.startswith(want_prefix): continue
    if any(x in n for x in ['ffn_gate_inp','ffn_gate_exps','ffn_up_exps','ffn_down_exps','ffn_gate_shexp','ffn_up_shexp','ffn_down_shexp']):
        tensors.append({'name':n,'type':t.tensor_type.name,'shape_ne': [int(x) for x in t.shape],'nbytes':int(t.n_bytes)})
print(json.dumps({'gguf':GGUF,'meta':meta,'tensors':tensors}, indent=2))
