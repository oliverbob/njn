# Tree-verified suffix speculation for Qwen4-35B-A3B on njn

Original design and code. Public ideas only: suffix/n-gram drafting (SuffixDecoding,
arXiv 2411.04975), tree attention verification, and recurrent-state rollback. Nothing
here is taken from seppia.

## What is in this folder, and what was actually verified

| File | Status |
|---|---|
| `suffix_draft.h` | CPU drafter. Compiled and unit-tested (ASan/UBSan). |
| `tree_spec.h` | Tree layout, attention mask, accept walk, KV/state commit plan. Compiled and unit-tested. |
| `spec_sim.cpp` | Tests + simulation. Proves the **lossless** property: speculative output == plain greedy output, token for token. |
| this file | GPU work you still have to write. **Not compiled or run: there is no GPU or nvcc in the authoring environment.** |

The speedups printed by `spec_sim` come from a cost model (`1 + a*(rows-1)` per round)
on a toy model. They show the shape (big on predictable text, nothing on novel text),
not real numbers.

## One round, end to end

```
1  drafts = suffix.propose(max_nodes, draft_len.depth())          CPU, microseconds
2  tree   = make_tree(last_committed_token, drafts)               CPU
3  verify pass over tree.rows() rows in ONE forward               GPU (the work below)
      row i: position = base_pos + depth[i]
             attention sees rows in anc_mask[i] + the committed KV
             recurrent layers read the parent row's state, write row i's state
      output per row: argmax token  -> pred[i]                    (greedy; no logits copy)
4  a = accept(tree, pred)                                         CPU on a few ints
5  commit: append a.commit to the sequence and to suffix index
         plan_commit(a): compact KV rows, keep recurrent slot a.path.back()
6  draft_len.on_round(...)
```

Every round commits at least one token, and the sequence is always exactly what plain
greedy decoding would have produced. Temperature > 0 needs a different accept rule
(rejection sampling); do greedy first.

## GPU pieces to write, in priority order

### 0. Measure first
Run nsys on plain decode. You are at ~6.6 ms/token (152 tok/s). Know what the time is
made of before touching anything. Everything below assumes launch gaps, MoE and
GatedDeltaNet are the big three; check.

### 1. Verify-pass batch of up to 16 rows
Rows come from `make_tree`. Cap rows at 16 at first (root + 15 drafts).

**Attention (full-attention layers):** write the tree mask from `anc_mask[i]` for the
verify rows, and let every row see all committed KV. Use a dense masked path for these
few rows even if the sparse-attention (QSA) path exists for normal decode; get it right
before optimizing it.

**Gated DeltaNet layers (the hard part, 3 of every 4 layers):** the recurrence is
sequential along a path, and branches must not see each other. Implement a tree-aware
decode op:
- inputs per row: `parent[i]`, and `out_slot = i`
- state buffer: `[rows + 1][heads][dk][dv]` per layer; slot 0 = committed state;
  slot `i` = state after row `i`
- process rows in index order (parents come first):
  `S_i = step(S_parent(i), k_i, v_i, gate_i, beta_i)`; output `o_i = S_i^T q_i`
- parallelize across heads and across dv; rows of the same depth are independent, but
  even a loop over rows inside one kernel is fine at 16 rows
- the causal conv1d in front of it needs the previous 3 inputs of the row's **path**,
  not of the previous row. Gather them by walking `parent[]` (depth <= 8), reading
  committed conv state for the part before the root.
- commit: the new committed state is `slot[a.path.back()]` for every layer. Prefer
  pointer swap (double-buffered state) over a copy.

Memory check: `rows x layers x state_bytes`. Compute it for your head dims before
choosing the row cap.

**MoE:** see 2.

### 2. Expert-deduplicated MoE verify kernel
With 16 rows x top-8 routing you touch up to 128 expert slots but far fewer unique
experts. Reading an expert's weights is the cost, so read each unique expert once:
1. router for all rows -> `[rows][8]` expert ids
2. build the unique list and, per unique expert, the list of rows that use it (a tiny
   kernel; use shared memory, one CTA)
3. grid over (unique expert, output tile). Each CTA streams its weight tile once
   (IQ4_XS dequant in registers, 128-bit loads) and multiplies it against every row
   assigned to that expert (m <= 16), accumulating in registers
4. combine: weighted sum per row, plus the shared expert, fused into the epilogue

Your `iq4_gemm_pipe2` is the wrong shape (large-M tensor-core prefill). This one is
skinny-M and memory-bound; judge it by GB/s of weights read, against the ~960 GB/s
the 4090 delivers.

### 3. LM head with fused argmax
Vocab is 248,320 x hidden 2048. Read the head weights once for all rows, keep a
running (max, index) per row, and write only `pred[i]`. For greedy there is no reason
to write 248k logits per row.

### 4. Whole-step graph capture
Capture one verify pass per row bucket (e.g. 1, 2, 4, 8, 16 rows) as a CUDA graph, and
pad to the bucket. One host sync per round: copy back `pred[]` (<= 16 ints). No
allocation or stream sync inside the loop.

## Order of work and the gate for each step

| Step | Deliverable | Gate before moving on |
|---|---|
| A | Profile plain decode | You can name the top 5 kernels and the idle gap per token |
| B | Fix the base step (fused GDN decode, graph capture, MoE batch-1 kernel) | plain >= ~200 tok/s, outputs bit-identical to before |
| C | Verify pass with `rows = 1` through the new path | identical tokens to B |
| D | Chain drafts (no branching) from `SuffixIndex` | token-for-token equal to plain greedy over the whole bench; `accept` > 1 on code |
| E | Tree drafts + tree mask + GDN slots | still equal to plain greedy; compare tok/s to D |
| F | Dedup MoE verify, fused-argmax head | tok/s at fixed rows goes up, rows cost less |
| G | Neural drafter (DFlash2 weights from RadixArk, or the model's own MTP head) feeding the same tree | beat suffix-only on non-repetitive categories |

The equality gate is the most important one. If any step changes the generated tokens
at temp 0, that step has a bug.

## Measuring it fairly

Use the Francesco/llm-serving-bench v3.3 prompt sets (short, code, agent, long) at
temperature 0 against your server's OpenAI-compatible endpoint, and report per category
plus average accepted tokens per round. One repeated paragraph (the current benchmark)
will mislead you in both directions.

## Realistic expectations

Plain decode near the memory-bandwidth limit is ~250 tok/s on this card with this quant
(that is where seppia's data puts it, and it matches the byte count). Speculation then
multiplies by the acceptance you get on the text: seppia's published ratios over its
plain decode (neural drafter + suffix together) are about 1.7x on chat/QA and about 4x
on code. Suffix drafting alone will do less on chat, because it can only copy text it
has already seen.