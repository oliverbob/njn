# seppia vs njn: component-by-component code comparison + bake-in plan

Date: 2026-12-17. Trees compared: `~/repo/sophia` @ `0b567b7` (builds the running
`build/sm89/seppia`; note `~/repo/seppia` is a stub - docs + empty build dir only)
vs `~/repo/njn/qwen4-engine/llama.cpp` @ `d525f61` + uncommitted spec work.
Method: two full source maps (seppia integration seams; our spec framework), every
claim below carries file:line from both trees.

Companion docs: `SEPPIA_PARITY_ANALYSIS.md` (measured parity), `~/repo/seppia/WHY-FAST.md`
(source-verified mechanism research), `GOAL.md` (scoreboard).

## Verdict up front

seppia's speed = engine floor x spec multiplier x memory headroom. Final numbers
from the 20-prompt held-out agent suite (256 tok, T=0, warm):

| | seppia | ours (best) | ratio |
|---|---:|---:|---:|
| decode tok/s | 466.2 | 229.4 (mtp-combo) | 2.03x |
| plain floor | ~254 (published 4090) | 143.9 (measured w7) | ~1.7x |
| spec multiplier | ~1.83x (466/254) | 1.60x (229/144) | ~1.15x |
| TTFT | 45-47 ms | 84-119 ms | ~2x |

1.7 x 1.15 ~ 1.96 ~ the observed 2.03x: **~80% of the remaining gap is the
engine floor (kernel track, KERNEL.md), ~20% is the spec multiplier.** No
further speculative-decoding tuning closes this; the floor does.

Bake-in track outcome (windows 1-7): the seppia-style machinery is built and
verified (SEPSUF01 loader, suffix-window AIMD, strength gating, majority vote,
min-draft floor) but produced **no demonstrable win on the champion config** —
position-matched graft effect on mtp-combo is +1% (noise; window 6's +13.5%
was an ordering artifact, reversed in window 7), variant B floor is null,
neural-length AIMD is a measured regression. The champion remains
mtp-combo (draft-mtp n3 p-min 0.10 + moe-cache 2048 + b4096/ub1024 + poll
100/poll-draft 1) at ~230 tok/s. The graft machinery stays in-tree, default
off, as tested tooling.

Measurement methodology finding (windows 5-7): phase-C position carries a
~10-11% throughput gradient (1st position penalized, saturating by 2nd).
All A/Bs must be position-matched; single-run deltas below ~10% are noise.
Noted in tune_window.sh.

The single most important structural finding: **seppia's AIMD adapts the suffix window,
not the neural draft length.** Our uncommitted AIMD adapted the neural length and
measured as a regression (df2-aimd 152.3 vs df2-base 170.9 tok/s; chain-corpus-aimd
143.8 vs chain-corpus 188.8). seppia never shrinks/grows the neural block - it is
fixed at block_size-1=7 (`dflash2.h`, `dflash2.cpp:1731-1736` analog); the adaptive
quantity is `SuffixAimd::window_tokens_` in [8, 127] (`suffix.h:63-84`).

## Component table

| # | component | seppia (file:line) | ours (file:line) | verdict |
|---|---|---|---|---|
| 1 | drafter selection | `live.cpp:184-254`; corpus present -> auto-upgrade dflash2/mtp/dspark to `Kind::hybrid` (`live.cpp:210-214`); auto-discovery `find_dflash2` (`live.cpp:553-576`) | explicit `--spec-type` list, comma-chained; priority order fixed at `speculative.cpp:3607-3621`; chain semantics "first non-empty draft wins" (`speculative.cpp:3864-3919`) | equivalent capability, ours is explicit not automatic |
| 2 | hybrid composition | `SuffixHybridMixin<Inner>` wraps inner drafter by value (`spec_helpers.h:430-551`); `HybridDFlash2` (`dflash2.cpp:682-880`) | two separate impls chained in one `common_speculative` (`speculative.cpp:3584-3796`); ngram impl + dflash2 impl, `impl_last` routes accept (`speculative.cpp:3931-3965`) | different shape, same effect: graft first, neural fallback |
| 3 | suffix index | `SuffixIndex`: flat hash-chain over 3-gram keys, 65536 buckets (`suffix.cpp:19-27,197-203`); two-tier: live history + mmap'd sorted suffix array corpus (`suffix.cpp:143-195,325-375`); merge rule "corpus wins only if match_len >= tier1+2" (`suffix.cpp:392`) | `common_speculative_corpus`: FNV-1a hash table key->continuations w/ counts (`speculative.cpp:2603-2666`); live `common_ngram_map` stores indices-into-history, max 4 values/key (`ngram-map.h:39-54`) | partial: no tier merge rule, no SA corpus, no wide probe |
| 4 | continuation choice | token-wise majority vote across <=16 tied positions (`suffix.cpp:29-90 pick_continuation`) | single best-count entry wins (`speculative.cpp:2660-2665`) | gap: vote is P1 |
| 5 | strength rules | `is_strong` / `is_strong_wide` / `is_d1_candidate` (`suffix.h:35-51`); wide probe fires only when count>=8 + match_len rules (`dflash2.cpp:713-741`) | none before today; corpus hit drafted unconditionally | **baked in today**: count<8 -> cap 7 tokens (`speculative.cpp:2666-2669`) |
| 6 | AIMD | `SuffixAimd::on_round`: init 16, [8,127], acc*4>=prop*3 -> x2, acc*2<prop -> /2 (`suffix.h:63-84`); tree variant `tree_wide_win_` (`dflash2.cpp:751-766,879`) | neural-length AIMD uncommitted (`speculative.cpp:1021-1023,1418-1443`) - measured regression, stays default-off; **suffix-window AIMD baked in today** (`speculative.cpp:2776-2777,2804-2805,2841-2854`) with seppia's exact rules | **baked in today** (graft path); neural AIMD kept but off |
| 7 | propose flow | append anchor -> wide probe -> if strong: `override_proposal` (skip GPU entirely, `dflash2.cpp:785-791,1924-1929`) else `set_suffix_hint` -> neural (`dflash2.cpp:792-818`); `commit_taps_only` keeps neural state in sync on overrides (`dflash2.cpp:832-834,857-869`) | chain latch: ngram impl drafts first; non-empty result -> `drafting=false`, dflash2 skips that seq (`speculative.cpp:3883-3884`) | equivalent outcome; no tap-sync needed because our neural draft ctx simply does not run |
| 8 | feedback loop | verified tokens appended to index every round (`spec.cpp:833-836` advance, `:815-817` finish_round, prompt via `note_prompt` `forward.cpp:2608-2612`) | live map rebuilt at `begin()` per prompt (`speculative.cpp:2799-2806`); `common_ngram_map_accept` advances idx (`ngram-map.cpp:518`); corpus static after init | partial: generated tokens reach the live map through `dp.prompt` scans, but the persistent corpus never grows in-session |
| 9 | confidence cutoff | `--min-confidence` drops low-prob drafts pre-verify (`args.cpp:509`) | `p_min` exists (`common.h:357`); dflash2 readout applies it (`speculative.cpp:1825-1835`) | equivalent |
| 10 | KV quant | seal2: 2.41-bit, FWHT rotation + sign mask + Viterbi trellis DP, sink(128 bf16)+window(256 bf16)+packed regions (`kv.h:46-110`, `seal_codec.cuh`, `seal_pack.cu:304-405`) | `-ctk/-ctv` up to Q4_0/IQ4_NL (`arg.cpp:281-292`); draft KV separate (`arg.cpp:4192-4216`) | gap: kernel project; interim = test q4_0/iq4_nl (already in tree, untested per PARITY_ANALYSIS tier-1 item 2) |
| 11 | KV tiering | `src/tier/`: host slab first-fit+LRU+supersede (`slab.cpp:25-120`), NVMe spill per-entry files (`disk.cpp:98-140`), session park/restore + prefix reuse (`session.cpp:22-248`) | none; KV lives in ctx, no cross-request parking | gap: server-architecture feature; matters for multi-turn TTFT, not single-stream decode |
| 12 | embed-host / PLE | UVA pinned host table, zero-copy GPU gather (`ple.cpp:459-553`, `kernels.cu:1731-1865`) or double-buffered pinned staging ring w/ events (`forward.cpp:549-578`) | `-ot per_layer_token_embd=CPU` = plain mmap, page-fault sensitive, no pinning | gap: medium; `cudaHostRegister`-style pinning could be added llama-side |
| 13 | vram budget / MoE spill | `moe_host::plan` pure planner -> per-layer VRAM slot counts (`placement.cpp:60-116`); host-resident experts as PinnedHost UVA (`load.cpp:1279-1301,2317-2332`); budget forces embed-host+seal2 when tight (`options.cpp:390-397`) | manual overrides: `-ot`, `--n-cpu-moe`, `--moe-cache-mib` (measured 92.7 tok/s, spec-interaction negative) | different philosophy: planner vs manual; ours lacks the auto-fit |
| 14 | engine floor | s8tc INT8 tensor-core dense + PDL + zero-alloc decode + graphs everywhere (`kernels/dense/s8tc.cu`, `common/pdl.cuh`, DESIGN 4) | llama.cpp mmv/mmq + partial graph reuse | kernel track (KERNEL.md pipe2), out of scope for spec bake-in |

## Baked in today (our way)

All in `common/speculative.cpp`, build green (`llama-server` links):

1. **Suffix-window AIMD on the graft path** (`speculative.cpp:2593-2597, 2776-2777,
   2804-2805, 2824-2828, 2841-2854`): per-seq window, init 16, clamped [8, 127],
   grow `acc*4 >= prop*3`, shrink `acc*2 < prop` - seppia's `SuffixAimd::on_round`
   rules verbatim, fed from the existing `accept()` routing. Window replaces the
   fixed `n_max` as the corpus draft limit.
2. **Strength gating on total support** (`speculative.cpp:2659-2668`): support =
   sum of entry counts for the key (seppia `SuffixWideMatch.count` analogue);
   support < 8 caps the draft at 7 tokens (tier-1 behavior), support >= 8 may use
   the full AIMD window.
3. **Position-pruned majority vote** (P1, `speculative.cpp:2669-2721`): replaces
   the best-single-entry pick. Top 32 entries by count; per position the token with
   the most support among entries still consistent with the voted prefix wins;
   diverged or exhausted entries are pruned (seppia `pick_continuation` shape).
4. **SEPSUF01 binary loader** (P3, `common_speculative_corpus_load_sepsuf01`):
   magic sniff before the text path; validates version / endian tag / tokens_offset;
   streams the int32 token array clamped to file size and `corpus_max_tokens`;
   sentinel (INT32_MAX), negative, or out-of-vocab ids split the stream into segments
   hashed like text corpus segments. Verified against the live `agent.suffix.bin`
   (3,582,738 tokens; header geometry exact: sa_off == tok_off + 4*num_tokens,
   file size == sa_off + 4*num_entries). The SA itself is unused - our hash table
   replaces the lookup.
5. **Bounded miss-path logging** (`speculative.cpp:2650-2656`): the old miss path
   built a full-history debug string on every miss regardless of log level; now an
   8-token tail dump.
6. **P4 variant B — weak-graft override floor** (implemented, default off, syntax
   checked, pending build + measurement): new `--spec-corpus-min-draft N`
   (`common.h` `corpus_min_draft`, `arg.cpp`, corpus struct `min_draft`, wired at
   the init gate). When the corpus graft produces fewer than N tokens, the result
   is discarded and the chain falls through to the neural drafter instead of
   committing a weak draft. N=0 (default) preserves current behavior; AIMD
   bookkeeping skips discarded drafts (`suffix_proposed` stays 0). Rationale:
   today ANY non-empty graft suppresses the neural block, even a 1-token weak hit;
   this tests whether weak grafts are worse than neural drafting.

Deliberately NOT ported: seppia's `commit_taps_only` (our chain never runs the
neural draft when the graft wins, so there is no desync to repair), tree-mode wide
probe buckets (needs the selector-lattice kernel work, P4 below), and the neural
AIMD removal (left in place, default-off, for A/B).

## Remaining bake-in plan (priority order)

| P | item | seppia ref | our seam | effort | status |
|---|---|---|---|---|---|
| P1 | majority-vote continuation across tied corpus entries | `suffix.cpp:29-90` | position-pruned vote in `common_speculative_corpus::draft` | S | **done** |
| P2 | tier merge rule: corpus overrides live map only if strictly longer match | `suffix.cpp:392` | n/a | S | **deferred**: our live map exposes no match length, and fallback order already prefers fresh in-session matches; revisit only if hit-rate data shows corpus wins being lost |
| P3 | SEPSUF01 loader: read `agent.suffix.bin` (sorted-SA format) directly, no re-export | `suffix.cpp:143-195` | magic sniff + segment split in `common_speculative_corpus_load` | M | **done** (SA itself unused; our hash table replaces the lookup) |
| P4 | suffix hint into neural draft: boost selector candidates matching the hint at readout | `dflash2.cpp:1944-1955`, `dflash2_kernels.cu:3103-3241` | CPU-side in dflash2 readout (`speculative.cpp:1788-1877`), no kernel change | M | open |
| P5 | in-session corpus growth from verified tokens | `spec.cpp:833-836` feedback loop | append accepted tokens to a per-slot ring consulted by the corpus | M | open |
| P6 | seal2-class KV / engine floor | `seal_codec.cuh`, `s8tc.cu` | kernel track (KERNEL.md), separate mission | L | open |

## Measurements 2026-12-17 (post bake-in, same 5-prompt suite)

Run 1, 10:54, `CORPUS=prompts/domain_corpus.txt`, new binary (vote + support gating +
suffix-window AIMD). All 7 configs clean:

| config | median tok/s | TTFT ms | this morning | delta |
|---|---:|---:|---:|---|
| df2-base | 172.1 | 118 | 170.9 | ~0 |
| df2-aimd | 151.3 | 98 | 152.3 | ~0 (regression vs base reconfirmed) |
| chain | 186.3 | 98 | 189.9 | ~0 |
| chain-corpus | 185.8 | 98 | 188.8 | ~0 (domain corpus still does not hit) |
| chain-corpus-aimd | 141.5 | 117 | 143.8 | ~0 |
| mtp-d3-p10 | 198.5 | 101 | 203.8 | ~0 |
| mtp-combo | 215.2 | 99 | 203.5 | +5% |
| seppia (live, warm) | 402.8 | 46 | 177-409 | hot day; per-prompt 346-569 |

No bake-in regression: every config inside this morning's noise band.

Run 2, 10:58, `CORPUS=~/.cache/seppia/agent.suffix.bin` (SEPSUF01 loader):

| config | median tok/s | TTFT ms |
|---|---:|---:|
| df2-base | 178.4 | 97 |
| df2-aimd | 155.9 | 101 |
| chain | 164.6 | 108 |
| chain-corpus | 181.6 | 102 |
| chain-corpus-aimd | 161.7 | 104 |
| mtp-d3-p10 | 208.4 | 105 |
| mtp-combo | SKIP (VRAM holder reappeared, 392 MiB short) | |

Loader log line: `SEPSUF01 binary, 3604480 tokens, 24729 segments, 45215 separators,
1620582 keys`. Bug found and fixed same day: the chunked read was unclamped, so the
last chunk over-read 21,742 ints from the suffix-array region (3,604,480 read vs the
header's 3,582,738). Reads now clamp to `num_tokens - done`; the next run should log
exactly 3,582,738 tokens and a separator count near the true sentinel count.

Findings:

- First positive in-run signal for the graft: chain-corpus 181.6 vs chain 164.6
  (+10.3%) with the agent corpus; the domain corpus moved nothing (+/-0). Direction
  is right, but n=5 with +-12% run-to-run spread is not conclusive - a larger prompt
  set or repeated suites is needed before baking conclusions in.
- Warm-day seppia reference (median 402.8, max 568.7) vs our best (mtp-combo 215.2)
  is 0.53x on this suite. This morning's "parity" was against a cold seppia (177.1).
  Honest gap decomposition stands: engine floor (~1.7x, kernel track) x spec
  acceptance (this bake-in track).

### Window 3 — 20-prompt held-out agent suite (11:08, `prompts/agent_prompts.txt`)

Suite: 20 real user messages sampled from opencode sessions created AFTER
agent.suffix.bin was built -> unseen by the corpus; tests generalization, not
memorization. seppia probed live in phase A, then stopped; matrix ran after.

| config | median tok/s | TTFT ms | total_med (256 tok) | n |
|---|---:|---:|---:|---:|
| seppia (live) | 423.5 | 1573 | 2.12 s | 20 |
| chain | 188.3 | 98 | 1.46 s | 20 |
| chain-corpus | 181.7 | 102 | 1.52 s | 20 |
| df2-base | 167.4 | 115 | 1.63 s | 20 |
| df2-aimd | 139.9 | 99 | 1.93 s | 20 |
| chain-corpus-aimd, mtp-d3-p10, mtp-combo | SKIP — mid-window VRAM holder (free ~21.5 GiB < 21.95 gate) | | | |

Findings:

1. Clamp fix verified: SEPSUF01 loader now logs exactly 3,582,738 tokens /
   24,999 separators / 1,620,579 keys (pre-fix run logged 3,604,480 tokens /
   45,215 separators — the extra ~20k "separators" were suffix-array ints
   read as tokens).
2. Corpus graft verdict on held-out prompts: chain-corpus 181.7 vs chain
   188.3 (-3.5%). Run 2's +10% was n=5 noise. Our fixed 12-token exact key is
   far less sensitive than seppia's 3-gram live index + longest-match SA: on
   diverse fresh prompts hits are rare, and when they hit, a short graft draft
   can displace a better neural draft. Variant B (min-draft floor) is queued
   for window 4; the structural fix is a more sensitive matcher (P4 direction).
3. seppia TTFT on this suite was bimodal and pathological: 40-70 ms on some
   prompts, 0.8-15.6 s on others (median 1573 ms), while isolated probes
   minutes after the window showed 4-121 ms. End-to-end we still won wall
   clock (total_med 1.46 s vs 2.12 s) despite 2.25x lower decode rate.
   Suspects: KV-disk park/restore stalls, idle-fresh state, contention with
   concurrent work. Window 4 phase A re-measures under identical protocol —
   do not bake the TTFT narrative until it reproduces or clears.
   **[Corrected by window 4: cold-start artifact — warm TTFT is 47 ms; see
   next section. The "pathological" framing is retracted.]**
4. df2-aimd regression reconfirmed at n=20 (139.9 vs df2-base 167.4):
   neural-length AIMD stays default-off.

### Window 4 — 11:27, variant-B attempt (RUN_FILTER on 6 configs)

| config | median tok/s | TTFT ms | note |
|---|---:|---:|---|
| seppia (phase A) | 426.5 | 47 | warm TTFT is excellent; window 3's 1573 ms median was a cold-start artifact |
| chain | 174.4 | 118 | |
| chain-corpus | 192.2 | 99 | +10.2% over chain HERE, -3.5% in window 3 -> corpus effect lives inside the +-10% run-to-run noise band; neither window is conclusive alone |
| chain-corpus-md2 / md3 | SKIP | | VRAM gate: free fell to 21.2-21.5 GiB < 21.95 |
| mtp-d3-p10 / mtp-combo | SKIP | | same gate, 21.6 GiB |

Cause of the skips: wan2gp restarted 11:29:54 and sdxs-api/studio 11:32:04,
mid-window (journalctl), ~2.1 GiB VRAM -> the gate correctly refused model
loads. Window 4's seppia auto-restore also failed (11:45: tier::HostRam:
4 GiB requested, 2951 MiB available — seppia pins ~27.4 GiB itself
(moe-cache 16.7 + PLE 10.7) and wan2gp/sdxs were up); the user relaunched
seppia manually at 12:03 (healthy, serving).

Net: variant B (min-draft floor) is still UNTESTED; it needs a quiet window
(~8-10 min with seppia down and wan2gp/sdxs left alone).

### Window 5 — 12:45, full variant-B A/B + mtp fill-in (ginto-recovery.timer stopped first)

Clean run: no skips, no mid-window holders (timer killed, services held down).

| config | median tok/s | TTFT ms |
|---|---:|---:|
| seppia (phase A, warm) | 464.6 | 45.6 |
| mtp-combo | **229.9** | 92.2 |
| mtp-d3-p10 | 203.9 | 92.3 |
| chain-corpus-md3 | 199.4 | 92.2 |
| chain-corpus-md2 | 199.1 | 93.0 |
| chain-corpus | 197.9 | 91.9 |
| chain | 186.4 | 111.1 |

Findings:

1. **Variant B is a null result**: md2/md3 floors moved chain-corpus by
   +0.6-0.8% (noise). Weak-draft suppression is not the lever; the floor flag
   stays available (default 0 = off) but is not baked into defaults.
2. **Corpus graft, three-window record**: -3.5% (W3), +10.2% (W4), +6.2% (W5).
   Sign-flipping within the +-10% noise band; mean leans positive (~+4%) but
   nothing here is conclusive at n=20 single-window.
3. **mtp-combo is the new champion** (229.9, +15% over the best chain variant):
   the serving knobs (--moe-cache-mib 2048 -b 4096 -ub 1024 --poll 100
   --poll-draft 1) matter more than the drafter family. Window 6 (running)
   tests whether the graft adds anything on top of it.
4. **seppia warm reference reconfirmed**: 464.6 tok/s, TTFT median 45.6 ms.
   One 3.3 s TTFT spike among the 20 (p4) — warm seppia is fast with occasional
   multi-second stalls (KV-disk park/restore suspect), not systematically slow.
   Window 3's 1573 ms median stays classified as a cold/idle artifact.
5. Gap to close, restated honestly: 464.6 / 229.9 = **2.02x** decode on this
   suite, and end-to-end seppia wins (~0.60 s vs ~1.21 s for 256 tokens).
   Window 3's "we win wall clock" was the cold-start artifact; retracted.

### Window 6 — 12:52, combo+graft probe (MTP_GRAB)

| config | median tok/s | TTFT ms |
|---|---:|---:|
| seppia (phase A, warm) | 467.2 | 44.7 |
| mtpc-ncorpus | 231.2 | 93.4 |
| mtpc-ngram | 214.2 | 105.2 |
| mtpc-anchor | 203.7 | 110.5 |

Findings:

1. ~~The graft helps the champion: mtpc-ncorpus +13.5% over anchor,
   mtpc-ngram (live map only) +5.2%.~~ **REVERSED by window 7**: position-
   matched across windows, the graft effect on the champion is +0.8-1.0%
   (noise). Window 6's ordering (anchor 1st, ncorpus 3rd) confounded the
   comparison with the warmup gradient. Corpus load itself was verified
   (SEPSUF01, 3,582,738 tokens, 1,620,579 keys).
2. Confound: anchor ran first, and same-config cross-window spread is large
   (window 5 mtp-combo 229.9 vs window 6 anchor 203.7, -11%). Window 7
   re-runs the pair in REVERSED order plus a plain-floor config before any
   bake-in decision.
3. seppia warm numbers reproduce: 467.2 @ 44.7ms TTFT (window 5: 464.6 @
   45.6ms). Warm seppia is a stable ~465/45ms reference.
4. ginto-recovery.timer was found running again at 12:56 (restarted by
   someone/something after window 6's chain stopped it); stopped again for
   window 7, restored at chain end.

### Window 7 — 12:58, reversal confirmation + plain floor (MTP_GRAB2)

| config (position) | median tok/s | TTFT ms |
|---|---:|---:|
| mtpc2-ncorpus (1st) | 205.8 | 119.2 |
| mtpc2-anchor (2nd) | 229.4 | 93.3 |
| mtpc2-plain (3rd) | 143.9 | 84.2 |
| seppia (phase A) | 466.2 | 46.5 |

Findings:

1. **Reversal kills the window-6 graft claim.** Position-matched across
   windows 6+7: at 1st position ncorpus 205.8 vs anchor 203.7 (+1.0%); at
   later positions ncorpus 231.2 (3rd) vs anchor 229.4 (2nd) (-0.8%). The
   graft effect on the champion is ~0, inside noise. Window 6's +13.5% was
   an ordering artifact.
2. **The position gradient is real and large.** Window 5 ran monotonic
   186.4 -> 229.9 across positions 1-6 (+23%); window 6 203.7 -> 231.2
   (1st->3rd); window 7 205.8 -> 229.4 (1st->2nd). The same config
   (mtp-combo args) measured 229.9 (W5, 6th), 229.4 (W7, 2nd), 203.7
   (W6, 1st): the penalty concentrates at 1st position (~-11%) and
   saturates by 2nd. Mechanism unconfirmed (page-cache warm for the 20 GB
   GGUF, GPU/CPU clock ramp are the suspects). Treat 1st position as
   ~-10% biased; A/B pairs must be adjacent or position-matched.
3. **Plain floor measured: 143.9 tok/s** (3rd position, so unbiased;
   consistent with the parity-suite plain 146-152). Our spec multiplier on
   the agent suite: 229.4 / 143.9 = **1.60x**.
4. **Gap decomposition, agent suite, warm:** seppia 466.2 / ours 229.4 =
   2.03x. Their published 4090 plain ~254 vs our ~144-150 gives a floor
   ratio ~1.7x; their suite multiplier ~466/254 = 1.83x vs our 1.60x gives
   ~1.15x. 1.7 x 1.15 ~ 1.96 ~ observed 2.03. **~80% of the remaining gap
   is engine floor (kernel track), ~20% is spec multiplier.**
5. seppia warm reference is remarkably stable across four windows:
   467.2 / 464.6 / 467.2 / 466.2 decode, TTFT 44.7-46.5 ms. Window 3's
   1573 ms median stays classified as a cold-start artifact.

Methodology consequence: single-run-per-config windows cannot resolve
effects below ~10%. All future A/Bs must be position-matched (adjacent
pairs, both orders) or repeated across windows. Noted in tune_window.sh.

### Window 8 — 13:05, length sensitivity (GEN_TOKENS=512)

| config | median tok/s | TTFT ms |
|---|---:|---:|
| seppia (phase A) | 469.1 | 45.8 |
| mtp-combo | 229.6 | 94.4 |
| mtp-d3-p10 (1st position) | 204.4 | 115.0 |

Findings:

1. **The gap is length-invariant**: 2.04x at 512 tok vs 2.03x at 256.
   Neither engine degrades with output length on this suite; seppia's
   published long-form domain numbers are workload-driven, not length-driven.
2. mtp-combo reproduces exactly (229.6 vs 229.4/229.9 at 256) — champion
   stable across lengths and windows.
3. d3-p10 ran 1st position (~-10% bias), so its 204.4 understates; the
   nominal +12.3% combo delta at 512 is not position-controlled and is
   consistent with the parity-suite "wash at 512" within uncertainty. No
   further window justified: combo is never worse at any measured length.
4. seppia 469.1 sits in the warm reference band (464.6-469.1 across five
   windows). **Spec track closed.**

## P4/P5 groundwork (read-only findings, 2026-12-17)

**P5 (in-session corpus growth) is largely already covered.** Verified in
`common/ngram-map.cpp`: `common_ngram_map_draft` searches three regions —
the hash map, then `[1, size_last_begin-n-m-1]` descending (prompt region),
then `[size_last_begin, cur_len-n-m-1]` descending (`ngram-map.cpp:296-300`),
which is the session-generated region. `dp.prompt` carries the full history
including accepted drafts, so freshly generated tokens ARE consulted every
round (newest first). This matches seppia's split: their SuffixIndex grows
in-session (our live map via scan) while their corpus file is built offline
(our static corpus). Remaining nuance: the generated-region scan is O(n) per
round — fine at 256-token generations, worth watching for long ones. P5
downgraded from "build growth" to "measure scan cost at 4K+ outputs".

**P4 (suffix hint into neural draft) has two candidate shapes**, both
CPU-side, no kernel changes:

- **Variant A — hint-boost readout.** In the dflash2 impl readout
  (`speculative.cpp:1815-1845`), each lattice row is
  `[top_k candidate ids as floats][top_k x top_k pairwise scores]`; the
  per-position score vector is `row + top_k + predecessor*top_k`. If a suffix
  hint token is known for that position and appears among the row's candidates,
  add a boost (seppia: `+0.35*(match_len-5)`, capped) to that candidate's score
  before argmax/softmax. Blocker: the chain currently SKIPS neural entirely
  when the graft drafts, so a hint path needs a new "graft too weak to commit"
  signal (e.g. corpus support below threshold, live-map hit below min_hits).
- **Variant B — override floor (simpler, test first).** Today ANY non-empty
  graft draft suppresses the neural block, even a 1-token weak hit. Add a
  minimum: if the graft result is shorter than N tokens (candidate N=2-3),
  discard it and let dflash2 run. ~5 lines at the chain layer
  (`common_speculative_draft`, `speculative.cpp:3883-3895`) or inside the
  ngram impl's draft(). Directly tests "is a weak graft worse than neural?"
  which the current matrix cannot answer.

Order: window results first (do they justify more graft work?), then B, then A
if B shows weak-graft suppression is real.

**Variant A design sketch** (for when B justifies it): dflash2-only runs happen
exactly when the graft missed, so A = "bias the neural draft toward the best weak
continuation". Give the dflash2 impl a pointer to the same corpus object; in its
`draft()`, call a new ungated `corpus->hint(hist, out, limit)` (best continuation
regardless of support); at readout (`speculative.cpp:1818-1824`), the lattice row
layout is `[top_k candidate ids as floats][top_k x top_k pairwise scores]`, so
scan `row[0..top_k)` for the hint token and add a seppia-style boost
(`+0.35*(match_len-5)`, capped) to that candidate's score before argmax/softmax.
No kernel/graph changes; ~40 lines. Verification stays standard (target rejects
badly-biased drafts), so the downside is bounded by wasted verify work.

## Measurement plan

Machine gotcha (found 2026-12-17, windows 3+4): `ginto-recovery.timer` runs
`~/repo/gintomusic/tools/ginto-recover.sh` every minute and restarts
gintomusic/wangp/sdxs-api/sdxs-studio/az-vision whenever they are down. It
undo'd the pre-window `systemctl stop` within ~60s both times, re-eating
~2 GiB VRAM and skipping configs at the 21950 MiB gate. Before any tune
window: `systemctl --user stop ginto-recovery.timer`, and re-enable it after.

A/B through the existing protocol (`scripts/tune_window.sh`, `KEEP_DOWN=1
PROBE_SEPPIA=0` for fast loops), same 5-prompt suite, n>=5 per config:

- `chain-corpus` (baseline, today's binary behavior) vs new binary with
  `--spec-corpus prompts/domain_corpus.txt` (AIMD window + strength gating active).
- Expectation: parity suite is short-burst chat where the corpus rarely hits; the
  win case is agent/long-form traffic (seppia's 524-927 tok/s domain numbers).
  If the suite is flat, that is expected - do not read it as failure; validate with
  a corpus-rich prompt set before judging.
- Neural AIMD stays off (`--spec-draft-aimd` not passed); it measured negative.

## Licensing note

Policy, constants, and rules above are reimplemented, not copied: no seppia source
(BSL 1.1, converts to Apache-2.0 on 2030-12-07) lands in this MIT fork. The
`agent.suffix.bin` corpus is user data (own agent history); P3 reads its format,
it does not import their code.