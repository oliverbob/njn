# RSI Proposal — Performance-Driven Recursive Self-Improvement

Status: **Draft for review** · 2026-12-15 · scope: `seppia` engine + `sophia` client
Constraint: **no model retraining, ever.** Improvement happens entirely at the system/inference layer.

---

## 1. Executive summary

sophia improves itself through a closed, measurement-gated loop:

```
observe → propose → build → measure → gate → adopt | rollback
```

- **Fitness = measured performance only** (`seppia bench` v3.3 JSON, `ppl_eval` quality gate,
  `[seppia:perf]` runtime telemetry). Nothing subjective enters the loop.
- **Every self-modification is a controlled experiment** recorded in a ledger. Wins *and* losses
  are first-class knowledge.
- **Each workspace owns a local SQLite database** ("RSI ledger") that accumulates experiments,
  validated heuristics, and measured kernel profiles. A workspace's *intelligence* is the
  accumulated, validated knowledge in its ledger — so workspaces genuinely differ in capability.
- **No weights are modified.** The loop tunes kernels' launch configs, engine options, draft
  settings, sampling defaults, and agent prompts/skills around frozen model weights.

This design converges independently with the strongest published evidence on LLM-driven program
improvement (FunSearch/AlphaEvolve), lifelong-learning agents (Voyager), failure-memory agents
(Reflexion), and four decades of program autotuning (OpenTuner/AutoTVM/Ansor). See §3.

---

## 2. Goals and non-goals

**Goals**

1. Find, verify, and adopt measurable performance wins (tok/s, TTFT, prefill throughput, spec
   accept rate) without regressing quality, VRAM, or correctness.
2. Persist improvement knowledge per workspace so capability compounds across sessions.
3. Keep every adoption reversible: immutable audit trail, artifact hashes, one-command rollback.
4. Stay inside the existing architecture: six-layer DAG, six seams, perf-lint rules, no new
   runtime dependencies in the engine.

**Non-goals (hard exclusions)**

- ❌ Model weight updates, fine-tuning, LoRA *training*, gradient steps of any kind. (The engine's
  existing LoRA *serving* path is untouched; the RSI loop never produces training data.)
- ❌ Subjective "code quality" improvements — those remain normal PRs (`GENERAL_OF_PRS`,
  `BIG_CHIEF_UNSLOP`).
- ❌ Autonomous deployment without gates. The loop proposes; gates dispose; humans approve scope
  changes.
- ❌ Editing the benchmark harness, prompts used for measurement, or the gate scripts from within
  the loop (§8).

---

## 3. Web verification — why this is the best-supported approach

Verified against current literature (searches run 2026-12-15). The design is not novel for
novelty's sake; it deliberately mirrors patterns with the strongest evidence.

| Prior work | Pattern it establishes | What we adopt |
|---|---|---|
| **FunSearch** (Nature 2023, DeepMind) | LLM proposes candidate programs; an automated **evaluator** scores them; an evolutionary loop keeps the fittest. The evaluator "guards against hallucinations." | Performance is the only oracle (§4). The agent never self-approves; an evaluator decides (§5). |
| **AlphaEvolve** (arXiv 2506.13131) | An **evolutionary database** stores candidates *with their evaluation results* and determines which programs seed future prompts. Open reimplementations store this history in **SQLite**. | The ledger is not a log — it *selects parents for the next proposal* (§6.4). SQLite per-workspace (§6). |
| **Evaluator-harness engineering** (arXiv 2605.15221; "Evaluator Harnesses Define Autonomous Algorithm Discovery") | Loop quality is determined by the *harness*, not the model: randomized prompting, verified evaluators, frozen evaluation criteria. | Bench/PPL/perf-lint harnesses are versioned + hashed artifacts; frozen read-only to the loop (§8). |
| **KernelBench** (Stanford) + hardware-feedback kernel agents (arXiv 2511.01884; Atrex-Kernel-Agent profile-driven optimization; two-stage tuner combining refactoring + search, arXiv 2601.12698) | Benchmark-driven LLM kernel optimization works; **profile feedback** (nsys/ncu-style) in the iteration loop is what makes it converge; audited leaderboards exist because reward-hacking is a real failure mode. | ncu/nsys results feed the gate and the ledger; held-out benchmark subset + PPL gate against gaming (§8). |
| **Autotuning lineage**: OpenTuner (PACT'14), AutoTVM/Ansor (OSDI'20, up to ~1,000 measured trials per test case), Droplet Search (coordinate descent on kernel schedulers) | Search over kernel configurations with *measured* fitness is a mature, proven technique; explore/exploit balance matters. | Repeated runs + σ-based verdicts (§4); explicit explore/exploit budget in the proposal agent (§6.4). |
| **Voyager** (2023, ~4.8k citations) | A persistent **skill library** of validated, composable skills lets an agent's abilities compound "without forgetting" — **with no parameter fine-tuning**. | Per-workspace ledger of validated heuristics (§6.3); promotion of validated knowledge upstream (§7). This is the direct precedent for "different intelligence per workspace." |
| **Reflexion** (2023, ~10.8k citations) | Natural-language self-critique of *failed* trials stored in episodic memory conditions the next attempt; no parameter updates. | Failed experiments are stored with verdicts and retrieved before proposing (§6.2) — negative knowledge is first-class. |

**Verdict.** The performance-oracle evolutionary loop with a hardened evaluator harness is the
best-evidenced architecture for LLM-driven program improvement, and every component we planned
(evolutionary ledger, profile-driven kernel work, failure memory, skill accumulation without
fine-tuning) has strong independent precedent. Our deltas from AlphaEvolve are conservative and
driven by sophia's context: (a) the target is a large *existing* codebase, not a greenfield
algorithm, so regression gates and rollback are mandatory; (b) performance is hardware-bound, so
knowledge is scoped per GPU/workspace rather than pooled; (c) weights are frozen by decree.

---

## 4. The oracle: performance is the only oracle

sophia already ships every measurement instrument the loop needs. No new telemetry is required.

| Oracle | Source | Settles |
|---|---|---|
| Throughput/latency | `seppia bench MODEL --json` (`src/cli/bench.cpp`, `src/cli/bench_suite.h`, suite v3.3, windows 4K→512K): `decode_tok_s`, `ttft_median_ms`, `prefill_tok_s`, `avg_tokens_per_verify`, `peak_vram_mib` | "Is this change faster?" |
| Quality | `ppl_eval` (`src/cli/ppl_eval.cpp`, cross-entropy/perplexity) | "Faster *without* getting dumber?" — hard anti-gaming gate |
| Runtime truth | `[seppia:perf]` line (`src/core/perf.cpp`), `LiveStats` (`include/seppia/engine.h`, `GET /v1/stats`), `perf::state().note(...)` fallback notes | "Did the fast path actually engage, or silently fall back?" |
| Static safety | `scripts/perf_lint.py --strict` | Zero-tolerance structural violations |
| Profiling | `scripts/profile_nsys.sh`, `scripts/profile_ncu.sh` | Kernel-level stalls, TC utilization, idle gaps |

**Fitness is a Pareto vector, not a scalar.** A candidate is a `win` iff:

1. The target metric improves by more than `k·σ` (σ from ≥3 repeated bench runs; `RunConfig.runs`
   already defaults to 3), **and**
2. No guard metric regresses beyond tolerance (PPL, TTFT, VRAM, accept rate), **and**
3. No new `[seppia:perf:warn]` lines or silent fallbacks (`perf_lint` clean, notes empty), **and**
4. All correctness gates pass (§5, stage 4).

Anything else is `regress`, `noise`, or `invalid` — all recorded, none adopted.

---

## 5. The loop: an experiment ledger

Each self-modification is a controlled experiment:

1. **Hypothesis** — must name a *mechanism*, not just a goal ("hoist K/V re-reads into SMEM for
   `decode_tc.cu` at seq ≥ N"), so results transfer as heuristics rather than dying as one-offs.
2. **Patch** — produced by the RSI agent; written to the ledger with `status=pending`. The agent
   never adopts its own work.
3. **Build** — disposable worktree, nested `<wt>/build/sm86|sm89` per `CMakePresets.json`, shared
   ccache, only touched targets (`test_kernels_*`, `seppia`, `sophia_code`). Never sibling
   `../build-foo`.
4. **Measure & gate** — bench (repeated runs) + PPL + targeted L0/L1 tests + `compute-sanitizer`
   (`racecheck`/`synccheck` on `test_kernels_*`, `memcheck` on lifecycle tests) + `cuobjdump`/`ptxas`
   register audit (0 spills, 0 SASS `STL`/`LDL`) + `perf_lint --strict` + nsys/ncu spot checks.
5. **Verdict** — computed (§4), never asserted.
6. **Record & route** — `win` → promotion candidate (§7); everything else → closed with its data
   retained as negative knowledge.

**Why this shape:** the literature is unambiguous that the *evaluator* is the system
(FunSearch/AlphaEvolve/evaluator-harness papers). A loop that adopts on plausibility drifts; a loop
that adopts only on measured, reproducible, guarded improvement compounds.

---

## 6. The per-workspace local DB ("RSI ledger")

### 6.1 Why SQLite

- sophia is a zero-Python, zero-service C++20 engine; SQLite is embedded, single-file, ACID, no
  daemon — same culture.
- WAL mode gives safe concurrent readers (agent reads while benchmarks write).
- Open-source AlphaEvolve reimplementations store evolution history in SQLite — direct precedent.
- Lives with the workspace, so intelligence diverges per worktree *by construction*.

### 6.2 Location & identity

`<repo>/.sophia/rsi/<workspace-key>.sqlite` (git-ignored), where
`workspace-key = hash(worktree-path, gpu_cc, gpu_name, driver, cuda_ver)`.
Different worktree or different GPU ⇒ different ledger ⇒ different intelligence. This is the
requested property: each workspace's capability equals what its own ledger has earned.

### 6.3 Schema

```sql
-- what this workspace knows about its own hardware
CREATE TABLE workspace (
  workspace_id TEXT PRIMARY KEY,      -- hash above
  gpu_cc INT, gpu_name TEXT, driver TEXT, cuda_ver TEXT,
  seeded_from TEXT,                   -- global-store version it initialized from
  created_at TEXT
);

-- fixed, versioned benchmarks (the fitness function definitions)
CREATE TABLE benchmark (
  bench_id TEXT PRIMARY KEY,          -- 'decode_qwen4_k8v4_4k', 'prefill_inkling2', 'spec_accept'
  name TEXT, version TEXT,            -- pins bench_suite k_suite_version
  inputs_hash TEXT,                   -- hash of exact prompt set + config (anti-gaming)
  config_json TEXT                    -- model, quant, ctx, draft kind, KV format
);

-- baseline + current measurement per benchmark (the numbers we defend)
CREATE TABLE measurement (
  bench_id TEXT REFERENCES benchmark(bench_id),
  metric TEXT,                        -- decode_tok_s | ttft_median_ms | prefill_tok_s |
                                     -- avg_tokens_per_verify | peak_vram_mib | ppl
  value REAL, std REAL, n_runs INT, measured_at TEXT,
  PRIMARY KEY (bench_id, metric, measured_at)
);

CREATE TABLE benchmark (
  bench_id TEXT PRIMARY KEY, name TEXT, version TEXT,
  inputs_hash TEXT, config_json TEXT
);

-- every experiment, win or lose (the experience)
CREATE TABLE experiment (
  exp_id TEXT PRIMARY KEY,
  hypothesis TEXT,                    -- mechanism, not just goal
  mode TEXT,                          -- 'exploit' | 'explore' (§6.4)
  target_file TEXT, diff TEXT,
  bench_id TEXT REFERENCES benchmark(bench_id),
  before_json TEXT, after_json TEXT,  -- full metric vectors, not headline numbers
  verdict TEXT,                       -- win | regress | noise | invalid
  promoted BOOL DEFAULT 0,
  created_at TEXT
);

-- learned, validated rules (transferable knowledge; the Voyager-style skill layer)
CREATE TABLE heuristic (
  rule_id TEXT PRIMARY KEY,
  scope TEXT,                         -- 'sm_86' | 'sm_89' | 'sm_120' | 'global'
  statement TEXT,                     -- e.g. 'prefer decode_m1 over decode_tc when seq<512 on sm_86'
  evidence_exp_ids TEXT,              -- provenance: which experiments validate this
  confidence REAL, validated_at TEXT,
  target_hash TEXT,                   -- hash of target source → staleness detection
  ttl_days INT
);

-- measured kernel profiles (facts, not guesses)
CREATE TABLE kernel_profile (
  kernel TEXT, gpu_cc INT, config_params TEXT,
  metric TEXT, value REAL,
  PRIMARY KEY (kernel, gpu_cc, config_params, metric)
);
```

Two design points that make this more than a log:

- **`heuristic.target_hash`** — when the target source changes, dependent heuristics are flagged
  stale and must be re-validated before reuse. Knowledge cannot rot silently.
- **Losses are retained** — the agent queries "what already failed on this kernel?" before
  proposing (Reflexion pattern), so the workspace never re-walks dead ends.

### 6.4 Intelligence gradient — how the DB makes workspaces differ

Intelligence = accumulated, validated knowledge available at proposal time. Before proposing a
change (e.g. to `src/kernels/attn/decode_tc.cu`), the agent assembles context by querying the
ledger: related experiments on the same kernel (with verdicts), validated heuristics scoped to this
`gpu_cc`, measured kernel profiles for this config, and current baseline numbers. That retrieval is
injected into the proposal prompt. **More ledger content → richer context → better-targeted
proposals → higher measured win rate.**

| Level | Ledger state | Agent capability |
|---|---|---|
| **L0 — Fresh** | Seeded from global store only | Propose blind; re-derives basics; low win rate |
| **L1 — Local experience** | N experiments run on this GPU | Avoids known failures; knows local baselines; targeted proposals |
| **L2 — Validated heuristics** | Validated rules with evidence + significance | Proposes informed by transferable rules; high win rate |
| **L3 — Cross-workspace merged** | Knowledge promoted to global store, validated across hardware | Draws from and contributes to a shared, hardware-validated body |

**Explore/exploit budget.** Following the Ansor/Droplet lesson (pure exploitation stalls; pure
exploration wastes trials), the proposal agent runs ~70% exploit (mutate/elaborate ledger elites)
and ~30% explore (novel niches: untried kernels, new tile regimes, different draft widths). Each
experiment records its mode, so the ledger can report which mode actually produced wins on this
hardware and the budget adapts.

**AlphaEvolve-style selection.** The ledger selects parents for the next proposal by score *and*
niche (metric vector), not by raw best — preventing convergence collapse onto a single
configuration. This is the one place we go beyond a plain log.

---

## 7. Cross-workspace knowledge flow

Divergence is a feature: performance is hardware- and workload-bound, so a 3090 workspace learns
3090-specific tiles and a 4090 workspace learns 4090-specific ones. Forcing sameness would destroy
the signal.

- **Seed (pull down):** a new workspace initializes from the **global store** — a curated,
  hardware-validated baseline (L0). The global store is append-only JSONL (git-committable,
  reviewable, diff-able), not a binary SQLite blob, to keep merges sane.
- **Promote (push up):** an experiment marked `promoted` exports to the global store only after
  (a) the human gate (`GENERAL_OF_PRS` scoring; `BIG_CHIEF_UNSLOP` for ≥250-line/architectural
  changes) and (b) **multi-hardware validation** if the scope is to become `global`. Single-GPU
  wins stay scoped to their `sm_XX`.
- **Staleness:** `target_hash` mismatch or TTL expiry demotes a heuristic to "needs re-validation."
- **Deletion:** deleting a worktree archives its ledger (promoted records already exported);
  intelligence survives the branch, unproven experiments die with it.

---

## 8. Failure modes and guards

| Failure mode | Guard |
|---|---|
| **Noise-chasing** (adopting within-variance "wins") | ≥3 runs; verdict requires improvement > k·σ; `measurement.std` recorded; re-measure before promote |
| **Benchmark overfitting** | Rotating held-out benchmark subset; wins re-validated on held-out before promote; mechanism required, suite-specific tricks rejected |
| **Metric gaming** (faster but dumber) | `ppl_eval` is a hard gate: speed win + PPL regression = reject |
| **Reward-hacking the harness** (KernelBench-audit lesson) | Benchmark suite, gate scripts, and measurement prompts are **frozen, hashed, and read-only** to the loop; `inputs_hash` verified each run |
| **Regression accumulation** (many small wins compounding) | Periodic full-suite re-baseline; Pareto-frontier tracking, not per-change deltas |
| **Silent fallback** | `[seppia:perf:warn]` + `perf::state().note(...)` must stay clean; any bypass is an automatic reject |
| **Stale knowledge** | `target_hash` + TTL → auto-demote to re-validate |
| **Machine leakage** (3090 win promoted as global) | `global` scope requires multi-GPU validation; else stays `sm_XX` |
| **DB bloat** | Compaction: archive closed experiments older than N days; keep all `win`/`promoted` rows forever |

---

## 9. Integration points (all existing, nothing invented)

- **Fitness oracle:** `seppia bench MODEL --json` (`src/cli/bench.cpp`, `bench_suite` v3.3);
  quality via `ppl_eval` (`src/cli/ppl_eval.cpp`).
- **Runtime truth:** `src/core/perf.cpp` (`[seppia:perf]`, fallback notes); `LiveStats` via
  `GET /v1/stats`.
- **Static gate:** `scripts/perf_lint.py --strict`.
- **Profiler gates:** `scripts/profile_nsys.sh`, `scripts/profile_ncu.sh`.
- **Build discipline:** worktree-nested builds, shared ccache, targeted targets (AGENTS.md).
- **Proposal generation:** reuse the existing agent loop (`src/serve/agent.cpp`, `/v1/agent`) or
  headless `sophia -p`, with ledger-retrieved context injected into the prompt.
- **Orchestrator:** standalone `tools/rsi/` (Python, stdlib `sqlite3` + subprocess — zero deps,
  consistent with `scripts/perf_lint.py`). It links nothing into `core`/`kernels`; it drives built
  binaries and owns the DB. Six-layer DAG stays acyclic; the engine stays CUDA-free of DB concerns.
- **What the loop may tune:** kernel launch configs/path selection (`src/kernels/**`), engine
  options (`include/seppia/engine.h` `Options`: `prefill_chunk_tokens`, KV format, draft settings,
  tier settings), draft widths/thresholds (`src/models/*/spec.cpp`), CLI/sampling defaults
  (`src/cli/sampling_defaults.cpp`), agent system prompt + skills (`src/serve/agent.cpp`,
  `include/seppia/skills.h`). **Never:** model weights, benchmark harnesses, gate scripts.

---

## 10. Milestones

- **M0 — Ledger + oracle wiring.** `tools/rsi/` orchestrator: run `seppia bench --json` +
  `ppl_eval`, compute verdicts per §4, record experiments in the workspace SQLite DB. No proposals,
  no auto-apply. *Deliverable: a workspace can answer "what is our current measured frontier, and
  what has been tried here before?"* — **implemented: see `tools/rsi/README.md`** (`rsi init`,
  `rsi measure`, `rsi experiment`, `rsi frontier`, `rsi history`, `rsi show`).
- **M1 — Semantic memory + retrieval.** Vector index (pgvector or local sqlite-vec) over experiment
  hypotheses/failure modes; proposal-context assembly queries ledger + vectors.
- **M2 — Proposal agent, human gate.** RSI agent writes candidate patches to the ledger
  (`status=pending`); humans review and apply manually. Explore/exploit budget active.
- **M3 — Auto-gate for small changes.** CI/worktree pipeline auto-applies ledger-validated changes
  under 250 lines, single-file, all gates green; everything else stays human-gated.
- **M4 — Global store + promotion.** Append-only JSONL global store; seed-on-init; promotion flow
  with multi-hardware validation; staleness demotion.

---

## 11. Open decisions

1. **Global store format** — recommendation: git-committed append-only JSONL (zero-service,
   reviewable). Alternative: small server DB if multi-site sync becomes real.
2. **Promotion policy** — recommendation: auto-promote single-GPU wins scoped `sm_XX`; human
   review mandatory for ≥250-line, architectural, or `global`-scope changes.
3. **Orchestrator language** — recommendation: Python (stdlib `sqlite3`), mirroring
   `perf_lint.py`. Alternative: pure C++ under `tools/rsi/` if zero-Python is preferred for tooling.
4. **Vector backend for M1** — sqlite-vec (keeps everything in the one ledger file) vs. pgvector
   (if a server already exists). Recommendation: sqlite-vec first.
5. **First milestone** — recommendation: M0 only. The ledger must exist before intelligence can
   accumulate in it.