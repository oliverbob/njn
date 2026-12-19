# tools/rsi — sophia RSI orchestrator (M0)

Implements milestone **M0** of [docs/RSI_PROPOSAL.md](../../docs/RSI_PROPOSAL.md):
the measurement ledger. It runs `seppia bench` / `seppia ppl` / `perf_lint`, computes
Pareto verdicts, and records everything in a per-workspace SQLite ledger.

**No proposals, no auto-apply.** The loop measures and remembers; humans (and later
milestones) decide.

## Layout

| File | Job |
|---|---|
| `rsi.py` | CLI entry (argparse dispatch only) |
| `cmds.py` | One function per subcommand + shared measure/record pipeline |
| `ledger.py` | All SQLite access |
| `oracle.py` | Drives `seppia bench`/`ppl`/`perf_lint`, flattens their JSON into metrics |
| `verdict.py` | Sigma resolution + Pareto verdict rule (proposal §4) |
| `workspace.py` | Repo root, GPU fingerprint, workspace key, ledger path |
| `schema.sql` | Ledger schema (proposal §6.3) |

Stdlib only (Python ≥ 3.10). Run from anywhere: `python3 tools/rsi/rsi.py ...`.

## Usage

```bash
# 1. Initialize this workspace's ledger (once per worktree+GPU)
python3 tools/rsi/rsi.py init --model Qwen4-35B-A3B --build-dir build/sm89 \
    --ppl-corpus /path/to/corpus.json

# 2. Establish the measured frontier (baseline)
python3 tools/rsi/rsi.py measure

# 3. Make a change, then record it as an experiment
python3 tools/rsi/rsi.py experiment \
    --hypothesis "hoist K/V re-reads into SMEM in decode_tc for seq>=N" \
    --target-file src/kernels/attn/decode_tc.cu \
    --metric short_decode_tok_s --direction up \
    --build-cmd "cmake --build build/sm89 --target seppia -j"

# 4. Inspect
python3 tools/rsi/rsi.py frontier
python3 tools/rsi/rsi.py history --verdict win
python3 tools/rsi/rsi.py show <exp-id-prefix>
```

## Verdict rule (proposal §4)

A measurement is a **win** iff the target metric improves by more than `sigma_k * sigma`
(default k=2.0; sigma from stored std, else history of past measurements of the same
metric, else a relative floor), **and** no guard metric (default `ppl`, plus `--guard`
additions) worsens beyond its relative tolerance, **and** gates pass: `perf_lint
--strict` clean, no `[seppia:perf:warn]` lines, build succeeds. Otherwise: `noise`,
`regress`, or `invalid`. Exit code: 0 for win/noise, 1 for regress/invalid.

## Storage

- Ledger: `<repo>/.sophia/rsi/<workspace-key>.sqlite` (git-ignored). The key hashes the
  worktree path + GPU identity, so each workspace accumulates its own intelligence.
- Bench/PPL JSON artifacts: `<repo>/.sophia/rsi/artifacts/`.
- Benchmark identity (`bench_id`) hashes the full measurement config + corpus contents,
  so incomparable runs never share a benchmark row.

## Taking a baseline

`rsi measure` runs `seppia bench`, which opens **its own engine instance** — it needs the
whole GPU. If `seppia serve` is running (it holds ~20 GiB of a 24 GiB card), stop it first
and restore it afterwards:

```bash
# 0. confirm the GPU is actually free (and that nothing you care about is served from it —
#    check `ss -tnp | grep :8003`; an active client means you'd interrupt it)
nvidia-smi --query-gpu=memory.used,memory.utilization.gpu --format=csv,noheader

# 1. stop serve (SIGTERM the `seppia serve` process), then:
python3 tools/rsi/rsi.py measure     # bench (suite from config) + ppl gate + perf_lint

# 2. restore serve with its original flags, e.g.:
nohup ./build/sm89/seppia serve <model> --drafter dflash2 --quant kv=seal2,draft=int8 \
  --embed-host --ctx 1048576 --host 0.0.0.0 --port 8003 --model-id qwen4-dflash \
  --drafter-path <dflash2-dir> --suffix-corpus <suffix-bin> --kv-host-budget 4gb \
  --kv-disk auto >> /tmp/seppia_serve.log 2>&1 &
```

Notes:
- The first non-smoke run downloads the llm-serving-bench v3.3 suite (network required).
- The suite in use is a config value (`rsi config suite`); the default `v3` includes the
  long-context windows (4K→512K) and takes much longer. `short` is the quick baseline.
- The PPL corpus path is also config (`rsi config ppl_corpus`); its sha256 is folded into
  the benchmark identity, so changing the corpus starts a new benchmark row.

## Not in M0 (later milestones)

Proposal agent, semantic/vector memory, auto-gating, global store + promotion
(proposal §10, M1–M4).