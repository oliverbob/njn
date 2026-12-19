"""rsi subcommand implementations. One function per subcommand; shared pipeline helpers
below. See docs/RSI_PROPOSAL.md (M0 scope: measure + ledger + verdicts, no auto-apply)."""

import json
import subprocess
import uuid
from pathlib import Path

import ledger
import oracle
import verdict as verdict_mod
import workspace

DEFAULTS = {
    "build_dir": "build/sm89",
    "suite": "v3",
    "runs": "3",
    "temperature": "0.0",
    "sigma_k": "2.0",
    "sigma_floor_rel": "0.02",
    "guard_ppl_rel": "0.005",
}

CONFIG_KEYS = ("model", "build_dir", "seppia_bin", "suite", "runs", "lengths", "bench_dir",
               "tokens", "temperature", "effort", "limit", "ppl_corpus", "ppl_window",
               "ppl_max_tokens")


class Ctx:
    def __init__(self):
        self.root = workspace.repo_root()
        self.gpu = workspace.gpu_identity()
        self.ws_id = workspace.workspace_id(self.root, self.gpu)
        self.conn = ledger.connect(workspace.ledger_path(self.root, self.ws_id))
        self.cfg = {k: ledger.config_get(self.conn, k) for k in CONFIG_KEYS}
        self.cfg = {k: v for k, v in self.cfg.items() if v is not None}
        for k, v in DEFAULTS.items():
            self.cfg.setdefault(k, v)

    def get(self, key: str) -> str | None:
        return self.cfg.get(key)


def _measure(ctx: Ctx, stem: str) -> dict:
    cfg = ctx.cfg
    bin_path = cfg.get("seppia_bin")
    if not cfg.get("seppia_bin") or not Path(cfg["seppia_bin"]).exists():
        raise SystemExit(
            f"rsi: seppia binary not found: {cfg.get('seppia_bin')!r} "
            "(build it, or `rsi config seppia_bin <path>`)")
    arts = workspace.artifacts_dir(ctx.root)
    arts.mkdir(parents=True, exist_ok=True)

    bench_json = arts / f"{stem}_bench.json"
    rc, _out, err = oracle.run_cmd(oracle.build_bench_cmd(cfg, bench_json), ctx.root)
    if rc != 0:
        raise SystemExit(f"rsi: bench failed (rc={rc}):\n{err[-2000:]}")
    report = json.loads(bench_json.read_text())
    metrics = oracle.flatten_bench_report(report)
    perf_warn = oracle.detect_perf_warn(err)
    lint_ok, lint_tail = oracle.run_perf_lint(ctx.root)

    if cfg.get("ppl_corpus"):
        ppl_json = arts / f"{stem}_ppl.json"
        prc, _pout, perr = oracle.run_cmd(oracle.build_ppl_cmd(cfg, ppl_json), ctx.root)
        if prc != 0:
            raise SystemExit(f"rsi: ppl failed (rc={prc}):\n{perr[-2000:]}")
        metrics.update(oracle.flatten_ppl_report(json.loads(ppl_json.read_text())))
        perf_warn = perf_warn or oracle.detect_perf_warn(perr)

    return {
        "metrics": metrics,
        "gate": {"perf_lint_ok": lint_ok, "perf_lint_tail": lint_tail, "perf_warn": perf_warn},
        "report_version": report.get("bench", "unknown"),
    }


def _record_measurement(ctx: Ctx, res: dict, source: str) -> tuple[str, str]:
    cfg = ctx.cfg
    cfg_hash = oracle.bench_cfg_for_hash(cfg)
    corpus_sha = (oracle.corpus_sha256(Path(cfg["ppl_corpus"]))
                  if cfg.get("ppl_corpus") else None)
    inputs_hash = oracle.bench_inputs_hash(cfg_hash, corpus_sha)
    bench_id = inputs_hash[:16]
    ledger.register_benchmark(
        ctx.conn, bench_id, f"bench:{cfg.get('suite', 'v3')}", res["report_version"],
        inputs_hash, json.dumps({**cfg_hash, "corpus_sha256": corpus_sha}, sort_keys=True))
    mid = uuid.uuid4().hex
    metrics = {name: (m.value, m.std, m.n_runs) for name, m in res["metrics"].items()}
    ledger.insert_measurement(ctx.conn, mid, bench_id, source, res["gate"], metrics)
    if not ledger.get_baseline(ctx.conn, ctx.ws_id):
        ledger.set_baseline(ctx.conn, ctx.ws_id, mid)
    return mid, bench_id


def _print_metrics(metrics: dict) -> None:
    width = max((len(m) for m in metrics), default=10)
    for name in sorted(metrics):
        value, std, n = metrics[name]
        std_s = f" ± {std:.4g} (n={n})" if std else ""
        print(f"  {name.ljust(width)}  {value:.6g}{std_s}")


def cmd_init(args) -> int:
    root = workspace.repo_root()
    gpu = workspace.gpu_identity()
    ws_id = workspace.workspace_id(root, gpu)
    conn = ledger.connect(workspace.ledger_path(root, ws_id))
    ledger.init_workspace(conn, ws_id, str(root), gpu)

    values = {"build_dir": args.build_dir, "model": args.model,
              "seppia_bin": str(root / args.build_dir / "seppia")}
    for key in CONFIG_KEYS:
        if key in ("build_dir", "seppia_bin"):
            continue
        val = getattr(args, key, None)
        if val:
            values[key] = str(val)
    for key, val in values.items():
        ledger.config_set(conn, key, val)

    print(f"workspace  {ws_id}")
    print(f"ledger     {workspace.ledger_path(root, ws_id)}")
    print(f"gpu        {gpu['gpu_name']} (sm_{gpu['gpu_cc'].replace('.', '')}), "
          f"driver {gpu['driver']}, cuda {gpu['cuda_ver']}")
    for key in ("model", "seppia_bin"):
        path = Path(values[key])
        status = "ok" if path.exists() else "MISSING"
        print(f"{key:<10} {path}  [{status}]")
    return 0


def cmd_config(args) -> int:
    ctx = Ctx()
    if args.key and args.value:
        ledger.config_set(ctx.conn, args.key, args.value)
        print(f"set {args.key} = {args.value}")
        return 0
    if args.key:
        val = ledger.config_get(ctx.conn, args.key)
        print(f"{args.key} = {val}" if val is not None else f"{args.key}: (unset)")
        return 0
    for key, val in sorted(ledger.config_all(ctx.conn).items()):
        print(f"{key} = {val}")
    return 0


def cmd_measure(args) -> int:
    ctx = Ctx()
    res = _measure(ctx, "measure")
    mid, bench_id = _record_measurement(ctx, res, "measure")
    print(f"measurement {mid[:8]}  benchmark {bench_id}")
    gate = res["gate"]
    print(f"perf_lint    {'PASS' if gate['perf_lint_ok'] else 'FAIL'}"
          + (f"  perf_warn: {gate['perf_warn']}" if gate["perf_warn"] else ""))
    _print_metrics({m: (v.value, v.std, v.n_runs) for m, v in res["metrics"].items()})
    if not ledger.get_baseline(ctx.conn, ctx.ws_id):
        ledger.set_baseline(ctx.conn, ctx.ws_id, mid)
        print("baseline set to this measurement")
    return 0


def cmd_baseline(args) -> int:
    ctx = Ctx()
    if args.set:
        latest = ledger.latest_measurement(ctx.conn)
        if latest is None:
            raise SystemExit("rsi: no measurements yet; run `rsi measure` first")
        ledger.set_baseline(ctx.conn, ctx.ws_id, latest[0]["measurement_id"])
        print(f"baseline set to {latest[0]['measurement_id'][:8]}")
        return 0
    baseline_id = ledger.get_baseline(ctx.conn, ctx.ws_id)
    if not baseline_id:
        print("baseline: (none)")
        return 0
    found = ledger.get_measurement(ctx.conn, baseline_id)
    meta, metrics = found
    print(f"baseline {baseline_id[:8]}  measured {meta['measured_at']}  source {meta['source']}")
    _print_metrics({m: (d["value"], d["std"], d["n_runs"]) for m, d in metrics.items()})
    return 0


def _parse_guards(ctx: Ctx, extra: list[str]) -> list[tuple[str, float]]:
    default_rel = float(ctx.get("guard_ppl_rel"))
    guards: list[tuple[str, float]] = [("ppl", default_rel)]
    for spec in extra:
        if ":" in spec:
            metric, rel = spec.rsplit(":", 1)
            guards.append((metric, float(rel)))
        else:
            guards.append((spec, default_rel))
    return guards


def cmd_experiment(args) -> int:
    ctx = Ctx()
    baseline_id = ledger.get_baseline(ctx.conn, ctx.ws_id)
    if not baseline_id:
        raise SystemExit("rsi: no baseline yet; run `rsi measure` first")
    exp_id = uuid.uuid4().hex

    if args.build_cmd:
        proc = subprocess.run(args.build_cmd, shell=True, cwd=ctx.root,
                              capture_output=True, text=True)
        if proc.returncode != 0:
            tail = (proc.stdout + proc.stderr).strip().splitlines()[-5:]
            ledger.insert_experiment(ctx.conn, {
                "exp_id": exp_id, "hypothesis": args.hypothesis, "mode": args.mode,
                "target_file": args.target_file, "diff_path": args.diff,
                "verdict": "invalid", "promoted": False,
                "reasons": ["build failed: " + " | ".join(tail)],
            })
            print("verdict: invalid (build failed)")
            return 1

    res = _measure(ctx, f"exp_{exp_id[:8]}")
    mid, bench_id = _record_measurement(ctx, res, "experiment")
    baseline = ledger.get_measurement(ctx.conn, ledger.get_baseline(ctx.conn, ctx.ws_id))
    after = ledger.get_measurement(ctx.conn, mid)
    if baseline is None:
        raise SystemExit("rsi: baseline measurement row vanished; re-run `rsi measure`")
    b_meta, before_metrics = baseline
    a_meta, after_metrics = after

    target = args.metric
    gates_ok = res["gate"]["perf_lint_ok"] and not res["gate"]["perf_warn"]
    gate_reasons = []
    if not res["gate"]["perf_lint_ok"]:
        gate_reasons.append("perf_lint failed")
    if res["gate"]["perf_warn"]:
        gate_reasons.append(f"perf warn: {res['gate']['perf_warn']}")

    if target not in before_metrics or target not in after_metrics:
        verdict, reasons = "invalid", gate_reasons + [f"target metric {target} absent"]
    else:
        b_val = before_metrics[target]["value"]
        a_val = after_metrics[target]["value"]
        history = ledger.metric_history(ctx.conn, target)
        sigma, sigma_src = verdict_mod.resolve_sigma(
            before_metrics[target]["std"], history, b_val, float(ctx.get("sigma_floor_rel")))
        before_all = {m: d["value"] for m, d in before_metrics.items()}
        after_all = {m: d["value"] for m, d in after_metrics.items()}
        verdict, reasons = verdict_mod.compute_verdict(
            b_val, a_val, sigma, float(ctx.get("sigma_k")), args.direction,
            _parse_guards(ctx, args.guard), before_all, after_all, gates_ok, gate_reasons)
        reasons.insert(0, f"sigma source: {sigma_src} (σ={sigma:.4g})")

    promoted = verdict == "win" and args.promote_on_win
    ledger.insert_experiment(ctx.conn, {
        "exp_id": exp_id, "hypothesis": args.hypothesis, "mode": args.mode,
        "target_file": args.target_file, "diff_path": args.diff, "bench_id": bench_id,
        "baseline_measurement_id": b_meta["measurement_id"], "measurement_id": mid,
        "target_metric": target, "target_direction": args.direction,
        "verdict": verdict, "reasons": reasons, "promoted": promoted,
    })
    if promoted:
        ledger.set_baseline(ctx.conn, ctx.ws_id, mid)

    print(f"experiment {exp_id[:8]}  verdict: {verdict}"
          + ("  (baseline promoted)" if promoted else ""))
    for reason in reasons:
        print(f"  - {reason}")
    return 0 if verdict in ("win", "noise") else 1


def cmd_frontier(args) -> int:
    ctx = Ctx()
    row = ledger.workspace_row(ctx.conn, ctx.ws_id)
    baseline_id = ledger.get_baseline(ctx.conn, ctx.ws_id)
    baseline = ledger.get_measurement(ctx.conn, baseline_id) if baseline_id else None
    latest = ledger.latest_measurement(ctx.conn)
    counts = ledger.verdict_counts(ctx.conn)

    if args.json:
        print(json.dumps({
            "workspace_id": ctx.ws_id,
            "gpu": {"name": row["gpu_name"], "cc": row["gpu_cc"], "driver": row["driver"],
                    "cuda": row["cuda_ver"]},
            "baseline": {"id": baseline_id,
                         "metrics": baseline[1] if baseline else None},
            "latest": {"id": latest[0]["measurement_id"], "at": latest[0]["measured_at"],
                       "metrics": latest[1]} if latest else None,
            "verdict_counts": counts,
        }, indent=2))
        return 0

    print(f"workspace  {ctx.ws_id}  ({row['gpu_name']}, sm_{(row['gpu_cc'] or '').replace('.', '')}, "
          f"driver {row['driver']}, cuda {row['cuda_ver']})")
    print(f"ledger     {workspace.ledger_path(ctx.root, ctx.ws_id)}")
    if baseline:
        meta, metrics = baseline
        print(f"baseline   {baseline_id[:8]}  measured {meta['measured_at']}")
        _print_metrics({m: (d["value"], d["std"], d["n_runs"]) for m, d in metrics.items()})
    else:
        print("baseline   (none — run `rsi measure`)")
    if latest:
        print(f"latest     {latest[0]['measurement_id'][:8]}  measured {latest[0]['measured_at']}")
    total = sum(counts.values())
    print(f"experiments {total} total — "
          + ", ".join(f"{k} {counts.get(k, 0)}" for k in ("win", "noise", "regress", "invalid")))
    return 0


def cmd_history(args) -> int:
    ctx = Ctx()
    rows = ledger.list_experiments(ctx.conn, limit=args.limit, verdict=args.verdict)
    if not rows:
        print("no experiments recorded")
        return 0
    for r in rows:
        hyp = r["hypothesis"]
        hyp = hyp[:60] + "…" if len(hyp) > 60 else hyp
        delta = f" → {r['target_metric']}" if r["target_metric"] else ""
        print(f"{r['exp_id'][:8]}  {r['created_at']}  {r['verdict']:<8} {r['mode']:<8}"
              f" {hyp}{delta}")
    return 0


def cmd_show(args) -> int:
    ctx = Ctx()
    row = ledger.get_experiment(ctx.conn, args.exp_id)
    if row is None:
        raise SystemExit(f"rsi: no experiment matching {args.exp_id}")
    doc = dict(row)
    doc["reasons"] = json.loads(row["reasons_json"])
    for key in ("baseline_measurement_id", "measurement_id"):
        if doc[key]:
            found = ledger.get_measurement(ctx.conn, doc[key])
            if found:
                doc[key + "_metrics"] = found[1]
    print(json.dumps(doc, indent=2, default=str))
    return 0