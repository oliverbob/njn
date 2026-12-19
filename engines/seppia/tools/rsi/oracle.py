"""Oracle: drive `seppia bench` / `seppia ppl` / perf_lint, parse their outputs."""

import hashlib
import json
import re
import subprocess
from dataclasses import dataclass
from pathlib import Path

PERF_WARN_TAG = "[seppia:perf:warn]"


@dataclass
class Metric:
    value: float
    std: float | None = None
    n_runs: int | None = None


def _sanitize(name: str) -> str:
    out = re.sub(r"[^a-z0-9]+", "_", name.lower())
    return out.strip("_")


def _push(out: dict, name: str, metric: Metric) -> None:
    out[_sanitize(name)] = metric


def _sample_std(vals: list[float]) -> float | None:
    n = len(vals)
    if len(vals) < 2:
        return None
    mean = sum(vals) / n
    var = sum((v - mean) ** 2 for v in vals) / (n - 1)
    return var ** 0.5


def flatten_bench_report(doc: dict) -> dict[str, Metric]:
    out: dict[str, Metric] = {}
    if "bench" not in doc:
        for prompt, entry in doc.items():
            if not isinstance(entry, dict) or "decode_tok_s" not in entry:
                continue
            runs = entry.get("runs") or []
            _push(out, f"{prompt}_decode_tok_s",
                  Metric(float(entry["decode_tok_s"]), _sample_std(runs), len(runs) or None))
            spec = entry.get("spec") or {}
            if "tokens_per_verify" in spec:
                _push(out, f"{prompt}_tokens_per_verify", Metric(float(spec["tokens_per_verify"])))
        return out

    short = doc.get("short") or {}
    for key in ("decode_tok_s", "ttft_median_ms", "ttft_p90_ms", "avg_tokens_per_verify"):
        if key in short:
            _push(out, f"short_{key}", Metric(float(short[key])))
    for cat, entry in (short.get("categories") or {}).items():
        for key in ("decode_tok_s", "ttft_median_ms", "ttft_p90_ms", "avg_tokens_per_verify"):
            if key in entry:
                _push(out, f"short_cat_{cat}_{key}", Metric(float(entry[key])))

    agent = doc.get("agent") or {}
    for key in ("decode_tok_s", "first_ttft_median_ms", "followup_ttft_median_ms",
                "followup_reused_ratio", "avg_tokens_per_verify"):
        if key in agent:
            _push(out, f"agent_{key}", Metric(float(agent[key])))

    for label, entry in (doc.get("long") or {}).items():
        if not isinstance(entry, dict):
            continue
        for key in ("prefill_tok_s", "ttft_ms", "decode_at_depth_tok_s", "peak_vram_mib"):
            if key in entry:
                _push(out, f"long_{label}_{key}", Metric(float(entry[key])))
    return out


def flatten_ppl_report(doc: dict) -> dict[str, Metric]:
    out: dict[str, Metric] = {}
    if "ppl" in doc:
        out["ppl"] = Metric(float(doc["ppl"]))
    return out


def bench_inputs_hash(cfg: dict[str, str], corpus_sha: str | None) -> str:
    payload = json.dumps(cfg, sort_keys=True) + "|" + (corpus_sha or "")
    return hashlib.sha256(payload.encode()).hexdigest()


def corpus_sha256(path: Path) -> str | None:
    if not path or not path.exists():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_bench_cmd(cfg: dict[str, str], json_out: Path) -> list[str]:
    cmd = [cfg["seppia_bin"], "bench", cfg["model"], "--suite", cfg.get("suite", "v3"),
           "--runs", cfg.get("runs", "3"), "--json", str(json_out)]
    if cfg.get("lengths"):
        cmd += ["--lengths", cfg["lengths"]]
    if cfg.get("bench_dir"):
        cmd += ["--bench-dir", cfg["bench_dir"]]
    if cfg.get("tokens"):
        cmd += ["--tokens", cfg["tokens"]]
    if cfg.get("temperature"):
        cmd += ["--temperature", cfg["temperature"]]
    if cfg.get("effort"):
        cmd += ["--effort", cfg["effort"]]
    if cfg.get("limit"):
        cmd += ["--limit", cfg["limit"]]
    return cmd


def build_ppl_cmd(cfg: dict[str, str], json_out: Path) -> list[str]:
    cmd = [cfg["seppia_bin"], "ppl", cfg["model"], "--corpus", cfg["ppl_corpus"],
           "--json", str(json_out)]
    if cfg.get("ppl_window"):
        cmd += ["--window", cfg["ppl_window"]]
    if cfg.get("ppl_max_tokens"):
        cmd += ["--max-tokens", cfg["ppl_max_tokens"]]
    return cmd


def run_cmd(cmd: list[str], cwd: Path) -> tuple[int, str, str]:
    proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    return proc.returncode, proc.stdout, proc.stderr


def run_perf_lint(repo_root: Path) -> tuple[bool, str]:
    rc, out, err = run_cmd(["python3", "scripts/perf_lint.py", "--strict"], repo_root)
    tail = (out + err).strip().splitlines()[-20:]
    return rc == 0, "\n".join(tail)


def detect_perf_warn(stderr: str) -> str | None:
    for line in stderr.splitlines():
        if PERF_WARN_TAG in line:
            return line.strip()[:500]
    return None


def bench_cfg_for_hash(cfg: dict[str, str]) -> dict[str, str]:
    keys = ("model", "suite", "runs", "lengths", "bench_dir", "tokens", "temperature",
            "effort", "limit", "ppl_corpus", "ppl_window", "ppl_max_tokens")
    return {k: cfg[k] for k in keys if cfg.get(k)}