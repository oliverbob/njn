"""Verdict computation (docs/RSI_PROPOSAL.md §4): Pareto rule over the metric vector."""

import statistics

HIGHER_IS_BETTER_KEYWORDS = ("tok_s", "tokens_per_verify", "throughput", "reused_ratio", "correct")
LOWER_IS_BETTER_KEYWORDS = ("ttft", "latency", "vram", "ppl", "nll")


def polarity(metric: str) -> str | None:
    name = metric.lower()
    for kw in HIGHER_IS_BETTER_KEYWORDS:
        if kw in name:
            return "higher"
    for kw in LOWER_IS_BETTER_KEYWORDS:
        if kw in name:
            return "lower"
    return None


def sample_std(values: list[float]) -> float | None:
    vals = [v for v in values if v is not None]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / (len(vals) - 1)
    return var ** 0.5


def resolve_sigma(stored_std: float | None, history: list[float], baseline_value: float,
                  floor_rel: float) -> tuple[float, str]:
    """(sigma, source). Source names which tier produced sigma so a thin-history
    verdict is auditable: stored-std > history-std > floor."""
    if stored_std and stored_std > 0:
        return stored_std, "stored-std"
    hist_std = sample_std(history)
    if hist_std and hist_std > 0:
        return hist_std, "history-std"
    return floor_rel * abs(baseline_value), "floor"


def compute_verdict(before: float, after: float, sigma: float, sigma_k: float, direction: str,
                    guards: list[tuple[str, float]], before_all: dict[str, float],
                    after_all: dict[str, float], gates_ok: bool,
                    gate_reasons: list[str]) -> tuple[str, list[str]]:
    if not gates_ok:
        return "invalid", list(gate_reasons)

    reasons: list[str] = []
    sign = 1.0 if direction == "up" else -1.0
    improvement = sign * (after - before)
    threshold = sigma_k * sigma
    reasons.append(f"delta={after - before:+.6g} threshold=±{threshold:.6g} "
                   f"(sigma={sigma:.6g}, k={sigma_k})")

    guard_failed = False
    for metric, rel in guards:
        if metric not in before_all or metric not in after_all:
            reasons.append(f"guard {metric}: absent, skipped")
            continue
        pol = polarity(metric)
        if pol is None:
            reasons.append(f"guard {metric}: unknown polarity, skipped")
            continue
        b, a = before_all[metric], after_all[metric]
        worse = (b - a) if pol == "higher" else (a - b)
        tolerance = rel * abs(b)
        if worse > tolerance:
            guard_failed = True
            reasons.append(f"guard {metric}: worsened {worse:+.6g} > {tolerance:.6g}")
        else:
            reasons.append(f"guard {metric}: ok ({worse:+.6g} <= {tolerance:.6g})")

    if improvement <= threshold:
        return "noise", reasons
    if guard_failed:
        return "regress", reasons
    return "win", reasons