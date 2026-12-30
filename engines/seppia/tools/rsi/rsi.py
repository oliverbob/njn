#!/usr/bin/env python3
"""sophia RSI orchestrator (M0): performance-measurement ledger over `seppia bench`/`ppl`.

See docs/RSI_PROPOSAL.md. Stdlib only; no auto-apply, no proposals — measurement + verdicts.
"""

import argparse
import sys

import cmds


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="rsi", description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("init", help="initialize the workspace ledger")
    p = p
    p.add_argument("--model", required=True, help="model path (same as `seppia bench MODEL`)")
    p.add_argument("--build-dir", default="build/sm89", help="build preset dir (default: build/sm89)")
    p.add_argument("--suite", help="bench suite spec (default: v3)")
    p.add_argument("--runs", help="repetitions per prompt (default: 3)")
    p.add_argument("--lengths", help="long-suite context lengths, e.g. 4K,32K")
    p.add_argument("--bench-dir", help="llm-serving-bench cache dir")
    p.add_argument("--tokens", help="max tokens generated per run")
    p.add_argument("--temperature", help="sampling temperature (default: 0.0)")
    p.add_argument("--effort", help="reasoning effort level")
    p.add_argument("--limit", help="cap prompts per suite category")
    p.add_argument("--ppl-corpus", help="corpus file for the `seppia ppl` quality gate")
    p.add_argument("--ppl-window", help="ppl sliding-window size")
    p.add_argument("--ppl-max-tokens", help="cap scored tokens in ppl")
    p.set_defaults(fn=cmds.cmd_init)

    p = sub.add_parser("config", help="show config (all or one key), or set KEY VALUE")
    p.add_argument("key", nargs="?")
    p.add_argument("value", nargs="?")
    p.set_defaults(fn=cmds.cmd_config)

    p = sub.add_parser("measure", help="run bench (+ppl) + gates, record a measurement")
    p.set_defaults(fn=cmds.cmd_measure)

    p = sub.add_parser("baseline", help="show the current baseline, or --set it to latest")
    p.add_argument("--set", action="store_true", dest="set")
    p.set_defaults(fn=cmds.cmd_baseline)

    p = sub.add_parser("experiment", help="measure the current tree against the baseline")
    p.add_argument("--hypothesis", required=True, help="the mechanism being tested, not just the goal")
    p.add_argument("--metric", required=True, help="target metric, e.g. short_decode_tok_s")
    p.add_argument("--direction", choices=("up", "down"), default="up",
                   help="which direction is improvement (default: up)")
    p.add_argument("--target-file", help="primary source file touched by the change")
    p.add_argument("--diff", help="path to the patch/diff file describing the change")
    p.add_argument("--mode", choices=("exploit", "explore"), default="exploit")
    p.add_argument("--build-cmd", help="shell command to build before measuring (e.g. cmake --build ...)")
    p.add_argument("--guard", action="append", default=[], metavar="METRIC[:REL]",
                   help="extra guard metric with optional relative tolerance (repeatable)")
    p.add_argument("--promote-on-win", action="store_true",
                   help="make this measurement the new baseline when the verdict is win")
    p.set_defaults(fn=cmds.cmd_experiment)

    p = sub.add_parser("frontier", help="show workspace baseline, latest measurement, verdict counts")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmds.cmd_frontier)

    p = sub.add_parser("history", help="list recorded experiments")
    p.add_argument("--limit", type=int, default=20)
    p.add_argument("--verdict", choices=("win", "noise", "regress", "invalid"))
    p.set_defaults(fn=cmds.cmd_history)

    p = sub.add_parser("show", help="show one experiment in full (id prefix ok)")
    p.add_argument("exp_id")
    p.set_defaults(fn=cmds.cmd_show)

    return ap


def main() -> int:
    args = build_parser().parse_args()
    return args.fn(args)


if __name__ == "__main__":
    sys.exit(main())