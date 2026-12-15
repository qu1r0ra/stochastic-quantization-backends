"""Command-line entry point: `python -m stoquant <command>`.

Recipes start commands with `python -m stoquant`: the console launcher runs
as a process named stoquant, which the readiness check reads as a competing
benchmark.
"""

from __future__ import annotations

import argparse
import importlib
import sys

COMMANDS = {
    "analyze": (
        "stoquant.study_analysis",
        "Run pre-registered C1-C3 replication and crossover analysis",
    ),
    "figures": ("stoquant.report", "Render snapshot figures and the report"),
    "bench-matrix": ("stoquant.cli", "Run the benchmark matrix"),
    "identity-digests": (
        "stoquant.identity_digests",
        "Verify cross-backend and CUDA-geometry SHA-256 digests",
    ),
    "pilot": ("stoquant.pilot", "Run the AVX2 thread-placement pilot"),
    "unbiasedness": ("stoquant.unbiasedness", "Run the Layer 3 expectation suite"),
    "vec-report": ("stoquant.vectorization", "Check AVX2 hot-loop vectorization"),
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="stoquant", description="Stochastic-rounding quantization benchmarks"
    )
    sub = parser.add_subparsers(dest="command", metavar="command", required=True)
    for name, (_, summary) in COMMANDS.items():
        sub.add_parser(name, help=summary, add_help=False)
    args, rest = parser.parse_known_args(argv)
    module = importlib.import_module(COMMANDS[args.command][0])
    result = module.main(rest, prog=f"stoquant {args.command}")
    return int(result or 0)


if __name__ == "__main__":
    sys.exit(main())
