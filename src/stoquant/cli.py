"""Command-line interface for the benchmark matrix."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from stoquant import layout
from stoquant.design import (
    COURSE_PROFILE,
    DEFAULT_BITS,
    DEFAULT_CASE_ORDER_SEED,
    DEFAULT_COUNTS,
    DEFAULT_K1,
    DEFAULT_TRIALS,
    EXTENSION_BOUNDARIES,
    PILOT_PROFILE,
    TRANSFER_POLICIES,
    resolve_path_selection,
)
from stoquant.inputs import DEFAULT_INPUT_SEED, INPUT_FAMILIES, MODEL_TENSOR_SETS
from stoquant.matrix import run_benchmark_matrix
from stoquant.runner import (
    DEFAULT_CASE_WARMUP_SECONDS,
    DEFAULT_COMPRESSION_SEED,
    DEFAULT_GPU_WARMUP_SECONDS,
    DEFAULT_IN_PROCESS_WARMUP_SECONDS,
    DEFAULT_REPS,
    DEFAULT_WARMUPS,
)
from stoquant.schema import read_manifest


def parse_args(argv: list[str] | None = None, prog: str | None = None) -> argparse.Namespace:
    """Parse and resolve the driver arguments; the defaults select the publication matrix."""
    parser = argparse.ArgumentParser(
        prog=prog, description="stoquant benchmark driver and snapshot creator"
    )
    parser.add_argument("--output-dir", type=Path, default=None, help="Directory to save snapshot")
    parser.add_argument(
        "--counts",
        type=int,
        nargs="+",
        default=None,
        help="Element counts (default: every power of two from 2^10 to 2^26)",
    )
    parser.add_argument(
        "--bits",
        type=int,
        nargs="+",
        default=None,
        help="Bit widths, 4 or 8 (default: both)",
    )
    parser.add_argument("--warmup", type=int, default=DEFAULT_WARMUPS, help="Warmup runs")
    parser.add_argument("--reps", type=int, default=DEFAULT_REPS, help="Measured repetitions")
    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_TRIALS,
        help="Independent processes per path, each trial in a balanced path order (all permutations, or Williams rows)",
    )
    parser.add_argument(
        "--input-seed", type=int, default=DEFAULT_INPUT_SEED, help="Seed for input generation"
    )
    parser.add_argument(
        "--compression-seed",
        type=int,
        default=DEFAULT_COMPRESSION_SEED,
        help="Seed for compression",
    )
    parser.add_argument(
        "--case-order-seed",
        type=int,
        default=DEFAULT_CASE_ORDER_SEED,
        help="Seed for the random order of (count, bits) cases",
    )
    parser.add_argument(
        "--gpu-warmup-seconds",
        type=float,
        default=DEFAULT_GPU_WARMUP_SECONDS,
        help="Untimed CUDA work before the first timed process (0 disables)",
    )
    parser.add_argument(
        "--case-warmup-seconds",
        type=float,
        default=DEFAULT_CASE_WARMUP_SECONDS,
        help="Untimed CUDA work before each case's timed processes (0 disables)",
    )
    parser.add_argument(
        "--warmup-seconds",
        type=float,
        default=DEFAULT_IN_PROCESS_WARMUP_SECONDS,
        help=(
            "Minimum untimed in-process warm-up per timed process, for every path; "
            "--warmup is the floor (0 disables)"
        ),
    )
    parser.add_argument(
        "--backends",
        type=str,
        nargs="+",
        default=["cpu", "cpu-avx2", "cuda"],
        help="Backends to benchmark (cpu, cpu-avx2, cuda)",
    )
    parser.add_argument(
        "--k1",
        choices=("reference", "optimized"),
        default=DEFAULT_K1,
        help="CUDA K1 variant for fixed-order paths (default: optimized)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="OpenMP thread count applied identically to all AVX2 paths",
    )
    parser.add_argument(
        "--affinity-mask",
        type=str,
        default=None,
        help="Affinity mask for the driver and every process it starts "
        "(hex/int, 'default', or 'even-logical-cpus')",
    )
    parser.add_argument(
        "--avx2-affinity-mask",
        type=str,
        default=None,
        help="Affinity mask for AVX2 processes only, parsed against the inherited mask; "
        "overrides --affinity-mask for them",
    )
    parser.add_argument(
        "--no-unordered",
        action="store_true",
        help="Omit the two benchmark-only unordered C2 paths",
    )
    parser.add_argument(
        "--boundaries",
        type=str,
        nargs="*",
        choices=EXTENSION_BOUNDARIES,
        default=None,
        help=(
            "Extension boundaries (default: gpu-origin with the cuda backend, otherwise none; "
            "pass the flag with no values for none)"
        ),
    )
    parser.add_argument(
        "--transfer-policies",
        type=str,
        nargs="+",
        choices=TRANSFER_POLICIES,
        default=None,
        help=(
            "Host transfer policies (default: pageable and pinned with the cuda backend, "
            "otherwise pageable); pinned needs pageable"
        ),
    )
    parser.add_argument(
        "--input-family",
        choices=INPUT_FAMILIES,
        default="dense",
        help="Input family: dense normal, sparse (90%% zeros), or model-shaped tensors",
    )
    parser.add_argument(
        "--model-tensors",
        choices=MODEL_TENSOR_SETS,
        default=None,
        help="Model family: one tensor per distinct shape and kind (default), or all tensors",
    )
    parser.add_argument(
        "--model-limit",
        type=int,
        default=None,
        help="Model family: keep only the first N selected tensors",
    )
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Run from an uncommitted tree (records the dirty files; not for evidence)",
    )
    parser.add_argument(
        "--pilot",
        action="store_true",
        help=(
            "Non-evidence pilot at four sizes and both bit widths, written under "
            "results/pilots/; records the readiness check without enforcing it"
        ),
    )
    parser.add_argument(
        "--course",
        action="store_true",
        help=(
            "Compact nine-size grid from 2^10 to 2^22 at 4 and 8 bits; "
            "cannot be combined with --counts or --bits"
        ),
    )
    parser.add_argument(
        "--ignore-readiness",
        action="store_true",
        help="Run despite a failed readiness check (marks the snapshot non-evidence)",
    )

    args = parser.parse_args(argv)
    if args.course and (args.counts is not None or args.bits is not None):
        parser.error("--course fixes the sizes and bit widths; drop --counts and --bits")
    if args.counts is None:
        args.counts = list(DEFAULT_COUNTS)
    if args.bits is None:
        args.bits = list(DEFAULT_BITS)
    if len(set(args.counts)) != len(args.counts):
        parser.error("--counts values must be unique")
    if len(set(args.bits)) != len(args.bits):
        parser.error("bit widths must be unique")
    args.boundaries, args.transfer_policies = resolve_path_selection(
        args.backends, args.boundaries, args.transfer_policies
    )
    return args


def main(argv: list[str] | None = None, prog: str | None = None) -> None:
    args = parse_args(argv, prog)
    profile = PILOT_PROFILE if args.pilot else COURSE_PROFILE if args.course else None
    root = layout.ROOT

    try:
        snapshot_dir = run_benchmark_matrix(
            root=root,
            output_dir=args.output_dir,
            counts=profile.counts if profile else args.counts,
            bit_widths=profile.bit_widths if profile else args.bits,
            backends=args.backends,
            warmups=args.warmup,
            reps=args.reps,
            trials=args.trials,
            input_seed=args.input_seed,
            compression_seed=args.compression_seed,
            case_order_seed=args.case_order_seed,
            gpu_warmup_seconds=args.gpu_warmup_seconds,
            case_warmup_seconds=args.case_warmup_seconds,
            in_process_warmup_seconds=args.warmup_seconds,
            allow_dirty=args.allow_dirty,
            pilot=args.pilot,
            ignore_readiness=args.ignore_readiness,
            boundaries=args.boundaries,
            transfer_policies=args.transfer_policies,
            input_family=args.input_family,
            model_tensors=args.model_tensors,
            model_limit=args.model_limit,
            k1=args.k1,
            threads=args.threads,
            affinity_mask=args.affinity_mask,
            avx2_affinity_mask=args.avx2_affinity_mask,
            include_unordered=not args.no_unordered,
        )
        manifest = read_manifest(snapshot_dir / "manifest.json")
        if not manifest["all_cases_passed"]:
            reasons = manifest["run_conditions"]["non_evidence_reasons"]
            print(
                "Benchmark completed with failed cases; snapshot is non-evidence. "
                f"Reasons: {'; '.join(reasons)}. Snapshot: {snapshot_dir}",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"Benchmark completed successfully. Snapshot written to: {snapshot_dir}")
    except (RuntimeError, ValueError, OSError, subprocess.SubprocessError) as exc:
        print(f"Benchmark driver failed: {exc}", file=sys.stderr)
        sys.exit(1)
