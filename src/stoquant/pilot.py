"""AVX2 thread-placement pilot helper implementing the pre-registered selection rule."""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from stoquant import layout
from stoquant.host import (
    DESKTOP_EXCLUDED_LOGICAL_CPUS,
    affinity_mask_excluding,
    benchmark_process_affinity,
    parse_affinity_mask,
    process_affinity,
)
from stoquant.inputs import DEFAULT_INPUT_SEED, generate_family_inputs
from stoquant.provenance import collect_git_provenance, find_binary, query_device_attributes
from stoquant.runner import (
    DEFAULT_COMPRESSION_SEED,
    REAL_BENCH_PROCESS,
    BenchProcess,
    run_bench_process,
)

PILOT_COUNT = 1 << 24
PILOT_BITS = 8
PILOT_TRIALS = 5
PILOT_REPS = 30
TIE_TOLERANCE = 0.01
MASK_PRIORITY = {
    "default": 0,
    "off-core-0": 0,
    "even-logical-cpus": 1,
    "even-off-core-0": 1,
    "p-core": 2,
}
PLATFORM_KINDS = ("desktop", "laptop", "hub")


def select_best_candidate(candidates: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Pick lowest median wall time; within 1%, pick fewer threads then mask priority."""
    if not candidates:
        raise ValueError("pilot candidates must be non-empty")
    best_ms = min(float(c["median_ms"]) for c in candidates)
    cutoff = best_ms * (1.0 + TIE_TOLERANCE)
    tied = [c for c in candidates if float(c["median_ms"]) <= cutoff]
    return min(
        tied,
        key=lambda c: (
            int(c["threads"]),
            MASK_PRIORITY.get(str(c["mask_name"]), 99),
            float(c["median_ms"]),
        ),
    )


def _cpu_count(mask: int) -> int:
    return mask.bit_count()


def run_thread_pilot(
    *,
    root: Path,
    platform_kind: str,
    p_core_mask: str | None = None,
    trials: int = PILOT_TRIALS,
    reps: int = PILOT_REPS,
    process: BenchProcess = REAL_BENCH_PROCESS,
) -> dict[str, Any]:
    git_prov = collect_git_provenance(root)
    binary = find_binary(root, require_cuda=False, git_prov=git_prov).path
    if platform_kind not in PLATFORM_KINDS:
        raise ValueError(f"unknown platform {platform_kind!r}; choose from {PLATFORM_KINDS}")

    pci_bus_id: str | None = None
    if platform_kind == "hub":
        try:
            probe = query_device_attributes(root, git_prov=git_prov)
        except (FileNotFoundError, RuntimeError, OSError, TypeError, ValueError) as exc:
            raise RuntimeError(
                "hub pilot needs the stream probe and its device attributes to place threads "
                f"on the GPU-local NUMA node; build it with just build-stream-probe ({exc})"
            ) from exc
        raw_bus = probe.attributes.get("pci_bus_id")
        if not isinstance(raw_bus, str) or not raw_bus:
            raise RuntimeError("hub pilot: the stream probe reported no pci_bus_id")
        pci_bus_id = raw_bus

    with benchmark_process_affinity(pci_bus_id=pci_bus_id) as affinity:
        inherited_mask = affinity["mask"]
        mask_specs: list[tuple[str, int]] = []
        if platform_kind == "laptop":
            base_threads = (6, 8, 12, 16, 24)
            mask_specs.append(("default", parse_affinity_mask("default", inherited_mask)))
            mask_specs.append(
                ("even-logical-cpus", parse_affinity_mask("even-logical-cpus", inherited_mask))
            )
            if p_core_mask is not None:
                mask_specs.append(("p-core", parse_affinity_mask(p_core_mask, inherited_mask)))
        elif platform_kind == "desktop":
            # Physical core 0 measured about 30% slower for launch-bound processes.
            # The pilot tests the full machine too, so AVX2 can keep all six cores.
            off_core_0 = affinity_mask_excluding(DESKTOP_EXCLUDED_LOGICAL_CPUS, inherited_mask)
            base_threads = (4, 5, 6, 8, 10, 12)
            mask_specs.append(("default", inherited_mask))
            mask_specs.append(
                ("even-logical-cpus", parse_affinity_mask("even-logical-cpus", inherited_mask))
            )
            mask_specs.append(("off-core-0", off_core_0))
            mask_specs.append(
                ("even-off-core-0", parse_affinity_mask("even-logical-cpus", off_core_0))
            )
        else:
            c_local = _cpu_count(inherited_mask)
            base_threads = tuple(sorted({min(t, c_local) for t in (8, 16, 32, c_local) if t >= 1}))
            mask_specs.append(("default", inherited_mask))
        candidates = _run_candidates(
            binary, mask_specs, base_threads, trials=trials, reps=reps, process=process
        )

    winner = select_best_candidate(candidates)
    return {
        "platform": platform_kind,
        "count": PILOT_COUNT,
        "bits": PILOT_BITS,
        "trials": trials,
        "reps": reps,
        "pci_bus_id": pci_bus_id,
        "numa_info": affinity.get("numa"),
        "omp_env": affinity.get("omp_env"),
        "selected": winner,
        "candidates": candidates,
    }


def _run_candidates(
    binary: Path,
    mask_specs: Sequence[tuple[str, int]],
    base_threads: Sequence[int],
    *,
    trials: int,
    reps: int,
    process: BenchProcess,
) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory() as tmp_name:
        tmp_dir = Path(tmp_name)
        inputs = generate_family_inputs("dense", (PILOT_COUNT,), tmp_dir, DEFAULT_INPUT_SEED)
        input_path = inputs[f"n{PILOT_COUNT}"].path

        for mask_name, mask in mask_specs:
            cap = _cpu_count(mask)
            thread_counts = sorted({min(t, cap) for t in base_threads if t >= 1})
            with process_affinity(mask):
                for threads in thread_counts:
                    trial_medians: list[float] = []
                    for _ in range(trials):
                        resp, err = run_bench_process(
                            binary,
                            input_path,
                            count=PILOT_COUNT,
                            bits=PILOT_BITS,
                            backend="cpu-avx2",
                            extra_args=["--threads", str(threads)],
                            seed=DEFAULT_COMPRESSION_SEED,
                            warmups=10,
                            reps=reps,
                            process=process,
                        )
                        if resp is None:
                            raise RuntimeError(
                                f"pilot failed ({mask_name}, threads={threads}): {err}"
                            )
                        trial_medians.append(float(np.median(resp.samples_ms)))
                    candidates.append(
                        {
                            "mask_name": mask_name,
                            "affinity_mask": hex(mask),
                            "threads": threads,
                            "trial_medians_ms": trial_medians,
                            "median_ms": float(np.median(trial_medians)),
                        }
                    )
    return candidates


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(prog=prog, description="Run AVX2 thread-placement pilot")
    parser.add_argument(
        "--platform",
        choices=PLATFORM_KINDS,
        default="laptop" if os.name == "nt" else "hub",
    )
    parser.add_argument("--p-core-mask", type=str, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)
    result = run_thread_pilot(
        root=layout.ROOT,
        platform_kind=args.platform,
        p_core_mask=args.p_core_mask,
    )
    encoded = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    return 0


if __name__ == "__main__":
    sys.exit(main())
