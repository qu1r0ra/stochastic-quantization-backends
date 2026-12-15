"""Experimental design: bench paths, path sets, Williams rows, trial and case ordering."""

from __future__ import annotations

import itertools
import os
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

DEFAULT_COUNTS = tuple(1 << exponent for exponent in range(10, 27))
DEFAULT_BITS = (4, 8)


@dataclass(frozen=True)
class SweepProfile:
    """Named matrix settings applied by the command-line interface."""

    name: str
    counts: tuple[int, ...]
    bit_widths: tuple[int, ...]


PILOT_PROFILE = SweepProfile(
    name="pilot",
    counts=(1 << 10, 1 << 14, 1 << 20, 1 << 26),
    bit_widths=DEFAULT_BITS,
)

# Compact nine-size grid: powers of two from 2^10 to 2^14, then every second power
# to 2^22, so the small-size crossover is bracketed by adjacent measured sizes.
COURSE_PROFILE = SweepProfile(
    name="course",
    counts=tuple(1 << exponent for exponent in (10, 11, 12, 13, 14, 16, 18, 20, 22)),
    bit_widths=DEFAULT_BITS,
)

DEFAULT_CASE_ORDER_SEED = 612

# Eleven publication paths require a Williams design of 22 balanced orders.
DEFAULT_TRIALS = 22
EXTENSION_BOUNDARIES = ("gpu-origin",)
PUBLICATION_BOUNDARIES = EXTENSION_BOUNDARIES
TRANSFER_POLICIES = ("pageable", "pinned")
# All orderings stay affordable up to four paths; beyond that a Williams design
# balances position and immediate predecessor in n (even) or 2n (odd) rows.
MAX_PERMUTATION_PATHS = 4
HOST_BOUNDARIES = ("comparator", "optimized", "unordered")
MAX_CPU_THREADS = 256  # native SQ_MAX_CPU_THREADS
K1_VARIANTS = ("reference", "optimized", "unordered")
DEFAULT_K1 = "optimized"


@dataclass(frozen=True)
class BenchPath:
    """One timed path: a backend, its timing boundary, and its host transfer policy.

    Resident paths move no host data, so their policy is "none"; transfer boundaries
    carry "pageable" or "pinned". Unordered C2 paths are benchmark-only.
    """

    backend: str
    boundary: str
    policy: str
    k1_override: str | None = None

    @property
    def key(self) -> str:
        if self.k1_override == "unordered":
            return f"{self.boundary}-unordered"
        return f"{self.boundary}-pinned" if self.policy == "pinned" else self.boundary

    @property
    def label(self) -> str:
        if self.backend == "cpu-avx2-unordered":
            return "cpu-avx2-unordered"
        return f"{self.backend}-{self.key}"

    @property
    def is_unordered(self) -> bool:
        return self.backend == "cpu-avx2-unordered" or self.k1_override == "unordered"

    @property
    def is_avx2(self) -> bool:
        return self.backend in {"cpu-avx2", "cpu-avx2-unordered"}

    def effective_k1(self, default_k1: str) -> str:
        return self.k1_override if self.k1_override is not None else default_k1

    def build_extra_args(self, threads: int | None = None) -> list[str]:
        args = [] if self.boundary in HOST_BOUNDARIES else ["--boundary", self.boundary]
        if self.policy == "pinned":
            args += ["--transfer-policy", "pinned"]
        if self.is_avx2:
            if threads is not None:
                args += ["--threads", str(threads)]
            elif os.name != "nt":
                # The Linux binary defaults to the online CPU count, not the inherited
                # affinity; pass the pinned count so the team matches the Windows rule.
                args += ["--threads", str(min(len(os.sched_getaffinity(0)), MAX_CPU_THREADS))]
        return args

    @property
    def extra_args(self) -> list[str]:
        return self.build_extra_args(threads=None)

    @property
    def baseline(self) -> BenchPath | None:
        """The policy-matched primary baseline path for claims against this path."""
        if self == COMPARATOR or self.is_unordered:
            return None
        if self == AVX2_COMPARATOR:
            return COMPARATOR
        if self.backend == "cpu-avx2" and self.boundary == "gpu-origin":
            return AVX2_COMPARATOR
        if self.backend == "cuda" and self.boundary == "gpu-origin":
            return BenchPath("cpu-avx2", "gpu-origin", self.policy)
        if self.backend == "cuda":
            return AVX2_COMPARATOR
        return COMPARATOR

    @property
    def pageable_twin(self) -> BenchPath:
        return BenchPath(self.backend, self.boundary, "pageable", self.k1_override)

    @property
    def nested_paths(self) -> tuple[BenchPath, ...]:
        """Paths whose measured work is contained in this path's work."""
        if self.backend == "cpu-avx2" and self.boundary == AVX2_GPU_ORIGIN.boundary:
            return (AVX2_COMPARATOR,)
        if self.backend == "cuda" and self.boundary == CUDA_GPU_ORIGIN.boundary:
            return (CUDA_RESIDENT,)
        if self.backend == "cuda" and self.boundary == CUDA_HOST_ORIGIN.boundary:
            return (
                CUDA_RESIDENT,
                BenchPath("cuda", CUDA_GPU_ORIGIN.boundary, self.policy),
            )
        return ()


COMPARATOR = BenchPath("cpu", "comparator", "none")
AVX2_COMPARATOR = BenchPath("cpu-avx2", "optimized", "none")
AVX2_UNORDERED = BenchPath("cpu-avx2-unordered", "unordered", "none")
AVX2_GPU_ORIGIN = BenchPath("cpu-avx2", "gpu-origin", "pageable")
AVX2_GPU_ORIGIN_PINNED = BenchPath("cpu-avx2", "gpu-origin", "pinned")
CUDA_RESIDENT = BenchPath("cuda", "resident", "none")
CUDA_RESIDENT_UNORDERED = BenchPath("cuda", "resident", "none", k1_override="unordered")
CUDA_HOST_ORIGIN = BenchPath("cuda", "host-origin", "pageable")
CUDA_HOST_ORIGIN_PINNED = BenchPath("cuda", "host-origin", "pinned")
CUDA_GPU_ORIGIN = BenchPath("cuda", "gpu-origin", "pageable")
CUDA_GPU_ORIGIN_PINNED = BenchPath("cuda", "gpu-origin", "pinned")

REPORT_PATHS = (
    COMPARATOR,
    AVX2_COMPARATOR,
    CUDA_RESIDENT,
    CUDA_HOST_ORIGIN,
)
PUBLICATION_PATHS = (
    COMPARATOR,
    AVX2_COMPARATOR,
    AVX2_UNORDERED,
    AVX2_GPU_ORIGIN,
    AVX2_GPU_ORIGIN_PINNED,
    CUDA_RESIDENT,
    CUDA_RESIDENT_UNORDERED,
    CUDA_HOST_ORIGIN,
    CUDA_HOST_ORIGIN_PINNED,
    CUDA_GPU_ORIGIN,
    CUDA_GPU_ORIGIN_PINNED,
)
REPORT_LABELS = (
    "Scalar C (reference)",
    "AVX2 optimized",
    "CUDA resident",
    "CUDA host-origin",
)
PUBLICATION_LABELS = (
    "Scalar C (reference)",
    "AVX2 optimized",
    "AVX2 unordered",
    "AVX2 GPU-origin pageable",
    "AVX2 GPU-origin pinned",
    "CUDA resident",
    "CUDA resident unordered",
    "CUDA host-origin pageable",
    "CUDA host-origin pinned",
    "CUDA GPU-origin pageable",
    "CUDA GPU-origin pinned",
)
PINNED_PAIRS = (
    (CUDA_HOST_ORIGIN, CUDA_HOST_ORIGIN_PINNED),
    (AVX2_GPU_ORIGIN, AVX2_GPU_ORIGIN_PINNED),
    (CUDA_GPU_ORIGIN, CUDA_GPU_ORIGIN_PINNED),
)


def resolve_path_selection(
    backends: Sequence[str],
    boundaries: Sequence[str] | None,
    transfer_policies: Sequence[str] | None,
) -> tuple[list[str], list[str]]:
    """Fill unset boundaries and policies: the publication matrix when CUDA is selected."""
    publication = "cuda" in backends
    resolved_boundaries: list[str] = (
        list(boundaries)
        if boundaries is not None
        else list(PUBLICATION_BOUNDARIES)
        if publication
        else []
    )
    resolved_policies: list[str] = (
        list(transfer_policies)
        if transfer_policies is not None
        else list(TRANSFER_POLICIES)
        if publication
        else ["pageable"]
    )
    return resolved_boundaries, resolved_policies


def build_paths(
    backends: Sequence[str],
    boundaries: Sequence[str] = (),
    transfer_policies: Sequence[str] = ("pageable",),
    *,
    include_unordered: bool = True,
) -> list[BenchPath]:
    """Selected benchmark paths in a fixed canonical order."""
    unknown = sorted(set(boundaries) - set(EXTENSION_BOUNDARIES))
    if unknown:
        raise ValueError(f"unknown extension boundaries: {unknown}")
    unknown = sorted(set(transfer_policies) - set(TRANSFER_POLICIES))
    if unknown:
        raise ValueError(f"unknown transfer policies: {unknown}")
    if "pageable" not in transfer_policies:
        raise ValueError("pinned paths are compared with their pageable twins; include 'pageable'")
    extended = bool(boundaries) or "pinned" in transfer_policies
    if extended and "cuda" not in backends:
        raise ValueError("the publication extension needs the 'cuda' backend")
    policies = [policy for policy in TRANSFER_POLICIES if policy in transfer_policies]

    paths: list[BenchPath] = [COMPARATOR]
    if "cpu-avx2" in backends:
        paths.append(AVX2_COMPARATOR)
        if include_unordered or "cpu-avx2-unordered" in backends:
            paths.append(AVX2_UNORDERED)
        if "gpu-origin" in boundaries:
            for policy in policies:
                paths.append(BenchPath("cpu-avx2", "gpu-origin", policy))
    elif "cpu-avx2-unordered" in backends:
        paths.append(AVX2_UNORDERED)
    if "cuda" in backends:
        paths.append(CUDA_RESIDENT)
        if include_unordered:
            paths.append(CUDA_RESIDENT_UNORDERED)
        paths.append(CUDA_HOST_ORIGIN)
        if "pinned" in policies:
            paths.append(CUDA_HOST_ORIGIN_PINNED)
        if "gpu-origin" in boundaries:
            for policy in policies:
                paths.append(BenchPath("cuda", "gpu-origin", policy))
    return paths


def trial_design(path_count: int) -> str:
    return "all-permutations" if path_count <= MAX_PERMUTATION_PATHS else "williams"


def williams_rows(n: int) -> list[list[int]]:
    """Williams balanced Latin square: each path once per position and after every other."""
    first = [0]
    low, high = 1, n - 1
    while len(first) < n:
        first.append(low)
        low += 1
        if len(first) < n:
            first.append(high)
            high -= 1
    rows = [[(x + i) % n for x in first] for i in range(n)]
    if n % 2 == 1:
        rows += [list(reversed(row)) for row in rows]
    return rows


def case_order(keys: Sequence[Any], bit_widths: Sequence[int], seed: int) -> list[tuple[Any, int]]:
    """Every (input, bits) case in a seeded random order; dense inputs are keyed by count."""
    cases = [(key, bits) for key in keys for bits in bit_widths]
    permutation = np.random.default_rng(seed).permutation(len(cases))
    return [cases[i] for i in permutation]


def trial_orders(paths: Sequence[Any], trials: int) -> list[list[int]]:
    """Trial path orders for the design that fits the number of paths.

    Up to four paths, cycle through every ordering in a fixed lexicographic sequence.
    Beyond that, repeat the Williams rows; trials must be a whole number of designs.
    """
    if trial_design(len(paths)) == "all-permutations":
        perms = [list(p) for p in itertools.permutations(range(len(paths)))]
        return [perms[t % len(perms)] for t in range(trials)]
    rows = williams_rows(len(paths))
    if trials % len(rows) != 0:
        raise ValueError(
            f"{len(paths)} paths use a Williams design of {len(rows)} orders; "
            f"trials must be a multiple of {len(rows)}, not {trials}"
        )
    return [rows[t % len(rows)] for t in range(trials)]
