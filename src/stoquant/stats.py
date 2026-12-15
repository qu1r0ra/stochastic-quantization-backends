"""Statistics, paired-ratio bootstrap CI, C2/C3 verdicts, crossover, and replication."""

from __future__ import annotations

import itertools
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from stoquant.design import (
    AVX2_COMPARATOR,
    AVX2_GPU_ORIGIN,
    AVX2_UNORDERED,
    COMPARATOR,
    CUDA_GPU_ORIGIN,
    CUDA_HOST_ORIGIN,
    CUDA_RESIDENT,
    CUDA_RESIDENT_UNORDERED,
    BenchPath,
)

# kernel_ms is intentionally excluded from STAGE_KEYS so other_ms never double-counts K1..K3.
STAGE_KEYS = ("k1_ms", "k2_ms", "k3_ms", "h2d_ms", "d2h_ms", "cpu_ms")

SPREAD_THRESHOLD = 1.25
STABILITY_THRESHOLD = 1.25
STABILITY_PERCENTILES = (10, 90)
QUANTILE_METHOD = "linear"
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 31
BOOTSTRAP_LEVEL = 0.95
C2_NEGLIGIBLE_LOW = 0.95
C2_NEGLIGIBLE_HIGH = 1.05
MAGNITUDE_DRIFT_THRESHOLD = 1.10

BASELINE_RULE = (
    "cpu-avx2-optimized is the primary baseline for cuda-resident, cuda-host-origin, "
    "cuda-host-origin-pinned, and the secondary AVX2 GPU-origin paths; "
    "cpu-avx2-gpu-origin is the baseline for cuda-gpu-origin; "
    "cpu-avx2-gpu-origin-pinned is the baseline for cuda-gpu-origin-pinned. "
    "Pinned paths add vs_pageable against their pageable twin. "
    "Ratios against cpu-comparator are descriptive only."
)
VERDICT_RULE = (
    "paired trial ratios r_t = baseline_t / candidate_t; point = exp(mean(log(r_t))); "
    "verdict is 'faster' when 95% bootstrap CI lower bound > 1 and no boundary inversion, "
    "'slower' when 95% CI upper bound < 1 and no boundary inversion, and 'inconclusive' otherwise"
)
C2_VERDICT_RULE = (
    "paired trial ratios overhead_t = fixed_t / unordered_t; point = exp(mean(log(overhead_t))); "
    "'negligible' when whole 95% CI lies within [0.95, 1.05], 'overhead' when not negligible "
    "and CI lower bound > 1, 'speedup' when not negligible and CI upper bound < 1, "
    "and 'inconclusive' otherwise"
)
DIRECTION_RULE = (
    "direction_supported: verdict is 'faster' or 'slower' and boundary_inversion is false"
)
MAGNITUDE_RULE = (
    "magnitude_supported: direction_supported and both the candidate and the baseline have "
    f"spread_p90_p10 <= {STABILITY_THRESHOLD} (90th over 10th percentile of trial medians, "
    f"numpy method '{QUANTILE_METHOD}')"
)
CLAIM_RULE_REV2 = (
    "claim_supported_rev2: verdict is not 'inconclusive', boundary_inversion is false, and "
    f"both the candidate and the baseline have spread_ratio <= {SPREAD_THRESHOLD} "
    "(maximum over minimum trial median)"
)
BOOTSTRAP_RULE = (
    f"{BOOTSTRAP_LEVEL:.0%} percentile bootstrap: resample paired trial indices with "
    f"replacement {BOOTSTRAP_RESAMPLES} times from numpy.random.default_rng({BOOTSTRAP_SEED}) "
    f"reset per comparison; compute exp(mean(log(r_t*))) per resample and percentiles via "
    f"numpy.percentile(..., method='{QUANTILE_METHOD}')"
)


def compute_statistics(samples_ms: Sequence[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=np.float64)
    if len(arr) == 0:
        return {}
    q25 = float(np.percentile(arr, 25, method=QUANTILE_METHOD))
    q75 = float(np.percentile(arr, 75, method=QUANTILE_METHOD))
    return {
        "median_ms": float(np.median(arr)),
        "iqr_ms": float(q75 - q25),
        "q25_ms": q25,
        "q75_ms": q75,
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
        "mean_ms": float(np.mean(arr)),
        "std_ms": float(np.std(arr)),
    }


def compute_case_statistics(trial_samples: Sequence[Sequence[float]]) -> dict[str, Any]:
    """Pooled statistics plus per-trial medians and across-trial median."""
    pooled = [sample for samples in trial_samples for sample in samples]
    stats: dict[str, Any] = compute_statistics(pooled)
    trial_medians = [float(np.median(np.asarray(s, dtype=np.float64))) for s in trial_samples]
    low = min(trial_medians)
    high = max(trial_medians)
    p_low, p_high = np.percentile(
        np.asarray(trial_medians, dtype=np.float64), STABILITY_PERCENTILES, method=QUANTILE_METHOD
    )
    stats["trial_medians_ms"] = trial_medians
    stats["across_trial_median_ms"] = float(np.median(np.asarray(trial_medians, dtype=np.float64)))
    stats["trial_median_min_ms"] = low
    stats["trial_median_max_ms"] = high
    stats["spread_ratio"] = high / low if low > 0 else float("inf")
    stats["unstable_rev2"] = stats["spread_ratio"] > SPREAD_THRESHOLD
    stats["spread_p90_p10"] = float(p_high / p_low) if p_low > 0 else float("inf")
    stats["stable"] = stats["spread_p90_p10"] <= STABILITY_THRESHOLD
    return stats


def _valid_positive_sequence(values: Sequence[Any]) -> np.ndarray | None:
    if not isinstance(values, Sequence) or not values:
        return None
    for value in values:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        if not math.isfinite(value) or value <= 0.0:
            return None
    return np.asarray(values, dtype=np.float64)


def paired_ratio_bootstrap(
    numerator_trials: Sequence[float],
    denominator_trials: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> tuple[float | None, float | None, float | None]:
    """Paired geometric mean exp(mean(log(num_t / den_t))) and percentile bootstrap CI."""
    num = _valid_positive_sequence(numerator_trials)
    den = _valid_positive_sequence(denominator_trials)
    if num is None or den is None or len(num) != len(den):
        return None, None, None
    log_ratios = np.log(num / den)
    point = float(np.exp(np.mean(log_ratios)))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(log_ratios), size=(resamples, len(log_ratios)))
    boot = np.exp(np.mean(log_ratios[indices], axis=1))
    tail = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(boot, (tail, 100.0 - tail), method=QUANTILE_METHOD)
    return point, float(low), float(high)


def bootstrap_speedup_ci(
    baseline_medians: Sequence[float],
    candidate_medians: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> tuple[float, float]:
    """Paired geometric-mean bootstrap interval of baseline_t / candidate_t."""
    _, low, high = paired_ratio_bootstrap(
        baseline_medians, candidate_medians, resamples=resamples, seed=seed, level=level
    )
    if low is None or high is None:
        return float("nan"), float("nan")
    return low, high


def compare_speedup(
    baseline: Mapping[str, Any], candidate: Mapping[str, Any], point_key: str
) -> dict[str, Any]:
    """Paired geometric-mean speedup and 95% bootstrap CI with C3 verdict."""
    baseline_trials = baseline.get("trial_medians_ms", ())
    candidate_trials = candidate.get("trial_medians_ms", ())
    point, ci_low, ci_high = paired_ratio_bootstrap(baseline_trials, candidate_trials)
    if point is None or ci_low is None or ci_high is None:
        return {
            point_key: None,
            "speedup_low": None,
            "speedup_high": None,
            "speedup_ci_low": None,
            "speedup_ci_high": None,
            "verdict": "inconclusive",
        }
    low = float(min(baseline_trials)) / float(max(candidate_trials))
    high = float(max(baseline_trials)) / float(min(candidate_trials))
    if ci_low > 1.0:
        verdict = "faster"
    elif ci_high < 1.0:
        verdict = "slower"
    else:
        verdict = "inconclusive"
    return {
        point_key: point,
        "speedup_low": low,
        "speedup_high": high,
        "speedup_ci_low": ci_low,
        "speedup_ci_high": ci_high,
        "verdict": verdict,
    }


def compare_c2_overhead(
    fixed_trials: Sequence[float],
    unordered_trials: Sequence[float],
    *,
    point_key: str = "overhead_ratio",
) -> dict[str, Any]:
    """C2 identity cost: paired fixed_t / unordered_t geometric mean and 4-state verdict."""
    point, ci_low, ci_high = paired_ratio_bootstrap(fixed_trials, unordered_trials)
    if point is None or ci_low is None or ci_high is None:
        return {
            point_key: None,
            "ci_low": None,
            "ci_high": None,
            "verdict": "inconclusive",
        }
    if C2_NEGLIGIBLE_LOW <= ci_low and ci_high <= C2_NEGLIGIBLE_HIGH:
        verdict = "negligible"
    elif ci_low > 1.0:
        verdict = "overhead"
    elif ci_high < 1.0:
        verdict = "speedup"
    else:
        verdict = "inconclusive"
    return {
        point_key: point,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "verdict": verdict,
    }


def compute_k1_share_bootstrap(
    k1_fixed_trials: Sequence[float],
    k1_unordered_trials: Sequence[float],
    wall_boundary_trials: Sequence[float],
    *,
    resamples: int = BOOTSTRAP_RESAMPLES,
    seed: int = BOOTSTRAP_SEED,
    level: float = BOOTSTRAP_LEVEL,
) -> dict[str, float | None]:
    """Transfer-inclusive K1 overhead share: median and 95% CI of (k1_fixed - k1_unord) / wall."""
    if not (
        isinstance(k1_fixed_trials, Sequence)
        and isinstance(k1_unordered_trials, Sequence)
        and isinstance(wall_boundary_trials, Sequence)
    ):
        return {"median_share": None, "ci_low": None, "ci_high": None}
    n = len(wall_boundary_trials)
    if n == 0 or len(k1_fixed_trials) != n or len(k1_unordered_trials) != n:
        return {"median_share": None, "ci_low": None, "ci_high": None}
    wall = _valid_positive_sequence(wall_boundary_trials)
    if wall is None:
        return {"median_share": None, "ci_low": None, "ci_high": None}
    for seq in (k1_fixed_trials, k1_unordered_trials):
        if any(
            isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v)
            for v in seq
        ):
            return {"median_share": None, "ci_low": None, "ci_high": None}
    shares = (
        np.asarray(k1_fixed_trials, dtype=np.float64)
        - np.asarray(k1_unordered_trials, dtype=np.float64)
    ) / wall
    median_share = float(np.median(shares))
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, n, size=(resamples, n))
    boot = np.median(shares[indices], axis=1)
    tail = 100.0 * (1.0 - level) / 2.0
    low, high = np.percentile(boot, (tail, 100.0 - tail), method=QUANTILE_METHOD)
    return {"median_share": median_share, "ci_low": float(low), "ci_high": float(high)}


def claim_support(
    verdict: str, inversion: bool, baseline: Mapping[str, Any], candidate: Mapping[str, Any]
) -> dict[str, bool]:
    """Direction and stability claim flags."""
    direction = verdict in {"faster", "slower"} and not inversion
    return {
        "direction_supported": direction,
        "magnitude_supported": (
            direction and bool(baseline.get("stable")) and bool(candidate.get("stable"))
        ),
        "claim_supported_rev2": (
            direction
            and not bool(baseline.get("unstable_rev2"))
            and not bool(candidate.get("unstable_rev2"))
        ),
    }


def direction_supported(stats: Mapping[str, Any]) -> bool:
    """Read the stored rule result, recomputing only for older snapshots."""
    if "direction_supported" in stats:
        return bool(stats["direction_supported"])
    return stats.get("verdict") in ("faster", "slower") and not stats.get("boundary_inversion")


def magnitude_supported(stats: Mapping[str, Any]) -> bool | None:
    value = stats.get("magnitude_supported")
    return value if value is None or isinstance(value, bool) else bool(value)


def rev2_supported(stats: Mapping[str, Any]) -> bool:
    return bool(stats.get("claim_supported_rev2", stats.get("claim_supported")))


def baseline_label(path: BenchPath) -> str | None:
    """The policy-matched primary baseline path for this path."""
    baseline = path.baseline
    return baseline.label if baseline is not None else None


def _across_trial_median(stats: Mapping[str, Any]) -> float:
    if "across_trial_median_ms" in stats:
        return float(stats["across_trial_median_ms"])
    trials = stats.get("trial_medians_ms")
    if isinstance(trials, Sequence) and trials:
        return float(np.median(np.asarray(trials, dtype=np.float64)))
    return float(stats["median_ms"])


def compare_case_group(cases: Sequence[dict[str, Any]], paths: Sequence[BenchPath]) -> None:
    """Attach C2/C3 verdicts, inversion flags, K1 shares, and claims to one case group."""
    by_label = {path.label: case for path, case in zip(paths, cases, strict=True)}
    stats_by_label = {label: case["statistics"] for label, case in by_label.items()}
    cuda_medians = {
        path.key: _across_trial_median(stats_by_label[path.label])
        for path in paths
        if path.backend == "cuda"
        and not path.is_unordered
        and stats_by_label[path.label] is not None
    }
    comparator = stats_by_label.get(COMPARATOR.label)
    avx2 = stats_by_label.get(AVX2_COMPARATOR.label)
    avx2_unord = stats_by_label.get(AVX2_UNORDERED.label)
    cuda_res = stats_by_label.get(CUDA_RESIDENT.label)
    cuda_unord = stats_by_label.get(CUDA_RESIDENT_UNORDERED.label)

    selected_labels = {path.label for path in paths}
    avx2_inversion: dict[str, bool] = {}
    for policy in ("pageable", "pinned"):
        cpu_path = BenchPath("cpu-avx2", AVX2_GPU_ORIGIN.boundary, policy)
        candidate = stats_by_label.get(cpu_path.label)
        baseline = stats_by_label.get(AVX2_COMPARATOR.label)
        if cpu_path.label not in selected_labels:
            avx2_inversion[policy] = False
        else:
            avx2_inversion[policy] = (
                candidate is None
                or baseline is None
                or _across_trial_median(candidate) < _across_trial_median(baseline)
            )
    selected_cuda_keys = {
        path.key for path in paths if path.backend == "cuda" and not path.is_unordered
    }
    cuda_inversion = {
        "pageable": boundary_inversion(cuda_medians, selected_keys=selected_cuda_keys),
        "pinned": boundary_inversion(cuda_medians, "pinned", selected_keys=selected_cuda_keys),
    }

    def path_inversion(path: BenchPath) -> bool:
        group = "pinned" if path.policy == "pinned" else "pageable"
        if path in (COMPARATOR, AVX2_COMPARATOR) or path.is_unordered:
            return False
        if path.backend == "cpu-avx2":
            return avx2_inversion[group]
        if path.boundary == CUDA_GPU_ORIGIN.boundary:
            return cuda_inversion[group] or avx2_inversion[group]
        return cuda_inversion[group]

    for path in paths:
        stats = stats_by_label[path.label]
        if stats is None:
            continue
        if path == COMPARATOR:
            stats.update(
                {
                    "baseline": "",
                    "speedup_vs_cpu": 1.0,
                    "speedup_low": 1.0,
                    "speedup_high": 1.0,
                    "speedup_ci_low": 1.0,
                    "speedup_ci_high": 1.0,
                    "verdict": "comparator",
                    "boundary_inversion": False,
                    "direction_supported": None,
                    "magnitude_supported": None,
                    "claim_supported_rev2": None,
                }
            )
            continue
        if path.is_unordered:
            stats.update(
                {
                    "baseline": "",
                    "verdict": "unordered-reference",
                    "boundary_inversion": False,
                    "direction_supported": None,
                    "magnitude_supported": None,
                    "claim_supported_rev2": None,
                }
            )
            continue

        inversion = path_inversion(path)
        base_label = baseline_label(path)
        base_stats = stats_by_label.get(base_label) if base_label else None
        if base_stats is None and path.backend == "cuda" and comparator is not None:
            base_label = COMPARATOR.label
            base_stats = comparator
        if base_stats is None:
            continue

        stats["baseline"] = base_label
        comp = compare_speedup(base_stats, stats, "speedup_vs_cpu")
        if inversion and comp["verdict"] in {"faster", "slower"}:
            comp["raw_verdict"] = comp["verdict"]
            comp["verdict"] = "inconclusive"
        stats.update(comp)
        stats["boundary_inversion"] = inversion
        if path == AVX2_COMPARATOR:
            stats.update(
                {
                    "descriptive": True,
                    "direction_supported": None,
                    "magnitude_supported": None,
                    "claim_supported_rev2": None,
                }
            )
        else:
            stats.update(claim_support(stats["verdict"], inversion, base_stats, stats))

        if path.backend == "cuda" and comparator is not None and base_label != COMPARATOR.label:
            stats["vs_comparator"] = {
                **compare_speedup(comparator, stats, "speedup_vs_comparator"),
                "descriptive": True,
            }

        if path.policy == "pinned":
            twin_path = path.pageable_twin
            twin = stats_by_label.get(twin_path.label)
            if twin is not None:
                pair_inversion = inversion or path_inversion(twin_path)
                vs_pageable = compare_speedup(twin, stats, "speedup_vs_pageable")
                if pair_inversion and vs_pageable["verdict"] in {"faster", "slower"}:
                    vs_pageable["raw_verdict"] = vs_pageable["verdict"]
                    vs_pageable["verdict"] = "inconclusive"
                stats["vs_pageable"] = {
                    **vs_pageable,
                    "boundary_inversion": pair_inversion,
                    **claim_support(vs_pageable["verdict"], pair_inversion, twin, stats),
                }

    # C2 identity cost: fixed-order vs unordered (end-to-end and K1 stage).
    if avx2 is not None and avx2_unord is not None:
        c2_cpu: dict[str, Any] = {
            "end_to_end": compare_c2_overhead(
                avx2.get("trial_medians_ms", ()),
                avx2_unord.get("trial_medians_ms", ()),
            ),
        }
        if "trial_k1_medians_ms" in avx2 and "trial_k1_medians_ms" in avx2_unord:
            c2_cpu["k1"] = compare_c2_overhead(
                avx2["trial_k1_medians_ms"], avx2_unord["trial_k1_medians_ms"]
            )
        avx2["c2_identity_cost"] = c2_cpu

    if cuda_res is not None and cuda_unord is not None:
        c2_cuda: dict[str, Any] = {
            "end_to_end": compare_c2_overhead(
                cuda_res.get("trial_medians_ms", ()),
                cuda_unord.get("trial_medians_ms", ()),
            ),
        }
        if "trial_k1_medians_ms" in cuda_res and "trial_k1_medians_ms" in cuda_unord:
            c2_cuda["k1"] = compare_c2_overhead(
                cuda_res["trial_k1_medians_ms"], cuda_unord["trial_k1_medians_ms"]
            )
        cuda_res["c2_identity_cost"] = c2_cuda

    # Transfer-inclusive K1 overhead share of total boundary wall time.
    for path in paths:
        stats = stats_by_label[path.label]
        if stats is None or path.policy == "none":
            continue
        if path.backend == "cuda" and cuda_res is not None and cuda_unord is not None:
            if "trial_k1_medians_ms" in cuda_res and "trial_k1_medians_ms" in cuda_unord:
                stats["k1_overhead_share"] = compute_k1_share_bootstrap(
                    cuda_res["trial_k1_medians_ms"],
                    cuda_unord["trial_k1_medians_ms"],
                    stats.get("trial_medians_ms", ()),
                )
        elif (
            path.backend == "cpu-avx2"
            and avx2 is not None
            and avx2_unord is not None
            and "trial_k1_medians_ms" in avx2
            and "trial_k1_medians_ms" in avx2_unord
        ):
            stats["k1_overhead_share"] = compute_k1_share_bootstrap(
                avx2["trial_k1_medians_ms"],
                avx2_unord["trial_k1_medians_ms"],
                stats.get("trial_medians_ms", ()),
            )


def boundary_inversion(
    medians: dict[str, float],
    policy: str = "pageable",
    *,
    selected_keys: set[str] | None = None,
) -> bool:
    """CUDA boundaries nest by the work they add; a path must not beat one it contains.

    Keys are deterministic CUDA path keys; policy picks one transfer policy. Selected
    paths with missing medians veto dependent claims, while omitted paths do not.
    """
    selected = medians.keys() if selected_keys is None else selected_keys
    for boundary in (CUDA_HOST_ORIGIN.boundary, CUDA_GPU_ORIGIN.boundary):
        path = BenchPath("cuda", boundary, policy)
        if path.key not in selected:
            continue
        candidate = medians.get(path.key)
        if candidate is None:
            return True
        for nested in path.nested_paths:
            if nested.key not in selected:
                continue
            nested_median = medians.get(nested.key)
            if nested_median is None or candidate < nested_median:
                return True
    return False


def compute_stage_medians(runs: Sequence[Mapping[str, Any]]) -> dict[str, float] | None:
    """Median of each timed stage and of the untimed remainder of each repetition.

    Excludes kernel_ms from STAGE_KEYS and other_ms so K1..K3 are never double-counted.
    """
    keys = [k for k in STAGE_KEYS if all(k in run for run in runs)]
    if not runs or not keys:
        return None
    medians = {
        key: float(
            np.median(np.concatenate([np.asarray(run[key], dtype=np.float64) for run in runs]))
        )
        for key in keys
    }
    wall = np.concatenate([np.asarray(run["samples_ms"], dtype=np.float64) for run in runs])
    staged = sum(
        np.concatenate([np.asarray(run[key], dtype=np.float64) for run in runs]) for key in keys
    )
    medians["other_ms"] = float(np.median(wall - staged))
    if all("kernel_ms" in run for run in runs):
        medians["kernel_ms"] = float(
            np.median(
                np.concatenate([np.asarray(run["kernel_ms"], dtype=np.float64) for run in runs])
            )
        )
    return medians


def compute_trial_stage_medians(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Per-trial stage medians (22-element arrays) and across-trial scalar medians."""
    result: dict[str, Any] = {}
    if runs and all("k1_ms" in run for run in runs):
        trial_k1 = [float(np.median(np.asarray(run["k1_ms"], dtype=np.float64))) for run in runs]
        result["trial_k1_medians_ms"] = trial_k1
        result["k1_median_ms"] = float(np.median(np.asarray(trial_k1, dtype=np.float64)))
    if runs and all("kernel_ms" in run for run in runs):
        trial_kernel = [
            float(np.median(np.asarray(run["kernel_ms"], dtype=np.float64))) for run in runs
        ]
        result["trial_kernel_medians_ms"] = trial_kernel
        result["kernel_median_ms"] = float(np.median(np.asarray(trial_kernel, dtype=np.float64)))
    return result


def classify_crossover(size_verdicts: Sequence[tuple[int, str]]) -> dict[str, Any]:
    """Pre-registered 5-branch crossover rule for dense and sparse 17-size grids.

    Treats 'unstable' and 'inconclusive' as unresolved.
    """
    ordered = sorted(size_verdicts, key=lambda item: item[0])
    if not ordered:
        return {"status": "unresolved", "label": "unresolved (no supported direction)"}
    slower_sizes = [size for size, v in ordered if v == "slower"]
    faster_sizes = [size for size, v in ordered if v == "faster"]
    if not slower_sizes and not faster_sizes:
        return {"status": "unresolved", "label": "unresolved (no supported direction)"}
    if not slower_sizes and faster_sizes:
        smallest_faster = min(faster_sizes)
        all_faster_above = all(v == "faster" for size, v in ordered if size >= smallest_faster)
        if all_faster_above:
            if smallest_faster == ordered[0][0]:
                return {
                    "status": "below_min",
                    "smallest_faster": smallest_faster,
                    "label": f"below {smallest_faster}",
                }
            return {
                "status": "below_threshold",
                "smallest_faster": smallest_faster,
                "label": f"below {smallest_faster} (smaller sizes unresolved)",
            }
    if not faster_sizes and slower_sizes:
        largest_slower = max(slower_sizes)
        if largest_slower == ordered[-1][0]:
            return {
                "status": "above_max",
                "largest_slower": largest_slower,
                "label": f"above {largest_slower}",
            }
        return {
            "status": "above_threshold",
            "largest_slower": largest_slower,
            "label": f"above {largest_slower} (larger sizes unresolved)",
        }
    largest_slower = max(slower_sizes)
    smallest_faster = min(faster_sizes)
    all_faster_above = all(v == "faster" for size, v in ordered if size >= smallest_faster)
    if largest_slower < smallest_faster and all_faster_above:
        return {
            "status": "bracketed",
            "interval": [largest_slower, smallest_faster],
            "label": f"[{largest_slower}, {smallest_faster}]",
        }
    transitions = [
        {"from_size": s1, "to_size": s2, "from_verdict": v1, "to_verdict": v2}
        for (s1, v1), (s2, v2) in itertools.pairwise(ordered)
        if v1 != v2
    ]
    return {
        "status": "non_monotone",
        "transitions": transitions,
        "label": "non-monotone transitions",
    }


def _drifted(v1: float | None, v2: float | None) -> bool:
    if (
        v1 is None
        or v2 is None
        or not math.isfinite(v1)
        or not math.isfinite(v2)
        or v1 <= 0.0
        or v2 <= 0.0
    ):
        return False
    return max(v1, v2) / min(v1, v2) > MAGNITUDE_DRIFT_THRESHOLD


def compare_replicated_runs(
    run1_verdict: str,
    run2_verdict: str,
    *,
    run1_ratio: float | None,
    run2_ratio: float | None,
    run1_candidate_median_ms: float | None,
    run2_candidate_median_ms: float | None,
    run1_baseline_median_ms: float | None,
    run2_baseline_median_ms: float | None,
) -> dict[str, Any]:
    """Two-run replication check: agreement verdict and >10% magnitude-drift flag."""
    replicated_verdict = run1_verdict if run1_verdict == run2_verdict else "unstable"
    magnitude_drift = (
        _drifted(run1_ratio, run2_ratio)
        or _drifted(run1_candidate_median_ms, run2_candidate_median_ms)
        or _drifted(run1_baseline_median_ms, run2_baseline_median_ms)
    )
    return {
        "verdict": replicated_verdict,
        "run1_verdict": run1_verdict,
        "run2_verdict": run2_verdict,
        "run1_ratio": run1_ratio,
        "run2_ratio": run2_ratio,
        "magnitude_drift": magnitude_drift,
    }
