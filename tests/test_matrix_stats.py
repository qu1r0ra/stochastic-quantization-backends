import numpy as np
import pytest
from _bench_test_support import fake_stats

from stoquant.design import (
    build_paths,
)
from stoquant.stats import (
    BOOTSTRAP_SEED,
    bootstrap_speedup_ci,
    boundary_inversion,
    compare_case_group,
    classify_crossover,
    compare_speedup,
    compute_case_statistics,
    compute_stage_medians,
    direction_supported,
)


def test_speedup_verdicts_use_trial_median_ranges():
    cpu = compute_case_statistics([[10.0, 10.0], [11.0, 11.0]])
    fast = compute_case_statistics([[1.0, 1.0], [1.1, 1.1]])
    slow = compute_case_statistics([[20.0, 20.0], [22.0, 22.0]])
    overlap = compute_case_statistics([[9.0, 9.0], [12.0, 12.0]])

    assert compare_speedup(cpu, fast, "speedup_vs_cpu")["verdict"] == "faster"
    assert compare_speedup(cpu, slow, "speedup_vs_cpu")["verdict"] == "slower"
    result = compare_speedup(cpu, overlap, "speedup_vs_cpu")
    assert result["verdict"] == "inconclusive"
    assert result["speedup_low"] < 1.0 < result["speedup_high"]
    assert cpu["spread_ratio"] == pytest.approx(1.1)


def test_spread_is_a_diagnostic_without_a_veto():
    medians = [1.0] * 23 + [3.0]
    stats = compute_case_statistics([[m] for m in medians])
    assert stats["spread_ratio"] == pytest.approx(3.0)
    assert stats["trial_median_min_ms"] == 1.0
    assert stats["trial_median_max_ms"] == 3.0
    for retired in ("stable", "unstable_rev2", "spread_p90_p10"):
        assert retired not in stats


def test_verdict_boundaries_are_strict_and_invalid_medians_are_inconclusive():
    baseline = compute_case_statistics([[2.0], [3.0]])
    # Equal trial medians -> ratio 1.0 -> CI [1.0, 1.0] -> inconclusive.
    equal = compute_case_statistics([[2.0], [3.0]])
    assert compare_speedup(baseline, equal, "speedup")["verdict"] == "inconclusive"

    # Mixed trial ratios straddling 1.0 -> CI spans 1.0 -> inconclusive.
    mixed_base = compute_case_statistics([[1.0], [2.0], [1.0], [2.0]])
    mixed_cand = compute_case_statistics([[2.0], [1.0], [2.0], [1.0]])
    assert compare_speedup(mixed_base, mixed_cand, "speedup")["verdict"] == "inconclusive"

    for invalid in (0.0, float("nan")):
        measured = compute_case_statistics([[invalid], [1.0]])
        comparison = compare_speedup(baseline, measured, "speedup")
        assert comparison["verdict"] == "inconclusive"
        assert comparison["speedup"] is None
        assert comparison["speedup_ci_low"] is None


def test_direction_claim_ignores_trial_spread():
    cpu = compute_case_statistics([[10.0], [10.2], [10.1], [10.3]])
    # Always faster than the comparator, though its trial medians spread 2x.
    noisy = compute_case_statistics([[1.0], [2.0], [1.0], [2.0]])
    comparison = compare_speedup(cpu, noisy, "speedup_vs_cpu")
    assert comparison["verdict"] == "faster"
    assert direction_supported({"verdict": "faster", "boundary_inversion": False})
    assert not direction_supported({"verdict": "faster", "boundary_inversion": True})
    assert not direction_supported({"verdict": "inconclusive", "boundary_inversion": False})


def test_bootstrap_ci_is_deterministic_and_brackets_the_point_estimate():
    cpu = [10.0, 10.4, 9.8, 10.1, 10.3, 9.9]
    cuda = [2.0, 2.2, 1.9, 2.1, 2.05, 1.95]
    first = bootstrap_speedup_ci(cpu, cuda)
    assert first == bootstrap_speedup_ci(cpu, cuda)
    low, high = first
    assert low < 10.05 / 2.025 < high
    assert bootstrap_speedup_ci(cpu, cuda, seed=BOOTSTRAP_SEED + 1) != first

    comparison = compare_speedup(
        compute_case_statistics([[m] for m in cpu]),
        compute_case_statistics([[m] for m in cuda]),
        "speedup_vs_cpu",
    )
    assert (comparison["speedup_ci_low"], comparison["speedup_ci_high"]) == first


def test_boundary_inversion_covers_every_resident_path():
    assert boundary_inversion({"resident": 1.0, "host-origin": 2.0}) is False
    assert boundary_inversion({"resident": 3.0, "host-origin": 2.0}) is True
    assert boundary_inversion({"resident": 1.0, "gpu-origin": 2.5, "host-origin": 2.0}) is True
    assert boundary_inversion({"resident": 1.0}) is False


def test_boundary_inversion_nests_gpu_origin_between_resident_and_host_origin():
    assert boundary_inversion({"resident": 1.0, "gpu-origin": 1.5, "host-origin": 2.0}) is False
    assert boundary_inversion({"resident": 2.0, "gpu-origin": 1.5, "host-origin": 3.0}) is True
    assert boundary_inversion({"resident": 1.0, "gpu-origin": 2.5, "host-origin": 2.0}) is True
    # Each transfer policy is checked on its own group.
    medians = {
        "resident": 1.0,
        "host-origin": 3.0,
        "gpu-origin": 2.0,
        "host-origin-pinned": 1.8,
        "gpu-origin-pinned": 1.5,
    }
    assert boundary_inversion(medians) is False
    assert boundary_inversion(medians, "pinned") is False
    medians["gpu-origin-pinned"] = 0.5
    assert boundary_inversion(medians) is False
    assert boundary_inversion(medians, "pinned") is True


def test_boundary_inversion_vetoes_a_selected_partner_without_a_median():
    assert (
        boundary_inversion(
            {"resident": 1.0, "host-origin": 2.0},
            selected_keys={"resident", "gpu-origin", "host-origin"},
        )
        is True
    )


def test_boundary_inversion_vetoes_a_selected_host_path_without_a_median():
    assert (
        boundary_inversion(
            {"resident": 1.0},
            selected_keys={"resident", "host-origin"},
        )
        is True
    )


def test_case_group_uses_policy_matched_baselines_and_groups():
    paths = build_paths(["cpu", "cpu-avx2", "cuda"], ["gpu-origin"], ["pageable", "pinned"])
    medians = {
        "cpu-comparator": 20.0,
        "cpu-avx2-optimized": 10.0,
        "cpu-avx2-unordered": 9.8,
        "cpu-avx2-gpu-origin": 12.0,
        "cpu-avx2-gpu-origin-pinned": 11.0,
        "cuda-resident": 1.0,
        "cuda-resident-unordered": 0.95,
        "cuda-host-origin": 4.0,
        "cuda-host-origin-pinned": 3.0,
        "cuda-gpu-origin": 2.0,
        # Faster than resident: an inversion in the pinned group only.
        "cuda-gpu-origin-pinned": 0.5,
    }
    cases = [{"statistics": fake_stats(medians[path.label])} for path in paths]
    compare_case_group(cases, paths)
    stats = {path.label: case["statistics"] for path, case in zip(paths, cases, strict=True)}

    assert stats["cpu-comparator"]["verdict"] == "comparator"
    assert stats["cuda-host-origin"]["baseline"] == "cpu-avx2-optimized"
    assert stats["cpu-avx2-gpu-origin"]["baseline"] == "cpu-avx2-optimized"
    assert stats["cuda-gpu-origin"]["baseline"] == "cpu-avx2-gpu-origin"
    assert stats["cuda-gpu-origin-pinned"]["baseline"] == "cpu-avx2-gpu-origin-pinned"
    assert stats["cuda-gpu-origin"]["speedup_vs_cpu"] == pytest.approx(6.0)
    assert stats["cpu-avx2-gpu-origin"]["verdict"] == "slower"
    assert stats["cpu-avx2-gpu-origin"]["boundary_inversion"] is False

    for label in ("cuda-resident", "cuda-host-origin", "cuda-gpu-origin"):
        assert stats[label]["boundary_inversion"] is False
        assert stats[label]["direction_supported"] is True
    for label in ("cuda-host-origin-pinned", "cuda-gpu-origin-pinned"):
        assert stats[label]["boundary_inversion"] is True
        assert stats[label]["direction_supported"] is False

    vs_pageable = stats["cuda-host-origin-pinned"]["vs_pageable"]
    assert vs_pageable["speedup_vs_pageable"] == pytest.approx(4.0 / 3.0)
    assert vs_pageable["verdict"] == "inconclusive"
    assert vs_pageable["boundary_inversion"] is True
    assert vs_pageable["direction_supported"] is False
    assert "vs_pageable" not in stats["cuda-host-origin"]

    vs_comparator = stats["cuda-gpu-origin"]["vs_comparator"]
    assert vs_comparator["speedup_vs_comparator"] == pytest.approx(10.0)
    assert vs_comparator["descriptive"] is True
    assert "direction_supported" not in vs_comparator


def test_cuda_claims_fail_closed_when_a_selected_veto_path_failed():
    paths = build_paths(["cpu", "cpu-avx2", "cuda"], ["gpu-origin"], ["pageable"])
    medians = {
        "cpu-comparator": 20.0,
        "cpu-avx2-optimized": 10.0,
        "cpu-avx2-unordered": 9.8,
        "cpu-avx2-gpu-origin": 12.0,
        "cuda-resident": 1.0,
        "cuda-resident-unordered": 0.95,
        "cuda-host-origin": 4.0,
        "cuda-gpu-origin": None,
    }
    cases = [
        {"statistics": None if medians[path.label] is None else fake_stats(medians[path.label])}
        for path in paths
    ]

    compare_case_group(cases, paths)
    stats = {path.label: case["statistics"] for path, case in zip(paths, cases, strict=True)}

    host_origin = stats["cuda-host-origin"]
    resident = stats["cuda-resident"]
    assert host_origin is not None
    assert resident is not None
    assert host_origin["boundary_inversion"] is True
    assert host_origin["direction_supported"] is False
    assert resident["direction_supported"] is False


def test_cpu_gpu_origin_faster_than_the_comparator_is_an_inversion():
    paths = build_paths(["cpu", "cpu-avx2", "cuda"], ["gpu-origin"], ["pageable"])
    medians = {
        "cpu-comparator": 20.0,
        "cpu-avx2-optimized": 10.0,
        "cpu-avx2-unordered": 9.8,
        "cpu-avx2-gpu-origin": 9.0,  # Faster than cpu-avx2-optimized -> inversion!
        "cuda-resident": 1.0,
        "cuda-resident-unordered": 0.95,
        "cuda-host-origin": 4.0,
        "cuda-gpu-origin": 2.0,
    }
    cases = [{"statistics": fake_stats(medians[path.label])} for path in paths]
    compare_case_group(cases, paths)
    stats = {path.label: case["statistics"] for path, case in zip(paths, cases, strict=True)}
    assert stats["cpu-avx2-gpu-origin"]["boundary_inversion"] is True
    assert stats["cuda-gpu-origin"]["boundary_inversion"] is True
    assert stats["cuda-host-origin"]["boundary_inversion"] is False


def test_inverted_pageable_twin_vetoes_the_pinning_comparison():
    paths = build_paths(["cpu", "cpu-avx2", "cuda"], ["gpu-origin"], ["pageable", "pinned"])
    medians = {
        "cpu-comparator": 20.0,
        "cpu-avx2-optimized": 10.0,
        "cpu-avx2-unordered": 9.8,
        "cpu-avx2-gpu-origin": 12.0,
        "cpu-avx2-gpu-origin-pinned": 11.0,
        "cuda-resident": 1.0,
        "cuda-resident-unordered": 0.95,
        "cuda-host-origin": 4.0,
        "cuda-host-origin-pinned": 3.0,
        # Faster than resident: an inversion in the pageable group only.
        "cuda-gpu-origin": 0.5,
        "cuda-gpu-origin-pinned": 1.5,
    }
    cases = [{"statistics": fake_stats(medians[path.label])} for path in paths]
    compare_case_group(cases, paths)
    stats = {path.label: case["statistics"] for path, case in zip(paths, cases, strict=True)}
    assert stats["cuda-gpu-origin"]["boundary_inversion"] is True
    assert stats["cuda-gpu-origin-pinned"]["boundary_inversion"] is False
    assert stats["cuda-gpu-origin-pinned"]["direction_supported"] is True
    vs_pageable = stats["cuda-gpu-origin-pinned"]["vs_pageable"]
    assert vs_pageable["boundary_inversion"] is True
    assert vs_pageable["direction_supported"] is False


def test_cuda_resident_claims_fail_closed_when_host_origin_veto_failed():
    paths = build_paths(["cpu", "cuda"], include_unordered=False)
    medians = {
        "cpu-comparator": 10.0,
        "cuda-resident": 1.0,
        "cuda-host-origin": None,
    }
    cases = [
        {"statistics": None if medians[path.label] is None else fake_stats(medians[path.label])}
        for path in paths
    ]

    compare_case_group(cases, paths)
    stats = {path.label: case["statistics"] for path, case in zip(paths, cases, strict=True)}

    result = stats["cuda-resident"]
    assert result is not None
    assert result["boundary_inversion"] is True
    assert result["direction_supported"] is False


def test_stage_medians_do_not_subtract_k1_inside_cpu_ms():
    run = {
        "samples_ms": [10.0, 12.0, 11.0],
        "k1_ms": [3.0, 3.0, 4.0],
        "cpu_ms": [6.0, 7.0, 6.5],
        "d2h_ms": [1.0, 2.0, 1.5],
    }
    medians = compute_stage_medians([run])
    assert medians is not None
    assert medians["k1_ms"] == 3.0
    wall = np.array(run["samples_ms"])
    expected = np.median(wall - (np.array(run["d2h_ms"]) + np.array(run["cpu_ms"])))
    assert medians["other_ms"] == pytest.approx(expected)


def test_stage_medians_subtract_k1_without_cpu_ms():
    run = {"samples_ms": [10.0, 12.0], "k1_ms": [3.0, 4.0], "d2h_ms": [1.0, 2.0]}
    medians = compute_stage_medians([run])
    assert medians is not None
    assert medians["other_ms"] == pytest.approx(np.median([6.0, 6.0]))


def test_crossover_faster_only_with_gaps_is_non_monotone():
    result = classify_crossover([(1024, "faster"), (2048, "inconclusive"), (4096, "faster")])
    assert result["status"] == "non_monotone"
