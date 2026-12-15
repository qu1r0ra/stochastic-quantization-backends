"""Unit and integration tests for the study experiment pipeline."""

from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from stoquant import layout
from stoquant.correctness import compare_unordered_digest
from stoquant.design import (
    AVX2_COMPARATOR,
    AVX2_GPU_ORIGIN,
    AVX2_GPU_ORIGIN_PINNED,
    AVX2_UNORDERED,
    COMPARATOR,
    CUDA_GPU_ORIGIN,
    CUDA_GPU_ORIGIN_PINNED,
    CUDA_HOST_ORIGIN,
    CUDA_HOST_ORIGIN_PINNED,
    CUDA_RESIDENT,
    CUDA_RESIDENT_UNORDERED,
    DEFAULT_K1,
    DEFAULT_TRIALS,
    PUBLICATION_PATHS,
    build_paths,
    trial_orders,
)
from stoquant.host import (
    EXCLUDED_LOGICAL_CPUS,
    _sysfs_pci_candidates,
    check_readiness,
    parse_affinity_mask,
    parse_cpulist,
)
from stoquant.identity_digests import run_identity_digests
from stoquant.pilot import select_best_candidate
from stoquant.provenance import find_binary
from stoquant.runner import run_bench_process
from stoquant.stats import (
    STAGE_KEYS,
    classify_crossover,
    compare_c2_overhead,
    compare_case_group,
    compare_replicated_runs,
    compare_speedup,
    compute_case_statistics,
    compute_k1_share_bootstrap,
    compute_stage_medians,
    compute_trial_stage_medians,
    paired_ratio_bootstrap,
)


def _write_f32(path: Path, values: np.ndarray) -> Path:
    path.write_bytes(np.asarray(values, dtype="<f4").tobytes())
    return path


def test_design_11_paths_and_22_williams_trials() -> None:
    assert len(PUBLICATION_PATHS) == 11
    assert DEFAULT_TRIALS == 22
    assert DEFAULT_K1 == "optimized"
    paths = build_paths(
        ("cpu", "cpu-avx2", "cuda"),
        boundaries=("gpu-origin",),
        transfer_policies=("pageable", "pinned"),
    )
    assert tuple(paths) == PUBLICATION_PATHS
    assert [p.label for p in paths] == [
        "cpu-comparator",
        "cpu-avx2-optimized",
        "cpu-avx2-unordered",
        "cpu-avx2-gpu-origin",
        "cpu-avx2-gpu-origin-pinned",
        "cuda-resident",
        "cuda-resident-unordered",
        "cuda-host-origin",
        "cuda-host-origin-pinned",
        "cuda-gpu-origin",
        "cuda-gpu-origin-pinned",
    ]
    assert CUDA_RESIDENT.baseline == AVX2_COMPARATOR
    assert CUDA_HOST_ORIGIN.baseline == AVX2_COMPARATOR
    assert CUDA_HOST_ORIGIN_PINNED.baseline == AVX2_COMPARATOR
    assert CUDA_GPU_ORIGIN.baseline == AVX2_GPU_ORIGIN
    assert CUDA_GPU_ORIGIN_PINNED.baseline == AVX2_GPU_ORIGIN_PINNED
    assert AVX2_UNORDERED.is_unordered
    assert CUDA_RESIDENT_UNORDERED.is_unordered
    orders = trial_orders(paths, 22)
    assert len(orders) == 22
    with pytest.raises(ValueError, match="multiple of 22"):
        trial_orders(paths, 30)


def test_paired_ratio_bootstrap_and_guards() -> None:
    base = [2.0] * 22
    cand = [1.0] * 22
    point, low, high = paired_ratio_bootstrap(base, cand)
    assert point == pytest.approx(2.0)
    assert low == pytest.approx(2.0)
    assert high == pytest.approx(2.0)

    # Non-positive or non-finite values yield (None, None, None) -> inconclusive.
    assert paired_ratio_bootstrap([0.0, 1.0], [1.0, 1.0]) == (None, None, None)
    assert paired_ratio_bootstrap([float("nan"), 1.0], [1.0, 1.0]) == (None, None, None)
    res = compare_speedup(
        {"trial_medians_ms": [0.0, 1.0]},
        {"trial_medians_ms": [1.0, 1.0]},
        "speedup_vs_cpu",
    )
    assert res["verdict"] == "inconclusive"
    assert res["speedup_vs_cpu"] is None


def test_c2_4state_mutually_exclusive_verdicts() -> None:
    # Negligible: whole CI within [0.95, 1.05] even when CI > 1.0
    neg = compare_c2_overhead([1.02] * 22, [1.0] * 22)
    assert neg["verdict"] == "negligible"

    # Overhead: not negligible and CI lower bound > 1.0
    ovh = compare_c2_overhead([1.15] * 22, [1.0] * 22)
    assert ovh["verdict"] == "overhead"

    # Speedup: not negligible and CI upper bound < 1.0
    spd = compare_c2_overhead([0.85] * 22, [1.0] * 22)
    assert spd["verdict"] == "speedup"

    # Inconclusive: CI spans 1.0 outside [0.95, 1.05]
    fixed = [0.8 if i % 2 == 0 else 1.25 for i in range(22)]
    inc = compare_c2_overhead(fixed, [1.0] * 22)
    assert inc["verdict"] == "inconclusive"


def test_k1_overhead_share_and_stage_keys_exclude_kernel_ms() -> None:
    assert "kernel_ms" not in STAGE_KEYS
    share = compute_k1_share_bootstrap([0.3] * 22, [0.1] * 22, [2.0] * 22)
    assert share["median_share"] == pytest.approx(0.1)
    assert share["ci_low"] == pytest.approx(0.1)
    assert share["ci_high"] == pytest.approx(0.1)

    runs = [
        {
            "samples_ms": [10.0, 10.0],
            "k1_ms": [2.0, 2.0],
            "k2_ms": [3.0, 3.0],
            "k3_ms": [1.0, 1.0],
            "kernel_ms": [6.5, 6.5],
        }
        for _ in range(3)
    ]
    stage_meds = compute_stage_medians(runs)
    assert stage_meds is not None
    # other_ms = 10 - (2 + 3 + 1) = 4.0 (kernel_ms NOT subtracted!)
    assert stage_meds["other_ms"] == pytest.approx(4.0)
    assert stage_meds["kernel_ms"] == pytest.approx(6.5)

    trial_stage = compute_trial_stage_medians(runs)
    assert trial_stage["trial_k1_medians_ms"] == [2.0, 2.0, 2.0]
    assert trial_stage["trial_kernel_medians_ms"] == [6.5, 6.5, 6.5]
    assert trial_stage["k1_median_ms"] == pytest.approx(2.0)
    assert trial_stage["kernel_median_ms"] == pytest.approx(6.5)


def test_classify_crossover_all_five_branches() -> None:
    assert (
        classify_crossover([(1024, "inconclusive"), (2048, "unstable")])["status"] == "unresolved"
    )
    assert classify_crossover([(1024, "faster"), (2048, "faster")])["status"] == "below_min"
    assert (
        classify_crossover([(1024, "inconclusive"), (2048, "faster"), (4096, "faster")])["status"]
        == "below_threshold"
    )
    assert classify_crossover([(1024, "slower"), (2048, "slower")])["status"] == "above_max"
    assert (
        classify_crossover([(1024, "slower"), (2048, "inconclusive")])["status"]
        == "above_threshold"
    )
    bracket = classify_crossover(
        [(1024, "slower"), (2048, "inconclusive"), (4096, "faster"), (8192, "faster")]
    )
    assert bracket["status"] == "bracketed"
    assert bracket["interval"] == [1024, 4096]
    non_mono = classify_crossover([(1024, "faster"), (2048, "slower"), (4096, "faster")])
    assert non_mono["status"] == "non_monotone"
    assert len(non_mono["transitions"]) == 2


def test_replicated_runs_unstable_and_magnitude_drift() -> None:
    agreed = compare_replicated_runs(
        "faster",
        "faster",
        run1_ratio=2.0,
        run2_ratio=2.05,
        run1_candidate_median_ms=1.0,
        run2_candidate_median_ms=1.02,
        run1_baseline_median_ms=2.0,
        run2_baseline_median_ms=2.04,
    )
    assert agreed["verdict"] == "faster"
    assert agreed["magnitude_drift"] is False

    drifted = compare_replicated_runs(
        "faster",
        "faster",
        run1_ratio=2.0,
        run2_ratio=2.5,
        run1_candidate_median_ms=1.0,
        run2_candidate_median_ms=1.0,
        run1_baseline_median_ms=2.0,
        run2_baseline_median_ms=2.5,
    )
    assert drifted["verdict"] == "faster"
    assert drifted["magnitude_drift"] is True

    unstable = compare_replicated_runs(
        "faster",
        "inconclusive",
        run1_ratio=1.1,
        run2_ratio=1.01,
        run1_candidate_median_ms=1.0,
        run2_candidate_median_ms=1.0,
        run1_baseline_median_ms=1.1,
        run2_baseline_median_ms=1.01,
    )
    assert unstable["verdict"] == "unstable"


def test_boundary_inversion_veto_uses_across_trial_median() -> None:
    paths = (COMPARATOR, AVX2_COMPARATOR, CUDA_RESIDENT, CUDA_HOST_ORIGIN)
    cases = [
        {"statistics": compute_case_statistics([[10.0]] * 22)},
        {"statistics": compute_case_statistics([[5.0]] * 22)},
        # Resident slower than host-origin -> inversion in pageable group!
        {"statistics": compute_case_statistics([[2.0]] * 22)},
        {"statistics": compute_case_statistics([[1.5]] * 22)},
    ]
    compare_case_group(cases, paths)
    assert cases[2]["statistics"]["boundary_inversion"] is True
    assert cases[2]["statistics"]["verdict"] == "inconclusive"
    assert cases[3]["statistics"]["boundary_inversion"] is True
    assert cases[3]["statistics"]["verdict"] == "inconclusive"


def test_host_readiness_a100_and_affinity_helpers() -> None:
    assert EXCLUDED_LOGICAL_CPUS == ()
    base_facts = {
        "physical_memory": {"total_bytes": 32 * 1024**3, "available_bytes": 16 * 1024**3},
        "stoquant_pids": [],
        "git_dirty_files": [],
        "gpu_clock_event_reasons": "0x0000000000000002",  # ApplicationsClocksSetting
    }
    assert check_readiness(base_facts) == []
    mig_facts = {**base_facts, "gpu_clock_event_reasons": "[N/A]"}
    assert check_readiness(mig_facts) == []

    assert _sysfs_pci_candidates("00000000:D8:00.0") == ["0000:d8:00.0", "00000000:d8:00.0"]
    assert parse_cpulist("0-2,5,7-8") == {0, 1, 2, 5, 7, 8}
    assert parse_affinity_mask("even-logical-cpus", 0b1111) == 0b0101
    assert parse_affinity_mask("0x3", 0b1111) == 0b0011


def test_pilot_selection_rule_tie_break() -> None:
    winner = select_best_candidate(
        [
            {"mask_name": "even-logical-cpus", "threads": 16, "median_ms": 1.000},
            {"mask_name": "default", "threads": 12, "median_ms": 1.005},
            {"mask_name": "even-logical-cpus", "threads": 12, "median_ms": 1.004},
        ]
    )
    # Within 1% of 1.000: fewer threads (12) beats 16, then 'default' beats 'even-logical-cpus'.
    assert winner["threads"] == 12
    assert winner["mask_name"] == "default"


def test_native_sha256_unordered_rejections_and_k1_ms(tmp_path: Path) -> None:
    binary = find_binary(layout.ROOT, require_cuda=False).path
    vec = np.random.default_rng(2026).standard_normal(1024, dtype=np.float32)
    input_path = _write_f32(tmp_path / "in.f32", vec)

    # Unordered CPU backend must reject compress, --record-output, and --output.
    for cmd in (
        [
            str(binary),
            "compress",
            "--input",
            str(input_path),
            "--output",
            str(tmp_path / "bad1.msq"),
            "--seed",
            "42",
            "--backend",
            "cpu-avx2-unordered",
        ],
        [
            str(binary),
            "bench",
            "--input",
            str(input_path),
            "--record-output",
            str(tmp_path / "bad2.msq"),
            "--seed",
            "42",
            "--backend",
            "cpu-avx2-unordered",
            "--warmup",
            "0",
            "--reps",
            "1",
        ],
        [
            str(binary),
            "bench",
            "--input",
            str(input_path),
            "--output",
            str(tmp_path / "bad3.msq"),
            "--seed",
            "42",
            "--backend",
            "cpu-avx2-unordered",
            "--warmup",
            "0",
            "--reps",
            "1",
        ],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode != 0
    assert not list(tmp_path.glob("bad*.msq"))

    # Deterministic cpu-avx2 bench emits record_sha256 matching hashlib.sha256 and k1_ms.
    rec_path = tmp_path / "det.msq"
    resp_det, err_det = run_bench_process(
        binary,
        input_path,
        count=1024,
        bits=8,
        backend="cpu-avx2",
        extra_args=["--record-output", str(rec_path), "--threads", "2"],
        seed=42,
        warmups=1,
        reps=3,
    )
    assert err_det is None and resp_det is not None
    raw_bytes = rec_path.read_bytes()
    assert resp_det.record_sha256 == hashlib.sha256(raw_bytes).hexdigest()
    expected_scale_hex = f"0x{struct.unpack_from('<I', raw_bytes, 16)[0]:08x}"
    assert resp_det.scale_bits_hex == expected_scale_hex
    assert len(resp_det.stage_samples_ms["k1_ms"]) == 3

    # Unordered cpu-avx2-unordered bench emits in-memory digest + k1_ms without writing .msq.
    resp_unord, err_unord = run_bench_process(
        binary,
        input_path,
        count=1024,
        bits=8,
        backend="cpu-avx2-unordered",
        extra_args=["--threads", "2"],
        seed=42,
        warmups=1,
        reps=3,
    )
    assert err_unord is None and resp_unord is not None
    assert resp_unord.record_sha256 is not None and len(resp_unord.record_sha256) == 64
    assert resp_unord.scale_bits_hex is not None and resp_unord.scale_bits_hex.startswith("0x")
    assert len(resp_unord.stage_samples_ms["k1_ms"]) == 3

    cmp = compare_unordered_digest(
        resp_det.record_sha256,
        resp_det.scale_bits_hex,
        resp_unord.record_sha256,
        resp_unord.scale_bits_hex,
    )
    assert isinstance(cmp["bytes_match"], bool)
    assert isinstance(cmp["scale_match"], bool)
    assert isinstance(cmp["scale_ulp_diff"], int) and cmp["scale_ulp_diff"] >= 0


def test_identity_digests_cpu_only() -> None:
    result = run_identity_digests(root=layout.ROOT, include_cuda=False)
    assert result["all_matched"] is True
    assert len(result["entries"]) == 8  # 4 pinned inputs x 2 bit widths
    assert json.dumps(result)


@pytest.mark.cuda
def test_cuda_unordered_avx2_gpu_origin_and_identity_digests(tmp_path: Path) -> None:
    binary = find_binary(layout.ROOT, require_cuda=True).path
    vec = np.random.default_rng(2026).standard_normal(4096, dtype=np.float32)
    input_path = _write_f32(tmp_path / "in.f32", vec)

    # cuda-resident-unordered rejects compress, --record-output, --output, and host-origin.
    for cmd in (
        [
            str(binary),
            "compress",
            "--input",
            str(input_path),
            "--output",
            str(tmp_path / "bad_c1.msq"),
            "--seed",
            "42",
            "--backend",
            "cuda",
            "--k1",
            "unordered",
        ],
        [
            str(binary),
            "bench",
            "--input",
            str(input_path),
            "--record-output",
            str(tmp_path / "bad_c2.msq"),
            "--seed",
            "42",
            "--backend",
            "cuda",
            "--boundary",
            "resident",
            "--k1",
            "unordered",
            "--warmup",
            "0",
            "--reps",
            "1",
        ],
        [
            str(binary),
            "bench",
            "--input",
            str(input_path),
            "--seed",
            "42",
            "--backend",
            "cuda",
            "--boundary",
            "host-origin",
            "--k1",
            "unordered",
            "--warmup",
            "0",
            "--reps",
            "1",
        ],
    ):
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        assert proc.returncode != 0
    assert not list(tmp_path.glob("bad_c*.msq"))

    # cuda-resident (optimized) and cuda-resident-unordered emit kernel_ms + in-memory digest.
    resp_opt, err_opt = run_bench_process(
        binary,
        input_path,
        count=4096,
        bits=8,
        backend="cuda",
        extra_args=["--boundary", "resident"],
        seed=42,
        warmups=1,
        reps=3,
        k1="optimized",
    )
    assert err_opt is None and resp_opt is not None
    assert len(resp_opt.stage_samples_ms["kernel_ms"]) == 3

    resp_unord, err_unord = run_bench_process(
        binary,
        input_path,
        count=4096,
        bits=8,
        backend="cuda",
        extra_args=["--boundary", "resident"],
        seed=42,
        warmups=1,
        reps=3,
        k1="unordered",
    )
    assert err_unord is None and resp_unord is not None
    assert len(resp_unord.stage_samples_ms["kernel_ms"]) == 3
    assert resp_unord.record_sha256 is not None and len(resp_unord.record_sha256) == 64

    # cpu-avx2-gpu-origin (pageable & pinned) matches cuda-resident record_sha256 and reports k1_ms.
    for extra in (
        ["--boundary", "gpu-origin", "--threads", "2"],
        ["--boundary", "gpu-origin", "--transfer-policy", "pinned", "--threads", "2"],
    ):
        resp_avx, err_avx = run_bench_process(
            binary,
            input_path,
            count=4096,
            bits=8,
            backend="cpu-avx2",
            extra_args=extra,
            seed=42,
            warmups=1,
            reps=3,
        )
        assert err_avx is None and resp_avx is not None
        assert resp_avx.record_sha256 == resp_opt.record_sha256
        assert len(resp_avx.stage_samples_ms["k1_ms"]) == 3
        assert resp_avx.configuration["threads"] == 2

    # Full 5-geometry CUDA identity-digests check.
    digests = run_identity_digests(root=layout.ROOT, include_cuda=True)
    assert digests["all_matched"] is True
    assert len(digests["entries"]) == 8
    assert len(digests["entries"][0]["digests"]) == 7  # cpu, cpu-avx2, 5 CUDA geometries


def _digest_case(digests: list[str]) -> dict:
    runs = [
        {
            "repetition_invocation_ids": [0],
            "warmup_invocation_ids": [0],
            "samples_ms": [1.0, 1.1, 0.9],
            "record_sha256": digest,
        }
        for digest in digests
    ]
    return {"case_id": "case", "correctness": {"status": "passed"}, "trial_runs": runs}


def test_record_digest_must_match_across_trials_and_deterministic_paths():
    from stoquant.sweep import compute_case_group_statistics

    paths = [COMPARATOR, AVX2_COMPARATOR]
    same = [_digest_case(["a" * 64, "a" * 64]), _digest_case(["a" * 64, "a" * 64])]
    compute_case_group_statistics(same, paths)

    across_trials = [_digest_case(["a" * 64, "b" * 64]), _digest_case(["a" * 64, "a" * 64])]
    with pytest.raises(RuntimeError, match="differs between trials"):
        compute_case_group_statistics(across_trials, paths)

    across_paths = [_digest_case(["a" * 64] * 2), _digest_case(["b" * 64] * 2)]
    with pytest.raises(RuntimeError, match="differs across deterministic paths"):
        compute_case_group_statistics(across_paths, paths)


def test_unordered_path_digest_may_vary_across_trials():
    from stoquant.sweep import compute_case_group_statistics

    paths = [COMPARATOR, AVX2_UNORDERED]
    varying = _digest_case(["a" * 64, "b" * 64])
    stable = _digest_case(["a" * 64, "a" * 64])
    compute_case_group_statistics([_digest_case(["c" * 64] * 2), varying], paths)
    assert varying["record_sha256_varies_across_trials"] is True
    assert varying["trial_record_sha256"] == ["a" * 64, "b" * 64]
    compute_case_group_statistics([_digest_case(["c" * 64] * 2), stable], paths)
    assert stable["record_sha256_varies_across_trials"] is False


def test_unordered_comparison_covers_every_trial():
    from stoquant.sweep import compute_case_group_statistics

    fixed = _digest_case(["a" * 64] * 2)
    unordered = _digest_case(["a" * 64, "b" * 64])
    for case, scales in ((fixed, ["00000010", "00000010"]), (unordered, ["00000010", "00000013"])):
        for run, scale in zip(case["trial_runs"], scales, strict=True):
            run["scale_bits_hex"] = scale
    compute_case_group_statistics([fixed, unordered], [AVX2_COMPARATOR, AVX2_UNORDERED])
    assert unordered["unordered_digest_comparison"] == {
        "bytes_match": False,
        "scale_match": False,
        "scale_ulp_diff": 3,
    }
