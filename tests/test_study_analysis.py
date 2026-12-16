"""Tests for the pre-registered C1-C3 study analysis pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from stoquant.design import PUBLICATION_PATHS
from stoquant.stats import compare_case_group
from stoquant.study_analysis import analyze_snapshots, main, write_analysis


def _make_case(
    *,
    input_key: str,
    count: int,
    bits: int,
    path_label: str,
    backend: str,
    boundary: str,
    policy: str,
    trial_ms: list[float],
    k1_ms: list[float],
    digest: str,
    input_family: str = "dense",
    bytes_match: bool | None = None,
) -> dict[str, Any]:
    ordered = sorted(trial_ms)
    median_ms = ordered[len(ordered) // 2]
    k1_ord = sorted(k1_ms)
    k1_med = k1_ord[len(k1_ord) // 2]
    case: dict[str, Any] = {
        "case_id": f"{input_key}_{bits}b_{path_label}",
        "input_key": input_key,
        "input_family": input_family,
        "count": count,
        "bits": bits,
        "backend": backend,
        "timing_boundary": boundary,
        "transfer_policy": policy,
        "path_label": path_label,
        "record_sha256": digest,
        "correctness": {"status": "passed"},
        "statistics": {
            "median_ms": median_ms,
            "across_trial_median_ms": median_ms,
            "trial_medians_ms": list(trial_ms),
            "trial_k1_medians_ms": list(k1_ms),
            "k1_median_ms": k1_med,
        },
    }
    if bytes_match is not None:
        case["unordered_digest_comparison"] = {
            "bytes_match": bytes_match,
            "scale_match": bytes_match,
            "scale_ulp_diff": 0 if bytes_match else 2,
        }
    return case


def _write_synthetic_snapshot(
    root: Path,
    *,
    family: str,
    cell_specs: list[tuple[str, int, int, dict[str, tuple[float, float]]]],
    digest_override: dict[tuple[str, int, str], str] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    all_cases: list[dict[str, Any]] = []
    for input_key, count, bits, timings in cell_specs:
        group: list[dict[str, Any]] = []
        base_digest = f"sha256-{input_key}-{bits}"
        for path in PUBLICATION_PATHS:
            wall_ms, k1_ms = timings[path.label]
            digest = (
                digest_override.get((input_key, bits, path.label), base_digest)
                if digest_override
                else base_digest
            )
            if path.is_unordered:
                digest = f"unord-{base_digest}"
            group.append(
                _make_case(
                    input_key=input_key,
                    count=count,
                    bits=bits,
                    path_label=path.label,
                    backend=path.backend,
                    boundary=path.boundary,
                    policy=path.policy,
                    trial_ms=[wall_ms] * 22,
                    k1_ms=[k1_ms] * 22,
                    digest=digest,
                    input_family=family,
                    bytes_match=False if path.is_unordered else None,
                )
            )
        compare_case_group(group, PUBLICATION_PATHS)
        all_cases.extend(group)

    case_ids: list[str] = []
    for case in all_cases:
        stem = f"case_{case['case_id']}"
        (root / f"{stem}.json").write_text(json.dumps(case), encoding="utf-8")
        case_ids.append(stem)

    manifest = {
        "schema_version": "2.1",
        "git_provenance": {
            "code_revision": "a1d2ecd" + "0" * 33,
            "code_revision_short": "a1d2ecd",
            "git_dirty": False,
        },
        "matrix_parameters": {
            "input_family": family,
            "trials": 22,
            "reps": 30,
            "paths": [path.label for path in PUBLICATION_PATHS],
            "cpu_avx2_threads_requested": 6,
            "case_order_seed": 612,
            "input_seed": 2026,
            "compression_seed": 42,
        },
        "run_conditions": {
            "evidence": True,
            "affinity": {"mask": "0xffc", "avx2_mask": "0x555", "previous_mask": "0xfff"},
        },
        "hardware": {"cpu": "synthetic"},
        "toolkit_and_driver": {"driver": "1"},
        "build_stamp": {"revision": "a1d2ecd" + "0" * 33, "binary_sha256": "b" * 64},
        "all_cases_passed": True,
        "cases": case_ids,
    }
    (root / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return root


def _timings(
    *,
    avx2_ms: float,
    avx2_k1_ms: float,
    avx2_unord_ms: float,
    avx2_unord_k1_ms: float,
    cuda_res_ms: float,
    cuda_res_k1_ms: float,
    cuda_unord_ms: float,
    cuda_unord_k1_ms: float,
    cuda_gpu_ms: float,
    cuda_host_ms: float,
) -> dict[str, tuple[float, float]]:
    return {
        "cpu-comparator": (avx2_ms * 4.0, avx2_k1_ms * 4.0),
        "cpu-avx2-optimized": (avx2_ms, avx2_k1_ms),
        "cpu-avx2-unordered": (avx2_unord_ms, avx2_unord_k1_ms),
        "cpu-avx2-gpu-origin": (avx2_ms + 2.0, avx2_k1_ms),
        "cpu-avx2-gpu-origin-pinned": (avx2_ms + 1.5, avx2_k1_ms),
        "cuda-resident": (cuda_res_ms, cuda_res_k1_ms),
        "cuda-resident-unordered": (cuda_unord_ms, cuda_unord_k1_ms),
        "cuda-gpu-origin": (cuda_gpu_ms, cuda_res_k1_ms),
        "cuda-gpu-origin-pinned": (cuda_gpu_ms, cuda_res_k1_ms),
        "cuda-host-origin": (cuda_host_ms, cuda_res_k1_ms),
        "cuda-host-origin-pinned": (cuda_host_ms, cuda_res_k1_ms),
    }


def test_replicated_analysis_wires_c1_c2_c3_and_crossovers(tmp_path: Path) -> None:
    small_r1 = _timings(
        avx2_ms=1.0,
        avx2_k1_ms=0.20,
        avx2_unord_ms=1.0,
        avx2_unord_k1_ms=0.20,
        cuda_res_ms=2.0,  # slower than AVX2 (1.0)
        cuda_res_k1_ms=0.30,
        cuda_unord_ms=1.8,  # fixed/unord = 1.11 -> overhead
        cuda_unord_k1_ms=0.20,  # k1 fixed/unord = 1.50 -> overhead
        cuda_gpu_ms=5.0,  # slower than AVX2 gpu-origin (3.0)
        cuda_host_ms=6.0,  # slower than AVX2 (1.0)
    )
    large_r1 = _timings(
        avx2_ms=10.0,
        avx2_k1_ms=2.0,
        avx2_unord_ms=10.0,
        avx2_unord_k1_ms=2.0,
        cuda_res_ms=1.0,  # faster than AVX2 (10.0)
        cuda_res_k1_ms=0.20,
        cuda_unord_ms=1.0,  # negligible
        cuda_unord_k1_ms=0.20,
        cuda_gpu_ms=2.0,  # faster than AVX2 gpu-origin (12.0)
        cuda_host_ms=3.0,  # faster than AVX2 (10.0)
    )
    # Run 2 flips cuda-gpu-origin-pinned at 1024 to faster (2.1 < avx2-gpu-origin-pinned 2.5,
    # keeping 2.0 <= 2.1 <= 6.0 so no boundary inversion), causing unstable,
    # and drifts cuda-resident at 4096 by > 10% while keeping verdict faster.
    small_r2 = dict(small_r1)
    small_r2["cuda-gpu-origin-pinned"] = (2.1, 0.30)
    large_r2 = dict(large_r1)
    large_r2["cuda-resident"] = (1.25, 0.20)  # 25% drift -> magnitude_drift=True, still faster

    r1 = _write_synthetic_snapshot(
        tmp_path / "run1",
        family="dense",
        cell_specs=[
            ("n1024", 1024, 8, small_r1),
            ("n4096", 4096, 8, large_r1),
        ],
    )
    r2 = _write_synthetic_snapshot(
        tmp_path / "run2",
        family="dense",
        cell_specs=[
            ("n1024", 1024, 8, small_r2),
            ("n4096", 4096, 8, large_r2),
        ],
    )

    out = write_analysis(r1, r2, tmp_path / "out")
    analysis = out["analysis"]
    assert analysis["replicated"] is True
    assert analysis["c1"]["all_matched"] is True
    assert analysis["c1"]["matched_cells"] == 2

    # C2 GPU at 1024: overhead in both runs, bytes_match=False.
    c2_gpu_small = next(
        row for row in analysis["c2"]["cells"] if row["count"] == 1024 and row["side"] == "gpu"
    )
    assert c2_gpu_small["end_to_end"]["verdict"] == "overhead"
    assert c2_gpu_small["k1"]["verdict"] == "overhead"
    assert c2_gpu_small["end_to_end"]["run1_ratio"] == pytest.approx(1.11, rel=0.05)
    assert c2_gpu_small["k1"]["run1_ratio"] == pytest.approx(1.5, rel=0.05)
    assert c2_gpu_small["end_to_end"]["run2_ratio"] is not None
    assert c2_gpu_small["k1"]["run2_ratio"] is not None
    assert c2_gpu_small["run1_bytes_match"] is False

    # C3 crossovers: cuda-resident is bracketed [1024, 4096];
    # cuda-gpu-origin-pinned is unstable at 1024 and faster at 4096 -> below_threshold.
    assert analysis["c3"]["crossovers"]["cuda-resident:8"]["status"] == "bracketed"
    assert analysis["c3"]["crossovers"]["cuda-resident:8"]["interval"] == [1024, 4096]
    assert analysis["c3"]["crossovers"]["cuda-gpu-origin-pinned:8"]["status"] == "below_threshold"

    # Magnitude drift flagged on cuda-resident at 4096.
    res_large = next(
        row
        for row in analysis["c3"]["cells"]
        if row["count"] == 4096 and row["path"] == "cuda-resident"
    )
    assert res_large["verdict"] == "faster"
    assert res_large["magnitude_drift"] is True

    # CLI entrypoint writes both files.
    cli_out = tmp_path / "cli-out"
    assert main([str(r1), "--run2", str(r2), "--output-dir", str(cli_out)]) == 0
    assert (cli_out / "analysis.json").is_file()
    assert (cli_out / "analysis.md").is_file()


def test_single_run_unreplicated_model_and_c1_mismatch(tmp_path: Path) -> None:
    t = _timings(
        avx2_ms=10.0,
        avx2_k1_ms=2.0,
        avx2_unord_ms=10.0,
        avx2_unord_k1_ms=2.0,
        cuda_res_ms=2.0,
        cuda_res_k1_ms=0.2,
        cuda_unord_ms=2.0,
        cuda_unord_k1_ms=0.2,
        cuda_gpu_ms=3.0,
        cuda_host_ms=4.0,
    )
    r1 = _write_synthetic_snapshot(
        tmp_path / "model-r1",
        family="model",
        cell_specs=[("layer1_conv1", 9408, 8, t)],
        digest_override={("layer1_conv1", 8, "cuda-resident"): "sha256-mismatch"},
    )
    analysis = analyze_snapshots(r1)
    assert analysis["replicated"] is False
    assert analysis["observation_mode"] == "unreplicated_single_run"
    assert analysis["c1"]["all_matched"] is False
    assert len(analysis["c1"]["mismatches"]) == 1
    assert analysis["c3"]["crossovers"] == {}
    assert analysis["c3"]["model_summary"]["cuda-resident:8"]["faster"] == 1
    assert len(analysis["c3"]["scalar_comparator"]) == 1
    assert analysis["c3"]["scalar_comparator"][0]["run1_avx2_vs_scalar"] == pytest.approx(4.0)


def _two_cell_snapshot(root: Path) -> Path:
    timings = _timings(
        avx2_ms=1.0,
        avx2_k1_ms=0.2,
        avx2_unord_ms=1.0,
        avx2_unord_k1_ms=0.2,
        cuda_res_ms=2.0,
        cuda_res_k1_ms=0.3,
        cuda_unord_ms=2.0,
        cuda_unord_k1_ms=0.3,
        cuda_gpu_ms=3.0,
        cuda_host_ms=4.0,
    )
    return _write_synthetic_snapshot(
        root, family="dense", cell_specs=[("n1024", 1024, 8, timings), ("n4096", 4096, 8, timings)]
    )


def _edit_manifest(root: Path, edit: Any) -> None:
    path = root / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda m: m["run_conditions"].update(evidence=False), "not an evidence run"),
        (lambda m: m.update(all_cases_passed=False), "case failed"),
        (lambda m: m["matrix_parameters"].update(trials=3), "pre-registered"),
        (lambda m: m["matrix_parameters"].update(reps=5), "pre-registered"),
        (lambda m: m.pop("run_conditions"), "not an evidence run"),
        (lambda m: m["matrix_parameters"].update(input_seed=7), "input_seed"),
        (lambda m: m["matrix_parameters"].update(case_order_seed=7), "case_order_seed"),
        (lambda m: m["matrix_parameters"].pop("compression_seed"), "compression_seed"),
        (lambda m: m["matrix_parameters"]["paths"].pop(), "pre-registered paths"),
        (lambda m: m["matrix_parameters"]["paths"].append("cpu-extra"), "pre-registered paths"),
    ],
)
def test_analysis_rejects_a_single_run_that_is_not_complete_evidence(tmp_path, edit, message):
    run = _two_cell_snapshot(tmp_path / "run")
    _edit_manifest(run, edit)
    with pytest.raises(ValueError, match=message):
        analyze_snapshots(run)


def test_analysis_rejects_a_missing_cell_or_short_trial_list(tmp_path):
    run = _two_cell_snapshot(tmp_path / "run")
    missing = next(run.glob("case_n4096_8b_cuda-resident.json"))
    missing.unlink()
    _edit_manifest(run, lambda m: m["cases"].remove(missing.stem))
    with pytest.raises(ValueError, match="missing"):
        analyze_snapshots(run)

    short = _two_cell_snapshot(tmp_path / "short")
    case_file = next(short.glob("case_n1024_8b_cpu-comparator.json"))
    case = json.loads(case_file.read_text(encoding="utf-8"))
    case["statistics"]["trial_medians_ms"] = case["statistics"]["trial_medians_ms"][:5]
    case_file.write_text(json.dumps(case), encoding="utf-8")
    with pytest.raises(ValueError, match="trials"):
        analyze_snapshots(short)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda m: m["git_provenance"].update(code_revision="f" * 40), "code_revision"),
        (lambda m: m["hardware"].update(cpu="other"), "hardware"),
        (lambda m: m["toolkit_and_driver"].update(driver="2"), "toolkit_and_driver"),
        (lambda m: m["build_stamp"].update(binary_sha256="c" * 64), "build_stamp"),
        (lambda m: m["run_conditions"]["affinity"].update(mask="0xff0"), "affinity"),
        (lambda m: m["run_conditions"]["affinity"].update(avx2_mask="0x333"), "affinity"),
        (
            lambda m: m["matrix_parameters"].update(cpu_avx2_threads_requested=8),
            "matrix_parameters",
        ),
    ],
)
def test_analysis_rejects_runs_that_differ_in_conditions(tmp_path, edit, message):
    run1 = _two_cell_snapshot(tmp_path / "run1")
    run2 = _two_cell_snapshot(tmp_path / "run2")
    _edit_manifest(run2, edit)
    with pytest.raises(ValueError, match=message):
        analyze_snapshots(run1, run2)


@pytest.mark.parametrize(
    ("edit", "message"),
    [
        (lambda m: m["git_provenance"].pop("code_revision"), "code_revision"),
        (lambda m: m.pop("hardware"), "hardware"),
        (lambda m: m.pop("toolkit_and_driver"), "toolkit_and_driver"),
        (lambda m: m["build_stamp"].pop("binary_sha256"), "build_stamp"),
        (lambda m: m.pop("build_stamp"), "build_stamp"),
        (lambda m: m["run_conditions"]["affinity"].pop("mask"), "affinity"),
        (lambda m: m["run_conditions"].pop("affinity"), "affinity"),
    ],
)
def test_analysis_rejects_runs_that_both_lack_a_field(tmp_path, edit, message):
    run1 = _two_cell_snapshot(tmp_path / "run1")
    run2 = _two_cell_snapshot(tmp_path / "run2")
    _edit_manifest(run1, edit)
    _edit_manifest(run2, edit)
    with pytest.raises(ValueError, match=message):
        analyze_snapshots(run1, run2)


def test_analysis_ignores_shell_dependent_previous_mask(tmp_path):
    run1 = _two_cell_snapshot(tmp_path / "run1")
    run2 = _two_cell_snapshot(tmp_path / "run2")
    _edit_manifest(run2, lambda m: m["run_conditions"]["affinity"].update(previous_mask="0x3"))
    assert analyze_snapshots(run1, run2)["replicated"] is True
