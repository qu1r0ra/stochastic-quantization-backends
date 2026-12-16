"""Pre-registered C1-C3 analysis over single-run or replicated benchmark snapshots.

Reads one snapshot (unreplicated observation mode) or two replicated snapshots
(Run 1 and Run 2) from a clean measurement revision and applies the pre-registered
verdict, replication, magnitude-drift, and 5-branch crossover rules from
``stoquant.stats``. Writes ``analysis.json`` and ``analysis.md`` without modifying
raw snapshot files.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, cast

from stoquant.design import (
    AVX2_COMPARATOR,
    AVX2_UNORDERED,
    COMPARATOR,
    CUDA_GPU_ORIGIN,
    CUDA_GPU_ORIGIN_PINNED,
    CUDA_HOST_ORIGIN,
    CUDA_HOST_ORIGIN_PINNED,
    CUDA_RESIDENT,
    CUDA_RESIDENT_UNORDERED,
    DEFAULT_CASE_ORDER_SEED,
    PUBLICATION_PATHS,
    BenchPath,
)
from stoquant.inputs import DEFAULT_INPUT_SEED
from stoquant.runner import DEFAULT_COMPRESSION_SEED
from stoquant.schema import read_snapshot
from stoquant.snapshot_store import derived_directory
from stoquant.stats import (
    classify_crossover,
    compare_replicated_runs,
    direction_supported,
)

DETERMINISTIC_LABELS: tuple[str, ...] = tuple(
    p.label for p in PUBLICATION_PATHS if not p.is_unordered
)
DETERMINISTIC_CUDA_PATHS: tuple[BenchPath, ...] = (
    CUDA_RESIDENT,
    CUDA_GPU_ORIGIN,
    CUDA_GPU_ORIGIN_PINNED,
    CUDA_HOST_ORIGIN,
    CUDA_HOST_ORIGIN_PINNED,
)
C2_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("cpu", AVX2_COMPARATOR.label, AVX2_UNORDERED.label),
    ("gpu", CUDA_RESIDENT.label, CUDA_RESIDENT_UNORDERED.label),
)


def _path_label(case: dict[str, Any]) -> str:
    if "path_label" in case:
        return str(case["path_label"])
    policy = case.get("transfer_policy", "pageable")
    return BenchPath(case["backend"], case["timing_boundary"], policy).label


def _input_key(case: dict[str, Any]) -> str:
    return str(case.get("input_key", f"n{case['count']}"))


def _median_ms(stats: dict[str, Any] | None) -> float | None:
    if not stats:
        return None
    value = stats.get("across_trial_median_ms", stats.get("median_ms"))
    return float(value) if value is not None else None


def _k1_median_ms(stats: dict[str, Any] | None) -> float | None:
    if not stats:
        return None
    value = stats.get("k1_median_ms")
    return float(value) if value is not None else None


def _index_run(
    cases: list[dict[str, Any]],
) -> dict[tuple[str, int, int, str], dict[str, Any]]:
    indexed: dict[tuple[str, int, int, str], dict[str, Any]] = {}
    for case in cases:
        key = (_input_key(case), int(case["count"]), int(case["bits"]), _path_label(case))
        indexed[key] = case
    return indexed


def _cell_keys(cases: list[dict[str, Any]]) -> list[tuple[str, int, int]]:
    return sorted(
        {(_input_key(c), int(c["count"]), int(c["bits"])) for c in cases},
        key=lambda item: (item[2], item[1], item[0]),
    )


def _effective_c3_verdict(stats: dict[str, Any] | None) -> str:
    if not stats:
        return "inconclusive"
    verdict = str(stats.get("verdict", "inconclusive"))
    if verdict in {"faster", "slower"} and not direction_supported(stats):
        return "inconclusive"
    return verdict


def _analyze_c1(
    cells: list[tuple[str, int, int]],
    run1: dict[tuple[str, int, int, str], dict[str, Any]],
    run2: dict[tuple[str, int, int, str], dict[str, Any]] | None,
) -> dict[str, Any]:
    total_cases = 0
    matched_cells = 0
    mismatches: list[dict[str, Any]] = []

    for input_key, count, bits in cells:
        digests_r1: dict[str, str | None] = {}
        digests_r2: dict[str, str | None] = {}
        for label in DETERMINISTIC_LABELS:
            c1 = run1.get((input_key, count, bits, label))
            if c1 is not None:
                total_cases += 1
                digests_r1[label] = c1.get("record_sha256")
            if run2 is not None:
                c2 = run2.get((input_key, count, bits, label))
                if c2 is not None:
                    total_cases += 1
                    digests_r2[label] = c2.get("record_sha256")

        all_values = list(digests_r1.values()) + list(digests_r2.values())
        non_null = {v for v in all_values if v is not None}
        has_missing = any(v is None for v in all_values)
        if all_values and not has_missing and len(non_null) == 1:
            matched_cells += 1
        else:
            mismatches.append(
                {
                    "input_key": input_key,
                    "count": count,
                    "bits": bits,
                    "run1_digests": digests_r1,
                    "run2_digests": digests_r2 if run2 is not None else None,
                }
            )

    return {
        "total_cells": len(cells),
        "matched_cells": matched_cells,
        "total_deterministic_cases": total_cases,
        "all_matched": len(mismatches) == 0 and len(cells) > 0,
        "mismatches": mismatches,
    }


def _replicate_c2_stage(
    r1_stage: dict[str, Any] | None,
    r2_stage: dict[str, Any] | None,
    r1_fixed_ms: float | None,
    r2_fixed_ms: float | None,
    r1_unord_ms: float | None,
    r2_unord_ms: float | None,
) -> dict[str, Any]:
    v1 = str(r1_stage.get("verdict", "inconclusive")) if r1_stage else "inconclusive"
    ratio1 = r1_stage.get("overhead_ratio") if r1_stage else None
    ci_low1 = r1_stage.get("ci_low") if r1_stage else None
    ci_high1 = r1_stage.get("ci_high") if r1_stage else None
    if r2_stage is None:
        return {
            "verdict": v1,
            "replicated": False,
            "run1_verdict": v1,
            "run2_verdict": None,
            "run1_ratio": ratio1,
            "run1_ci_low": ci_low1,
            "run1_ci_high": ci_high1,
            "run2_ratio": None,
            "run2_ci_low": None,
            "run2_ci_high": None,
            "magnitude_drift": False,
        }
    v2 = str(r2_stage.get("verdict", "inconclusive"))
    ratio2 = r2_stage.get("overhead_ratio")
    rep = compare_replicated_runs(
        v1,
        v2,
        run1_ratio=ratio1,
        run2_ratio=ratio2,
        run1_candidate_median_ms=r1_fixed_ms,
        run2_candidate_median_ms=r2_fixed_ms,
        run1_baseline_median_ms=r1_unord_ms,
        run2_baseline_median_ms=r2_unord_ms,
    )
    return {
        **rep,
        "replicated": True,
        "run1_ci_low": ci_low1,
        "run1_ci_high": ci_high1,
        "run2_ci_low": r2_stage.get("ci_low"),
        "run2_ci_high": r2_stage.get("ci_high"),
    }


def _analyze_c2(
    cells: list[tuple[str, int, int]],
    run1: dict[tuple[str, int, int, str], dict[str, Any]],
    run2: dict[tuple[str, int, int, str], dict[str, Any]] | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for input_key, count, bits in cells:
        for side, fixed_label, unord_label in C2_PAIRS:
            f1 = run1.get((input_key, count, bits, fixed_label))
            u1 = run1.get((input_key, count, bits, unord_label))
            if f1 is None or u1 is None:
                continue
            f1_stats = f1.get("statistics") or {}
            u1_stats = u1.get("statistics") or {}
            c2_1 = f1_stats.get("c2_identity_cost") or {}

            f2 = run2.get((input_key, count, bits, fixed_label)) if run2 is not None else None
            u2 = run2.get((input_key, count, bits, unord_label)) if run2 is not None else None
            f2_stats = (f2.get("statistics") or {}) if f2 is not None else None
            u2_stats = (u2.get("statistics") or {}) if u2 is not None else None
            c2_2 = (f2_stats.get("c2_identity_cost") or {}) if f2_stats is not None else None

            end_to_end = _replicate_c2_stage(
                c2_1.get("end_to_end"),
                c2_2.get("end_to_end") if c2_2 is not None else None,
                _median_ms(f1_stats),
                _median_ms(f2_stats),
                _median_ms(u1_stats),
                _median_ms(u2_stats),
            )
            k1_stage = _replicate_c2_stage(
                c2_1.get("k1"),
                c2_2.get("k1") if c2_2 is not None else None,
                _k1_median_ms(f1_stats),
                _k1_median_ms(f2_stats),
                _k1_median_ms(u1_stats),
                _k1_median_ms(u2_stats),
            )
            unord_cmp1 = u1.get("unordered_digest_comparison") or {}
            unord_cmp2 = (u2.get("unordered_digest_comparison") or {}) if u2 is not None else None

            u1_ms = _median_ms(u1_stats)
            u1_k1_ms = _k1_median_ms(u1_stats)
            k1_share_r1 = (
                (u1_k1_ms / u1_ms) if (u1_k1_ms is not None and u1_ms and u1_ms > 0) else None
            )
            u2_ms = _median_ms(u2_stats)
            u2_k1_ms = _k1_median_ms(u2_stats)
            k1_share_r2 = (
                (u2_k1_ms / u2_ms) if (u2_k1_ms is not None and u2_ms and u2_ms > 0) else None
            )

            rows.append(
                {
                    "input_key": input_key,
                    "count": count,
                    "bits": bits,
                    "side": side,
                    "fixed_path": fixed_label,
                    "unordered_path": unord_label,
                    "run1_unordered_median_ms": u1_ms,
                    "run2_unordered_median_ms": u2_ms,
                    "run1_k1_share_of_unordered": k1_share_r1,
                    "run2_k1_share_of_unordered": k1_share_r2,
                    "end_to_end": end_to_end,
                    "k1": k1_stage,
                    "run1_bytes_match": unord_cmp1.get("bytes_match"),
                    "run2_bytes_match": unord_cmp2.get("bytes_match")
                    if unord_cmp2 is not None
                    else None,
                    "run1_scale_ulp_diff": unord_cmp1.get("scale_ulp_diff"),
                    "run2_scale_ulp_diff": unord_cmp2.get("scale_ulp_diff")
                    if unord_cmp2 is not None
                    else None,
                }
            )

    transfer_shares: list[dict[str, Any]] = []
    for input_key, count, bits in cells:
        for path in PUBLICATION_PATHS:
            if path.policy == "none":
                continue
            c1 = run1.get((input_key, count, bits, path.label))
            if c1 is None:
                continue
            share1 = (c1.get("statistics") or {}).get("k1_overhead_share")
            if not share1:
                continue
            c2 = run2.get((input_key, count, bits, path.label)) if run2 is not None else None
            share2 = (
                ((c2.get("statistics") or {}).get("k1_overhead_share")) if c2 is not None else None
            )
            transfer_shares.append(
                {
                    "input_key": input_key,
                    "count": count,
                    "bits": bits,
                    "path": path.label,
                    "run1_k1_overhead_share": share1,
                    "run2_k1_overhead_share": share2,
                }
            )

    return {"cells": rows, "transfer_k1_shares": transfer_shares}


def _analyze_c3(
    family: str,
    cells: list[tuple[str, int, int]],
    run1: dict[tuple[str, int, int, str], dict[str, Any]],
    run2: dict[tuple[str, int, int, str], dict[str, Any]] | None,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    for input_key, count, bits in cells:
        for path in DETERMINISTIC_CUDA_PATHS:
            c1 = run1.get((input_key, count, bits, path.label))
            if c1 is None:
                continue
            s1 = c1.get("statistics") or {}
            base_label = str(s1.get("baseline") or (path.baseline.label if path.baseline else ""))
            b1 = run1.get((input_key, count, bits, base_label)) if base_label else None
            b1_ms = _median_ms(b1.get("statistics") if b1 else None)
            c1_ms = _median_ms(s1)
            v1 = _effective_c3_verdict(s1)
            r1_ratio = s1.get("speedup_vs_cpu")

            if run2 is None:
                entry: dict[str, Any] = {
                    "verdict": v1,
                    "replicated": False,
                    "run1_verdict": v1,
                    "run2_verdict": None,
                    "run1_ratio": r1_ratio,
                    "run1_ci_low": s1.get("speedup_ci_low"),
                    "run1_ci_high": s1.get("speedup_ci_high"),
                    "run2_ratio": None,
                    "run2_ci_low": None,
                    "run2_ci_high": None,
                    "magnitude_drift": False,
                    "run1_boundary_inversion": bool(s1.get("boundary_inversion")),
                    "run2_boundary_inversion": None,
                    "run1_candidate_median_ms": c1_ms,
                    "run2_candidate_median_ms": None,
                    "run1_baseline_median_ms": b1_ms,
                    "run2_baseline_median_ms": None,
                }
            else:
                c2 = run2.get((input_key, count, bits, path.label))
                s2 = (c2.get("statistics") or {}) if c2 is not None else {}
                b2 = run2.get((input_key, count, bits, base_label)) if base_label else None
                b2_ms = _median_ms(b2.get("statistics") if b2 else None)
                c2_ms = _median_ms(s2)
                v2 = _effective_c3_verdict(s2)
                r2_ratio = s2.get("speedup_vs_cpu")
                rep = compare_replicated_runs(
                    v1,
                    v2,
                    run1_ratio=r1_ratio,
                    run2_ratio=r2_ratio,
                    run1_candidate_median_ms=c1_ms,
                    run2_candidate_median_ms=c2_ms,
                    run1_baseline_median_ms=b1_ms,
                    run2_baseline_median_ms=b2_ms,
                )
                entry = {
                    **rep,
                    "replicated": True,
                    "run1_ci_low": s1.get("speedup_ci_low"),
                    "run1_ci_high": s1.get("speedup_ci_high"),
                    "run2_ci_low": s2.get("speedup_ci_low"),
                    "run2_ci_high": s2.get("speedup_ci_high"),
                    "run1_boundary_inversion": bool(s1.get("boundary_inversion")),
                    "run2_boundary_inversion": bool(s2.get("boundary_inversion")),
                    "run1_candidate_median_ms": c1_ms,
                    "run2_candidate_median_ms": c2_ms,
                    "run1_baseline_median_ms": b1_ms,
                    "run2_baseline_median_ms": b2_ms,
                }

            rows.append(
                {
                    "input_key": input_key,
                    "count": count,
                    "bits": bits,
                    "path": path.label,
                    "baseline": base_label,
                    **entry,
                }
            )

    crossovers: dict[str, dict[str, Any]] = {}
    if family in ("dense", "sparse"):
        bit_widths = sorted({r["bits"] for r in rows})
        for bits in bit_widths:
            for path in DETERMINISTIC_CUDA_PATHS:
                size_verdicts = [
                    (int(r["count"]), str(r["verdict"]))
                    for r in rows
                    if r["bits"] == bits and r["path"] == path.label
                ]
                if size_verdicts:
                    crossovers[f"{path.label}:{bits}"] = classify_crossover(size_verdicts)

    model_summary: dict[str, dict[str, int]] = {}
    if family == "model":
        bit_widths = sorted({r["bits"] for r in rows})
        for bits in bit_widths:
            for path in DETERMINISTIC_CUDA_PATHS:
                subset = [r for r in rows if r["bits"] == bits and r["path"] == path.label]
                if not subset:
                    continue
                model_summary[f"{path.label}:{bits}"] = {
                    "total": len(subset),
                    "faster": sum(1 for r in subset if r["verdict"] == "faster"),
                    "slower": sum(1 for r in subset if r["verdict"] == "slower"),
                    "inconclusive": sum(1 for r in subset if r["verdict"] == "inconclusive"),
                    "unstable": sum(1 for r in subset if r["verdict"] == "unstable"),
                    "magnitude_drift": sum(1 for r in subset if r["magnitude_drift"]),
                }

    scalar_rows: list[dict[str, Any]] = []
    for input_key, count, bits in cells:
        avx1 = run1.get((input_key, count, bits, AVX2_COMPARATOR.label))
        cmp1 = run1.get((input_key, count, bits, COMPARATOR.label))
        if avx1 is None or cmp1 is None:
            continue
        s_avx1 = avx1.get("statistics") or {}
        s_cmp1 = cmp1.get("statistics") or {}
        avx2 = (
            run2.get((input_key, count, bits, AVX2_COMPARATOR.label)) if run2 is not None else None
        )
        cmp2 = run2.get((input_key, count, bits, COMPARATOR.label)) if run2 is not None else None
        s_avx2 = (avx2.get("statistics") or {}) if avx2 is not None else None
        s_cmp2 = (cmp2.get("statistics") or {}) if cmp2 is not None else None
        scalar_rows.append(
            {
                "input_key": input_key,
                "count": count,
                "bits": bits,
                "run1_avx2_vs_scalar": s_avx1.get("speedup_vs_cpu"),
                "run2_avx2_vs_scalar": s_avx2.get("speedup_vs_cpu") if s_avx2 else None,
                "run1_scalar_median_ms": _median_ms(s_cmp1),
                "run1_avx2_median_ms": _median_ms(s_avx1),
                "run2_scalar_median_ms": _median_ms(s_cmp2),
                "run2_avx2_median_ms": _median_ms(s_avx2),
            }
        )

    return {
        "cells": rows,
        "crossovers": crossovers,
        "model_summary": model_summary,
        "scalar_comparator": scalar_rows,
    }


PREREGISTERED_TRIALS = 22
PREREGISTERED_REPS = 30
PREREGISTERED_SEEDS = {
    "case_order_seed": DEFAULT_CASE_ORDER_SEED,
    "input_seed": DEFAULT_INPUT_SEED,
    "compression_seed": DEFAULT_COMPRESSION_SEED,
}


def _validate_run(
    label: str,
    manifest: dict[str, Any],
    cases: list[dict[str, Any]],
) -> None:
    """Refuse a snapshot that is not a complete, clean, pre-registered evidence run."""
    conditions = manifest.get("run_conditions")
    if not isinstance(conditions, dict) or conditions.get("evidence") is not True:
        raise ValueError(f"{label}: not an evidence run")
    if manifest.get("all_cases_passed") is not True:
        raise ValueError(f"{label}: a case failed")
    parameters = manifest.get("matrix_parameters", {})
    if (
        parameters.get("trials") != PREREGISTERED_TRIALS
        or parameters.get("reps") != PREREGISTERED_REPS
    ):
        raise ValueError(
            f"{label}: trials and reps differ from the pre-registered "
            f"{PREREGISTERED_TRIALS} x {PREREGISTERED_REPS}"
        )
    for seed_key, seed in PREREGISTERED_SEEDS.items():
        if parameters.get(seed_key) != seed:
            raise ValueError(f"{label}: {seed_key} differs from the pre-registered {seed}")
    paths = parameters.get("paths") or []
    if set(paths) != {path.label for path in PUBLICATION_PATHS} or len(paths) != len(
        PUBLICATION_PATHS
    ):
        raise ValueError(
            f"{label}: paths differ from the {len(PUBLICATION_PATHS)} pre-registered paths"
        )
    present = {(_input_key(c), int(c["count"]), int(c["bits"]), _path_label(c)) for c in cases}
    missing = [
        f"{cell[0]}/{cell[1]}/{cell[2]}b/{path}"
        for cell in _cell_keys(cases)
        for path in paths
        if (*cell, path) not in present
    ]
    if missing:
        raise ValueError(f"{label}: missing cases: {', '.join(missing[:5])}")
    for case in cases:
        trial_medians = (case.get("statistics") or {}).get("trial_medians_ms")
        if not isinstance(trial_medians, list) or len(trial_medians) != PREREGISTERED_TRIALS:
            raise ValueError(f"{label}: {case.get('case_id')} lacks {PREREGISTERED_TRIALS} trials")


def _validate_pair(manifest1: dict[str, Any], manifest2: dict[str, Any]) -> None:
    """Refuse two runs that do not share revision, parameters, machine, toolchain, and masks."""
    git1 = manifest1.get("git_provenance", {})
    git2 = manifest2.get("git_provenance", {})
    # Two runs that both lack a field must not count as agreeing on it.
    if not git1.get("code_revision") or git1.get("code_revision") != git2.get("code_revision"):
        raise ValueError("code_revision differs between runs")
    parameters1 = manifest1.get("matrix_parameters")
    if parameters1 != manifest2.get("matrix_parameters"):
        raise ValueError("matrix_parameters differ between runs")
    for key in ("hardware", "toolkit_and_driver"):
        if not manifest1.get(key) or manifest1.get(key) != manifest2.get(key):
            raise ValueError(f"{key} differs between runs")
    stamp1 = manifest1.get("build_stamp") or {}
    stamp2 = manifest2.get("build_stamp") or {}
    if any(
        not stamp1.get(key) or stamp1.get(key) != stamp2.get(key)
        for key in ("revision", "binary_sha256")
    ):
        raise ValueError("build_stamp differs between runs")
    affinity1 = (manifest1.get("run_conditions") or {}).get("affinity") or {}
    affinity2 = (manifest2.get("run_conditions") or {}).get("affinity") or {}
    # "mask" is always recorded; "avx2_mask" is legitimately None when no AVX2 mask was set.
    if not affinity1.get("mask") or any(
        affinity1.get(key) != affinity2.get(key) for key in ("mask", "avx2_mask")
    ):
        raise ValueError("affinity masks differ between runs")


def analyze_snapshots(run1_dir: Path, run2_dir: Path | None = None) -> dict[str, Any]:
    """Run pre-registered C1, C2, and C3 analysis over one or two snapshots."""
    manifest1, raw_cases1 = read_snapshot(run1_dir)
    cases1 = [cast(dict[str, Any], c) for c in raw_cases1]
    _validate_run("run 1", cast(dict[str, Any], manifest1), cases1)
    family = str(
        manifest1.get("matrix_parameters", {}).get("input_family")
        or (cases1[0].get("input_family", "dense") if cases1 else "dense")
    )
    run1 = _index_run(cases1)
    cells = _cell_keys(cases1)

    manifest2: dict[str, Any] | None = None
    run2: dict[tuple[str, int, int, str], dict[str, Any]] | None = None
    if run2_dir is not None:
        m2, raw_cases2 = read_snapshot(run2_dir)
        manifest2 = cast(dict[str, Any], m2)
        cases2 = [cast(dict[str, Any], c) for c in raw_cases2]
        family2 = str(
            manifest2.get("matrix_parameters", {}).get("input_family")
            or (cases2[0].get("input_family", "dense") if cases2 else "dense")
        )
        if family2 != family:
            raise ValueError(f"input family mismatch between runs: {family} vs {family2}")
        _validate_run("run 2", manifest2, cases2)
        _validate_pair(cast(dict[str, Any], manifest1), manifest2)
        keys1 = {(_input_key(c), int(c["count"]), int(c["bits"]), _path_label(c)) for c in cases1}
        keys2 = {(_input_key(c), int(c["count"]), int(c["bits"]), _path_label(c)) for c in cases2}
        if keys1 != keys2:
            raise ValueError("cases differ between runs")
        run2 = _index_run(cases2)

    return {
        "input_family": family,
        "replicated": run2 is not None,
        "observation_mode": "replicated_two_run" if run2 is not None else "unreplicated_single_run",
        "run1": {
            "snapshot": run1_dir.name,
            "revision": manifest1.get("git_provenance", {}).get("code_revision_short"),
            "all_cases_passed": bool(manifest1.get("all_cases_passed")),
        },
        "run2": (
            {
                "snapshot": run2_dir.name,
                "revision": manifest2.get("git_provenance", {}).get("code_revision_short"),
                "all_cases_passed": bool(manifest2.get("all_cases_passed")),
            }
            if run2_dir is not None and manifest2 is not None
            else None
        ),
        "c1": _analyze_c1(cells, run1, run2),
        "c2": _analyze_c2(cells, run1, run2),
        "c3": _analyze_c3(family, cells, run1, run2),
    }


def _fmt_ratio(ratio: float | None, low: float | None, high: float | None) -> str:
    if ratio is None:
        return "—"
    if low is None or high is None:
        return f"{ratio:.3g}"
    return f"{ratio:.3g} [{low:.3g}, {high:.3g}]"


def render_analysis_markdown(analysis: dict[str, Any]) -> str:
    """Format the pre-registered analysis dictionary as a concise Markdown report."""
    mode = "two-run replicated" if analysis["replicated"] else "unreplicated single-run observation"
    lines = [
        f"# Study analysis ({analysis['input_family']}, {mode})",
        "",
        f"- Run 1: `{analysis['run1']['snapshot']}` (rev `{analysis['run1']['revision']}`)",
    ]
    if analysis["run2"] is not None:
        lines.append(
            f"- Run 2: `{analysis['run2']['snapshot']}` (rev `{analysis['run2']['revision']}`)"
        )
    else:
        lines.append("- Run 2: none (cells are unreplicated observations, not headline claims)")

    c1 = analysis["c1"]
    lines += [
        "",
        "## C1: Record identity",
        "",
        (
            f"Matched cells: {c1['matched_cells']}/{c1['total_cells']} "
            f"({c1['total_deterministic_cases']} deterministic cases, all_matched={c1['all_matched']})."
        ),
    ]
    if c1["mismatches"]:
        lines.append("")
        for m in c1["mismatches"]:
            lines.append(f"- MISMATCH: {m['input_key']} ({m['bits']}-bit, n={m['count']})")

    lines += [
        "",
        "## C2: Identity cost",
        "",
        "| Input | Bits | Side | Unord ms (R1) | End-to-end (R1) | Verdict | K1 (R1) | K1 verdict | Drift | Bytes match (R1) |",
        "|---|---:|---|---:|---|---|---|---|---|---|",
    ]
    for row in analysis["c2"]["cells"]:
        e2e = row["end_to_end"]
        k1 = row["k1"]
        u_ms = (
            f"{row['run1_unordered_median_ms']:.4g}"
            if row["run1_unordered_median_ms"] is not None
            else "—"
        )
        drift = bool(e2e["magnitude_drift"] or k1["magnitude_drift"])
        lines.append(
            f"| {row['input_key']} | {row['bits']} | {row['side']} | {u_ms} | "
            f"{_fmt_ratio(e2e['run1_ratio'], e2e['run1_ci_low'], e2e['run1_ci_high'])} | "
            f"{e2e['verdict']} | "
            f"{_fmt_ratio(k1['run1_ratio'], k1['run1_ci_low'], k1['run1_ci_high'])} | "
            f"{k1['verdict']} | {drift} | {row['run1_bytes_match']} |"
        )

    c3 = analysis["c3"]
    if c3["crossovers"]:
        lines += ["", "## C3: Pre-registered 5-branch crossovers", ""]
        for key, result in sorted(c3["crossovers"].items()):
            lines.append(f"- {key}: `{result['status']}` — {result['label']}")
    if c3["model_summary"]:
        lines += ["", "## C3: Model-family summary (no crossover)", ""]
        for key, counts in sorted(c3["model_summary"].items()):
            lines.append(
                f"- {key}: {counts['faster']}/{counts['total']} faster, "
                f"{counts['slower']} slower, {counts['inconclusive']} inconclusive, "
                f"{counts['unstable']} unstable, {counts['magnitude_drift']} magnitude-drift"
            )

    unstable_c3 = [r for r in c3["cells"] if r["verdict"] == "unstable"]
    drifted_c3 = [r for r in c3["cells"] if r["magnitude_drift"]]
    lines += [
        "",
        "## C3: Replication flags",
        "",
        f"- Unstable cells: {len(unstable_c3)}",
        f"- Magnitude-drift (>10%) cells: {len(drifted_c3)}",
        "",
    ]
    return "\n".join(lines)


def write_analysis(
    run1_dir: Path,
    run2_dir: Path | None = None,
    output_dir: Path | None = None,
) -> dict[str, Any]:
    analysis = analyze_snapshots(run1_dir, run2_dir)
    out = output_dir if output_dir is not None else derived_directory(run1_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "analysis.json"
    md_path = out / "analysis.md"
    json_path.write_text(
        json.dumps(analysis, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    md_path.write_text(
        render_analysis_markdown(analysis),
        encoding="utf-8",
        newline="\n",
    )
    return {"analysis": analysis, "json": json_path, "markdown": md_path}


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Apply pre-registered C1-C3 replication and crossover rules to snapshots",
    )
    parser.add_argument("run1", type=Path, help="Primary snapshot directory (Run 1)")
    parser.add_argument(
        "--run2",
        type=Path,
        default=None,
        help="Replicated snapshot directory (Run 2); omit for unreplicated observation mode",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Write analysis.json and analysis.md here instead of Run 1's derived/ directory",
    )
    args = parser.parse_args(argv)
    result = write_analysis(args.run1, args.run2, args.output_dir)
    print(result["json"])
    print(result["markdown"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
