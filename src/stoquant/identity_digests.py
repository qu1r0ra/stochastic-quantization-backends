"""Cross-backend and cross-geometry SHA-256 identity digest verification (C1)."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from pathlib import Path
from typing import Any

from stoquant import layout
from stoquant.inputs import (
    DEFAULT_INPUT_SEED,
    generate_family_inputs,
)
from stoquant.provenance import (
    collect_git_provenance,
    collect_hardware_and_toolchain,
    find_binary,
    query_device_attributes,
)
from stoquant.runner import (
    DEFAULT_COMPRESSION_SEED,
    REAL_BENCH_PROCESS,
    BenchProcess,
    compress_args,
)

CUDA_GEOMETRIES: tuple[tuple[int, int | None], ...] = (
    (256, None),
    (32, 1),
    (128, 7),
    (512, 1),
    (1024, 3),
)
PINNED_BITS: tuple[int, ...] = (4, 8)
MODEL_TENSOR_NAME = "layer1.0.conv1.weight"


def _geometry_label(block_size: int, grid_size: int | None) -> str:
    return f"cuda_b{block_size}_g{'auto' if grid_size is None else grid_size}"


def _prepare_pinned_inputs(tmp_dir: Path) -> list[tuple[str, Path, int]]:
    dense = generate_family_inputs(
        "dense", (1 << 14, (1 << 14) + 3), tmp_dir / "dense", DEFAULT_INPUT_SEED
    )
    sparse = generate_family_inputs("sparse", (1 << 14,), tmp_dir / "sparse", DEFAULT_INPUT_SEED)
    model = generate_family_inputs(
        "model", (), tmp_dir / "model", DEFAULT_INPUT_SEED, model_tensors="all"
    )
    model_key = f"model_{MODEL_TENSOR_NAME}"
    if model_key not in model:
        raise RuntimeError(f"model tensor {MODEL_TENSOR_NAME!r} not found in generated model set")
    sparse_item = next(iter(sparse.values()))
    return [
        ("dense_2p14", dense[f"n{1 << 14}"].path, 1 << 14),
        ("dense_2p14_plus_3", dense[f"n{(1 << 14) + 3}"].path, (1 << 14) + 3),
        ("sparse_2p14", sparse_item.path, sparse_item.provenance["count"]),
        (
            model_key,
            model[model_key].path,
            model[model_key].provenance["count"],
        ),
    ]


def run_identity_digests(
    *,
    root: Path,
    binary: Path | None = None,
    k1: str = "optimized",
    seed: int = DEFAULT_COMPRESSION_SEED,
    tensor_id: int = 0,
    invocation_id: int = 0,
    include_cuda: bool = True,
    process: BenchProcess = REAL_BENCH_PROCESS,
) -> dict[str, Any]:
    """Run C1 identity-digest checks across scalar C, AVX2, and 5 CUDA geometries."""
    git_prov = collect_git_provenance(root)
    if binary is None:
        binary = find_binary(root, require_cuda=include_cuda, git_prov=git_prov).path
    pci_bus_id: str | None = None
    if include_cuda:
        raw_bus = query_device_attributes(root, git_prov=git_prov).attributes.get("pci_bus_id")
        pci_bus_id = raw_bus if isinstance(raw_bus, str) and raw_bus else None
    toolchain = collect_hardware_and_toolchain(root, pci_bus_id=pci_bus_id)

    records: list[dict[str, Any]] = []
    all_matched = True

    with tempfile.TemporaryDirectory() as tmp_name:
        tmp_dir = Path(tmp_name)
        pinned = _prepare_pinned_inputs(tmp_dir)
        for input_name, input_path, count in pinned:
            for bits in PINNED_BITS:
                digests: dict[str, str] = {}
                for backend in ("cpu", "cpu-avx2"):
                    out_file = tmp_dir / f"{input_name}_b{bits}_{backend}.msq"
                    cmd = compress_args(
                        binary,
                        input_path,
                        out_file,
                        seed=seed,
                        bits=bits,
                        tensor_id=tensor_id,
                        invocation_id=invocation_id,
                        backend=backend,
                        k1=k1,
                    )
                    proc = process.run(cmd)
                    if proc.returncode != 0:
                        raise RuntimeError(
                            f"{backend} compress failed on {input_name} ({bits}-bit): "
                            f"{proc.stderr.strip()}"
                        )
                    digests[backend] = hashlib.sha256(out_file.read_bytes()).hexdigest()

                if include_cuda:
                    for block_size, grid_size in CUDA_GEOMETRIES:
                        label = _geometry_label(block_size, grid_size)
                        out_file = tmp_dir / f"{input_name}_b{bits}_{label}.msq"
                        cmd = [
                            *compress_args(
                                binary,
                                input_path,
                                out_file,
                                seed=seed,
                                bits=bits,
                                tensor_id=tensor_id,
                                invocation_id=invocation_id,
                                backend="cuda",
                                k1=k1,
                            ),
                            "--block-size",
                            str(block_size),
                        ]
                        if grid_size is not None:
                            cmd += ["--grid-size", str(grid_size)]
                        proc = process.run(cmd)
                        if proc.returncode != 0:
                            raise RuntimeError(
                                f"{label} compress failed on {input_name} ({bits}-bit): "
                                f"{proc.stderr.strip()}"
                            )
                        digests[label] = hashlib.sha256(out_file.read_bytes()).hexdigest()

                unique = set(digests.values())
                matched = len(unique) == 1
                if not matched:
                    all_matched = False
                records.append(
                    {
                        "input": input_name,
                        "count": count,
                        "bits": bits,
                        "matched": matched,
                        "sha256": next(iter(unique)) if matched else None,
                        "digests": digests,
                    }
                )

    return {
        "k1": k1,
        "seed": seed,
        "tensor_id": tensor_id,
        "invocation_id": invocation_id,
        "git_provenance": git_prov,
        "hardware": toolchain["hardware"],
        "toolkit_and_driver": toolchain["toolkit_and_driver"],
        "all_matched": all_matched,
        "entries": records,
    }


def main(argv: list[str] | None = None, prog: str | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=prog,
        description="Verify byte-identical SHA-256 digests across scalar C, AVX2, and 5 CUDA geometries",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--cpu-only", action="store_true", help="Check scalar C and AVX2 only")
    args = parser.parse_args(argv)
    result = run_identity_digests(root=layout.ROOT, include_cuda=not args.cpu_only)
    encoded = json.dumps(result, indent=2)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + "\n", encoding="utf-8")
    print(encoded)
    if not result["all_matched"]:
        print("identity-digests: MISMATCH DETECTED", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
