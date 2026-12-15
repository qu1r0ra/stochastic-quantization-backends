"""Provenance: git state, build commands, hardware and toolchain, GPU state, binary lookup."""

from __future__ import annotations

import json
import os
import platform
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, NamedTuple

from stoquant.build_stamp import tree_fingerprint, verify_stamp

GPU_STATE_FIELDS = (
    "pstate",
    "clocks.sm",
    "clocks.mem",
    "clocks.max.sm",
    "temperature.gpu",
    "power.draw",
    "clocks_event_reasons.active",
)
GPU_STATE_FIELDS_LEGACY = (
    "pstate",
    "clocks.sm",
    "clocks.mem",
    "clocks.max.sm",
    "temperature.gpu",
    "power.draw",
    "clocks_throttle_reasons.active",
)
BUILD_RECIPE = "build-cuda"


@dataclass(frozen=True)
class BuildCommands:
    """Parsed build provenance with compile arguments kept out of its JSON record."""

    source: str
    commands: list[str]
    comparator_c: str
    avx2_c: str
    cuda_nvcc: str
    host_tokens: list[str] | None
    avx2_tokens: list[str] | None

    def as_record(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "commands": list(self.commands),
            "comparator_c": self.comparator_c,
            "avx2_c": self.avx2_c,
            "cuda_nvcc": self.cuda_nvcc,
        }


class VerifiedBinary(NamedTuple):
    path: Path
    stamp: dict[str, Any]


class VerifiedDeviceProbe(NamedTuple):
    attributes: dict[str, Any]
    stamp: dict[str, Any]


def find_binary(
    root: Path,
    *,
    require_cuda: bool = True,
    git_prov: dict[str, Any] | None = None,
    binary_name: str | None = None,
) -> VerifiedBinary:
    binary_name = binary_name or ("stoquant.exe" if os.name == "nt" else "stoquant")
    path = root / "build" / binary_name
    if not path.is_file():
        raise FileNotFoundError(
            f"stoquant binary not found at {path}. Build it first with just build-cuda."
        )
    git = collect_git_provenance(root) if git_prov is None else git_prov
    if git["code_revision"] == "unknown":
        raise RuntimeError("cannot verify a build stamp without git provenance")
    stamp = verify_stamp(
        root,
        path,
        revision=git["code_revision"],
        tree_dirty=git["git_dirty"],
        fingerprint=git["tree_fingerprint"],
        require_cuda=require_cuda,
        expected_recipe=("build-cpu", "build-cuda") if not require_cuda else "build-cuda",
    )
    return VerifiedBinary(path, stamp)


def query_device_attributes(root: Path, *, git_prov: dict[str, Any]) -> VerifiedDeviceProbe:
    """Verify the publication probe before reading its device constants."""

    name = "stream_probe.exe" if os.name == "nt" else "stream_probe"
    path = root / "build" / name
    if not path.is_file():
        raise FileNotFoundError(
            f"publication stream probe not found at {path}. Build it first with just build-stream-probe."
        )
    stamp = verify_stamp(
        root,
        path,
        revision=git_prov["code_revision"],
        tree_dirty=git_prov["git_dirty"],
        fingerprint=git_prov["tree_fingerprint"],
        require_cuda=False,
        expected_recipe="build-stream-probe",
    )
    attributes = json.loads(run_command([str(path), "--device-only"], root))
    if not isinstance(attributes, dict):
        raise TypeError("publication stream probe must return a JSON object")
    return VerifiedDeviceProbe(attributes, stamp)


def run_command(args: Sequence[str], cwd: Path) -> str:
    result = subprocess.run(
        args,
        cwd=cwd,
        capture_output=True,
        text=True,
        check=False,
    )
    if result.returncode != 0:
        detail = (result.stderr or result.stdout).strip()
        raise RuntimeError(f"Command {' '.join(args)} failed (exit {result.returncode}): {detail}")
    return result.stdout.strip()


def collect_git_provenance(root: Path) -> dict[str, Any]:
    try:
        rev = run_command(["git", "rev-parse", "HEAD"], root)
        short_rev = run_command(["git", "rev-parse", "--short", "HEAD"], root)
        status_output = run_command(["git", "status", "--porcelain"], root)
        dirty_files = [line for line in status_output.splitlines() if line.strip()]
        fingerprint = tree_fingerprint(root)
    except (subprocess.SubprocessError, OSError, RuntimeError):
        rev = "unknown"
        short_rev = "unknown"
        dirty_files = ["<git status unavailable>"]
        fingerprint = "unknown"
    return {
        "code_revision": rev,
        "code_revision_short": short_rev,
        "git_dirty": bool(dirty_files),
        "dirty_files": dirty_files,
        "tree_fingerprint": fingerprint,
    }


def collect_build_commands(stamp: dict[str, Any]) -> BuildCommands:
    """Read compiler commands from the verified binary's build stamp."""
    commands = stamp.get("commands")
    if not isinstance(commands, list) or not all(isinstance(command, str) for command in commands):
        raise RuntimeError("verified build stamp has invalid compiler commands")
    parsed = parse_build_commands(commands)
    return BuildCommands(
        source=f"verified build stamp ({stamp.get('recipe', 'unknown')})",
        commands=parsed.commands,
        comparator_c=parsed.comparator_c,
        avx2_c=parsed.avx2_c,
        cuda_nvcc=parsed.cuda_nvcc,
        host_tokens=parsed.host_tokens,
        avx2_tokens=parsed.avx2_tokens,
    )


def parse_build_commands(commands: Sequence[str]) -> BuildCommands:
    """Flags of the scalar comparator, the AVX2 comparator and the CUDA kernels.

    Each C entry is the compile of its own source file, so the per-file flags of the
    AVX2 translation unit never stand in for the scalar comparator's.
    """
    host_flags: list[str] | None = None
    avx2_flags: list[str] | None = None
    nvcc_flags: list[str] | None = None
    for command in commands:
        tokens = command.split()
        if tokens and tokens[0].endswith("with-msvc.ps1"):
            tokens = tokens[1:]
        if not tokens:
            continue
        tool = Path(tokens[0]).name.lower()
        compiles = any(t.lower() in ("/c", "-c") for t in tokens)
        sources = {t.replace("\\", "/").rsplit("/", 1)[-1] for t in tokens[1:]}
        if compiles and tool in ("cl.exe", "cl", "gcc", "cc", "clang"):
            if host_flags is None and "quantizer.c" in sources:
                host_flags = strip_compile_io(tokens[1:])
            elif avx2_flags is None and "quantizer_avx2.c" in sources:
                avx2_flags = strip_compile_io(tokens[1:])
        elif nvcc_flags is None and compiles and tool in ("nvcc", "nvcc.exe"):
            nvcc_flags = strip_compile_io(tokens[1:])

    return BuildCommands(
        source="parsed compile commands",
        commands=list(commands),
        comparator_c=" ".join(host_flags) if host_flags is not None else "unknown",
        avx2_c=" ".join(avx2_flags) if avx2_flags is not None else "unknown",
        cuda_nvcc=" ".join(nvcc_flags) if nvcc_flags is not None else "unknown",
        host_tokens=host_flags,
        avx2_tokens=avx2_flags,
    )


def strip_compile_io(tokens: Sequence[str]) -> list[str]:
    """Drop the compile switch, source file, and output path, keeping the flags."""
    kept: list[str] = []
    skip_next = False
    for token in tokens:
        if skip_next:
            skip_next = False
            continue
        lowered = token.lower()
        if lowered in ("/c", "-c"):
            continue
        if lowered == "-o":
            skip_next = True
            continue
        if lowered.startswith("/fo"):
            continue
        if lowered.endswith((".c", ".cu", ".obj", ".o")):
            continue
        kept.append(token)
    return kept


def _nvidia_smi_query(fields: Sequence[str], pci_bus_id: str | None = None) -> list[str] | None:
    cmd = ["nvidia-smi"]
    if pci_bus_id:
        cmd += ["-i", pci_bus_id]
    cmd += [f"--query-gpu={','.join(fields)}", "--format=csv,noheader"]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except (subprocess.SubprocessError, OSError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    values = [v.strip() for v in proc.stdout.strip().splitlines()[0].split(",")]
    return values if len(values) == len(fields) else None


def query_gpu_state(pci_bus_id: str | None = None) -> dict[str, str]:
    """Record the GPU's clock, power, and thermal state at one instant."""
    values = _nvidia_smi_query(GPU_STATE_FIELDS, pci_bus_id=pci_bus_id)
    if values is not None:
        state: dict[str, str] = dict(zip(GPU_STATE_FIELDS, values, strict=True))
        state["captured_at_utc"] = datetime.now(UTC).isoformat()
        return state
    legacy = _nvidia_smi_query(GPU_STATE_FIELDS_LEGACY, pci_bus_id=pci_bus_id)
    if legacy is not None:
        state = dict(zip(GPU_STATE_FIELDS, legacy, strict=True))
        state["clock_reason_source"] = "clocks_throttle_reasons.active"
        state["captured_at_utc"] = datetime.now(UTC).isoformat()
        return state
    return {"status": "unavailable"}


def _linux_cpu_model() -> str | None:
    cpuinfo = Path("/proc/cpuinfo")
    if not cpuinfo.is_file():
        return None
    for line in cpuinfo.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lower().startswith("model name") and ":" in line:
            return line.split(":", 1)[1].strip()
    return None


def _os_version_string() -> str:
    if os.name != "nt":
        os_release = Path("/etc/os-release")
        if os_release.is_file():
            for line in os_release.read_text(encoding="utf-8", errors="replace").splitlines():
                if line.startswith("PRETTY_NAME="):
                    return line.split("=", 1)[1].strip().strip('"')
    return platform.platform()


def _linux_numa_topology() -> dict[str, Any] | None:
    if os.name == "nt":
        return None
    node_root = Path("/sys/devices/system/node")
    if not node_root.is_dir():
        return None
    nodes: dict[str, str] = {}
    for entry in sorted(node_root.iterdir()):
        if entry.is_dir() and entry.name.startswith("node") and entry.name[4:].isdigit():
            cpulist = entry / "cpulist"
            if cpulist.is_file():
                nodes[entry.name] = cpulist.read_text(encoding="utf-8").strip()
    return {"nodes": nodes} if nodes else None


def collect_hardware_and_toolchain(root: Path, pci_bus_id: str | None = None) -> dict[str, Any]:
    # Host CPU
    host_cpu = (
        (_linux_cpu_model() if os.name != "nt" else None)
        or platform.processor()
        or os.environ.get("PROCESSOR_IDENTIFIER")
        or platform.machine()
    )

    # GPU name, compute cap, driver, PCIe, power limit, MIG
    gpu_name = "unknown"
    driver_version = "unknown"
    compute_cap = "unknown"
    pcie_gen_max = "unknown"
    pcie_width_max = "unknown"
    power_limit = "unknown"
    mig_mode = "unknown"
    gpu_fields = (
        "name",
        "driver_version",
        "compute_cap",
        "pcie.link.gen.max",
        "pcie.link.width.max",
        "power.limit",
        "mig.mode.current",
    )
    parts = _nvidia_smi_query(gpu_fields, pci_bus_id=pci_bus_id)
    if parts is not None:
        (
            gpu_name,
            driver_version,
            compute_cap,
            pcie_gen_max,
            pcie_width_max,
            power_limit,
            mig_mode,
        ) = parts
    else:
        basic = _nvidia_smi_query(("name", "driver_version", "compute_cap"), pci_bus_id=pci_bus_id)
        if basic is not None:
            gpu_name, driver_version, compute_cap = basic

    # CUDA toolkit version
    cuda_toolkit = "unknown"
    try:
        nvcc_out = subprocess.run(
            ["nvcc", "--version"],
            capture_output=True,
            text=True,
            check=False,
        )
        if nvcc_out.returncode == 0 and nvcc_out.stdout.strip():
            for line in nvcc_out.stdout.splitlines():
                if "release" in line:
                    cuda_toolkit = line.strip()
                    break
    except (subprocess.SubprocessError, OSError):
        pass

    # C compiler version
    c_compiler = "unknown"
    try:
        if os.name == "nt":
            script = root / "tools" / "with-msvc.ps1"
            if script.is_file():
                cl_proc = subprocess.run(
                    [
                        "powershell.exe",
                        "-NoProfile",
                        "-ExecutionPolicy",
                        "Bypass",
                        "-File",
                        str(script),
                        "cl.exe",
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                output = cl_proc.stderr or cl_proc.stdout
                for line in output.splitlines():
                    if "Microsoft (R) C/C++" in line or "Optimizing Compiler" in line:
                        c_compiler = line.strip()
                        break
        else:
            cc = os.environ.get("CC", "gcc")
            cc_out = subprocess.run([cc, "--version"], capture_output=True, text=True, check=False)
            if cc_out.returncode == 0:
                c_compiler = cc_out.stdout.splitlines()[0].strip()
    except (subprocess.SubprocessError, OSError):
        pass

    numa = _linux_numa_topology()
    return {
        "hardware": {
            "gpu_name": gpu_name,
            "compute_capability": compute_cap,
            "host_cpu": host_cpu,
            "os_version": _os_version_string(),
            "pcie_gen_max": pcie_gen_max,
            "pcie_width_max": pcie_width_max,
            "power_limit": power_limit,
            "mig_mode": mig_mode,
            **({"pci_bus_id": pci_bus_id} if pci_bus_id else {}),
            **({"numa_topology": numa} if numa is not None else {}),
        },
        "toolkit_and_driver": {
            "cuda_toolkit": cuda_toolkit,
            "driver_version": driver_version,
            "c_compiler": c_compiler,
        },
    }
