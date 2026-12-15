"""Host control: readiness checks, process affinity, power-plan and HAGS probes."""

from __future__ import annotations

import contextlib
import ctypes
import json
import math
import os
import re
import subprocess
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from stoquant.provenance import collect_git_provenance, query_gpu_state

# The driver excludes no logical CPU by default. On the desktop, bench-matrix
# gets --affinity-mask without physical core 0 (logical CPUs 0 and 1) for the
# driver, scalar and CUDA processes. AVX2 processes get the pilot-selected mask
# through --avx2-affinity-mask.
EXCLUDED_LOGICAL_CPUS: tuple[int, ...] = ()
DESKTOP_EXCLUDED_LOGICAL_CPUS: tuple[int, ...] = (0, 1)
AVX2_BACKENDS: tuple[str, ...] = ("cpu-avx2", "cpu-avx2-unordered")

# Evidence runs require at least 4 GiB of available physical memory.
MIN_AVAILABLE_PHYSICAL_BYTES = 4 * 1024**3
# nvidia-smi clocks_event_reasons bits. GpuIdle and ApplicationsClocksSetting
# (used on managed A100 nodes) are benign.
CLOCK_EVENT_REASONS = {
    0x1: "GpuIdle",
    0x2: "ApplicationsClocksSetting",
    0x4: "SwPowerCap",
    0x8: "HwSlowdown",
    0x10: "SyncBoost",
    0x20: "SwThermalSlowdown",
    0x40: "HwThermalSlowdown",
    0x80: "HwPowerBrakeSlowdown",
    0x100: "DisplayClockSetting",
}
BENIGN_CLOCK_EVENTS = 0x1 | 0x2


def _checked_probe_output(proc: subprocess.CompletedProcess[str], name: str) -> str:
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip() or "no diagnostic output"
        raise RuntimeError(f"{name} exited with status {proc.returncode}: {detail}")
    if proc.stderr.strip():
        raise RuntimeError(f"{name} wrote to stderr: {proc.stderr.strip()}")
    return proc.stdout


def _parse_json_array(output: str, name: str) -> list[Any]:
    try:
        value = json.loads(output)
    except json.JSONDecodeError as error:
        raise RuntimeError(f"{name} returned unparseable JSON: {error.msg}") from None
    if not isinstance(value, list):
        raise RuntimeError(  # noqa: TRY004 - malformed tool output is a probe failure.
            f"{name} returned unparseable JSON: expected an array"
        )
    return value


def uptime_seconds() -> float:
    if os.name == "nt":
        kernel32 = ctypes.windll.kernel32
        kernel32.GetTickCount64.restype = ctypes.c_uint64
        uptime = kernel32.GetTickCount64() / 1000.0
    else:
        uptime = float(Path("/proc/uptime").read_text(encoding="utf-8").split()[0])
    if not math.isfinite(uptime) or uptime < 0:
        raise ValueError("uptime probe returned an invalid value")
    return uptime


def physical_memory_status() -> dict[str, int | float | None]:
    """Return physical memory totals and used percentage for readiness."""
    if os.name == "nt":

        class MemoryStatusEx(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]

        status = MemoryStatusEx()
        status.dwLength = ctypes.sizeof(status)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        global_memory_status_ex = kernel32.GlobalMemoryStatusEx
        global_memory_status_ex.argtypes = (ctypes.POINTER(MemoryStatusEx),)
        global_memory_status_ex.restype = ctypes.c_bool
        if not global_memory_status_ex(ctypes.byref(status)):
            raise ctypes.WinError(ctypes.get_last_error())
        total_bytes = int(status.ullTotalPhys)
        available_bytes = int(status.ullAvailPhys)
    else:
        meminfo_total, meminfo_avail = _linux_meminfo_bytes()
        cgroup_limit, cgroup_avail = _linux_cgroup_memory_bytes()
        total_bytes = meminfo_total
        if cgroup_limit is not None and cgroup_limit < total_bytes:
            total_bytes = cgroup_limit
        available_bytes = (
            min(meminfo_avail, cgroup_avail) if cgroup_avail is not None else meminfo_avail
        )
        if total_bytes <= 0 or available_bytes < 0 or available_bytes > total_bytes:
            raise ValueError("physical-memory probe returned invalid byte counts")
        return {
            "total_bytes": total_bytes,
            "available_bytes": available_bytes,
            "meminfo_available_bytes": meminfo_avail,
            "cgroup_available_bytes": cgroup_avail,
            "used_percent": (total_bytes - available_bytes) * 100.0 / total_bytes,
        }

    if total_bytes <= 0 or available_bytes < 0 or available_bytes > total_bytes:
        raise ValueError("physical-memory probe returned invalid byte counts")
    return {
        "total_bytes": total_bytes,
        "available_bytes": available_bytes,
        "used_percent": (total_bytes - available_bytes) * 100.0 / total_bytes,
    }


def _linux_meminfo_bytes() -> tuple[int, int]:
    meminfo = Path("/proc/meminfo")
    if meminfo.is_file():
        values: dict[str, int] = {}
        for line in meminfo.read_text(encoding="utf-8", errors="replace").splitlines():
            if ":" not in line:
                continue
            key, rest = line.split(":", 1)
            parts = rest.strip().split()
            if parts and parts[0].isdigit():
                values[key] = int(parts[0]) * 1024
        if "MemTotal" in values and "MemAvailable" in values:
            return values["MemTotal"], values["MemAvailable"]
    total_bytes = int(os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    available_bytes = int(os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE"))
    return total_bytes, available_bytes


def _linux_cgroup_memory_bytes() -> tuple[int | None, int | None]:
    v2_max = Path("/sys/fs/cgroup/memory.max")
    v2_cur = Path("/sys/fs/cgroup/memory.current")
    if v2_max.is_file() and v2_cur.is_file():
        raw_max = v2_max.read_text(encoding="utf-8").strip()
        raw_cur = v2_cur.read_text(encoding="utf-8").strip()
        if raw_max.isdigit() and raw_cur.isdigit():
            limit = int(raw_max)
            current = int(raw_cur)
            return limit, max(0, limit - current)
        return None, None
    v1_max = Path("/sys/fs/cgroup/memory/memory.limit_in_bytes")
    v1_cur = Path("/sys/fs/cgroup/memory/memory.usage_in_bytes")
    if v1_max.is_file() and v1_cur.is_file():
        raw_max = v1_max.read_text(encoding="utf-8").strip()
        raw_cur = v1_cur.read_text(encoding="utf-8").strip()
        if raw_max.isdigit() and raw_cur.isdigit():
            limit = int(raw_max)
            if limit < (1 << 60):
                return limit, max(0, limit - int(raw_cur))
    return None, None


def _without_self(pids: list[int]) -> list[int]:
    """Drop this process and its parent: a console-script launcher shares the name."""
    own = {os.getpid(), os.getppid()}
    return [pid for pid in pids if pid not in own]


def list_processes(name: str) -> list[int]:
    if os.name == "nt":
        script = (
            "$ErrorActionPreference = 'Stop'; "
            f"$ids = @(Get-Process | Where-Object {{ $_.ProcessName -eq '{name}' }} | "
            "ForEach-Object { $_.Id }); "
            "ConvertTo-Json -InputObject $ids -Compress"
        )
        proc = subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", script],
            capture_output=True,
            text=True,
            encoding="utf-8",
            check=False,
        )
        output = _checked_probe_output(proc, "list_processes").strip()
        ids = _parse_json_array(output, "list_processes")
        if any(type(pid) is not int or pid <= 0 for pid in ids):
            raise RuntimeError("list_processes returned an unparseable process ID")
        return _without_self(ids)
    else:
        proc = subprocess.run(["pgrep", "-x", name], capture_output=True, text=True, check=False)
        if proc.returncode == 1 and not proc.stderr.strip() and not proc.stdout.strip():
            return []
        output = _checked_probe_output(proc, "list_processes")
    pids = output.split()
    if any(not pid.isdecimal() for pid in pids):
        raise RuntimeError(f"list_processes returned unparseable output: {output.strip()!r}")
    return _without_self([int(pid) for pid in pids])


def query_power_plan() -> str:
    if os.name != "nt":
        return "unavailable"
    proc = subprocess.run(
        ["powercfg", "/getactivescheme"], capture_output=True, text=True, check=False
    )
    output = _checked_probe_output(proc, "query_power_plan").strip()
    guid = r"[0-9a-fA-F]{8}-(?:[0-9a-fA-F]{4}-){3}[0-9a-fA-F]{12}"
    if not re.search(guid, output):
        raise RuntimeError("query_power_plan returned unparseable output")
    return output


def query_ac_power() -> str:
    """Windows line status: online, offline (on battery), or unknown."""
    if os.name != "nt":
        return "unknown"

    class PowerStatus(ctypes.Structure):
        _fields_ = [
            ("ac_line_status", ctypes.c_ubyte),
            ("battery_flag", ctypes.c_ubyte),
            ("battery_life_percent", ctypes.c_ubyte),
            ("system_status_flag", ctypes.c_ubyte),
            ("battery_life_time", ctypes.c_ulong),
            ("battery_full_life_time", ctypes.c_ulong),
        ]

    status = PowerStatus()
    if not ctypes.windll.kernel32.GetSystemPowerStatus(ctypes.byref(status)):  # type: ignore[attr-defined]
        raise RuntimeError("GetSystemPowerStatus failed")
    return {0: "offline", 1: "online"}.get(status.ac_line_status, "unknown")


def query_hags() -> str:
    """Hardware-accelerated GPU scheduling: HwSchMode 2 is on, 1 is off, unset is the default."""
    if os.name != "nt":
        return "unavailable"
    import winreg

    try:
        with winreg.OpenKey(
            winreg.HKEY_LOCAL_MACHINE, r"SYSTEM\CurrentControlSet\Control\GraphicsDrivers"
        ) as key:
            value, _ = winreg.QueryValueEx(key, "HwSchMode")
    except FileNotFoundError:
        return "unset"
    if type(value) is not int:
        raise RuntimeError("query_hags returned an unparseable registry value")
    return str(value)


def probe_linux_load_context() -> dict[str, Any] | None:
    """Record /proc/loadavg and vmstat 1 3 idle% as shared-node context (not a hard gate)."""
    if os.name == "nt":
        return None
    context: dict[str, Any] = {}
    loadavg = Path("/proc/loadavg")
    if loadavg.is_file():
        context["loadavg"] = loadavg.read_text(encoding="utf-8").strip()
    try:
        proc = subprocess.run(["vmstat", "1", "3"], capture_output=True, text=True, check=False)
        if proc.returncode == 0 and proc.stdout.strip():
            lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
            idles = []
            for line in lines[2:]:
                cols = line.split()
                if len(cols) >= 15 and cols[14].isdigit():
                    idles.append(int(cols[14]))
            if idles:
                context["vmstat_idle_percent"] = idles
    except (subprocess.SubprocessError, OSError):
        pass
    return context or None


def probe_readiness_facts(
    root: Path, git_prov: dict[str, Any] | None = None, pci_bus_id: str | None = None
) -> dict[str, Any]:
    """Gather the machine facts the readiness check judges, plus context it only records."""
    probe_failures: dict[str, str] = {}
    context_probe_failures: dict[str, str] = {}

    def probe(name: str, call: Any, fallback: Any) -> Any:
        try:
            return call()
        except Exception as error:  # noqa: BLE001 - readiness names every failed probe.
            detail = str(error).strip() or type(error).__name__
            probe_failures[name] = f"{type(error).__name__}: {detail}"
            return fallback

    gpu_state = probe(
        "query_gpu_state",
        (lambda: query_gpu_state(pci_bus_id=pci_bus_id)) if pci_bus_id else query_gpu_state,
        {},
    )
    if not isinstance(gpu_state, dict):
        probe_failures["query_gpu_state"] = "returned an unparseable result"
        gpu_state = {}
    git_info = (
        git_prov
        if git_prov is not None
        else probe("collect_git_provenance", lambda: collect_git_provenance(root), {})
    )
    if not isinstance(git_info, dict) or not isinstance(git_info.get("dirty_files"), list):
        probe_failures["collect_git_provenance"] = "returned an unparseable result"
        dirty_files: list[str] = ["<git status unavailable>"]
    else:
        dirty_files = git_info["dirty_files"]

    facts: dict[str, Any] = {
        "physical_memory": probe("physical_memory_status", physical_memory_status, {}),
        "stoquant_pids": probe("list_processes", lambda: list_processes("stoquant"), []),
        "git_dirty_files": dirty_files,
        "gpu_clock_event_reasons": gpu_state.get("clocks_event_reasons.active"),
        "power_plan": probe("query_power_plan", query_power_plan, "unavailable"),
        "hags_hwschmode": probe("query_hags", query_hags, "unavailable"),
        "ac_power": probe("query_ac_power", query_ac_power, "unknown"),
    }
    load_ctx = probe_linux_load_context()
    if load_ctx is not None:
        facts["host_load_context"] = load_ctx
    try:
        facts["uptime_seconds"] = uptime_seconds()
    except Exception as error:  # noqa: BLE001 - uptime is recorded context, not a readiness gate.
        detail = str(error).strip() or type(error).__name__
        context_probe_failures["uptime_seconds"] = f"{type(error).__name__}: {detail}"
        facts["uptime_seconds"] = None
    if probe_failures:
        facts["probe_failures"] = probe_failures
    if context_probe_failures:
        facts["context_probe_failures"] = context_probe_failures
    return facts


def check_readiness(facts: dict[str, Any]) -> list[str]:
    """Named reasons the machine is not ready for an evidence sweep; empty when ready."""
    probe_failures = facts.get("probe_failures", {})
    if not isinstance(probe_failures, dict):
        failures = ["host probe failed: probe_readiness_facts: unparseable failure details"]
        failed_probe_names: set[str] = set()
    else:
        failures = [
            f"host probe failed: {name}: {detail}"
            for name, detail in sorted(probe_failures.items())
        ]
        failed_probe_names = set(probe_failures)
    memory = facts.get("physical_memory")
    if (
        not isinstance(memory, dict)
        or type(memory.get("total_bytes")) is not int
        or type(memory.get("available_bytes")) is not int
        or memory["total_bytes"] <= 0
        or memory["available_bytes"] < 0
        or memory["available_bytes"] > memory["total_bytes"]
    ):
        if "physical_memory_status" not in failed_probe_names:
            failures.append("host probe failed: physical_memory_status: invalid memory facts")
    elif memory["available_bytes"] < MIN_AVAILABLE_PHYSICAL_BYTES:
        failures.append(
            f"available physical memory {memory['available_bytes'] / 1024**3:.2f} GiB "
            f"is below {MIN_AVAILABLE_PHYSICAL_BYTES / 1024**3:.0f} GiB minimum"
        )
    if facts.get("ac_power") == "offline":
        failures.append("running on battery; connect AC power")
    if facts["stoquant_pids"]:
        pids = ", ".join(str(pid) for pid in facts["stoquant_pids"])
        failures.append(f"stoquant already running (pid {pids})")
    raw_reasons = facts.get("gpu_clock_event_reasons")
    mig_na = isinstance(raw_reasons, str) and raw_reasons.strip() in {"[N/A]", "N/A"}
    if not mig_na:
        try:
            reasons = int(raw_reasons, 16) if isinstance(raw_reasons, str) else None
        except (TypeError, ValueError):
            reasons = None
        if reasons is None:
            if "query_gpu_state" not in failed_probe_names:
                failures.append(
                    "host probe failed: query_gpu_state: GPU clock-event reasons unavailable"
                )
        else:
            active = reasons & ~BENIGN_CLOCK_EVENTS
            if active:
                names = [name for bit, name in CLOCK_EVENT_REASONS.items() if active & bit]
                failures.append(
                    f"GPU clock-event reasons active: {', '.join(names) or hex(active)}"
                )
    return failures


def affinity_mask_excluding(excluded: Sequence[int], current_mask: int) -> int:
    mask = current_mask
    for cpu in excluded:
        mask &= ~(1 << cpu)
    if mask == 0:
        raise RuntimeError(f"no logical CPU left after excluding {list(excluded)}")
    return mask


def _kernel32() -> Any:
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    kernel32.GetProcessAffinityMask.argtypes = (
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.POINTER(ctypes.c_size_t),
    )
    kernel32.SetProcessAffinityMask.argtypes = (ctypes.c_void_p, ctypes.c_size_t)
    return kernel32


def excluded_cpus(previous_mask: int, mask: int) -> list[int]:
    """Logical CPUs in the previous mask that the applied mask leaves out."""
    removed = previous_mask & ~mask
    return [cpu for cpu in range(removed.bit_length()) if (removed >> cpu) & 1]


def get_process_affinity() -> int:
    if os.name == "nt":
        kernel32 = _kernel32()
        process_mask = ctypes.c_size_t()
        system_mask = ctypes.c_size_t()
        if not kernel32.GetProcessAffinityMask(
            kernel32.GetCurrentProcess(), ctypes.byref(process_mask), ctypes.byref(system_mask)
        ):
            raise ctypes.WinError(ctypes.get_last_error())
        return process_mask.value
    return sum(1 << cpu for cpu in os.sched_getaffinity(0))


def set_process_affinity(mask: int) -> None:
    """Restrict this process; every child it starts inherits the mask."""
    if os.name == "nt":
        kernel32 = _kernel32()
        if not kernel32.SetProcessAffinityMask(kernel32.GetCurrentProcess(), mask):
            raise ctypes.WinError(ctypes.get_last_error())
        return
    os.sched_setaffinity(0, {cpu for cpu in range(mask.bit_length()) if mask >> cpu & 1})


@contextlib.contextmanager
def process_affinity(mask: int) -> Iterator[None]:
    previous = get_process_affinity()
    set_process_affinity(mask)
    try:
        yield
    finally:
        set_process_affinity(previous)


def _argv_backend(argv: Sequence[str]) -> str | None:
    args = list(argv)
    for index, arg in enumerate(args[:-1]):
        if arg == "--backend":
            return args[index + 1]
    return None


@dataclass(frozen=True)
class BackendAffinityProcess:
    """Start each process of a listed backend under that backend's affinity mask.

    The child inherits the mask. A process of any other backend keeps the driver's mask.
    """

    inner: Any
    backend_masks: Mapping[str, int]

    def run(self, argv: Sequence[str], *, creationflags: int = 0) -> Any:
        backend = _argv_backend(argv)
        mask = self.backend_masks.get(backend) if backend is not None else None
        if mask is None:
            return self.inner.run(argv, creationflags=creationflags)
        with process_affinity(mask):
            return self.inner.run(argv, creationflags=creationflags)


def parse_cpulist(text: str) -> set[int]:
    """Parse a Linux cpulist string such as '0-3,8,10-11' into a set of CPU IDs."""
    cpus: set[int] = set()
    for part in text.strip().split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo_s, hi_s = part.split("-", 1)
            cpus.update(range(int(lo_s), int(hi_s) + 1))
        else:
            cpus.add(int(part))
    return cpus


def parse_affinity_mask(spec: str | int, available_mask: int) -> int:
    """Parse an explicit affinity mask (hex/int, 'default', or 'even-logical-cpus')."""
    if isinstance(spec, int):
        mask = spec
    else:
        cleaned = spec.strip().lower()
        if cleaned == "default":
            return available_mask
        if cleaned == "even-logical-cpus":
            mask = sum(
                1 << cpu
                for cpu in range(available_mask.bit_length())
                if (available_mask >> cpu) & 1 and cpu % 2 == 0
            )
        else:
            mask = int(cleaned, 0)
    mask &= available_mask
    if mask == 0:
        raise RuntimeError(
            f"affinity mask {spec!r} leaves no logical CPUs in {hex(available_mask)}"
        )
    return mask


def _sysfs_pci_candidates(pci_bus_id: str) -> list[str]:
    lowered = pci_bus_id.strip().lower()
    candidates = []
    # nvidia-smi emits 8-hex-digit domains (00000000:d8:00.0); sysfs uses 4-digit (0000:d8:00.0).
    if len(lowered) >= 9 and lowered.startswith("0000") and lowered[8] == ":":
        candidates.append(lowered[4:])
    candidates.append(lowered)
    return candidates


def resolve_linux_gpu_numa_affinity(
    pci_bus_id: str | None, inherited_mask: int
) -> tuple[int, dict[str, Any]]:
    """Intersect GPU-local NUMA node CPUs with inherited cpuset; fall back cleanly."""
    info: dict[str, Any] = {
        "pci_bus_id": pci_bus_id,
        "numa_node": None,
        "fallback": None,
    }
    if os.name == "nt" or not pci_bus_id:
        return inherited_mask, info
    numa_path: Path | None = None
    for cand in _sysfs_pci_candidates(pci_bus_id):
        path = Path("/sys/bus/pci/devices") / cand / "numa_node"
        if path.is_file():
            numa_path = path
            break
    if numa_path is None:
        info["fallback"] = "sysfs numa_node file not found; kept inherited cpuset"
        return inherited_mask, info
    try:
        node_id = int(numa_path.read_text(encoding="utf-8").strip())
    except ValueError:
        info["fallback"] = "unparseable numa_node; kept inherited cpuset"
        return inherited_mask, info
    info["numa_node"] = node_id
    if node_id < 0:
        info["fallback"] = f"numa_node={node_id} (< 0); kept inherited cpuset"
        return inherited_mask, info
    cpulist_path = Path(f"/sys/devices/system/node/node{node_id}/cpulist")
    if not cpulist_path.is_file():
        info["fallback"] = f"node{node_id} cpulist missing; kept inherited cpuset"
        return inherited_mask, info
    node_cpus = parse_cpulist(cpulist_path.read_text(encoding="utf-8"))
    node_mask = sum(1 << cpu for cpu in node_cpus)
    intersected = inherited_mask & node_mask
    if intersected == 0:
        info["fallback"] = f"node{node_id} has no overlap with inherited cpuset; kept inherited"
        return inherited_mask, info
    return intersected, info


@contextlib.contextmanager
def benchmark_process_affinity(
    *,
    affinity_mask: str | int | None = None,
    pci_bus_id: str | None = None,
) -> Iterator[dict[str, Any]]:
    """Apply explicit affinity or Linux GPU-local NUMA affinity; excludes no CPU by default.

    No mask, or 'default', on Linux with a PCI bus id selects the GPU-local NUMA mask.
    """
    previous_mask = get_process_affinity()
    numa_info: dict[str, Any] | None = None
    default_requested = affinity_mask is None or (
        isinstance(affinity_mask, str) and affinity_mask.strip().lower() == "default"
    )
    if os.name != "nt" and pci_bus_id and default_requested:
        mask, numa_info = resolve_linux_gpu_numa_affinity(pci_bus_id, previous_mask)
    elif affinity_mask is not None:
        mask = parse_affinity_mask(affinity_mask, previous_mask)
    else:
        mask = previous_mask

    prev_omp_bind = os.environ.get("OMP_PROC_BIND")
    prev_omp_places = os.environ.get("OMP_PLACES")
    set_omp = os.name != "nt"
    if set_omp:
        os.environ["OMP_PROC_BIND"] = "close"
        os.environ["OMP_PLACES"] = "cores"
    try:
        with process_affinity(mask):
            yield {
                "excluded_logical_cpus": excluded_cpus(previous_mask, mask),
                "mask": mask,
                "previous_mask": previous_mask,
                "requested_affinity_mask": str(affinity_mask)
                if affinity_mask is not None
                else None,
                **({"numa": numa_info} if numa_info is not None else {}),
                **(
                    {"omp_env": {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}}
                    if set_omp
                    else {}
                ),
            }
    finally:
        if set_omp:
            if prev_omp_bind is None:
                os.environ.pop("OMP_PROC_BIND", None)
            else:
                os.environ["OMP_PROC_BIND"] = prev_omp_bind
            if prev_omp_places is None:
                os.environ.pop("OMP_PLACES", None)
            else:
                os.environ["OMP_PLACES"] = prev_omp_places
