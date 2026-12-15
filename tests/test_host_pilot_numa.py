import contextlib
import os
from types import SimpleNamespace

import pytest

from stoquant import host, pilot


def test_list_processes_excludes_own_pid_and_parent(monkeypatch):
    own, parent = os.getpid(), os.getppid()
    assert host._without_self([own, parent, 4242, 7]) == [4242, 7]


def test_linux_list_processes_excludes_own_pid(monkeypatch):
    if host.os.name == "nt":
        pytest.skip("pgrep path is POSIX only")
    out = f"{os.getpid()}\n{os.getppid()}\n99\n"
    result = host.subprocess.CompletedProcess(args=["pgrep"], returncode=0, stdout=out, stderr="")
    monkeypatch.setattr(host.subprocess, "run", lambda *_a, **_k: result)
    assert host.list_processes("stoquant") == [99]


@pytest.mark.parametrize("requested", [None, "default"])
def test_linux_default_affinity_uses_gpu_numa_mask(monkeypatch, requested):
    calls = []

    def fake_numa(bus_id, inherited):
        calls.append((bus_id, inherited))
        return 0b1111, {"node": 1}

    monkeypatch.setattr(host.os, "name", "posix")
    monkeypatch.setattr(host, "get_process_affinity", lambda: 0xFF)
    monkeypatch.setattr(host, "resolve_linux_gpu_numa_affinity", fake_numa)
    monkeypatch.setattr(host, "process_affinity", lambda mask: contextlib.nullcontext())

    with host.benchmark_process_affinity(
        affinity_mask=requested, pci_bus_id="0000:01:00.0"
    ) as info:
        assert info["mask"] == 0b1111
        assert info["numa"] == {"node": 1}
        assert info["omp_env"] == {"OMP_PROC_BIND": "close", "OMP_PLACES": "cores"}
    assert calls == [("0000:01:00.0", 0xFF)]


def _stub_pilot(monkeypatch, attributes=None, raises=None):
    monkeypatch.setattr(pilot, "collect_git_provenance", lambda root: {"code_revision": "x"})
    monkeypatch.setattr(pilot, "find_binary", lambda *a, **k: SimpleNamespace(path="bin"))

    def probe(root, *, git_prov):
        if raises is not None:
            raise raises
        return SimpleNamespace(attributes=attributes)

    monkeypatch.setattr(pilot, "query_device_attributes", probe)


@pytest.mark.parametrize(
    ("attributes", "raises"),
    [({}, None), ({"pci_bus_id": ""}, None), (None, FileNotFoundError("missing probe"))],
)
def test_hub_pilot_fails_fast_without_a_pci_bus_id(monkeypatch, tmp_path, attributes, raises):
    _stub_pilot(monkeypatch, attributes, raises)
    with pytest.raises(RuntimeError, match="hub pilot"):
        pilot.run_thread_pilot(root=tmp_path, platform_kind="hub", trials=1, reps=1)


def test_hub_pilot_records_numa_and_omp_provenance(monkeypatch, tmp_path):
    _stub_pilot(monkeypatch, {"pci_bus_id": "0000:01:00.0"})

    @contextlib.contextmanager
    def fake_affinity(*, affinity_mask=None, pci_bus_id=None):
        assert pci_bus_id == "0000:01:00.0"
        yield {"mask": 0b1111, "numa": {"node": 1}, "omp_env": {"OMP_PLACES": "cores"}}

    monkeypatch.setattr(pilot, "benchmark_process_affinity", fake_affinity)
    monkeypatch.setattr(
        pilot,
        "_run_candidates",
        lambda *a, **k: [{"threads": 4, "mask": "default", "median_ms": 1.0}],
    )
    monkeypatch.setattr(pilot, "select_best_candidate", lambda c: c[0])

    result = pilot.run_thread_pilot(root=tmp_path, platform_kind="hub", trials=1, reps=1)

    assert result["pci_bus_id"] == "0000:01:00.0"
    assert result["numa_info"] == {"node": 1}
    assert result["omp_env"] == {"OMP_PLACES": "cores"}


def test_desktop_pilot_tests_full_and_off_core_0_masks(monkeypatch, tmp_path):
    _stub_pilot(monkeypatch)

    @contextlib.contextmanager
    def fake_affinity(*, affinity_mask=None, pci_bus_id=None):
        assert pci_bus_id is None
        yield {"mask": 0xFFF}

    seen = {}

    def fake_candidates(binary, mask_specs, base_threads, **_k):
        seen["masks"] = dict(mask_specs)
        seen["threads"] = tuple(base_threads)
        return [{"threads": 6, "mask_name": "off-core-0", "median_ms": 1.0}]

    monkeypatch.setattr(pilot, "benchmark_process_affinity", fake_affinity)
    monkeypatch.setattr(pilot, "_run_candidates", fake_candidates)

    result = pilot.run_thread_pilot(root=tmp_path, platform_kind="desktop", trials=1, reps=1)

    assert seen["masks"] == {
        "default": 0xFFF,
        "even-logical-cpus": 0x555,
        "off-core-0": 0xFFC,
        "even-off-core-0": 0x554,
    }
    assert seen["threads"] == (4, 5, 6, 8, 10, 12)
    assert result["platform"] == "desktop"
    assert result["selected"]["mask_name"] == "off-core-0"


def test_excluded_cpus_derive_from_the_applied_mask():
    assert host.excluded_cpus(0xFFF, 0xFFC) == [0, 1]
    assert host.excluded_cpus(0xFFF, 0xFFF) == []


def test_backend_affinity_process_masks_only_listed_backends(monkeypatch):
    applied = []

    @contextlib.contextmanager
    def fake_affinity(mask):
        applied.append(mask)
        yield

    class Inner:
        def __init__(self):
            self.calls = []

        def run(self, argv, *, creationflags=0):
            self.calls.append((list(argv), list(applied)))
            return "ok"

    monkeypatch.setattr(host, "process_affinity", fake_affinity)
    inner = Inner()
    wrapped = host.BackendAffinityProcess(inner, dict.fromkeys(host.AVX2_BACKENDS, 0xFFF))

    assert wrapped.run(["bin", "bench", "--backend", "cpu-avx2"]) == "ok"
    assert wrapped.run(["bin", "bench", "--backend", "cuda"]) == "ok"
    assert wrapped.run(["bin", "bench", "--backend", "cpu-avx2-unordered"]) == "ok"
    assert applied == [0xFFF, 0xFFF]
    assert [masks for _, masks in inner.calls] == [[0xFFF], [0xFFF], [0xFFF, 0xFFF]]
