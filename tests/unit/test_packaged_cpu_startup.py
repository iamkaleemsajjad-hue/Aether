"""Verify the native AEG load order without requiring any compiler or accelerator."""

from __future__ import annotations

import hashlib
from types import SimpleNamespace

import pytest

from aether.kernels import native_cpu
from aether.runtime import aeg_loader


def _package(tmp_path):
    library = tmp_path / "embedded.dll"
    library.write_bytes(b"non-executable unit test payload")
    desc = {
        "backend": "native_cpu",
        "path": library.name,
        "sha256": hashlib.sha256(library.read_bytes()).hexdigest(),
        "build_identity": native_cpu.NativeCPUKernels.reference().build_identity(),
    }
    return SimpleNamespace(root=tmp_path, metadata={"kernel_artifacts": [desc]}), desc


def _unexpected(*args, **kwargs):
    pytest.fail("unexpected compiler discovery or library load")


def test_standalone_package_binds_without_discovery(tmp_path, monkeypatch):
    """Use the real digest and binding checks with an inert loader and fake ABI."""
    package, desc = _package(tmp_path)
    symbols = {k: SimpleNamespace() for k in native_cpu._SIGNATURES}
    local = SimpleNamespace(**symbols)
    monkeypatch.setenv("AETHER_KERNEL_CACHE", str(tmp_path / "kernel-cache"))
    monkeypatch.setattr(aeg_loader, "get_native_kernels", _unexpected)
    monkeypatch.setattr(native_cpu, "detect_toolchain", _unexpected)
    monkeypatch.setattr(native_cpu, "_open_shared_library", lambda *_: local)
    result = aeg_loader._prepare_native_kernels(package)
    assert result.is_native and result.toolchain is None
    assert result.build_identity() == desc["build_identity"]
    assert result.library_path.parent == tmp_path / "kernel-cache"
    assert all(symbol.argtypes for symbol in symbols.values())


@pytest.mark.parametrize("reason", ["missing", "mismatched", "incompatible", "unloadable"])
def test_local_provider_used_if_packaged_kernel_is_unavailable(tmp_path, monkeypatch, reason):
    """Fallback keeps the previous independently owned host provider."""
    package, desc = _package(tmp_path)
    singleton = native_cpu.NativeCPUKernels.reference()
    probes = []
    monkeypatch.setattr(
        aeg_loader, "get_native_kernels", lambda: probes.append("host") or singleton
    )
    monkeypatch.setenv("AETHER_KERNEL_CACHE", str(tmp_path / "kernel-cache"))
    monkeypatch.setattr(native_cpu, "_open_shared_library", _unexpected)
    if reason == "missing":
        desc["path"] = "not-present.dll"
    elif reason == "mismatched":
        desc["sha256"] = "0" * 64
    elif reason == "incompatible":
        desc["build_identity"]["required_cpu_features"] = ["unknown-instruction"]
    else:

        def unavailable(*args):
            probes.append("load")
            raise OSError("missing dependency")

        monkeypatch.setattr(native_cpu, "_open_shared_library", unavailable)
    result = aeg_loader._prepare_native_kernels(package)
    assert probes == (["load", "host"] if reason == "unloadable" else ["host"])
    assert result is not singleton and not result.is_native
    assert singleton.build_error is None


@pytest.mark.parametrize("field,value", [("sha256", ""), ("path", "../untrusted")])
def test_malformed_package_is_rejected_before_discovery(tmp_path, monkeypatch, field, value):
    """Reject invalid path or missing digest before considering a host fallback."""
    package, desc = _package(tmp_path)
    desc[field] = value
    monkeypatch.setattr(aeg_loader, "get_native_kernels", _unexpected)
    monkeypatch.setattr(native_cpu, "_open_shared_library", _unexpected)
    with pytest.raises(aeg_loader.AEGLoadError):
        aeg_loader._prepare_native_kernels(package)


def test_windows_retry_keeps_host_dll_dependency_resolution(tmp_path, monkeypatch):
    """A package from a different host may require the local compiler's DLLs."""
    package, _ = _package(tmp_path)
    monkeypatch.setattr(aeg_loader, "os", SimpleNamespace(name="nt"))
    candidate = native_cpu.NativeCPUKernels.reference()
    candidate.toolchain = native_cpu.CompilerToolchain("msvc", "verified", is_msvc=True)
    calls = []

    def open_library(provider, path, *, expected_sha256, build_identity):
        calls.append((provider.toolchain, path, expected_sha256, build_identity))
        return provider.toolchain is not None

    monkeypatch.setattr(aeg_loader, "get_native_kernels", lambda: candidate)
    monkeypatch.setattr(native_cpu.NativeCPUKernels, "load_library", open_library)
    result = aeg_loader._prepare_native_kernels(package)
    assert len(calls) == 2 and calls[0][1:] == calls[1][1:]
    assert calls[0][0] is None and calls[1][0] == candidate.toolchain
    assert result is not candidate and result.toolchain == candidate.toolchain


def test_packaged_dependency_hint_cannot_select_an_artifact_path(tmp_path, monkeypatch):
    """Only independently found absolute paths with matching host metadata qualify."""
    local = tmp_path / "bin" / "g++.exe"
    local.parent.mkdir()
    local.write_bytes(b"inert placeholder")
    info = local.stat()
    expected = {
        "name": "g++",
        "executable": str(local.resolve()),
        "size_bytes": info.st_size,
        "modified_ns": info.st_mtime_ns,
    }
    monkeypatch.setattr(native_cpu, "_find_executable", lambda name: str(local))
    monkeypatch.setattr(native_cpu, "detect_toolchain", _unexpected)
    helper = native_cpu._packaged_windows_dependency_hint
    assert helper({"compiler": expected}).executable == str(local.resolve())
    for key, wrong in (
        ("name", "not-a-driver"),
        ("executable", str(tmp_path / "arbitrary" / local.name)),
        ("size_bytes", -1),
        ("modified_ns", -1),
    ):
        assert helper({"compiler": {**expected, key: wrong}}) is None
    assert helper({"compiler": []}) is None
    monkeypatch.chdir(local.parent)
    assert helper({"compiler": expected}) is None
    monkeypatch.setattr(native_cpu, "_find_executable", lambda name: local.name)
    assert helper({"compiler": expected}) is None
