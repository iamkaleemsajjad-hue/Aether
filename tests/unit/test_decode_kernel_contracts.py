"""Decode kernel contracts for fresh builds, legacy libraries and NumPy."""

from __future__ import annotations

import subprocess
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest

from aether.kernels.native_cpu import NativeCPUKernels, get_native_kernels


def test_snapshot_policy_is_request_local_and_never_serialized():
    from aether.runtime.cpu_engine import KVCache

    temporary = KVCache(1)
    temporary._retain_outputs = False
    assert KVCache(1)._retain_outputs
    assert "_retain_outputs" not in {entry.name for entry in fields(temporary)}


@pytest.mark.parametrize("flag", ["-fopenmp", "/openmp"])
def test_temporary_compiler_probe_links_openmp_without_spawning_workers(monkeypatch, flag):
    from aether.kernels import native_cpu

    def inspect_probe(cmd, **kwargs):
        source = (Path(kwargs["cwd"]) / "probe.cpp").read_text(encoding="utf-8")
        assert "#pragma omp parallel for num_threads(1)" in source
        return subprocess.CompletedProcess(cmd, 1, stderr=b"probe inspected")

    monkeypatch.setattr(native_cpu, "_PROBE_FAILURES", {})
    monkeypatch.setattr(native_cpu.subprocess, "run", inspect_probe)
    compiler = native_cpu.CompilerToolchain("probe", "example", base_flags=(flag,))
    assert not native_cpu._verify_toolchain(compiler)
    assert "probe inspected" in native_cpu.compiler_probe_failures()["example"]


@pytest.fixture(scope="module")
def compiled():
    kernels = get_native_kernels()
    if kernels.toolchain is None:
        pytest.skip("No host compiler")
    assert kernels.ensure_compiled(), kernels.build_error
    return kernels


@pytest.mark.parametrize("value", [3.0, np.inf, np.nan])
def test_greedy_selects_first_even_across_thread_partitions(compiled, value):
    scores = np.full(32768, -7.0, np.float32)
    scores[9::4096] = value
    for _ in range(24):
        assert compiled.argmax(scores) == int(scores.argmax()) == 9
        # This symbol is also callable directly from an emitted library.
        assert compiled._lib.aether_argmax(scores, scores.size) == 9


def test_legacy_parallel_reduction_is_not_used_for_token_selection():
    class OldLibrary:
        def aether_argmax(self, *_):
            raise AssertionError("Legacy reducer can choose any tied partition")

    kernels = NativeCPUKernels.reference()
    kernels._lib = OldLibrary()
    assert kernels.argmax(np.array([1.0, 2.0, 2.0])) == 1


@pytest.mark.parametrize("width", [512, 513, 1025])
def test_online_attention_writes_every_channel(compiled, width):
    rng = np.random.default_rng(7)
    q = rng.standard_normal((4, width), dtype=np.float32)
    k = rng.standard_normal((9, 2, width), dtype=np.float32)
    v = rng.standard_normal(k.shape, dtype=np.float32)
    expected = NativeCPUKernels.reference().flash_attn(q, k, v, 2)
    actual = compiled.flash_attn(q, k, v, 2)
    out = np.full_like(q, np.nan)
    compiled._lib.aether_flash_attn(q, k, v, out, 4, 2, len(k), width, width**-0.5)
    for result in (actual, out):
        assert np.isfinite(result).all()
        np.testing.assert_allclose(result, expected, rtol=1e-5, atol=5e-6)


def test_legacy_wide_attention_uses_portable_path():
    class OldLibrary:
        def aether_flash_attn(self, *_):
            raise AssertionError("Legacy accumulator stops after 512 channels")

    kernels = NativeCPUKernels.reference()
    kernels._lib = OldLibrary()
    q = np.ones((2, 518), np.float32)
    kv = np.ones((1, 1, 518), np.float32)
    np.testing.assert_array_equal(kernels.flash_attn(q, kv, kv, 1), q)


@pytest.mark.parametrize("kv_heads,group", [(1, 1), (1, 8), (2, 3), (4, 1)])
def test_grouped_reference_uses_no_expanded_kv(kv_heads, group, monkeypatch):
    rng = np.random.default_rng(723)
    q = rng.standard_normal((kv_heads * group, 64), dtype=np.float32)
    k = rng.standard_normal((37, kv_heads, 64), dtype=np.float32)
    v = rng.standard_normal(k.shape, dtype=np.float32)
    keys, values = (np.repeat(x, group, axis=1).transpose(1, 0, 2) for x in (k, v))
    scores = np.einsum("hd,hsd->hs", q, keys) * 0.125
    weights = np.exp(scores - scores.max(axis=-1, keepdims=True))
    weights /= weights.sum(axis=-1, keepdims=True)
    expected = np.einsum("hs,hsd->hd", weights, values)

    def forbid_repeat(*args, **kwargs):
        pytest.fail("Reference decode expanded the KV cache")

    monkeypatch.setattr(np, "repeat", forbid_repeat)
    actual = NativeCPUKernels.reference().flash_attn(q, k, v, kv_heads)
    assert expected.tobytes() == actual.tobytes()


@pytest.mark.parametrize("shape,kv", [((0, 1, 4), 1), ((2, 0, 4), 0), ((2, 1, 0), 1)])
def test_empty_decode_geometry_is_rejected(shape, kv):
    k = np.zeros(shape, np.float32)
    with pytest.raises(ValueError, match="positive"):
        NativeCPUKernels.reference().flash_attn(np.zeros((1, shape[-1])), k, k, kv)


@pytest.mark.parametrize("offset,width", [(-1, 4), (2, 4), (0, 3)])
def test_rotation_rejects_out_of_range_table_reads(compiled, offset, width):
    table = np.ones((3, width), np.float32)
    with pytest.raises(ValueError, match="RoPE"):
        compiled.rope(np.zeros((2, 1, 8), np.float32), table, table, offset)


def test_rotation_respects_wide_table_stride_and_offset(compiled):
    table = np.arange(24, dtype=np.float32).reshape(4, 6)
    x = np.ones((2, 1, 8), np.float32)
    rotated = compiled.rope(x, table, np.zeros_like(table), position_offset=2)
    expected = np.tile(table[2:, None, :4], (1, 1, 2))
    np.testing.assert_array_equal(rotated, expected)


@pytest.mark.parametrize("sampled", [False, True])
def test_only_private_requests_can_discard_continuation_outputs(monkeypatch, sampled):
    from cpu_family_fixtures import engine_for_family

    engine = engine_for_family("dense")
    observed = []
    original = engine.forward

    def record(*args, **kwargs):
        rows, cache = original(*args, **kwargs)
        observed.append((cache.last_hidden is not None, cache.last_logits is not None))
        return rows, cache

    monkeypatch.setattr(engine, "forward", record)
    ids = np.array([1, 4, 2])
    options = dict(max_tokens=4, temperature=0.7, seed=33) if sampled else dict(max_tokens=4)
    expected, saved = engine.generate_with_cache(ids, **options)
    assert observed == [(True, True)] * 5
    assert saved.last_hidden is not None and saved.last_logits is not None
    observed.clear()
    assert engine.generate(ids, **options) == expected
    assert observed == [(False, False)] * 4
    observed.clear()
    list(engine.generate_iter(np.array([], dtype=np.int64), cache=saved, max_tokens=1))
    assert observed == [(True, True)]
