"""Lossless CPU decode. The native tests are additional to the portable guards."""

from __future__ import annotations

import ctypes

import numpy as np
import pytest

from aether.runtime import packed_decode as pd


@pytest.fixture
def torch(monkeypatch):
    """Use local CPU inference settings and restore the application's thread count."""
    lib = pytest.importorskip("torch")
    threads = lib.get_num_threads()
    lib.set_num_threads(2)
    monkeypatch.setenv("AETHER_TORCH_DTYPE", "float32")
    monkeypatch.setenv("AETHER_DECODE_CALIBRATION", "0")
    monkeypatch.delenv("AETHER_KEEP_HOST_WEIGHTS", raising=False)
    try:
        yield lib
    finally:
        lib.set_num_threads(threads)


def _exact_weight(torch, rows=512, cols=512):
    return torch.randn((rows, cols), generator=torch.Generator().manual_seed(73)).bfloat16().float()


def _unexpected(*args):
    pytest.fail("unsupported projection reached the native kernel")


def test_binary16_storage_is_exact_or_refused(torch):
    """Do not round weights or overlook an invalid final coefficient."""
    generator = torch.Generator().manual_seed(134)
    w = torch.randn(1024, 512, generator=generator).half().float()
    w[0, 0] = -0.0
    assert pd._pack_exact(w, torch) is None
    packed = pd._pack_exact(w, torch, half=True)
    assert torch.equal(packed.float().view(torch.int32), w.view(torch.int32))
    for invalid in (0.1, float("inf"), float("nan"), 1e-10):
        w[-1, -1] = invalid
        assert pd._pack_exact(w, torch, half=True) is None


def test_half_kernel_does_not_load_without_f16c(monkeypatch):
    """AVX2 alone cannot enable a half conversion instruction."""
    from aether.backends import capabilities
    from aether.kernels.native_cpu import NativeCPUKernels

    monkeypatch.setattr(capabilities, "cpu_runtime_features", lambda: {"avx2": True, "fma3": True})
    monkeypatch.setattr(NativeCPUKernels, "ensure_compiled", _unexpected)
    assert NativeCPUKernels()._packed_half_gemv() is None
    assert NativeCPUKernels()._packed_half_gemv(column_major=True) is None
    assert NativeCPUKernels()._exact_half_packer() is None


def test_exact_half_packer_all_finite_patterns_and_late_rejections():
    """Cover every finite binary16 value, including negative zero and subnormals."""
    from aether.kernels.native_cpu import get_native_kernels

    pack = get_native_kernels()._exact_half_packer()
    if pack is None:
        pytest.skip("native F16C kernel unavailable")
    words = np.arange(65536, dtype=np.uint16)
    words = words[words & 0x7C00 != 0x7C00]
    x = words.view(np.float16).astype(np.float32)
    dest = np.empty_like(words)
    assert pack(x.ctypes.data, dest.ctypes.data, x.size) == 1
    np.testing.assert_array_equal(words, dest)
    assert pack(x.ctypes.data, dest.ctypes.data, x.size - 1) == 0
    for lane, invalid in enumerate([np.nan, np.inf, -np.inf, 1e-40, -1e-11, 0.1, 65536, -1e30]):
        x[-8 + lane] = invalid
        assert pack(x.ctypes.data, dest.ctypes.data, x.size) == 0
        x[-8 + lane] = 0.0


def test_bias_requires_its_own_kernel_equivalence_probe(torch, monkeypatch):
    """An exact dot alone cannot qualify an incompatible addmm order."""
    weight = _exact_weight(torch)
    bias = torch.ones(512)
    plan = pd.PackedDecode(torch, _unexpected)
    linear = torch.nn.functional.linear
    monkeypatch.setattr(plan, "_gemv", lambda x, w: linear(x, w.float()))

    def reordered(x, w, b=None):
        result = linear(x, w, b)
        if b is not None and x.ndim == 3:
            result[..., -1] += 1.0
        return result

    monkeypatch.setattr(torch.nn.functional, "linear", reordered)
    assert plan.qualify(weight, torch.Generator().manual_seed(1), bias) is weight
    assert plan.mismatches == 1 and plan.report()["biased_matrices"] == 0


def test_qualified_bias_matches_prefill_decode_and_rejects_changed_pair(torch, native):
    rng = torch.Generator().manual_seed(42)
    weight = _exact_weight(torch)
    bias = torch.randn(512, generator=rng)
    plan = pd.PackedDecode(torch, *native)
    packed = plan.qualify(weight, rng, bias)
    if packed is weight:
        assert plan.mismatches == 1
        pytest.skip("installed BLAS uses a different dot or bias order")
    assert plan.report()["biased_matrices"] == 1
    plan.workspace_elements = weight.numel()
    with torch.inference_mode():
        for shape in [(1, 512), (1, 1, 512), (1, 9, 512), (4, 1, 512)]:
            x = torch.randn(shape, generator=rng)
            expected = torch.nn.functional.linear(x, weight, bias)
            y = plan.for_rows(x.numel() // 512)(x, packed, bias)
            assert torch.equal(y.view(torch.int32), expected.view(torch.int32))
        x = torch.randn((1, 512), generator=rng)
        changed = bias.neg()
        assert torch.equal(plan.project(x, packed, changed),
                           torch.nn.functional.linear(x, weight, changed))
    assert plan.calls == 2 and plan.expansions == 3


def test_binary16_reduction_matches_local_torch_when_qualified(torch, native):
    """Probe the actual F16C build or verify that the reference is retained."""
    from aether.kernels.native_cpu import get_native_kernels

    kernel = get_native_kernels()._packed_half_gemv()
    if kernel is None:
        pytest.skip("native F16C kernel unavailable")
    generator = torch.Generator().manual_seed(25)
    w = torch.randn((512, 512), generator=generator).half().float()
    plan = pd.PackedDecode(torch, *native, half_kernel=kernel)
    encoded = plan.qualify(w, generator)
    if encoded is w:
        assert plan.mismatches == 1 and plan.packed == 0
    else:
        assert encoded.dtype == torch.float16 and plan.half_matrices == 1
        with torch.inference_mode():
            for n in (1, 3):
                x = torch.randn((n, 512), generator=generator)
                reference = torch.nn.functional.linear(x, w)
                assert torch.equal(plan.project(x, encoded), reference)


def test_storage_is_lossless_even_in_last_chunk(torch):
    """Reject a single nonrepresentable coefficient anywhere in a matrix."""
    weight = _exact_weight(torch, 1024)
    weight[0, 0] = -0.0
    encoded = pd._pack_exact(weight, torch)
    assert encoded.element_size() == 2
    assert torch.equal(encoded.float().view(torch.int32), weight.view(torch.int32))
    assert pd._pack_exact(weight.T, torch) is None
    assert pd._pack_exact(weight[:-1], torch) is None
    assert pd._pack_exact(weight[:64], torch) is None
    assert pd._pack_exact(weight.double(), torch) is None
    for invalid in (1 + 2**-23, float("inf"), -float("inf"), float("nan")):
        weight[-1, -1] = invalid
        assert pd._pack_exact(weight, torch) is None


def test_probe_rejects_wrong_accumulation_without_touching_rng(torch):
    """Decline a miscomputing kernel even for an exactly packable matrix."""

    def bad_kernel(w, x, out, rows, cols):
        ctypes.memset(out, 0, rows * 4)
        return 1

    plan = pd.PackedDecode(torch, bad_kernel)
    weight = _exact_weight(torch)
    before = torch.get_rng_state()
    assert plan.qualify(weight, torch.Generator().manual_seed(1)) is weight
    assert plan.packed == plan.saved_bytes == 0 and plan.mismatches == 1
    assert torch.equal(torch.get_rng_state(), before)


def test_ineligible_execution_uses_original_linear(torch, monkeypatch):
    """Irregular layouts, gradients and changed modes must stay out of native code."""
    plan = pd.PackedDecode(torch, _unexpected)
    weight = _exact_weight(torch).bfloat16()
    x = torch.ones(1, 512)

    def verify(x, w=weight, bias=None):
        assert torch.equal(plan.project(x, w, bias), torch.nn.functional.linear(x, w.float(), bias))

    verify(x.requires_grad_())
    with torch.inference_mode():
        verify(x, bias=torch.ones(512))
        verify(x, weight.T)
        verify(x, weight[:-1])
        verify(x.expand(2, -1))
        verify(torch.ones(1024)[::2])
        verify(x, weight.float())
        with torch.autocast("cpu", dtype=torch.bfloat16):
            verify(x)
        with monkeypatch.context() as context:
            context.setattr(torch, "get_num_threads", lambda: 4)
            verify(x)
        with monkeypatch.context() as context:
            context.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
            verify(x)
    assert plan.calls == 0


def test_expansion_scratch_is_private_and_never_returned(torch, monkeypatch):
    """Simultaneous requests must own distinct reusable prefill buffers."""
    plan = pd.PackedDecode(torch, _unexpected)
    w = _exact_weight(torch).bfloat16()
    plan.workspace_elements = w.numel()
    x = torch.ones((3, 512))
    original = torch.nn.functional.linear
    expected = original(x, w.float())
    addresses = []

    def observe(x, w, bias=None):
        addresses.append(w.data_ptr())
        return original(x, w, bias)

    monkeypatch.setattr(torch.nn.functional, "linear", observe)
    with torch.inference_mode():
        left, right = plan.for_rows(3), plan.for_rows(3)
        a = left(x, w)
        b = right(x, w)
        c = left(x, -w)
    assert addresses[0] == addresses[2] != addresses[1]
    assert torch.equal(a, expected) and torch.equal(b, expected)
    assert torch.equal(c, -expected)
    assert plan.expansions == 3 and plan.calls == 0


def test_unavailable_isa_never_builds_kernel(monkeypatch):
    """A CPU without FMA must never enter the build or execution path."""
    from aether.backends import capabilities
    from aether.kernels.native_cpu import NativeCPUKernels

    monkeypatch.setattr(capabilities, "cpu_runtime_features", lambda: {"avx": True, "avx2": True})
    monkeypatch.setattr(NativeCPUKernels, "ensure_compiled", _unexpected)
    assert NativeCPUKernels()._packed_decode_f32() is None


@pytest.fixture
def native(torch):
    """Require a real local build for the hardware-dependent checks."""
    from aether.kernels.native_cpu import get_native_kernels

    if not pd._supported(torch):
        pytest.skip("AVX2 MKL required for native reduction parity")
    kernel = get_native_kernels()._packed_decode_f32()
    if kernel is None:
        pytest.skip("no local AVX2/FMA kernel build")
    return kernel


def test_native_packing_exhaustive_word_order_and_rejection(torch, native):
    """Check every finite high word and exercise late rejection in every lane."""
    pack = native[1]
    bits = torch.arange(65536, dtype=torch.int32)
    finite = bits[(bits & 0x7F80) != 0x7F80]
    nonfinite = bits[(bits & 0x7F80) == 0x7F80]
    pattern = finite.repeat(5)[: 512 * 512].reshape(512, 512)
    raw = pattern << 16
    x = raw.view(torch.float32)
    result = pd._pack_exact(x, torch, pack)
    assert torch.equal(result.view(torch.int16), pattern.to(torch.int16))
    for lane in range(16):
        raw[-1, -1 - lane] = 1 << lane
        assert pd._pack_exact(x, torch, pack) is None
        raw[-1, -1 - lane] = 0
    scratch = torch.empty(16, dtype=torch.bfloat16)
    for invalid in nonfinite << 16:
        first = invalid.repeat(16)
        assert pack(first.data_ptr(), scratch.data_ptr(), 16) == 0
    assert pack(x.data_ptr(), scratch.data_ptr(), 15) == 0


@pytest.mark.parametrize("rows,cols", [(960, 576), (576, 1536), (3072, 576), (1024, 2816)])
def test_native_single_row_matches_installed_blas(torch, native, rows, cols):
    """Compare every output bit for fresh inputs after the two probes."""
    plan = pd.PackedDecode(torch, *native)
    weight = _exact_weight(torch, rows, cols)
    rng = torch.Generator().manual_seed(43)
    w = plan.qualify(weight, rng)
    if w is weight:
        assert plan.mismatches == 1
        pytest.skip("local BLAS reduction differs, native projection declined")
    with torch.inference_mode():
        for shape in ((cols,), (1, cols), (1, 1, cols)):
            x = torch.randn(shape, generator=rng)
            ref = torch.nn.functional.linear(x, weight)
            actual = plan.project(x, w)
            assert torch.equal(actual.view(torch.int32), ref.view(torch.int32))
    assert plan.calls == 3 and plan.expansions == 0


def _engine(kv_heads):
    from aether.kernels.native_cpu import NativeCPUKernels
    from aether.runtime.cpu_engine import CPUExecutionEngine, LayerWeights, ModelWeights
    from aether.runtime.torch_engine import TorchAEGEngine

    rng = np.random.default_rng(987)

    def weight(rows=512):
        w = rng.normal(0, 0.025, (rows, 512)).astype(np.float32)
        w.view(np.uint32)[:] &= 0xFFFF0000
        return w

    def norm():
        return np.ones(512, dtype=np.float32)

    layer = LayerWeights(
        attention_norm=norm(),
        q_proj=weight(),
        k_proj=weight(kv_heads * 64),
        v_proj=weight(kv_heads * 64),
        o_proj=weight(),
        ffn_norm=norm(),
        gate_proj=weight(),
        up_proj=weight(),
        down_proj=weight(),
    )
    table = weight()
    model = ModelWeights(embedding=table, layers=[layer], final_norm=norm(), lm_head=table)
    cpu = CPUExecutionEngine(
        model, num_heads=8, num_kv_heads=kv_heads, kernels=NativeCPUKernels.reference()
    )
    return TorchAEGEngine(cpu, "cpu")


def test_retained_host_policy_keeps_cpu_source(torch, monkeypatch):
    """Preserve host ownership when the caller requests it."""
    engine = _engine(2)
    before = engine.embedding
    monkeypatch.setenv("AETHER_KEEP_HOST_WEIGHTS", "1")
    assert "retained" in pd.prepare_owned_cpu_decoder(engine)
    assert engine.embedding is before and not engine.host_weights_released
    assert engine._packed_decode is None


@pytest.mark.parametrize("option", ["off", "retain", "lora", "ttt", "vectors", "declined", "on"])
def test_backend_respects_artifact_and_ownership_constraints(tmp_path, monkeypatch, option):
    """Only fresh, privately owned portable decoders may use the optional loader."""
    from aether.adapters import lora
    from aether.backends import artifact_validation
    from aether.backends.torch_backend import TorchBackend
    from aether.core.aeg_format import AEGPackage
    from aether.runtime import aeg_loader

    (tmp_path / "manifest.json").write_text("{}")
    if option == "ttt":
        (tmp_path / "ttt").mkdir()
        (tmp_path / "ttt/fast_weight_config.json").write_text("{}")
    if option == "vectors":
        (tmp_path / "graph").mkdir()
        (tmp_path / "graph/metadata.json").write_text('{"task_vectors":{"vectors":[{}]}}')
    monkeypatch.setenv("AETHER_CPU_PACKED_DECODE", "0" if option == "off" else "1")
    monkeypatch.delenv("AETHER_KEEP_HOST_WEIGHTS", raising=False)
    monkeypatch.setattr(AEGPackage, "load", lambda self: self)
    monkeypatch.setattr(AEGPackage, "supports_portable_backend", lambda self, name: True)
    monkeypatch.setattr(artifact_validation, "verify_aeg_integrity", lambda p, **kw: None)
    monkeypatch.setattr(artifact_validation, "validate_aeg_evaluation", lambda p, **kw: True)
    monkeypatch.setattr(aeg_loader, "package_is_runnable", lambda p: True)
    monkeypatch.setattr(
        lora, "load_compiled_lora_adapters", lambda p: {"x": {}} if option == "lora" else {}
    )
    default, packed = object(), object()
    attempts = []

    def candidate(root, *, allow_uncertified):
        attempts.append(root)
        assert not allow_uncertified
        return None if option == "declined" else packed

    monkeypatch.setattr(pd, "load_packed_decoder", candidate)
    monkeypatch.setattr(aeg_loader, "load_engine_from_path", lambda p, **kw: default)
    handle = TorchBackend()._try_load_compiled_aeg(
        "test", str(tmp_path), retain_host_weights=option == "retain"
    )
    assert handle.engine is (packed if option == "on" else default)
    assert attempts == ([tmp_path] if option in {"on", "declined"} else [])


def test_head_only_packing_bypasses_block_dispatch(torch, native, monkeypatch):
    """Keep the packed vocabulary kernel active while ordinary layers use linear."""
    packed, reference = _engine(2), _engine(2)
    qualify = pd.PackedDecode.qualify

    def head_only(plan, weight, generator, bias=None):
        if weight is packed.lm_head:
            return qualify(plan, weight, generator, bias)
        return weight

    monkeypatch.setattr(pd.PackedDecode, "qualify", head_only)
    reason = pd.prepare_owned_cpu_decoder(packed)
    if reason:
        assert "failed kernel probes" in reason
        pytest.skip(reason)
    plan = packed._packed_decode
    assert plan.packed == 1 and plan.workspace_elements == 0
    monkeypatch.setattr(plan, "for_rows", _unexpected)
    assert packed._pass_projection(1) is torch.nn.functional.linear
    assert packed._pass_projection(8) is torch.nn.functional.linear
    for batch in ([[1, 2, 3]], [[1, 2, 3], [5]]):
        assert packed.generate_batch(batch, max_tokens=4) == reference.generate_batch(
            batch, max_tokens=4
        )
    assert plan.calls == 4 and plan.expansions == 4


@pytest.mark.parametrize("kv_heads", [1, 2, 8], ids=["mqa", "gqa", "mha"])
def test_cached_logits_tied_weights_and_worker_ownership(torch, native, kv_heads):
    """Verify prefill, cache updates, generation and a second worker on shared weights."""
    from aether.runtime.execution_precision import TorchPrecisionAdapter
    from aether.runtime.torch_cache_handoff import clone_torch_engine_for_worker

    ref, packed = _engine(kv_heads), _engine(kv_heads)
    original = packed.memory_census()["device_weight_bytes"]
    reason = pd.prepare_owned_cpu_decoder(packed)
    if reason:
        assert "failed kernel probes" in reason
        pytest.skip(reason)
    report = packed.projection_report()["packed_decode"]
    assert packed.embedding is packed.lm_head
    assert packed.host_weights_released
    assert (
        original - packed.memory_census()["device_weight_bytes"] == report["weight_bytes_saved"] > 0
    )
    assert packed.compute_dtype == torch.float32
    ref_cache = actual_cache = None
    for ids in ([10, 7, 57, 1], [8], [75], [68]):
        expected, ref_cache = ref.forward_step(np.asarray(ids), ref_cache)
        actual, actual_cache = packed.forward_step(np.asarray(ids), actual_cache)
        np.testing.assert_array_equal(expected.view(np.int32), actual.view(np.int32))
    for prompts in ([[1, 2, 3]], [[2, 5, 9], [8, 7, 4]], [[2, 1], [4, 3, 7]]):
        args = {"max_tokens": 4, "temperature": 0.0}
        assert packed.generate_batch(prompts, **args) == ref.generate_batch(prompts, **args)
    n = packed._packed_decode.calls
    assert n > 0 and packed._packed_decode.expansions > 0
    clone = clone_torch_engine_for_worker(packed)
    assert clone.embedding is packed.embedding
    assert clone._packed_decode.calls == clone._packed_decode.expansions == 0
    assert clone.generate_batch([[1, 2]], **args) == ref.generate_batch([[1, 2]], **args)
    assert packed._packed_decode.calls == n and clone._packed_decode.calls > 0
    with pytest.raises(ValueError, match="packed CPU decode"):
        TorchPrecisionAdapter(packed)
