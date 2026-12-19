"""Memory savings require the same attention semantics and usable independent caches."""

from __future__ import annotations

import numpy as np
import pytest
from tools.measure_memory_paths import fixture

from aether.runtime.cpu_engine import KVCache


@pytest.mark.parametrize("heads", [1, 2, 8])
@pytest.mark.parametrize("sparse", [False, True])
def test_tiled_prefill_matches_expanded_reference(heads, sparse, monkeypatch):
    """Compare complete softmax rows, including a one-row tail tile."""
    engine = fixture(heads, 128)
    engine.weights.position_type = "alibi"
    engine.weights.attn_logit_softcap = 1.75
    rng = np.random.default_rng(71)
    q = rng.standard_normal((5, 8, 16), dtype=np.float32)
    k, v = rng.standard_normal((2, 7, heads, 16), dtype=np.float32)
    keys = np.array([0, 3, 11, 12, 13, 14, 15])
    queries = keys[-5:]
    # Even though all seven rows fit, two of their logical positions are too old.
    distance = keys[None, :] - queries[:, None]
    allowed = (distance <= 0) & (distance > -7)
    if sparse:
        engine.sparse_attention_plan = {
            "enabled": True,
            "patterns": [
                {"pattern": "a_shape", "local_window": 1, "sink_tokens": 0} for _ in range(8)
            ],
        }
        allowed &= distance >= -1
    scores = np.einsum("qhd,khd->hqk", q, k.repeat(8 // heads, axis=1)) * 0.25
    scores = scores + engine._alibi_slopes[:, None, None] * distance
    scores = 1.75 * np.tanh(scores / 1.75)
    scores[:, ~allowed] = -np.inf
    exp = np.exp(scores - scores.max(-1, keepdims=True))
    expected = np.einsum(
        "hqk,khd->qhd", exp / exp.sum(-1, keepdims=True), v.repeat(8 // heads, axis=1)
    )
    engine._SCORE_TILE_ELEMENTS = 2 * 8 * len(keys)
    monkeypatch.setattr(np, "repeat", lambda *a, **k: pytest.fail("expanded a KV head"))
    actual = engine._attention(q, k, v, 2, keys, queries, window_size=7)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)


def test_only_project_requested_rows_and_clone_live_state(monkeypatch):
    """Check projection count, cache ownership and divergence after append."""
    engine = fixture(2, 256)
    ids = np.arange(13)
    full, _ = engine.forward_step(ids, return_all_logits=True)
    assert full.shape == (13, 256)
    rows = []
    linear = engine._linear

    def observe(hidden, weight, *args, **kwargs):
        if weight is engine.weights.lm_head:
            rows.append(hidden.shape[0])
        return linear(hidden, weight, *args, **kwargs)

    monkeypatch.setattr(engine, "_linear", observe)
    cache = KVCache(num_layers=1)
    cache.reserve(100)
    last, cache = engine.forward_step(ids, cache)
    assert rows == [1]
    np.testing.assert_allclose(last, full[-1], atol=1e-5, rtol=1e-5)
    clone = cache.clone()
    assert cache.keys[0].shape[0] == 100
    for field in ("positions", "keys", "values"):
        original, copy = getattr(cache, field)[0], getattr(clone, field)[0]
        assert copy.shape[0] == len(ids)
        assert not np.shares_memory(original, copy)
    next_logits, clone = engine.forward_step([4], clone)
    assert cache.length == 13 and clone.length == 14
    baseline, _ = engine.forward(np.append(ids, 4))
    np.testing.assert_allclose(next_logits, baseline[-1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("parallel", [False, True])
def test_torch_prefill_does_not_pin_discarded_rows(parallel, monkeypatch):
    """Check storage size and clone growth for one and two logical devices."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine
    from aether.runtime.torch_tensor_parallel import TorchTensorParallelAEGEngine

    monkeypatch.setenv("AETHER_TORCH_DTYPE", "float32")
    cpu = fixture(2, 256)
    engine = (
        TorchTensorParallelAEGEngine(cpu, ["cpu", "cpu"])
        if parallel
        else TorchAEGEngine(cpu, "cpu")
    )
    full, state = engine.forward(np.arange(13))
    last = state.last_logits
    assert last.untyped_storage().nbytes() == last.numel() * last.element_size()
    np.testing.assert_allclose(last.float().cpu().numpy(), full[-1])
    assert state.clone().keys[0].shape[0] == 13
    outputs, batch = engine.forward_batch([np.arange(13), np.arange(7)], reserve=100)
    last = batch.last_logits
    assert last.untyped_storage().nbytes() == last.numel() * last.element_size()
    torch.testing.assert_close(last, outputs[:, -1])
    clone = batch.clone()
    assert clone.keys[0].shape[1] == clone.live.shape[1] == 13
    assert clone.keys[0].data_ptr() != batch.keys[0].data_ptr()
    engine._extend_live(clone, 14)
    _, grown = engine._forward_device(torch.tensor([[4], [5]]), clone, batched=True)
    assert grown.length == 14 and batch.length == 13


@pytest.mark.parametrize("cap", [None, 2.0])
def test_torch_batched_alibi_and_grouped_fallback_match_expansion(cap, monkeypatch):
    """Cover both SDPA with a float bias and the explicit capped path."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    monkeypatch.setenv("AETHER_TORCH_DTYPE", "float32")
    engine = TorchAEGEngine(fixture(2, 128), "cpu")
    engine.is_alibi = True
    engine.attn_logit_softcap = cap
    rng = torch.Generator().manual_seed(23)
    q = torch.randn(2, 7, 8, 16, generator=rng)
    k, v = torch.randn(2, 2, 7, 2, 16, generator=rng)
    pos = torch.arange(7).expand(2, -1)
    distance = pos[:, None, :] - pos[:, :, None]
    scores = torch.einsum("bqhd,bkhd->bhqk", q, k.repeat_interleave(4, 2)) * 0.25
    scores += engine._alibi_slopes[None, :, None, None] * distance[:, None]
    if cap:
        scores = cap * torch.tanh(scores / cap)
    scores.masked_fill_((distance > 0)[:, None], -torch.inf)
    expected = torch.einsum("bhqk,bkhd->bqhd", scores.softmax(-1), v.repeat_interleave(4, 2))
    actual = engine._attention(q, k, v, pos, pos)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)


def test_final_batch_token_needs_no_lookahead(monkeypatch):
    """One generated token should cost a single prefill."""
    pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    engine = TorchAEGEngine(fixture(2, 128), "cpu")
    calls = []
    forward = engine._forward_device

    def observe(*args, **kwargs):
        calls.append(kwargs.get("logits"))
        return forward(*args, **kwargs)

    monkeypatch.setattr(engine, "_forward_device", observe)
    outputs = engine.generate_batch([[1, 2], [3]], max_tokens=1)
    assert all(len(row) == 1 for row in outputs)
    assert calls == ["last"]


@pytest.mark.parametrize("width", [None, 3, 5])
def test_invalid_norms_are_never_synthesized(width):
    """Missing and wrong-width normalization data must stop loading."""
    from aether.runtime.aeg_loader import AEGLoadError, _norm_vector

    value = None if width is None else np.ones(width, dtype=np.float32)
    with pytest.raises(AEGLoadError, match="normalization tensor"):
        _norm_vector(value, 4)


@pytest.mark.parametrize("heads", [1, 2, 8])
def test_private_tiles_preserve_full_rows_and_inputs(heads):
    engine = fixture(heads, 128)
    rng = np.random.default_rng(79)
    q = rng.standard_normal((67, 8, 16), dtype=np.float32)
    k, v = rng.standard_normal((2, 321, heads, 16), dtype=np.float32)
    copies = [a.copy() for a in (q, k, v)]
    engine._SCORE_TILE_ELEMENTS = 33 * 8 * len(k)
    engine.reuse_prefill_buffers = False
    original = engine._attention(q, k, v, 254, window_size=48, scale=1.0)
    engine.reuse_prefill_buffers = True
    actual = engine._attention(q, k, v, 254, window_size=48, scale=1.0)
    np.testing.assert_array_equal(original, actual)
    for x, y in zip(copies, (q, k, v), strict=True):
        np.testing.assert_array_equal(x, y)


def test_native_owned_paths_and_alias_fallback():
    from aether.kernels.native_cpu import get_native_kernels

    kernels = get_native_kernels()
    gen = np.random.default_rng(19)
    x = gen.standard_normal((213, 501), dtype=np.float32)
    up = gen.standard_normal(x.shape, dtype=np.float32)
    expected = kernels.swiglu(x, up)
    gate = x.copy()
    got = kernels.swiglu_owned(gate, up)
    if kernels.is_native:
        assert got is gate
    np.testing.assert_array_equal(got, expected)
    backup = x.copy()
    np.testing.assert_array_equal(kernels.swiglu_owned(x, x), kernels.swiglu(x, x))
    np.testing.assert_array_equal(x, backup)
    scores = x.copy()
    scores[:, 1::3] = -np.inf
    ref = kernels.softmax(scores)
    assert kernels.softmax_owned(scores) is scores
    np.testing.assert_array_equal(scores, ref)
