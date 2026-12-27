"""The packed schedule must preserve the full decoder and stop-state semantics."""

from types import SimpleNamespace

import numpy as np
import pytest
from cpu_family_fixtures import engine_for_family


@pytest.mark.parametrize("mode", ("rope", "qk_norm", "absolute"))
@pytest.mark.parametrize("batch", (None, 1, 4, 16))
def test_packed_splits_share_storage_and_preserve_batched_logits(monkeypatch, mode, batch):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    source = engine_for_family("dense")
    if mode == "absolute":
        source.weights.position_type = "learned"
        source.weights.position_embedding = np.ones((32, 8), dtype=np.float32) * 0.01
    if mode == "qk_norm":
        for layer in source.weights.layers:
            layer.q_norm = np.ones(4, dtype=np.float32)
            layer.k_norm = np.ones(4, dtype=np.float32)
    engine = TorchAEGEngine(source, "cpu")
    ids = np.array([1, 5, 6, 4])
    step = np.array([3])
    if batch:
        ids = np.repeat(ids[None], batch, axis=0)
        step = np.repeat(step[None], batch, axis=0)

    def execute():
        logits, cache = engine._forward_device(ids, batched=batch is not None, reserve=8)
        follow, _ = engine._forward_device(step, cache, batched=batch is not None)
        return logits, follow

    actual = []
    original = torch.Tensor.split_with_sizes

    def track(tensor, sizes, dim=0):
        parts = original(tensor, sizes, dim)
        for view in parts:
            assert view.untyped_storage().data_ptr() == tensor.untyped_storage().data_ptr()
        actual.append((tuple(sizes), dim))
        return parts

    monkeypatch.setattr(torch.Tensor, "split_with_sizes", track)
    observed = execute()
    # Check each pass independently. The FP32 per-head RMS path splits
    # (QK, V) on decode and still splits (Q, K, V) on multi-token prefill.
    prefill = (12, 4) if mode == "rope" else (8, 4, 4)
    joint = mode == "qk_norm" and engine._fused_rms_norm is not None
    decode = (12, 4) if joint else prefill
    projection_splits = [
        sizes for sizes, axis in actual if axis == -1 and sum(sizes) == 16
    ]
    assert projection_splits == [prefill] * len(engine.layers) + [decode] * len(engine.layers)
    if joint:
        # The additional view splits the normalized heads for their learned scales.
        assert actual.count(((2, 1), -2)) == 3 * len(engine.layers)
    assert actual.count(((12, 12), -1)) == 2 * len(engine.layers)

    # Compare against the same packed weights with individual slices. The
    # projections, attention and reduction order must remain identical.
    def sliced(tensor, sizes, dim=0):
        start = 0
        views = []
        for size in sizes:
            views.append(tensor.narrow(dim, start, size))
            start += size
        assert start == tensor.size(dim)
        return tuple(views)

    monkeypatch.setattr(torch.Tensor, "split_with_sizes", sliced)
    for value, expected in zip(observed, execute(), strict=True):
        torch.testing.assert_close(value, expected, rtol=0, atol=0)


@pytest.mark.parametrize("stop", (2, 3))
def test_lookahead_rewinds_logits_and_length_before_exposing_stop(stop):
    """Exercise host scheduling only. No measurement or simulated GPU kernels."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine, TorchKVCache

    def logits(token):
        return torch.arange(6).eq(token).float()

    def advance(token, cache, **kwargs):
        cache.length += 1
        cache.last_logits = logits(int(token.item()) + 1)
        return cache.last_logits, cache

    cache = TorchKVCache([], [], length=9, last_logits=logits(2))
    host = SimpleNamespace(
        device=SimpleNamespace(type="queued"),
        _sample_device=lambda row, *_: row.argmax(),
        _begin_readback=lambda token: token,
        _finish_readback=lambda token: token.item(),
        _forward_device=advance,
    )
    stream = TorchAEGEngine._generate_pipelined(host, cache, cache.last_logits, 5, 0, 0, 1, [stop])
    assert [next(stream) for _ in range(stop - 1)] == list(range(2, stop + 1))
    assert cache.length == 9 + stop - 2
    torch.testing.assert_close(cache.last_logits, logits(stop), rtol=0, atol=0)
    assert list(stream) == []
