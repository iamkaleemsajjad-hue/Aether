"""Regression limits on executed work. No wall-clock assumptions or device emulation."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from cpu_family_fixtures import engine_for_family


def _state(family, backend):
    source = engine_for_family(family)
    if backend == "numpy":
        return source
    pytest.importorskip("torch")
    from aether.runtime import torch_state_engine as ts

    return {
        "mamba": ts.TorchMambaAEGEngine,
        "mamba2": ts.TorchMamba2AEGEngine,
        "rwkv": ts.TorchRWKVAEGEngine,
    }[family](source, "cpu")


def _array(value):
    return value.detach().cpu().numpy() if hasattr(value, "detach") else value


@pytest.mark.parametrize("family", ["mamba", "mamba2", "rwkv"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize("finish_cache", [False, True])
def test_state_generation_projects_only_observable_rows(monkeypatch, family, backend, finish_cache):
    engine = _state(family, backend)
    ids = np.array([1, 4, 7, 3, 5, 2])
    expected = []
    rows, oracle = engine.forward(ids)
    for _ in range(4):
        token = int(np.argmax(rows[-1]))
        expected.append(token)
        rows, oracle = engine.forward([token], oracle)

    projected, transitions, saved = [], [], []
    norm_name = "_rwkv_norm" if backend == "torch" and family == "rwkv" else "_norm"
    norm, step = getattr(engine, norm_name), engine._step
    final_weight = engine.final_norm if backend == "torch" else engine.weights.final_norm

    def track_norm(value, weight, *args):
        if weight is final_weight:
            projected.append(value.shape[0])
        return norm(value, weight, *args)

    def track_step(*args):
        transitions.append(1)
        return step(*args)

    monkeypatch.setattr(engine, norm_name, track_norm)
    monkeypatch.setattr(engine, "_step", track_step)
    actual = list(
        engine.generate_iter(ids, 4, cache_callback=saved.append if finish_cache else None)
    )
    assert actual == expected
    assert sum(projected) == 4 + int(finish_cache)
    assert len(transitions) == (len(ids) + 3 + int(finish_cache)) * len(engine.weights.layers)
    if finish_cache:
        assert len(saved) == 1 and saved[0].length == oracle.length
        np.testing.assert_array_equal(_array(saved[0].last_logits), _array(oracle.last_logits))
        np.testing.assert_array_equal(
            engine.forward([5], saved[0])[0], engine.forward([5], oracle)[0]
        )


@pytest.mark.parametrize("family", ["mamba", "mamba2", "rwkv"])
@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_state_borrowed_cache_and_stop_contract(family, backend):
    engine = _state(family, backend)
    ids = [2, 5, 7]
    rows, cache = engine.forward(ids)
    assert rows.shape[0] == len(ids)
    projected = rows[-1].copy()
    rows.fill(-10)
    np.testing.assert_array_equal(_array(cache.last_logits), projected)
    token = engine.generate([3], 1, cache=cache)[0]
    assert cache.length == len(ids) + 2
    stopped = []
    assert engine.generate(
        ids, 4, eos_token_id=[int(projected.argmax()), token], cache_callback=stopped.append
    ) == [int(projected.argmax())]
    assert stopped[0].length == len(ids)
    np.testing.assert_array_equal(_array(stopped[0].last_logits), projected)
    with pytest.raises(ValueError, match="vocabulary"):
        engine.forward([2, -1], cache)
    assert cache.length == len(ids) + 2


@pytest.mark.parametrize("family", ["mamba", "mamba2", "rwkv", "hybrid"])
def test_no_torch_vocabulary_readback_or_device_bounds_on_host_prompt(monkeypatch, family):
    torch = pytest.importorskip("torch")
    if family == "hybrid":
        from aether.runtime.torch_engine import TorchHybridAEGEngine

        engine = TorchHybridAEGEngine(engine_for_family("hybrid"), "cpu")
    else:
        engine = _state(family, "torch")
    transfers, checks = [], []
    cpu, minimum = torch.Tensor.cpu, torch.Tensor.min

    def readback(tensor, *args, **kwargs):
        transfers.append(tensor.shape)
        return cpu(tensor, *args, **kwargs)

    def bounds(tensor, *args, **kwargs):
        if tensor.dtype == torch.long:
            checks.append(tensor.shape)
        return minimum(tensor, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "cpu", readback)
    monkeypatch.setattr(torch.Tensor, "min", bounds)
    assert len(engine.generate([1, 4, 3], 3)) == 3
    assert not transfers and not checks


@pytest.mark.parametrize("family", ["mamba", "mamba2"])
@pytest.mark.parametrize("backend", ["torch", "numpy"])
def test_state_step_full_rows_or_independent_last_vector(family, backend):
    engine = _state(family, backend)
    ids = [3, 2, 1, 4, 6]
    all_rows, oracle = engine.forward_step(ids, return_all_logits=True)
    last, cache = engine.forward_step(ids)
    np.testing.assert_array_equal(last, all_rows[-1])
    last.fill(-1)
    assert cache.length == oracle.length == len(ids)
    np.testing.assert_array_equal(_array(cache.last_logits), all_rows[-1])
    np.testing.assert_array_equal(engine.forward([5], cache)[0], engine.forward([5], oracle)[0])


@pytest.mark.parametrize("heads,groups,total", [(4, 1, 1), (8, 1, 7), (8, 2, 128), (12, 4, 257)])
def test_grouped_decode_preserves_planned_contraction_and_avoids_replanning(
    monkeypatch, heads, groups, total
):
    engine = engine_for_family("dense")
    engine.num_heads, engine.num_kv_heads, engine.head_dim = heads, groups, 32
    rng = np.random.default_rng(total)
    q = rng.normal(size=(1, heads, 32)).astype("f")
    k, v = rng.normal(size=(2, total, groups, 32)).astype("f")
    k, v = k[::-1], v[::-1]
    from aether.runtime import cpu_engine

    original = cpu_engine._grouped_decode
    einsum = np.einsum
    calls, planned = [], []

    def observe(*args, **kwargs):
        planned.append(kwargs.get("optimize", False))
        return einsum(*args, **kwargs)

    def compare(left, cache, *, context):
        result = original(left, cache, context=context)
        equation = "hrt,thd->hrd" if context else "hrd,thd->hrt"
        expected = einsum(equation, left, cache, optimize=True)
        np.testing.assert_array_equal(result, expected)
        calls.append(context)
        return result

    monkeypatch.setattr(np, "einsum", observe)
    monkeypatch.setattr(cpu_engine, "_grouped_decode", compare)
    engine._attention(q, k, v, total - 1, window_size=17)
    assert calls == [False, True]
    version = np.lib.NumpyVersion(np.__version__)
    if (version.major, version.minor) in {(2, 4), (2, 5)}:
        assert planned == []  # Both contractions went directly to matmul.
    elif (version.major, version.minor) < (2, 3):
        assert planned == [False, False]
    else:
        assert planned == [True, True]  # Preserve NumPy's unqualified layout.


@pytest.mark.parametrize("renormalize", [True, False])
@pytest.mark.parametrize("backend", ["numpy", "torch", "sharded"])
def test_single_row_moe_dispatch_visits_only_selected_experts(monkeypatch, renormalize, backend):
    from aether.runtime.cpu_engine import ExpertWeights

    source = engine_for_family("dense")
    source.weights.moe_renormalize_topk = renormalize
    rng = np.random.default_rng(342)

    def matrix(*shape):
        return rng.normal(0, 0.1, shape).astype("f")

    layer = source.weights.layers[0]
    layer.router = matrix(32, 8)
    layer.num_activated_experts = 4
    layer.experts = [
        ExpertWeights(
            matrix(12, 8), matrix(12, 8), matrix(8, 12), matrix(12), matrix(12), matrix(8)
        )
        for _ in range(32)
    ]
    # Include equal probabilities. The original backend picks the winners.
    layer.router[1:5] = layer.router[0]
    hidden = matrix(1, 8)
    if backend == "numpy":
        engine, lib = source, np
    else:
        lib = pytest.importorskip("torch")
        if backend == "torch":
            from aether.runtime.torch_engine import TorchAEGEngine

            engine = TorchAEGEngine(source, "cpu")
        else:
            from aether.runtime.torch_tensor_parallel import TorchTensorParallelAEGEngine

            engine = TorchTensorParallelAEGEngine(source, ["cpu", "cpu"])
        layer = engine.layers[0]
        hidden = lib.from_numpy(hidden)
    scanned = []
    old_where = lib.where

    def track(*args, **kwargs):
        if len(args) == 1:
            scanned.append(args[0].shape)
        return old_where(*args, **kwargs)

    monkeypatch.setattr(lib, "where", track)
    actual = _array(engine._moe_ffn(hidden, layer))
    assert not scanned
    # Compare against the multirow route. Keep the same accumulation order.
    pair = np.repeat(_array(hidden), 2, axis=0)
    reference = _array(engine._moe_ffn(pair if backend == "numpy" else lib.from_numpy(pair), layer))
    np.testing.assert_allclose(actual, reference[:1], atol=1e-6, rtol=1e-6)


def test_precision_probe_does_not_reuse_a_sibling_device_verdict(monkeypatch):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    monkeypatch.setattr(TorchAEGEngine, "_HALF_PRECISION_SUPPORT", {})
    seen = []

    def ones(shape, *, dtype, device):
        seen.append(device.index)
        if device.index == 1:
            raise RuntimeError("second device cannot run half")
        return torch.ones(shape, dtype=dtype)

    api = SimpleNamespace(
        ones=ones,
        full=lambda shape, x, **kw: torch.full(shape, x),
        float32=torch.float32,
        float16=torch.float16,
        allclose=torch.allclose,
    )
    for index in [0, 1, 0, 1]:
        device = SimpleNamespace(type="xpu", index=index)
        assert TorchAEGEngine._probe_compute_dtype(api, device) == (
            torch.float16 if index == 0 else torch.float32
        )
    assert seen == [0, 1]
