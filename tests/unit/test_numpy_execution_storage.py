"""Check arithmetic and allocation ownership across NumPy execution paths."""

import numpy as np
import pytest
from cpu_family_fixtures import engine_for_family

from aether.runtime.normalization import layer_norm


def _two_pass(x, weight, eps, bias=None):
    mean = x.mean(axis=-1, keepdims=True)
    variance = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    y = (x - mean) / np.sqrt(variance + eps) * weight
    return y if bias is None else y + bias


def test_layer_norm_reuses_centered_storage_after_variance(monkeypatch):
    """Only the private centered activation is eligible for destructive reuse."""
    x = np.arange(63, dtype=np.float32).reshape(7, 9)
    scale = np.ones(9, dtype=np.float32)
    bias = np.full(9, 0.5, dtype=np.float32)
    expected = _two_pass(x, scale, 1e-5, bias)
    centered = []
    square = np.square

    def record(values):
        centered.append(values)
        return square(values)

    monkeypatch.setattr(np, "square", record)
    actual = layer_norm(x, scale, 1e-5, bias)
    assert len(centered) == 1 and actual is centered[0]
    np.testing.assert_array_equal(actual, expected)


@pytest.mark.parametrize("shape", [(1,), (1, 17), (16, 64), (2, 32, 128), (1, 4096)])
@pytest.mark.parametrize("kind", ["plain", "bias", "strided", "near_constant", "mixed"])
def test_layer_norm_keeps_reduction_order_and_owns_output(shape, kind):
    """Use the original two-pass NumPy expression as the byte-level oracle."""
    rng = np.random.default_rng(53)
    x = rng.standard_normal(shape, dtype=np.float32)
    if kind == "strided":
        x = x[..., ::-1]
    if kind == "near_constant":
        x = x * np.float32(1e-3) + np.float32(2048)
    weight = rng.standard_normal(shape[-1], dtype=np.float32)
    bias = rng.standard_normal(shape[-1], dtype=np.float32) if kind == "bias" else None
    if kind == "mixed":
        weight = weight.astype(np.float64)
    for array in (x, weight, bias):
        if array is not None:
            array.flags.writeable = False
    expected = _two_pass(x, weight, 1e-5, bias)
    actual = layer_norm(x, weight, 1e-5, bias)
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    assert actual.tobytes() == expected.tobytes()
    assert actual.flags.writeable and not np.shares_memory(actual, x)


@pytest.mark.parametrize("family", ["dense", "mamba", "mamba2", "rwkv", "mla", "encoder"])
def test_numpy_executors_use_their_declared_layer_norm(family):
    """Exercise the individual executor adapters and their affine terms."""
    rng = np.random.default_rng(55)
    x, weight, bias = rng.standard_normal((3, 8), dtype=np.float32)
    if family == "encoder":
        from types import SimpleNamespace

        from aether.runtime.encoder_engine import EncoderExecutionEngine

        engine = SimpleNamespace(weights=SimpleNamespace(norm_eps=1e-5))
        actual = EncoderExecutionEngine._layer_norm(engine, x, weight, bias)
    else:
        engine = engine_for_family(family)
        if family == "rwkv":
            bias = None
            actual = engine._norm(x, weight, 1e-5)
        else:
            engine.weights.norm_type = "layernorm"
            engine.weights.norm_eps = 1e-5
            if family == "dense":
                actual = engine._norm(x, weight, bias)
            else:
                bias = None
                actual = engine._norm(x, weight)
    np.testing.assert_array_equal(actual, _two_pass(x, weight, 1e-5, bias))


@pytest.mark.parametrize(
    "length,width", [(7, 1), (7, 2), (23, 3), (23, 4), (127, 16), (128, 64), (1025, 32)]
)
@pytest.mark.parametrize("window", [None, 13])
def test_mha_decode_reads_values_directly_without_changing_key_reduction(
    monkeypatch, length, width, window
):
    """Compare packed and strided values while checking both matmul inputs."""
    engine = engine_for_family("dense")
    engine.num_heads = engine.num_kv_heads = 4
    engine.head_dim = width
    rng = np.random.default_rng(41)
    k, v = rng.standard_normal((2, length, 4, width), dtype=np.float32)
    q = rng.standard_normal((1, 4, width), dtype=np.float32)
    if window:
        engine.weights.attn_logit_softcap = 20.0
    # The transposed, already packed V buffer exercises the previous path.
    packed = np.ascontiguousarray(v.transpose(1, 0, 2)).transpose(1, 0, 2)
    expected = engine._attention(q, k, packed, length - 1, window_size=window)
    calls = []
    original = np.matmul

    def observe(lhs, rhs):
        calls.append((np.shares_memory(rhs, k), np.shares_memory(rhs, v)))
        return original(lhs, rhs)

    monkeypatch.setattr(np, "matmul", observe)
    v.flags.writeable = False
    actual = engine._attention(q, k, v, length - 1, window_size=window)
    assert calls == [(False, False), (False, width >= 4)]
    assert actual.tobytes() == expected.tobytes()
