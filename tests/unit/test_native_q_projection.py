"""Native decode must apply the same encoded-Q equation as prefill."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import pytest

from aether.kernels.native_cpu import NativeCPUKernels, get_native_kernels
from aether.runtime.cpu_engine import CPUExecutionEngine, LayerWeights, ModelWeights

if TYPE_CHECKING:
    from numpy.typing import NDArray


def test_prefill_bias_reuses_only_owned_products(monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1024)
    x = rng.standard_normal((49, 32), dtype=np.float32)
    original = x.copy()
    weight = rng.standard_normal((32, 32), dtype=np.float32)
    bias = rng.standard_normal((32,), dtype=np.float32)
    engine = CPUExecutionEngine(_weights(), num_heads=4, num_kv_heads=2)
    kernels = get_native_kernels()
    engine.kernels = kernels
    products = []
    implementation = kernels.sgemm

    def capture(a, b):
        products.append(implementation(a, b))
        return products[-1]

    monkeypatch.setattr(kernels, "sgemm", capture)
    projected = engine._linear(x, weight, bias=bias)
    assert projected is products[0]
    np.testing.assert_array_equal(projected, (original @ weight.T) + bias)
    np.testing.assert_array_equal(x, original)
    with pytest.raises(ValueError, match="bias"):
        engine._linear(x, weight, bias=bias[:1])

    class Borrowed(NativeCPUKernels):
        def sgemm(self, a, b, force_native=False):
            return a

    engine.kernels = object.__new__(Borrowed)
    np.testing.assert_array_equal(engine._linear(x, np.eye(32), bias=bias), original + bias)
    np.testing.assert_array_equal(x, original)


def _weights() -> ModelWeights:
    rng = np.random.default_rng(2510)
    width, intermediate, vocab = 32, 64, 41

    def matrix(rows: int, columns: int) -> NDArray[np.float32]:
        return rng.normal(0, 0.15, (rows, columns)).astype(np.float32)

    layer = LayerWeights(
        attention_norm=np.linspace(0.7, 1.3, width, dtype=np.float32),
        q_proj=matrix(width, width),
        k_proj=matrix(16, width),
        v_proj=matrix(16, width),
        o_proj=matrix(width, width),
        ffn_norm=np.ones(width, dtype=np.float32),
        gate_proj=matrix(intermediate, width),
        up_proj=matrix(intermediate, width),
        down_proj=matrix(width, intermediate),
    )
    return ModelWeights(
        embedding=matrix(vocab, width),
        layers=[layer],
        final_norm=np.ones(width, dtype=np.float32),
        lm_head=matrix(vocab, width),
    )


@pytest.fixture(params=["reference", "native"])
def kernels(request: pytest.FixtureRequest) -> NativeCPUKernels:
    """Exercise NumPy and the actual compiled provider separately."""
    if request.param == "reference":
        return NativeCPUKernels.reference()
    provider = get_native_kernels()
    if not provider.ensure_compiled():
        pytest.skip(f"Real native Q regression requires a host compiler: {provider.build_error}")
    assert provider.is_native
    return provider


@pytest.mark.parametrize("per_channel", [False, True])
def test_encoded_q_prefill_and_cached_decode_use_actual_scales(
    kernels: NativeCPUKernels,
    per_channel: bool,
) -> None:
    """Compare real forwards against independently expanded signed INT8 weights.

    Q = RMSNorm(x) @ ((codes - zero) * scale).T. RMSNorm follows Zhang and
    Sennrich (2019), eq. (4), with HF's epsilon inside the square root:
    https://arxiv.org/abs/1910.07467
    https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py

    The reference never calls the encoded-weight codec or fused Q projection.
    Both engines use the same actual provider for the remaining operations.
    """
    weights = _weights()
    layer = weights.layers[0]
    codes = np.random.default_rng(71).integers(-7, 8, layer.q_proj.shape, dtype=np.int8)
    scale = np.linspace(0.02, 0.08, codes.shape[0] if per_channel else 1, dtype=np.float32)
    zero = np.arange(scale.size, dtype=np.float32) % 3 - 1
    expanded = (codes.astype(np.float32) - zero[:, None]) * scale[:, None]
    encoded_layer = replace(layer, q_proj=codes, quant_meta={"q_proj": ("int8", scale, zero)})
    reference_layer = replace(layer, q_proj=expanded, quant_meta=None)
    encoded = CPUExecutionEngine(replace(weights, layers=[encoded_layer]), 4, 2, kernels=kernels)
    reference = CPUExecutionEngine(
        replace(weights, layers=[reference_layer]),
        4,
        2,
        kernels=kernels,
    )

    actual_cache = expected_cache = None
    for ids in ([1, 2, 3], [4], [5], [6]):
        actual, actual_cache = encoded.forward(np.asarray(ids), actual_cache)
        expected, expected_cache = reference.forward(np.asarray(ids), expected_cache)
        np.testing.assert_allclose(actual, expected, rtol=3e-5, atol=3e-6)
        np.testing.assert_array_equal(actual.argmax(axis=-1), expected.argmax(axis=-1))
        assert actual_cache.length == expected_cache.length
        for index in range(weights.num_layers):
            for observed, wanted in zip(
                actual_cache.layer_view(index),
                expected_cache.layer_view(index),
                strict=True,
            ):
                assert observed is not None and wanted is not None
                np.testing.assert_allclose(observed, wanted, rtol=3e-5, atol=3e-6)
