"""Small real-device checks. Hardware that is absent must appear as skipped."""

from __future__ import annotations

import numpy as np
import pytest
from cpu_family_fixtures import engine_for_family


@pytest.fixture(params=("cpu", "cuda", "rocm", "mps", "xpu"))
def device(request, monkeypatch):
    torch = pytest.importorskip("torch")
    kind = request.param
    if kind in ("cuda", "rocm"):
        hip = bool(getattr(torch.version, "hip", None))
        if (kind == "rocm") != hip or not torch.cuda.is_available():
            pytest.skip(f"No {kind} Torch device")
        kind = "cuda"
    elif kind != "cpu":
        api = getattr(torch.backends if kind == "mps" else torch, kind, None)
        if api is None or not api.is_available():
            pytest.skip(f"No {kind} Torch device")
    monkeypatch.setenv("AETHER_TORCH_DTYPE", "float32")
    target = torch.device(kind if kind == "cpu" else f"{kind}:0")
    probe = torch.ones((4, 4), device=target)
    assert (probe @ probe)[0, 0].item() == 4
    assert probe.device == target
    return target


@pytest.mark.parametrize("family", ["dense", "hybrid", "mamba", "mamba2", "rwkv"])
def test_greedy_cache_and_weights_are_on_requested_device(device, family):
    from aether.runtime.torch_engine import TorchAEGEngine, TorchHybridAEGEngine
    from aether.runtime.torch_state_engine import (
        TorchMamba2AEGEngine,
        TorchMambaAEGEngine,
        TorchRWKVAEGEngine,
    )

    source = engine_for_family(family)
    wrapper = {
        "dense": TorchAEGEngine,
        "hybrid": TorchHybridAEGEngine,
        "mamba": TorchMambaAEGEngine,
        "mamba2": TorchMamba2AEGEngine,
        "rwkv": TorchRWKVAEGEngine,
    }[family]
    engine = wrapper(source, str(device))
    assert engine.embedding.device == device
    prompt = np.array([1, 7, 6, 2, 3])
    history = prompt
    expected = []
    cache = None
    for _ in range(4):
        full, _ = engine.forward(history)
        cached, cache = engine.forward(history if cache is None else history[-1:], cache)
        assert cache.last_logits.device == device and cache.length == len(history)
        np.testing.assert_allclose(cached[-1], full[-1], rtol=1e-4, atol=1e-5)
        expected.append(int(full[-1].argmax()))
        history = np.append(history, expected[-1])
    assert engine.generate(prompt, max_tokens=4) == expected
    assert engine.generate(prompt, max_tokens=4, eos_token_id=expected[0]) == expected[:1]


def test_encoder_pooling_and_mask_placement(device):
    from test_request_buffers import _encoder

    from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine

    source = _encoder()
    engine = TorchEncoderAEGEngine(source, str(device))
    ids = np.array([[7, 9, 1], [4, 2, 6]])
    mask = ids != 1
    assert engine._encode_device(ids, mask, None).device == device
    np.testing.assert_allclose(
        engine.pooled(ids, mask), source.pooled(ids, mask), rtol=1e-4, atol=1e-5
    )


def test_seq2seq_bias_and_logits_placement(device):
    import torch
    from test_request_buffers import _seq2seq

    from aether.runtime.torch_transformer_engine import TorchSeq2SeqAEGEngine

    source = _seq2seq()
    engine = TorchSeq2SeqAEGEngine(source, str(device))
    ids, prefix = np.arange(32), np.array([0, 4, 3, 2])
    encoded = engine._encode(torch.as_tensor(ids, device=device))
    logits = engine._decode(torch.as_tensor(prefix, device=device), encoded)
    assert encoded.device == logits.device == device
    np.testing.assert_allclose(
        logits.cpu().numpy(), source.decode(prefix, source.encode(ids)), rtol=1e-4, atol=1e-5
    )
