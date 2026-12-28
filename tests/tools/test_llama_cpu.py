"""Check GGUF provenance and cache ownership without requiring native llama.cpp in CI."""

from __future__ import annotations

import json
from types import SimpleNamespace

import numpy as np
import pytest
from benchmark.llama_cpu import REVISION, LlamaCPU, _neox_weights, binding
from benchmark.research_t4.protocol import digest


def test_neox_projection_layout_and_all_values(tmp_path):
    """Two QKV heads interleave by head in HF and by component in GGUF."""
    from safetensors.numpy import save_file

    bias = np.arange(12, dtype=np.float16)
    weight = np.arange(48, dtype=np.float16).reshape(12, 4)
    prefix = "gpt_neox.layers.0.attention.query_key_value."
    save_file({prefix + "bias": bias, prefix + "weight": weight}, tmp_path / "model.safetensors")
    config = {"num_attention_heads": 2, "hidden_size": 4}
    rows = [0, 1, 6, 7, 2, 3, 8, 9, 4, 5, 10, 11]
    tensors = {
        "blk.0.attn_qkv.bias": SimpleNamespace(data=bias[rows].astype(np.float32)),
        "blk.0.attn_qkv.weight": SimpleNamespace(data=weight[rows].astype(np.float32)),
    }
    assert _neox_weights(tmp_path, config, tensors)["verified_elements"] == 60
    tensors["blk.0.attn_qkv.weight"].data[-1, -1] += 1
    with pytest.raises(ValueError, match="weight values differ"):
        _neox_weights(tmp_path, config, tensors)


def test_reject_different_source_and_modified_gguf(tmp_path):
    """The receipt must identify the admitted checkpoint and current GGUF."""
    model = tmp_path / "model.gguf"
    model.write_bytes(b"fixture")
    bridge = tmp_path / "bridge.dll"
    bridge.write_bytes(b"dummy bytes never loaded")
    proof = {"revision": REVISION, "source": "one", "gguf_sha256": digest(model)}
    (tmp_path / "conversion.json").write_text(json.dumps(proof), encoding="utf8")
    result = binding(tmp_path, bridge, "one")
    assert result["bridge_sha256"] == digest(bridge)
    with pytest.raises(ValueError, match="provenance"):
        binding(tmp_path, bridge, "other")
    model.write_bytes(b"changed")
    with pytest.raises(ValueError, match="digest"):
        binding(tmp_path, bridge, "one")


def test_fresh_replay_does_not_overwrite_teacher_history():
    """The native teacher stream must survive an interleaved independent replay."""
    calls = []

    def run(handle, slot, past, tokens, length, count, output, logits):
        calls.append((slot, past, length))
        for i in range(3):
            logits[i] = i + past
        return 0

    engine = object.__new__(LlamaCPU)
    engine.lib = SimpleNamespace(bench_run=run)
    engine.handle = None
    engine.vocab = 3
    engine._last_slot = 0
    engine._generation = [0, 0]
    first, cache = engine.step([1, 2])
    engine.step([1, 2])
    second, _ = engine.step([1], cache)
    np.testing.assert_array_equal(first, [0, 1, 2])
    np.testing.assert_array_equal(second, [2, 3, 4])
    assert calls == [(1, 0, 2), (0, 0, 2), (1, 2, 1)]
    with pytest.raises(ValueError, match="stale"):
        engine.step([1], cache)
