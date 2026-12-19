"""Narrow compatibility for identical historical GPT-Neo attention buffers."""

from types import SimpleNamespace

import numpy as np
import pytest

from aether.evaluation.admission_worker import _validate_neo_buffers


def test_only_registered_identical_neo_mask_is_admitted(tmp_path):
    """Preserve the float-only parameter guard, even for lookalike or stale masks."""
    torch = pytest.importorskip("torch")
    safetensors = pytest.importorskip("safetensors.numpy")
    name = "transformer.h.0.attn.attention.bias"
    path = tmp_path / "model.safetensors"
    source = np.tril(np.ones((1, 1, 5, 5), dtype=bool))
    safetensors.save_file({name: source}, str(path))
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="gpt_neo"),
        named_buffers=lambda: [(name, torch.from_numpy(source.copy()))],
    )
    assert _validate_neo_buffers(model, [(path, name)]) == {name}
    with pytest.raises(ValueError, match="repeated"):
        _validate_neo_buffers(model, [(path, name)] * 2)
    safetensors.save_file({name: ~source}, str(path))
    with pytest.raises(ValueError, match="differs"):
        _validate_neo_buffers(model, [(path, name)])
    model.config.model_type = "llama"
    with pytest.raises(ValueError, match="outside"):
        _validate_neo_buffers(model, [(path, name)])
