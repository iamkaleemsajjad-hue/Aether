"""Only reproducible, non-trainable source buffers may bypass float checks."""

from types import SimpleNamespace

import numpy as np
import pytest

from aether.evaluation.admission_sources import inspect_source, select_oracle

safetensors = pytest.importorskip("safetensors.numpy")


def _inspect(path, family, weights):
    config = SimpleNamespace(model_type=family, max_position_embeddings=73, num_hidden_layers=1)
    safetensors.save_file(weights, str(path / "model.safetensors"))
    return inspect_source(path, config)


def test_legacy_pythia_buffers_are_verified_row_by_row(tmp_path):
    """Accept the causal triangle and its historical FP16 mask sentinel."""
    name = "gpt_neox.layers.0.attention."
    mask = np.tri(73, dtype=np.uint8)[None, None]
    weights = {name + "bias": mask, name + "masked_bias": np.array(-np.inf, dtype=np.float16)}
    names, verified, pending = _inspect(tmp_path, "gpt_neox", weights)
    assert names == verified == set(weights)
    assert not pending
    mask[0, 0, 72, 1] = 0
    with pytest.raises(ValueError, match="mask differs"):
        _inspect(tmp_path, "gpt_neox", weights)


@pytest.mark.parametrize(
    ("family", "name", "value", "reason"),
    [
        (
            "gpt_neox",
            "gpt_neox.layers.1.attention.bias",
            np.tri(73, dtype=np.uint8)[None, None],
            "unexpected",
        ),
        ("gpt_neox", "gpt_neox.layers.0.attention.bias", np.tri(73, dtype=bool), "layout"),
        (
            "gpt_neox",
            "gpt_neox.layers.0.attention.masked_bias",
            np.array(-np.inf, np.float32),
            "sentinel",
        ),
        (
            "gpt_neox",
            "gpt_neox.layers.0.attention.masked_bias",
            np.array(np.inf, np.float16),
            "sentinel",
        ),
        (
            "gpt_neox",
            "gpt_neox.layers.0.attention.query_key_value.weight",
            np.array([42], np.uint8),
            "floating",
        ),
        (
            "bert",
            "roberta.embeddings.position_ids",
            np.arange(73, dtype=np.int64)[None],
            "position",
        ),
        (
            "roberta",
            "roberta.embeddings.position_ids",
            np.arange(73, dtype=np.int32)[None],
            "position",
        ),
        (
            "roberta",
            "roberta.embeddings.position_ids",
            np.arange(1, 74, dtype=np.int64)[None],
            "position",
        ),
    ],
)
def test_unknown_or_corrupt_tensor_is_never_excused(tmp_path, family, name, value, reason):
    """A familiar tensor name alone cannot exempt a value from validation."""
    with pytest.raises(ValueError, match=reason):
        _inspect(tmp_path, family, {name: value})


@pytest.mark.parametrize(
    ("config", "reason"),
    [
        ({"model_type": "deberta-v2", "relative_attention": True}, "relative attention"),
        ({"model_type": "bert", "is_decoder": True}, "decoder"),
        ({"model_type": "t5", "decoder_start_token_id": 3}, "decoder_start_token_id"),
    ],
)
def test_incompatible_source_semantics_fail_closed(config, reason):
    """Reject encoders and decoders outside the reference contract."""
    pytest.importorskip("transformers")
    with pytest.raises(ValueError, match=reason):
        select_oracle(SimpleNamespace(**config), set())
