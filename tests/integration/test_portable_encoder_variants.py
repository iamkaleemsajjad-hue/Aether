"""Compile one FP32 artifact and compare each encoder executor to its source."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Compiler, CompilerConfig
from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "family,options",
    [
        ("Albert", {"num_hidden_groups": 2, "inner_group_num": 2, "embedding_size": 8}),
        ("Albert", {"num_hidden_groups": 1, "embedding_size": 32}),
        ("Electra", {"embedding_size": 12}),
        ("Deberta", {"relative_attention": False, "type_vocab_size": 0}),
        ("DebertaV2", {"relative_attention": False, "type_vocab_size": 2}),
    ],
)
def test_shared_encoder_artifact(tmp_path, family, options):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    torch.manual_seed(102)
    config = getattr(tf, family + "Config")(
        hidden_size=32,
        intermediate_size=48,
        num_attention_heads=4,
        num_hidden_layers=4,
        max_position_embeddings=128,
        vocab_size=128,
        **options,
    )
    model = tf.AutoModel.from_config(config).eval()
    # A zero bias cannot detect a dropped or misrouted bias vector.
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("bias"):
                param.uniform_(-0.04, 0.04)
    src, artifact = tmp_path / "source", tmp_path / "encoder.aeg"
    model.save_pretrained(src, safe_serialization=True)
    Tokenizer(models.BPE(vocab={chr(i): i for i in range(128)}, merges=[])).save(
        str(src / "tokenizer.json")
    )
    package = Compiler(
        CompilerConfig(
            targets=["cuda_sm70"],
            precision="FP32",
            quality_mode="diagnostic",
            cache_dir=str(tmp_path / "cache"),
        )
    ).compile(str(src), output_path=artifact)
    package.verify_integrity()
    assert package.supports_runtime_target("cpu_generic")
    assert package.supports_runtime_target("cuda_sm70")
    cpu = load_engine_from_path(artifact, allow_uncertified=True)
    portable = TorchEncoderAEGEngine(cpu, "cpu")
    assert cpu.weights.scale_operand == {"Deberta": "query", "DebertaV2": "key"}.get(
        family, "scores"
    )
    if family == "Albert":
        inner = options.get("inner_group_num", 1)
        assert len(cpu.weights.layers) == 4 * inner
        physical = options["num_hidden_groups"] * inner
        assert len({id(layer) for layer in cpu.weights.layers}) == physical
        assert len({id(layer) for layer in portable.layers}) == physical
        assert len([k for k in package.weights if k.endswith("_q_proj")]) == physical
    with torch.inference_mode():
        for length in (1, 17, 127):
            ids = torch.randint(2, 128, (2, length))
            mask = torch.ones_like(ids)
            mask[1, (length + 1) // 2 :] = 0
            types = torch.randint(0, max(1, config.type_vocab_size), ids.shape)
            expected = model(ids, attention_mask=mask, token_type_ids=types)
            target = (expected.last_hidden_state * mask.unsqueeze(-1)).numpy()
            for engine in (cpu, portable):
                got = engine.encode(ids.numpy(), mask.numpy(), types.numpy())
                np.testing.assert_allclose(got, target, atol=8e-6, rtol=1e-5)
                if family == "Albert":
                    pooled = engine.pooled(ids.numpy(), mask.numpy(), types.numpy())
                    np.testing.assert_allclose(
                        pooled, expected.pooler_output.numpy(), atol=8e-6, rtol=1e-5
                    )
                if not config.type_vocab_size:
                    with pytest.raises(ValueError, match="segment"):
                        engine.encode(ids.numpy(), token_type_ids=np.ones_like(ids.numpy()))
    package.verify_integrity()


@pytest.mark.parametrize("heads,dim,length,tile", [(1, 7, 11, 1), (3, 8, 33, 8), (4, 16, 127, 13)])
def test_blocked_encoder_preserves_dense_softmax_and_bounds_scratch(
    monkeypatch, heads, dim, length, tile
):
    from types import SimpleNamespace
    from aether.runtime.encoder_engine import EncoderExecutionEngine

    rng = np.random.default_rng(187)
    q, k, v = (rng.standard_normal((3, length, heads, dim)).astype(np.float32) for _ in range(3))
    mask = rng.random((3, 1, 1, length)) < 0.25
    mask[-1] = True
    # NumPy 2 promotes an out-of-place division by np.float64 to FP64.
    # Compare the tiled engine against the same dense FP32 computation.
    scores = np.einsum("bqhd,bkhd->bhqk", q, k) / np.float32(np.sqrt(dim))
    assert scores.dtype == np.float32
    np.copyto(scores, np.finfo(scores.dtype).min, where=mask)
    scores -= scores.max(-1, keepdims=True)
    np.exp(scores, out=scores)
    scores /= np.maximum(scores.sum(-1, keepdims=True), 1e-12)
    expected = np.einsum("bhqk,bkhd->bqhd", scores, v)
    engine = object.__new__(EncoderExecutionEngine)
    engine.weights = SimpleNamespace(scale_operand="scores")
    engine._SCORE_TILE_ELEMENTS = 3 * heads * length * tile
    sizes = []
    einsum = np.einsum

    def observe(formula, *args, **kwargs):
        result = einsum(formula, *args, **kwargs)
        if formula.endswith("->bhqk"):
            sizes.append(result.size)
        return result

    monkeypatch.setattr(np, "einsum", observe)
    dense_v = np.ascontiguousarray(v.swapaxes(1, 2)).swapaxes(1, 2)
    actual = engine._attention(q, k, dense_v, mask)
    assert actual.dtype == np.float32
    assert max(sizes) <= engine._SCORE_TILE_ELEMENTS
    assert sum(sizes) == scores.size
    np.testing.assert_array_equal(actual.reshape(expected.shape), expected)
