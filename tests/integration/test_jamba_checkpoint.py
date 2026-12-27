"""Hybrid selection norms and independent attention and expert schedules."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Compiler, CompilerConfig
from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.torch_engine import TorchHybridAEGEngine

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "experts,period,offset,kv,conv",
    [(1, 2, 0, 4, 1), (3, 2, 0, 1, 3), (3, 2, 1, 2, 4), (4, 1, 0, 2, 2)],
)
def test_jamba_source_and_branching_cache(tmp_path, experts, period, offset, kv, conv):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    torch.manual_seed(124)
    config = tf.JambaConfig(
        vocab_size=128,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=kv,
        intermediate_size=48,
        max_position_embeddings=256,
        mamba_d_state=5,
        mamba_d_conv=conv,
        mamba_dt_rank=3,
        mamba_expand=2,
        mamba_proj_bias=True,
        expert_layer_period=period,
        expert_layer_offset=offset,
        attn_layer_period=2,
        attn_layer_offset=1,
        num_experts=experts,
        num_experts_per_tok=min(2, experts),
        use_mamba_kernels=False,
    )
    source = tf.JambaForCausalLM(config).eval()
    with torch.no_grad():
        for name, parameter in source.named_parameters():
            if name.endswith("layernorm.weight"):
                parameter.uniform_(0.75, 1.25)
            if name.endswith("bias"):
                parameter.uniform_(-0.025, 0.025)
    src = tmp_path / "source"
    path = tmp_path / "hybrid.aeg"
    source.save_pretrained(src, safe_serialization=True)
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
    ).compile(str(src), output_path=path)
    package.verify_integrity()
    assert package.supports_runtime_target("cpu_generic")
    cpu = load_engine_from_path(path, allow_uncertified=True)
    assert cpu.weights.position_type.lower() == "none"
    assert cpu._mamba.state_size == 5
    assert cpu._mamba.inner_size == 64
    assert cpu._mamba.dt_rank == 3
    assert cpu._mamba.conv_kernel == conv
    assert not cpu._transformer.weights.moe_renormalize_topk
    for i, layer in enumerate(cpu.weights.layers):
        if i % 2:
            assert layer.scan_ffn is None
            ffn = layer.transformer
        else:
            assert layer.mamba.selection_norms is not None
            ffn = layer.scan_ffn
        assert bool(ffn.experts) == (config.layers_num_experts[i] > 1)
    ids = np.random.default_rng(64).integers(4, 128, size=129)
    with torch.inference_mode():
        t = torch.tensor(ids)[None]
        original = source(t, use_cache=False).logits[0].numpy()
        expected = []
        for _ in range(6):
            token = int(source(t, use_cache=False).logits[0, -1].argmax())
            expected.append(token)
            t = torch.cat((t, torch.tensor([[token]])), 1)
        for engine in (cpu, TorchHybridAEGEngine(cpu, "cpu")):
            prefix, state = engine.forward(ids[:11])
            branch = state.clone()
            suffix, state = engine.forward(ids[11:], state)
            assert branch.length == 11 and state.length == 129
            repeated, _ = engine.forward(ids[11:17], branch)
            np.testing.assert_array_equal(suffix[:6], repeated)
            actual = np.concatenate((prefix, suffix))
            np.testing.assert_allclose(actual, original, rtol=1e-5, atol=1e-5)
            np.testing.assert_array_equal(actual.argmax(-1), original.argmax(-1))
            assert engine.generate(ids[:], max_tokens=6, temperature=0.0) == expected
    package.verify_integrity()
