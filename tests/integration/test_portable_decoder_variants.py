"""Cross-target artifact replay beyond a single toy shape per architecture."""

import numpy as np
import pytest

from aether import Compiler, CompilerConfig
from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.torch_engine import TorchAEGEngine
from benchmark.paired_runtime import tree_id

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    "family,kwargs,length",
    [
        (
            "Mixtral",
            dict(
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                num_local_experts=16,
                num_experts_per_tok=2,
            ),
            35,
        ),
        (
            "Qwen3Moe",
            dict(
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                num_experts=32,
                num_experts_per_tok=4,
                moe_intermediate_size=48,
                head_dim=12,
                norm_topk_prob=False,
            ),
            31,
        ),
        (
            "Olmoe",
            dict(
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                num_experts=16,
                num_experts_per_tok=2,
            ),
            63,
        ),
        ("Llama", dict(num_attention_heads=4, num_key_value_heads=1, num_hidden_layers=3), 2048),
        (
            "Qwen3",
            dict(
                num_attention_heads=6,
                num_key_value_heads=2,
                num_hidden_layers=2,
                head_dim=16,
                tie_word_embeddings=True,
            ),
            513,
        ),
        (
            "GPTNeo",
            dict(
                num_heads=3,
                num_layers=2,
                attention_types=[[["global", "local"], 1]],
                window_size=33,
            ),
            1025,
        ),
        (
            "Gemma2",
            dict(
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=2,
                head_dim=12,
                sliding_window=31,
            ),
            257,
        ),
    ],
)
def test_reload_alternate_geometry_and_compare_long_ragged_prefix(tmp_path, family, kwargs, length):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers", minversion="4.57")
    from tokenizers import Tokenizer, models
    from benchmark.architecture_matrix import check_decoder_batch

    torch.manual_seed(73)
    config = getattr(tf, family + "Config")(
        hidden_size=48,
        vocab_size=263,
        intermediate_size=112,
        max_position_embeddings=length + 8,
        **kwargs,
    )
    model = tf.AutoModelForCausalLM.from_config(config).eval()
    source, path = tmp_path / "source", tmp_path / "model.aeg"
    model.save_pretrained(source, safe_serialization=True)
    Tokenizer(models.BPE(vocab={chr(i): i for i in range(263)}, merges=[])).save(
        str(source / "tokenizer.json")
    )
    package = Compiler(
        CompilerConfig(
            precision="FP32",
            targets=["metal_m3"],
            quality_mode="diagnostic",
            cache_dir=str(tmp_path / "cache"),
        )
    ).compile(str(source), output_path=path)
    package.verify_integrity()
    assert package.supports_runtime_target("cpu_generic")
    assert package.supports_runtime_target("cuda_sm70")
    before = tree_id(path)
    cpu = load_engine_from_path(path, allow_uncertified=True)
    portable = TorchAEGEngine(cpu, "cpu")
    with torch.inference_mode():
        audit = check_decoder_batch(model, portable, [length, 7], 8)
        for row in audit["rows"]:
            assert row["ids_equal"], (row["source_ids"], row["generated_ids"])
            assert row["passed"], row["prefill"]
        short = audit["rows"][1]
        actual = cpu.generate(np.asarray(short["prompt"]), max_tokens=8, temperature=0.0)
        assert list(actual) == short["source_ids"]
    assert tree_id(path) == before
