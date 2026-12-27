"""Offline architecture-detection contract tests for supported HF configs."""

from __future__ import annotations

import pytest

from aether.compiler.stage1_ingestion.architecture_detector import ArchitectureDetector
from aether.core.exceptions import ArchitectureDetectionError


def _jamba_config(**kwargs):
    return dict(
        model_type="jamba", architectures=["JambaForCausalLM"],
        num_hidden_layers=10, hidden_size=32, intermediate_size=64,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=128,
        mamba_d_state=8, num_experts=1, **kwargs,
    )


def test_jamba_source_default_schedule():
    arch = ArchitectureDetector()._from_config(_jamba_config())
    assert arch.hybrid_layer_types == ["ssm"] * 4 + ["attention"] + ["ssm"] * 5


@pytest.mark.parametrize("name,model,position,normalization", [
    ("BertModel", "bert", "absolute", "LayerNorm"),
    ("T5ForConditionalGeneration", "t5", "relative", "RMSNorm"),
    ("RwkvForCausalLM", "rwkv", "none", "LayerNorm"),
    ("MambaForCausalLM", "mamba", "none", "RMSNorm"),
])
def test_specialized_execution_metadata(name, model, position, normalization):
    arch = ArchitectureDetector()._from_config({
        "model_type": model, "architectures": [name], "context_length": 197,
        "num_hidden_layers": 2, "num_attention_heads": 4, "hidden_size": 48,
        "layer_norm_epsilon": 1e-5, "vocab_size": 263,
    })
    assert (arch.context_length, arch.position_type, arch.norm_type) == (197, position, normalization)


@pytest.mark.parametrize("invalid", [
    {"layers_block_type": ["mamba"]}, {"layer_types": "mamba"},
    {"attention_layer_indices": [-1]}, {"attention_layer_indices": [10]},
    {"attention_layer_indices": "4"}, {"attn_layer_offset": -1},
    {"attn_layer_period": 0}, {"attn_layer_period": 4, "attn_layer_offset": 4},
])
def test_jamba_invalid_schedule_cannot_be_replaced_by_defaults(invalid):
    with pytest.raises(ValueError, match="hybrid"):
        ArchitectureDetector()._from_config(_jamba_config(**invalid))


@pytest.mark.parametrize("value", [-1.0, "bad", True, float("nan"), float("inf")])
def test_invalid_mpt_clip_cannot_be_silently_ignored(value):
    with pytest.raises(ValueError, match="clip_qkv"):
        ArchitectureDetector()._from_config({
            "architectures": ["MptForCausalLM"], "model_type": "mpt",
            "n_layers": 2, "n_heads": 4, "d_model": 48, "vocab_size": 263,
            "attn_config": {"clip_qkv": value, "alibi": True},
        })


@pytest.mark.parametrize("option", [
    {"relative_attention": True}, {"talking_head": True},
    {"conv_kernel_size": 3}, {"position_biased_input": False},
    {"attention_head_size": 16}, {"num_attention_heads": 0},
    {"hidden_act": "silu"},
])
def test_authoritative_config_cannot_fall_back_to_named_geometry(tmp_path, option):
    import json

    root = tmp_path / "deberta-v3-base"
    root.mkdir()
    (root / "config.json").write_text(json.dumps({
        "model_type": "deberta-v2", "architectures": ["DebertaV2Model"],
        "hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 4,
        "intermediate_size": 64, "vocab_size": 128, **option,
    }))
    with pytest.raises(ArchitectureDetectionError, match="unsupported"):
        ArchitectureDetector().detect(str(root))


@pytest.mark.parametrize(
    ("model_type", "architecture", "family", "is_encoder"),
    [
        ("bert", "BertModel", "bert_family", True),
        ("roberta", "RobertaModel", "roberta_family", True),
        ("deberta-v2", "DebertaV2Model", "deberta_family", True),
        ("electra", "ElectraModel", "electra_family", True),
        ("albert", "AlbertModel", "albert_family", True),
        ("distilbert", "DistilBertModel", "bert_family", True),
        ("mpnet", "MPNetModel", "bert_family", True),
        ("gpt2", "GPT2LMHeadModel", "gpt_family", False),
        ("gpt_neox", "GPTNeoXForCausalLM", "gpt_family", False),
        ("llama", "LlamaForCausalLM", "llama_family", False),
    ],
)
def test_huggingface_architecture_matrix(
    model_type: str,
    architecture: str,
    family: str,
    is_encoder: bool,
) -> None:
    config = {
        "model_type": model_type,
        "architectures": [architecture],
        "num_hidden_layers": 2,
        "hidden_size": 32,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "intermediate_size": 64,
        "vocab_size": 128,
        "max_position_embeddings": 64,
        # GPT-2 compatibility fields are included deliberately; the detector
        # must prefer the modern fields when both are present.
        "n_layer": 2,
        "n_embd": 32,
        "n_head": 4,
        "n_positions": 64,
    }
    detected = ArchitectureDetector()._from_config(config)
    assert detected.family == family
    assert detected.is_encoder is is_encoder
    assert detected.layers == 2
    assert detected.hidden_size == 32
    assert detected.context_length == 64


def test_gpt2_legacy_dimensions_are_normalized() -> None:
    detected = ArchitectureDetector()._from_config(
        {
            "model_type": "gpt2",
            "architectures": ["GPT2LMHeadModel"],
            "n_layer": 12,
            "n_embd": 768,
            "n_head": 12,
            "n_positions": 1024,
            "n_inner": 3072,
            "vocab_size": 50257,
        }
    )
    assert detected.family == "gpt_family"
    assert detected.layers == 12
    assert detected.hidden_size == 768
    assert detected.num_attention_heads == 12
    assert detected.num_kv_heads == 12
    assert detected.context_length == 1024
    assert detected.intermediate_size == 3072


@pytest.mark.parametrize(
    ("name", "family", "is_encoder", "is_encoder_decoder", "ssm_variant"),
    [
        ("InternVL", "vision_family", False, False, None),
        ("BERT", "bert_family", True, False, None),
        ("FLAN-T5", "encoder_decoder_family", False, True, None),
        ("Mamba", "hybrid_ssm_family", False, False, "selective_scan"),
        ("RWKV", "hybrid_ssm_family", False, False, "selective_scan"),
        ("DeepSeek", "deepseek_family", False, False, None),
    ],
)
def test_name_only_family_fallback_preserves_capabilities(
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    family: str,
    is_encoder: bool,
    is_encoder_decoder: bool,
    ssm_variant: str | None,
) -> None:
    """Name fallback must not erase the graph contract before config load."""
    monkeypatch.setenv("AETHER_HF_OFFLINE", "1")
    detected = ArchitectureDetector().detect(name)
    assert detected.family == family
    assert detected.is_encoder is is_encoder
    assert detected.is_encoder_decoder is is_encoder_decoder
    assert detected.ssm_variant == ssm_variant


def test_unknown_encoder_decoder_config_uses_declared_base_contract() -> None:
    detected = ArchitectureDetector()._from_config(
        {
            "model_type": "custom_seq2seq",
            "architectures": ["CustomForConditionalGeneration"],
            "is_encoder_decoder": True,
            "num_encoder_layers": 2,
            "num_decoder_layers": 3,
            "d_model": 32,
            "num_heads": 4,
            "d_ff": 64,
            "vocab_size": 128,
        }
    )
    assert detected.family == "encoder_decoder_family"
    assert detected.is_encoder_decoder is True
    assert detected.encoder_layers == 2
    assert detected.decoder_layers == 3

