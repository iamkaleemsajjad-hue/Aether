"""Local, untrained source fixtures are regression tests, never product admission."""

import numpy as np
import pytest


@pytest.mark.parametrize("key", ["bert", "roberta", "electra", "t5"])
def test_encoder_artifact_respects_source_bindings(tmp_path, key):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from aether.runtime.aeg_loader import load_engine_from_path
    from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine
    from benchmark.architecture_matrix import probe

    record = {"registry": {"level": "runs"}}
    probe(key, record, tmp_path)
    for field in ("decoder" if key == "t5" else "encoder", "portable"):
        assert record[field]["max_abs"] < 2e-5
    if key == "t5":
        return
    source = tf.AutoModel.from_pretrained(tmp_path / "src", local_files_only=True).eval()
    cpu = load_engine_from_path(tmp_path / "out.aeg", allow_uncertified=True)
    portable = TorchEncoderAEGEngine(cpu, "cpu")
    for idx, layer in enumerate(cpu.weights.layers):
        attention = source.encoder.layer[idx].attention.self
        for name, weights in (
            ("query", layer.q_proj),
            ("key", layer.k_proj),
            ("value", layer.v_proj),
        ):
            np.testing.assert_array_equal(getattr(attention, name).weight.detach().numpy(), weights)
    pad = source.config.pad_token_id or 0
    ids = [[pad, 12, 22, pad, 11], [pad] * 5]
    mask = torch.tensor(ids).ne(pad)
    with torch.inference_mode():
        expected = source(torch.tensor(ids), attention_mask=mask).last_hidden_state.numpy()
    for engine in (cpu, portable):
        got = engine.encode(ids, mask.numpy())
        np.testing.assert_allclose(got[mask.numpy()], expected[mask.numpy()], atol=2e-5)
        np.testing.assert_array_equal(got[~mask.numpy()], 0)
        if key == "electra":
            with pytest.raises(ValueError, match="pooler"):
                engine.pooled(ids)


@pytest.mark.parametrize("family", ["gpt_neo", "mpt"])
def test_static_control_rejects_incompatible_masks(tmp_path, family):
    pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="4.57")
    from benchmark.architecture_matrix import fixture
    from benchmark.research_t4.adapters import HF

    fixture(family, tmp_path)
    with pytest.raises(ValueError, match="dynamic KV"):
        HF(tmp_path, "cpu", variant="inductor", static_capacity=128)


@pytest.mark.parametrize("family", ["llama", "qwen3", "bloom"])
def test_static_control_has_same_greedy_ids_and_no_stale_slots(tmp_path, family, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers", minversion="4.57")
    pytest.importorskip("safetensors")
    from benchmark.architecture_matrix import fixture
    from benchmark.research_t4.adapters import HF

    fixture(family, tmp_path)
    # Check static KV semantics independently of the platform-specific compiler.
    # The real Linux audit additionally requires Dynamo graph counters.
    manual = HF(tmp_path, "cpu", variant="manual")
    if family == "bloom":
        assert not manual.explicit_positions
    ids = [7, 13, 42, 15]
    expected = manual.generate(ids, 8)
    import torch._dynamo.config as config

    keys = ("suppress_errors", "fail_on_recompile_limit_hit", "recompile_limit")
    if not all(hasattr(config, k) for k in keys):
        pytest.skip("requires the pinned Inductor guard controls")
    with config.patch({k: getattr(config, k) for k in keys}):
        monkeypatch.setattr(torch, "compile", lambda f, **kwargs: f)
        subject = HF(tmp_path, "cpu", variant="inductor", static_capacity=12)
        assert subject.generate(ids, 8) == expected
        pointer = subject.generation_cache.layers[0].keys.data_ptr()
        _, branch = subject.step(ids)
        assert branch[0].layers[0].keys.data_ptr() != pointer
        assert subject.generate(ids[::-1], 8) == manual.generate(ids[::-1], 8)
        assert subject.generation_cache.layers[0].keys.data_ptr() == pointer
        assert subject.generate(ids, 8) == expected
        with pytest.raises(ValueError, match="capacity"):
            subject.generate(ids, 10)
