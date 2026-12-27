"""Source equivalence and cache ownership for scalar-channel RWKV checkpoints."""

from __future__ import annotations

import numpy as np
import pytest

from aether import Compiler, CompilerConfig
from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.spec_decode import clone_cache
from aether.runtime.torch_state_engine import TorchRWKVAEGEngine

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("period", [0, 2])
def test_rwkv_scalar_checkpoint_and_independent_histories(tmp_path, period):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models

    torch.manual_seed(77)
    cfg = tf.RwkvConfig(
        hidden_size=32,
        intermediate_size=96,
        num_hidden_layers=4,
        context_length=128,
        vocab_size=128,
        rescale_every=period,
    )
    model = tf.RwkvForCausalLM(cfg).eval()
    # Nonzero LayerNorm biases, distinct mix vectors and a time_first
    # bonus on the current key are all necessary to detect silent swaps.
    with torch.no_grad():
        for name, value in model.named_parameters():
            if name.endswith("bias"):
                value.uniform_(-0.15, 0.15)
            elif "time_first" in name or "time_decay" in name:
                value.uniform_(-1.5, 1.5)
            elif "time_mix" in name:
                value.uniform_(0.05, 0.95)
            elif value.ndim == 2 and ".blocks." in name:
                value.normal_(0, 0.1)
    source, path = tmp_path / "source", tmp_path / "model.aeg"
    model.save_pretrained(source, safe_serialization=True)
    Tokenizer(models.BPE(vocab={chr(i): i for i in range(128)}, merges=[])).save(
        str(source / "tokenizer.json")
    )
    package = Compiler(
        CompilerConfig(
            targets=["metal_m3"],
            precision="FP32",
            quality_mode="diagnostic",
            cache_dir=str(tmp_path / "cache"),
        )
    ).compile(str(source), output_path=path)
    package.verify_integrity()
    cpu = load_engine_from_path(path, allow_uncertified=True)
    portable = TorchRWKVAEGEngine(cpu, "cpu")
    ids = np.random.default_rng(31).integers(0, 128, size=65)
    with torch.inference_mode():
        tokens = torch.tensor(ids)[None]
        expected = model(tokens, use_cache=True).logits[0].cpu().numpy()
        generated = []
        for _ in range(12):
            next_id = int(model(tokens, use_cache=False).logits[0, -1].argmax())
            generated.append(next_id)
            tokens = torch.cat([tokens, torch.tensor([[next_id]])], dim=1)
        for engine in (cpu, portable):
            prefix, state = engine.forward(ids[:5])
            copy = clone_cache(state)
            suffix, state = engine.forward(ids[5:], state)
            assert state.length == len(ids) and copy.length == 5
            repeat, _ = engine.forward(ids[5:], copy)
            np.testing.assert_array_equal(repeat, suffix)
            actual = np.concatenate((prefix, suffix))
            np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=8e-6)
            np.testing.assert_array_equal(actual.argmax(-1), expected.argmax(-1))
            assert engine.generate(ids, max_tokens=12, temperature=0.0) == generated
    package.verify_integrity()
