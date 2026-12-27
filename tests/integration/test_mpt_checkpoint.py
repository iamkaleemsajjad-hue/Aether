"""MPT execution constants survive compilation and cache replay."""

import numpy as np
import pytest

from aether import Compiler, CompilerConfig
from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.torch_engine import TorchAEGEngine
from aether.runtime.torch_tensor_parallel import TorchTensorParallelAEGEngine

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("clip", [None, 0.033])
def test_mpt_activation_context_and_qkv_clipping(tmp_path, clip):
    torch = pytest.importorskip("torch")
    tf = pytest.importorskip("transformers")
    from tokenizers import Tokenizer, models
    from benchmark.architecture_matrix import check_decoder_batch

    torch.manual_seed(473)
    config = tf.MptConfig(
        d_model=48,
        n_heads=4,
        n_layers=2,
        vocab_size=263,
        max_seq_len=192,
        attn_config={"clip_qkv": clip, "softmax_scale": 0.32, "alibi": True},
    )
    model = tf.MptForCausalLM(config).eval()
    folder, path = tmp_path / "source", tmp_path / "mpt.aeg"
    model.save_pretrained(folder, safe_serialization=True)
    Tokenizer(models.BPE(vocab={chr(i): i for i in range(263)}, merges=[])).save(
        str(folder / "tokenizer.json")
    )
    package = Compiler(
        CompilerConfig(
            precision="FP32",
            targets=["cuda_sm70"],
            quality_mode="diagnostic",
            cache_dir=str(tmp_path / "cache"),
        )
    ).compile(str(folder), output_path=path)
    package.verify_integrity()
    engine = load_engine_from_path(path, allow_uncertified=True)
    portable = TorchAEGEngine(engine, "cpu")
    ids = np.arange(1, 94)
    with torch.inference_mode():
        target = model(torch.tensor(ids[None, :])).logits[0].numpy()
        parallel = TorchTensorParallelAEGEngine(engine, ["cpu:0", "cpu:1"])
        for backend in (engine, portable, parallel):
            actual, cache = backend.forward(ids)
            np.testing.assert_allclose(actual, target, atol=2e-6, rtol=1e-5)
            step, _ = backend.forward(np.array([95]), cache)
            full = model(torch.tensor([ids.tolist() + [95]])).logits[0, -1].numpy()
            np.testing.assert_allclose(step[-1], full, atol=2e-6, rtol=1e-5)
        assert check_decoder_batch(model, portable, [94, 7], 8)["passed"]
    assert package.manifest.architecture.context_length == 192
    assert not engine.weights.gelu_approximate
    assert engine.weights.clip_qkv == clip
