"""Writable inference outputs must never change the next token of a live cache."""

import numpy as np
import pytest
from cpu_family_fixtures import engine_for_family


@pytest.mark.parametrize("api", ["forward", "step", "step_all", "batch"])
@pytest.mark.parametrize("length", [1, 4])
def test_decoder_output_is_independent_of_continuation_logits(api, length):
    """A caller can mask every returned score without changing continuation."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    engine = TorchAEGEngine(engine_for_family("dense"), "cpu")
    ids = np.arange(1, length + 1, dtype=np.int64)
    with torch.inference_mode():
        if api == "batch":
            result, cache = engine.forward_batch([ids, ids])
        elif api == "forward":
            result, cache = engine.forward(ids)
        else:
            result, cache = engine.forward_step(ids, None, return_all_logits=api == "step_all")
        before = cache.last_logits.clone()
        np.testing.assert_array_equal(
            result if api == "step" else result[..., -1, :], before.numpy()
        )
        result[...] = -900.0
        torch.testing.assert_close(cache.last_logits, before, rtol=0, atol=0)
        if api != "batch":
            # No new prompt rows means sampling must use the retained score.
            suffix = engine.generate(np.array([], dtype=np.int64), max_tokens=1, cache=cache)
            assert list(suffix) == [int(before.argmax())]


def test_private_decode_can_still_share_its_single_row():
    """Internal generation can retain its single projected row without cloning."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    engine = TorchAEGEngine(engine_for_family("dense"), "cpu")
    logits, cache = engine._forward_device(np.array([1, 2, 3]), logits="last")
    assert logits.data_ptr() == cache.last_logits.data_ptr()
    assert cache.last_logits.untyped_storage().nbytes() == logits.numel() * logits.element_size()
    torch.testing.assert_close(cache.last_logits, logits[-1], rtol=0, atol=0)


@pytest.mark.parametrize("executor", ["mla", "sharded"])
def test_other_torch_forward_paths_do_not_export_writable_cache_storage(executor):
    """Sharded and latent attention executors follow the same ownership contract."""
    torch = pytest.importorskip("torch")
    if executor == "mla":
        from aether.runtime.torch_state_engine import TorchMLAAEGEngine

        engine = TorchMLAAEGEngine(engine_for_family("mla"), "cpu")
    else:
        from aether.runtime.torch_tensor_parallel import TorchTensorParallelAEGEngine

        engine = TorchTensorParallelAEGEngine(engine_for_family("dense"), ["cpu", "cpu"])

    logits, cache = engine.forward(np.array([1]))
    saved = cache.last_logits.clone()
    logits.fill(0)
    torch.testing.assert_close(cache.last_logits, saved, rtol=0, atol=0)


@pytest.mark.parametrize("precision", ["float32", "float16", "bfloat16"])
@pytest.mark.parametrize("rotary", [4, 8])
@pytest.mark.parametrize("batched", [False, True])
def test_half_split_rotary_is_exact_for_strided_heads(precision, rotary, batched):
    """A projected head view must keep the same rotation and untouched suffix."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    engine = TorchAEGEngine(engine_for_family("dense"), "cpu")
    engine.rotary_dim = rotary
    dtype = getattr(torch, precision)
    generator = torch.Generator().manual_seed(7)
    shape = (2, 17, 5, 8) if batched else (17, 5, 8)
    storage = torch.randn(shape, dtype=dtype, generator=generator)
    original = storage.clone()
    x = storage[..., :3, :]
    angle = torch.randn((17, 1, rotary), dtype=dtype, generator=generator)
    cos, sin = angle.cos(), angle.sin()
    head = x[..., :rotary]
    half = rotary // 2
    rotated = torch.cat((-head[..., half:], head[..., :half]), dim=-1)
    expected = torch.cat((head * cos + rotated * sin, x[..., rotary:]), dim=-1)
    actual = engine._rope(x, cos, sin)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(storage, original, rtol=0, atol=0)
