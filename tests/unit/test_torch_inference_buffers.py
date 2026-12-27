"""Check scratch storage changes without requiring accelerator hardware."""

from types import SimpleNamespace

import pytest


@pytest.mark.parametrize("precision", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("tracking", [False, True])
def test_torch_layer_norm_and_softcap_match_unfused_operations(precision, tracking):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine, _torch_layer_norm

    gen = torch.Generator().manual_seed(9123)
    data = torch.randn(3, 7, 11, generator=gen, dtype=getattr(torch, precision))
    saved = data.clone()
    x = data.transpose(0, 1).requires_grad_(tracking)
    weight = data[0, 0]
    engine = SimpleNamespace(torch=torch)
    with torch.set_grad_enabled(tracking):
        centered = x - x.mean(-1, keepdim=True)
        expected = centered / torch.sqrt(centered.pow(2).mean(-1, keepdim=True) + 1e-5) * weight
        result = _torch_layer_norm(torch, x, weight, 1e-5)
        cap = TorchAEGEngine._softcap(engine, x, 30)
        for a, b in [(result, expected), (cap, torch.tanh(x / 30) * 30)]:
            assert torch.equal(a, b)
            assert a.data_ptr() != x.data_ptr()
            if tracking:
                ga, gb = (torch.autograd.grad(y.sum(), x)[0] for y in (a, b))
                torch.testing.assert_close(ga, gb)
    assert torch.equal(saved, data)


def test_top_k_retains_ties_and_avoids_host_scalar_tensor(monkeypatch):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    engine = SimpleNamespace(torch=torch)
    logits = torch.tensor([[2.0, 2.0, 1.0], [0.0, 2.0, 1.0]], dtype=torch.float16)
    saved = logits.clone()
    scores = []

    def capture(probs, count):
        scores.append(probs)
        return probs.argmax(-1, keepdim=True)

    monkeypatch.setattr(torch, "tensor", lambda *a, **k: pytest.fail("Host scalar allocated"))
    monkeypatch.setattr(torch, "multinomial", capture)
    actual = TorchAEGEngine._sample_device(engine, logits, 1.0, 1, 1.0)
    assert actual.tolist() == [0, 1]
    assert scores[0].tolist() == [[0.5, 0.5, 0.0], [0.0, 1.0, 0.0]]
    assert torch.equal(saved, logits)


@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "float32", "float64"])
@pytest.mark.parametrize("batched", [False, True])
def test_greedy_keeps_original_precision_and_first_maximum(monkeypatch, dtype, batched):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    engine = SimpleNamespace(torch=torch)
    logits = torch.tensor(
        [[1, 2, 2, 1], [float("-inf")] * 4, [3, float("nan"), float("nan"), 1],
         [1.0, 1.000000001, 0, -1], [-0.0, 0.0, -0.0, 0.0]],
        dtype=getattr(torch, dtype),
    )
    if not batched:
        logits = logits[0]
    reference = logits.float().argmax(-1)
    original = torch.argmax
    seen = []

    def observe(tensor, dim):
        seen.append(tensor.data_ptr())
        return original(tensor, dim)

    monkeypatch.setattr(torch, "argmax", observe)
    actual = TorchAEGEngine._sample_device(engine, logits, 0.0, 0, 0.0)
    assert torch.equal(actual, reference)
    if dtype != "float64":
        assert seen == [logits.data_ptr()]
