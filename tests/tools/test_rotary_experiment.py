"""Validate the rotary experiment separately from qualified device execution."""

import os

import pytest

from benchmark.research_t4.protocol import PROTOCOL_VERSION, ablation_engines, rotary_executed
from benchmark.research_t4.rotary import RotaryExperiment


def test_rotary_experiment_matrix_is_versioned():
    assert "fused_rotary" not in ablation_engines("smol", 2)
    assert "fused_rotary" not in ablation_engines("neo", PROTOCOL_VERSION)
    for model in ("smol", "qwen"):
        assert "fused_rotary" in ablation_engines(model, PROTOCOL_VERSION)


def test_missing_or_invalid_kernel_evidence_cannot_qualify():
    cell = {"rotary_calls": 10, "rotary_layouts_checked": 2}
    assert rotary_executed(cell)
    for key in cell:
        for value in (None, 0, True, -1, "1"):
            assert not rotary_executed({**cell, key: value})


@pytest.fixture(scope="module")
def experiment():
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from aether.runtime.torch_engine import TorchAEGEngine

    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        pytest.skip("Set TRITON_INTERPRET=1 before Python starts or run on a GPU")

    class Reference:
        def __init__(self):
            self.torch = torch

        _rotate = TorchAEGEngine._rotate
        _rope = TorchAEGEngine._rope

    class Probe(RotaryExperiment, Reference):
        pass

    return torch, device, Probe


@pytest.mark.parametrize("interleaved", [False, True])
@pytest.mark.parametrize("dtype", ["float16", "float32"])
@pytest.mark.parametrize(
    "batch,seq,heads,width,rotary,shared",
    [
        (0, 1, 12, 64, 64, True),
        (0, 3, 2, 128, 128, True),
        (2, 3, 3, 80, 48, True),
        (2, 2, 3, 97, 24, False),
        (3, 1, 2, 16, 14, False),
    ],
)
def test_rotary_packed_inputs(
    experiment, interleaved, dtype, batch, seq, heads, width, rotary, shared
):
    torch, device, probe = experiment
    rng = torch.Generator().manual_seed(791)
    engine = probe()
    engine.rotary_dim = rotary
    engine.rope_interleaved = interleaved

    def draw(*shape):
        return torch.randn(*shape, generator=rng).to(device=device, dtype=getattr(torch, dtype))

    lead = (batch,) if batch else ()
    factors = (1 if shared else batch,) if batch else ()
    packed = draw(*lead, seq, heads + 2, width)
    x = packed[..., 1 : heads + 1, :]
    tables = [draw(*factors, seq, 1, rotary) for _ in range(2)]
    original = [t.clone() for t in (packed, *tables)]
    for _ in range(2):
        result = engine._rope(x, *tables)
        expected = super(RotaryExperiment, engine)._rope(x, *tables)
        assert torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
        assert result.is_contiguous() and result.data_ptr() != x.data_ptr()
    assert engine.rotary_calls == 2 and len(engine.rotary_layouts) == 1
    for actual, saved in zip((packed, *tables), original):
        assert torch.equal(actual, saved)


def test_rotary_layout_checks_fail_closed(experiment):
    torch, device, probe = experiment
    engine = probe()
    engine.rotary_dim = 4
    engine.rope_interleaved = False
    x = torch.ones(2, 1, 4, device=device)
    with pytest.raises(ValueError, match="rotary width"):
        engine._rope(x, x[:1], x[:1])
    with pytest.raises(ValueError, match="inference layouts"):
        engine._rope(x, x.half(), x.half())
    engine._kernel = lambda *a, **kw: torch.zeros_like(x)
    with pytest.raises(ArithmeticError, match="bitwise"):
        engine._rope(x, x, x)
    assert engine.rotary_calls == 0 and not engine.rotary_layouts
