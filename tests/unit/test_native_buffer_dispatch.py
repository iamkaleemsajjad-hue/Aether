"""The CPU adapter preserves array validation and owns every exported buffer."""

import ctypes
import gc
import weakref

import numpy as np
import pytest

from aether.kernels import native_cpu


@pytest.mark.parametrize(
    "value",
    [
        None,
        [0.5],
        np.arange(4, dtype=np.int32),
        np.ones(4, dtype=np.float64),
        np.arange(8, dtype=np.float32)[::2],
        np.arange(8, dtype=np.float32)[::-1],
        np.ones((3, 2), dtype=np.float32, order="F"),
        np.ones(4, dtype=np.dtype("f4").newbyteorder("S")),
    ],
)
def test_reject_invalid_native_argument(value):
    with pytest.raises(TypeError):
        native_cpu._F32.from_param(value)


def test_borrowed_float32_buffer_uses_exact_slice_and_keeps_owner_alive(monkeypatch):
    values = np.arange(30, dtype=np.float32)[3:27].reshape(4, 6)
    source = weakref.ref(values)
    original = native_cpu._F32_CHECKED

    def fail(*args):
        pytest.fail("ordinary FP32 arrays should not require a general ndpointer cast")

    monkeypatch.setattr(original, "from_param", fail)
    adapter = native_cpu._F32.from_param(values)
    del values
    gc.collect()
    assert source() is not None
    pointer = ctypes.cast(adapter, ctypes.POINTER(ctypes.c_float))
    assert pointer[0] == 3 and pointer[23] == 26
    pointer[1] = 5.5
    assert source()[0, 1] == 5.5
    del pointer, adapter
    gc.collect()
    assert source() is None


def test_readonly_and_empty_sources_keep_numpy_validation():
    values = np.arange(4, dtype=np.float32)
    values.flags.writeable = False
    assert native_cpu._F32.from_param(values) is not None
    assert native_cpu._F32.from_param(values[:0]) is not None
    # Read-only weights must remain usable at the real ctypes conversion boundary.
    callback = ctypes.CFUNCTYPE(ctypes.c_float, ctypes.c_void_p)(
        lambda addr: ctypes.cast(addr, ctypes.POINTER(ctypes.c_float))[2]
    )
    callback.argtypes = [native_cpu._F32]
    assert callback(values) == callback(values.copy()) == 2


@pytest.mark.parametrize("batched", (False, True))
def test_alibi_reuses_position_views_and_preserves_attention(monkeypatch, batched):
    torch = pytest.importorskip("torch")
    from cpu_family_fixtures import engine_for_family

    from aether.runtime.torch_engine import TorchAEGEngine

    engine = TorchAEGEngine(engine_for_family("dense"), "cpu")
    engine.is_alibi = True
    engine.num_kv_heads = engine.num_heads
    length = 17
    shape = (2, length, 2, 4) if batched else (length, 2, 4)
    q, k, v = torch.randn((3, *shape), generator=torch.Generator().manual_seed(357))
    positions = torch.arange(length)
    if batched:
        positions = positions.expand(2, -1)
    qh, kh, vh = [value.transpose(-3, -2) for value in (q, k, v)]
    distances = torch.arange(length)[None, :] - torch.arange(length)[:, None]
    bias = engine._alibi_slopes[:, None, None] * distances
    bias.masked_fill_(distances > 0, -torch.inf)
    expected = torch.softmax(qh @ kh.transpose(-1, -2) * 0.5 + bias, -1) @ vh
    observed = []
    original = torch.Tensor.unsqueeze

    def track(tensor, dim):
        if tensor.dtype == torch.long:
            observed.append(dim)
        return original(tensor, dim)

    monkeypatch.setattr(torch.Tensor, "unsqueeze", track)
    output = engine._attention(q, k, v, positions, positions)
    torch.testing.assert_close(output, expected.transpose(-3, -2), atol=1e-6, rtol=1e-5)
    assert len(observed) == 2
