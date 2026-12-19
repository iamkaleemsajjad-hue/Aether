"""Live-row ownership and exact-value tests for the memory changes."""

import numpy as np
import pytest

from aether.kernels.native_cpu import NativeCPUKernels
from aether.runtime.paged_kv_cache import PagedKVPool


@pytest.mark.parametrize("dtype", ["float16", "float32", "bfloat16"])
def test_page_storage_ownership_and_prefix_lifetimes(dtype):
    """Two layers can share token identity but must retain different, partial pages."""
    pytest.importorskip("torch")
    pool = PagedKVPool(2, 1, 4, page_size=4, max_pages=6, dtype=dtype)
    assert pool._uses_torch
    assert (pool._np_pool.ctypes.data == pool._pool.data_ptr()) == (dtype != "bfloat16")
    pool.allocate_sequence("source")
    for layer in range(2):
        for n in range(3):
            k = np.full((1, 4), layer * 10 + n, np.float32)
            pool.append_kv("source", layer, k, -k)
        for _ in range(3):
            prefix = pool.insert_prefix([4, 5], "source", layer)
    assert pool.lookup_prefix([4]) == (None, 0)
    for layer in range(2):
        assert pool.attach_prefix("copy", prefix, layer) == 2
    pool.free_sequence("source")
    pool.evict_prefix(prefix)
    assert pool.stats().used_pages == 2
    for layer in range(2):
        pool.append_kv("copy", layer, np.ones(4), -np.ones(4))
        k, v = pool.get_kv("copy", layer, as_torch=False)
        np.testing.assert_array_equal(k[:, 0, 0], [10 * layer, 10 * layer + 1, 1])
        np.testing.assert_array_equal(v, -k)
    pool.free_sequence("copy")
    assert pool.stats().used_pages == 0


def test_swiglu_private_scratch_does_not_modify_aliased_inputs():
    """Preserve FP64 order even with strided and overlapping views."""
    a = np.linspace(-80, 80, 1000, dtype=np.float32)
    gate, up = a[::2], a[::-2]
    original = a.copy()
    expected = (gate / (1.0 + np.exp(-gate.astype(np.float64))) * up).astype(np.float32)
    np.testing.assert_array_equal(NativeCPUKernels.reference().swiglu(gate, up), expected)
    np.testing.assert_array_equal(a, original)


@pytest.mark.parametrize("gelu", [True, False])
def test_fresh_activation_only(gelu):
    """Packed input, gradient fallback and mixed dtypes must remain valid."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    e = object.__new__(TorchAEGEngine)
    e.torch, e.ffn_is_gelu, e.gelu_approximate = torch, gelu, False
    x = torch.randn((4, 12), requires_grad=True)
    gate, up = x.chunk(2, dim=-1)
    before = x.detach().clone()
    expected = (torch.nn.functional.gelu if gelu else torch.nn.functional.silu)(gate) * up
    e._activation(gate, up).sum().backward()
    assert x.grad is not None
    with torch.no_grad():
        torch.testing.assert_close(e._activation(gate, up), expected, atol=0, rtol=0)
        assert e._activation(gate, up.double()).dtype == torch.float64
        torch.testing.assert_close(x, before)
