"""Exercise optional native matrix layout and the non-contracted FP32 order."""

import numpy as np
import pytest

from aether.kernels.native_cpu import get_native_kernels
from aether.runtime.native_projection import ColumnHead, _encode


def test_native_storage_and_layout_refusals():
    """Preserve signed zero, reject overflow, and refuse a borrowed strided matrix."""
    array = np.full((1024, 512), -0.0, dtype=np.float32)
    array[-1, -1] = 2**-24
    packed = _encode(array, "F")
    assert packed.flags.f_contiguous and np.array_equal(
        packed.astype(np.float32).view("u4"), array.view("u4")
    )
    for invalid in (0.1, np.inf, np.nan, 1e10):
        array[-1, -1] = invalid
        assert _encode(array, "F") is None
    with pytest.raises(ValueError, match="invalid native"):
        ColumnHead(packed[::2], None).project(np.ones((1, 512), np.float32))


def test_column_kernel_order_and_tile_tail():
    """Each channel must have exactly the same FP32 product and subtotal order."""
    kernel = get_native_kernels()._packed_half_gemv(column_major=True)
    if kernel is None:
        pytest.skip("no local AVX2, FMA and F16C build")
    rng = np.random.default_rng(67)
    matrix = rng.normal(size=(2056, 128)).astype("f2").astype("f4")
    x = rng.normal(size=(1, 128)).astype("f4")
    expected = (matrix * x).reshape(2056, -1, 4).cumsum(-1)[:, :, -1].cumsum(-1)[:, -1]
    actual = ColumnHead(_encode(matrix, "F"), kernel).project(x).ravel()
    np.testing.assert_array_equal(actual.view("u4"), expected.view("u4"))
