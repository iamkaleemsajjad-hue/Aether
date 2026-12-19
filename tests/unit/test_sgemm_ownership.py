"""SGEMM owns its result without retaining a second FP32 output payload."""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from aether.kernels.native_cpu import NativeCPUKernels


@pytest.mark.parametrize("rows", [1, 4])
def test_blas_result_needs_only_one_output_payload(rows: int) -> None:
    """NumPy matmul allocates the output; a same-dtype copy must not double it.

    https://numpy.org/doc/1.26/reference/generated/numpy.matmul.html
    This measures allocation, not elapsed time or process RSS. Inputs, the
    expected result and BLAS warmup are outside the traced region.
    """
    rng = np.random.default_rng(1710)
    left = rng.normal(size=(rows, 3)).astype(np.float32)
    right = rng.normal(size=(3, 65536 // rows)).astype(np.float32)
    expected = left @ right
    kernels = NativeCPUKernels.reference()
    tracemalloc.start()
    try:
        actual = kernels.sgemm(left, right)
        current, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert current >= actual.nbytes, "NumPy payload allocation must be observable"
    assert peak <= actual.nbytes + 64 * 1024, (actual.nbytes, current, peak)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


@pytest.mark.parametrize("kind", ["contiguous", "transposed", "strided", "float64", "integer"])
def test_result_is_independent_writable_fp32_storage(kind: str) -> None:
    """Preserve the public ownership/dtype contract for real input layouts."""
    rng = np.random.default_rng(7)
    left = rng.normal(size=(3, 8)).astype(np.float32)
    right = rng.normal(size=(8, 6)).astype(np.float32)
    if kind == "transposed":
        right = np.ascontiguousarray(right.T).T
    elif kind == "strided":
        left = left[:, ::-1]
        right = right[::-1]
    elif kind == "float64":
        left = left.astype(np.float64)
        right = right.astype(np.float64)
    elif kind == "integer":
        left = (left * 10).astype(np.int16)
        right = (right * 10).astype(np.int16)
    expected = np.asarray(left, np.float32) @ np.asarray(right, np.float32)
    left.flags.writeable = right.flags.writeable = False
    kernels = NativeCPUKernels.reference()
    actual = kernels.sgemm(left, right)
    other = kernels.sgemm(left, right)
    assert actual.dtype == np.float32 and actual.flags.writeable and actual.flags.owndata
    assert not np.shares_memory(actual, left) and not np.shares_memory(actual, right)
    assert not np.shares_memory(actual, other)
    np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))
    actual.fill(1729)
    np.testing.assert_array_equal(other.view(np.uint32), expected.view(np.uint32))
