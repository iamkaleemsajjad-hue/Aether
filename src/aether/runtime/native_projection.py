"""Opt-in lossless vocabulary packing for a private native CPU decoder.

Keep the public shape and FP32 arithmetic. Bind a column-oriented kernel only
when every weight round trips and its local reduction order matches BLAS.
This module does not import Torch and never rewrites an AEG.
"""

from __future__ import annotations

import statistics
import time
from dataclasses import dataclass
from typing import Any

import numpy as np


def _encode(matrix: np.ndarray, order: str, pack: Any = None) -> np.ndarray | None:
    """Compare the bit representation, including negative zero, in bounded slabs."""
    if (
        matrix.dtype != np.float32
        or matrix.ndim != 2
        or not matrix.flags.c_contiguous
        or not 0 < matrix.shape[1] < 2**31
        or not 0 < matrix.shape[0] < 2**31
    ):
        return None
    result = None
    rows = max(1, 262144 // matrix.shape[1])
    # The row-major scratch slab is reused while assigning into either
    # destination order. Non-aligned widths still use the NumPy check.
    scratch = None
    if pack is not None and matrix.shape[1] % 8 == 0 and matrix.flags.aligned:
        scratch = np.empty((min(rows, len(matrix)), matrix.shape[1]), dtype=np.float16)
    for offset in range(0, len(matrix), rows):
        block = matrix[offset : offset + rows]
        if scratch is not None:
            narrow = scratch[:len(block)]
            if pack(block.ctypes.data, narrow.ctypes.data, block.size) != 1:
                return None
        else:
            with np.errstate(over="ignore", under="ignore", invalid="ignore"):
                narrow = block.astype(np.float16)
                wide = narrow.astype(np.float32)
            if not np.isfinite(wide).all() or not np.array_equal(wide.view("u4"), block.view("u4")):
                return None
        if result is None:
            result = np.empty(matrix.shape, order=order, dtype=np.float16)
        result[offset : offset + rows] = narrow
    return result


@dataclass
class ColumnHead:
    """Keep an owning reference to the checked layout, never a naked address."""

    matrix: np.ndarray
    kernel: Any
    saved_bytes: int = 0
    calls: int = 0
    reference_ms: float = 0
    candidate_ms: float = 0

    def project(self, x: np.ndarray) -> np.ndarray:
        """Apply the qualified native symbol to one FP32 row."""
        w = self.matrix
        rows, cols = w.shape
        if (
            x.shape != (1, cols)
            or x.dtype != np.float32
            or not x.flags.c_contiguous
            or w.dtype != np.float16
            or not w.flags.f_contiguous
            or not w.flags.aligned
            or not x.flags.aligned
            or rows % 8
            or cols % 4
            or not 0 < rows < 2**31
            or not 0 < cols < 2**31
        ):
            raise ValueError("invalid native column projection operands")
        output = np.empty((1, rows), dtype=np.float32)
        if self.kernel(w.ctypes.data, x.ctypes.data, output.ctypes.data, rows, cols) != 1:
            raise RuntimeError("native column projection refused its checked layout")
        self.calls += 1
        return output

    def report(self) -> dict:
        """Record actual calls separately from load-time selection probes."""
        return {
            "kernel": "aether_column_half_gemv_f32",
            "compute": "float32",
            "weight_bytes_saved": self.saved_bytes,
            "gemv_calls": self.calls,
            "blas_probe_ms": self.reference_ms,
            "column_probe_ms": self.candidate_ms,
        }


def prepare_native_head(engine: Any) -> str | None:
    """Prepare a newly loaded, privately owned, unmodified CPU engine only."""
    from aether.kernels.native_cpu import NativeCPUKernels, get_native_kernels
    from aether.runtime.cpu_engine import CPUExecutionEngine

    if type(engine) is not CPUExecutionEngine or type(engine.kernels) is not NativeCPUKernels:
        return "requires the standard native CPU decoder"
    weights = engine.weights
    head = weights.lm_head
    rows, cols = head.shape
    if rows % 8 or cols % 4 or head.size < 262144 or engine.active_lora_adapter is not None:
        return "ineligible output layout or active adapter"
    provider = get_native_kernels()
    kernel = provider._packed_half_gemv(column_major=True)
    if kernel is None:
        return "no compatible AVX2, FMA and F16C kernel"
    pack = provider._exact_half_packer()
    packed = _encode(head, "F", pack)
    if packed is None:
        return "vocabulary is not exactly representable"
    candidate = ColumnHead(packed, kernel, head.nbytes - packed.nbytes)
    random = np.random.default_rng(7199)
    samples: list[list[float]] = [[], []]
    for trial in range(7):
        x = random.standard_normal((1, cols), dtype=np.float32)
        for index in (0, 1) if trial % 2 else (1, 0):
            start = time.perf_counter()
            if index:
                observed = candidate.project(x)
            else:
                reference = engine._linear(x, head)
            if trial:
                samples[index].append(1000 * (time.perf_counter() - start))
        if not np.isfinite(reference).all() or not np.array_equal(
            observed.view("u4"), reference.view("u4")
        ):
            return "native reduction differs from local BLAS"
    candidate.reference_ms, candidate.candidate_ms = map(statistics.median, samples)
    if candidate.candidate_ms >= candidate.reference_ms:
        return "column projection did not improve the local median"
    candidate.calls = 0
    if np.shares_memory(head, weights.embedding):
        if head.shape != weights.embedding.shape or not np.array_equal(
            head.view("u4"), weights.embedding.view("u4")
        ):
            return "unsupported vocabulary alias"
        weights.embedding = packed
        weights.lm_head = packed
    else:
        # Admission has finished. Retire the old head before allocating a
        # second packed table so their conversion peaks do not accumulate.
        weights.lm_head = packed
        del head
        table = _encode(weights.embedding, "C", pack)
        if table is not None:
            candidate.saved_bytes += weights.embedding.nbytes - table.nbytes
            weights.embedding = table
    engine._column_head = candidate
    return None
