"""Measure Q projection with the K/V normalization that the engine also needs.

This is an isolated operation comparison, not an end-to-end decode benchmark.
RMSNorm: Zhang and Sennrich (2019), eq. (4), https://arxiv.org/abs/1910.07467.
The checkpoint/HF stabilization is sqrt(mean(x*x) + epsilon).
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import statistics
import time
import tracemalloc
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Callable

    import numpy as np
    from numpy.typing import NDArray

    from aether.kernels.native_cpu import NativeCPUKernels


def _fused_then_norm(
    kernels: NativeCPUKernels,
    source: NDArray[np.float32],
    gain: NDArray[np.float32],
    weight: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    query = kernels.rmsnorm_linear(source, gain, weight)
    return query, kernels.rmsnorm(source, gain)


def _reuse_norm(
    kernels: NativeCPUKernels,
    source: NDArray[np.float32],
    gain: NDArray[np.float32],
    weight: NDArray[np.float32],
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    normed = kernels.rmsnorm(source, gain)
    return kernels.sgemm(normed, weight.T), normed


def main() -> int:
    """Run actual compiled kernels with a fixed thread count and paired order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    for variable in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
        os.environ[variable] = "1"
    import numpy as np
    import psutil

    from aether.kernels.native_cpu import get_native_kernels

    # Largest matrix is 4 MiB; retain headroom rather than causing swap pressure.
    if psutil.virtual_memory().available < 128 * 1024 * 1024 + 16 * 1024 * 1024:
        raise RuntimeError("Q microbenchmark requires 16 MiB plus 128 MiB free headroom")
    if args.output.exists():
        raise FileExistsError(args.output)
    kernels = get_native_kernels()
    if not kernels.ensure_compiled():
        raise RuntimeError(f"A real native provider is required: {kernels.build_error}")
    identity = kernels.build_identity()
    compiler = identity.get("compiler")
    if isinstance(compiler, dict) and compiler.get("executable"):
        # Publish the compiler name and flags without the local user profile path.
        identity["compiler"] = {**compiler, "executable": Path(compiler["executable"]).name}
    report: dict[str, Any] = {
        "scope": "Isolated Q projection plus the normalization required for K/V",
        "cpu": platform.processor(),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "threads": 1,
        "native_build": identity,
        "warmups_per_mode": 7,
        "paired_timing_samples_per_mode": 51,
        "traced_allocation_samples_per_mode": 11,
        "cases": [],
    }
    for width in (64, 512, 1024):
        rng = np.random.default_rng(2510 + width)
        source = rng.normal(size=(1, width)).astype(np.float32)
        gain = rng.uniform(0.7, 1.3, width).astype(np.float32)
        weight = rng.normal(0, 0.03, (width, width)).astype(np.float32)

        modes: dict[str, Callable[[], tuple[NDArray[np.float32], NDArray[np.float32]]]] = {
            "fused_then_norm": partial(_fused_then_norm, kernels, source, gain, weight),
            "reuse_norm": partial(_reuse_norm, kernels, source, gain, weight),
        }
        x64 = source.astype(np.float64)
        norm_oracle = x64 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + 1e-5) * gain
        query_oracle = norm_oracle @ weight.astype(np.float64).T
        row: dict[str, Any] = {"width": width, "projection_bytes": weight.nbytes, "modes": {}}
        timings: dict[str, list[int]] = {name: [] for name in modes}
        for repeat in range(7 + 51):
            for name in list(modes)[:: 1 if repeat % 2 == 0 else -1]:
                began = time.perf_counter_ns()
                query, normed = modes[name]()
                elapsed = time.perf_counter_ns() - began
                np.testing.assert_allclose(normed, norm_oracle, rtol=3e-5, atol=3e-6)
                np.testing.assert_allclose(query, query_oracle, rtol=3e-5, atol=3e-6)
                if repeat >= 7:
                    timings[name].append(elapsed)
        for name, operation in modes.items():
            allocations = []
            for _ in range(11):
                tracemalloc.start()
                outputs = operation()
                current, peak = tracemalloc.get_traced_memory()
                tracemalloc.stop()
                allocations.append({"current_bytes": current, "peak_bytes": peak})
                del outputs
            query, _ = operation()
            row["modes"][name] = {
                "nanoseconds": timings[name],
                "median_nanoseconds": statistics.median(timings[name]),
                "traced_allocations": allocations,
                "max_query_error_vs_float64": float(np.max(np.abs(query - query_oracle))),
            }
        report["cases"].append(row)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
