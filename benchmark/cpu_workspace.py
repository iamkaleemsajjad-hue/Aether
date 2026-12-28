"""Compare FP32 CPU scratch allocations against a trusted earlier cpu_engine.py.

Run with two BLAS threads. Both classes share the installed kernel provider.
This isolates changes to CPUExecutionEngine, not end-to-end model throughput.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import platform
import statistics
import sys
import time
import tracemalloc
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING

import numpy as np

from aether.kernels.native_cpu import NativeCPUKernels
from aether.runtime import cpu_engine

if TYPE_CHECKING:
    from collections.abc import Callable


def _baseline(path: Path) -> type:
    name = "aether.runtime._workspace_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError("provide a trusted Python source file from a prior checkout")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.CPUExecutionEngine


def _engine(cls: type, heads: int, kv: int, width: int):
    # The tested methods only need these fields. Do not load a model or
    # attribute unrelated checkpoint residency to an individual operator.
    engine = object.__new__(cls)
    engine.num_heads = heads
    engine.num_kv_heads = kv
    engine.head_dim = width
    engine.weights = SimpleNamespace(position_type="absolute", attn_logit_softcap=None)
    engine.kernels = NativeCPUKernels.reference()
    engine.active_lora_adapter = None
    engine.reuse_prefill_buffers = True
    engine.sparse_attention_plan = None
    return engine


def _measure(functions: list[Callable], repeats: int, iterations: int) -> dict:
    before, after = (fn() for fn in functions)
    assert before.dtype == after.dtype == np.float32
    assert before.shape == after.shape
    assert np.isfinite(before).all()
    np.testing.assert_array_equal(before.view(np.uint32), after.view(np.uint32))
    digest = hashlib.sha256(before.tobytes()).hexdigest()
    del before, after
    peaks = []
    for fn in functions:
        tracemalloc.start()
        try:
            fn()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
    samples: list[list[float]] = [[], []]
    for trial in range(repeats):
        for index in (0, 1) if trial % 2 == 0 else (1, 0):
            fn = functions[index]
            start = time.perf_counter_ns()
            for _ in range(iterations):
                fn()
            samples[index].append((time.perf_counter_ns() - start) / iterations / 1e6)
    return {
        "output_sha256": digest,
        "traced_peak_bytes": peaks,
        "iterations": iterations,
        "samples_ms": samples,
        "median_ms": list(map(statistics.median, samples)),
    }


def _attention(engine, q, k, v, positions, window):
    offset = len(k) - len(q)
    return lambda: engine._attention(
        q, k, v, offset, positions, positions[offset:], window, scale=0.125
    )


def _projection(engine, x, w, b):
    return lambda: engine._linear(x, w, bias=b)


def run(baseline: Path, repeats: int) -> dict:
    """Run paired trials and require bitwise agreement before measuring."""
    if repeats < 3:
        raise ValueError("use at least three paired observations")
    classes = (_baseline(baseline), cpu_engine.CPUExecutionEngine)
    rows = []
    rng = np.random.default_rng(81)
    for seq, total, heads, kv, window in [
        (1, 32, 8, 8, None),
        (1, 1024, 8, 8, 256),
        (1, 1024, 8, 2, None),
        (1, 4096, 8, 2, 256),
        (128, 128, 8, 2, None),
        (384, 384, 8, 8, 128),
        (1, 2048, 16, 16, None),
        (1, 2051, 13, 13, 256),
    ]:
        q = rng.standard_normal((seq, heads, 64), dtype=np.float32)
        k = rng.standard_normal((total, kv, 64), dtype=np.float32)
        v = rng.standard_normal(k.shape, dtype=np.float32)
        positions = np.arange(total)
        methods = [
            _attention(_engine(cls, heads, kv, 64), q, k, v, positions, window) for cls in classes
        ]
        record = _measure(methods, repeats, 8 if seq == 1 and total <= 1024 else 1)
        rows.append(
            dict(
                op="attention",
                seq=seq,
                total=total,
                heads=heads,
                kv=kv,
                width=64,
                window=window,
                **record,
            )
        )
    rng = np.random.default_rng(533)
    for n, width, outputs in [(1, 768, 3072), (49, 768, 3072), (256, 768, 3072), (1024, 128, 512)]:
        x = rng.standard_normal((n, width), dtype=np.float32)
        w = rng.standard_normal((outputs, width), dtype=np.float32)
        b = rng.standard_normal((1, outputs), dtype=np.float32)
        methods = [_projection(_engine(cls, 1, 1, width), x, w, b) for cls in classes]
        record = _measure(methods, repeats, 1)
        rows.append(dict(op="biased_projection", seq=n, width=width, outputs=outputs, **record))
    return {
        "engine_sha256": [
            hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (baseline, Path(cpu_engine.__file__))
        ],
        "arms": ["baseline", "candidate"],
        "implementation": "NumPy FP32 CPU reference kernels",
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "thread_environment": {
            name: os.getenv(name)
            for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "records": rows,
    }


def main() -> None:
    """Write raw measurements and print both medians for each shape."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True, help="trusted prior cpu_engine.py")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=11)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("select an unused output path")
    results = run(args.baseline, args.repeats)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    for row in results["records"]:
        print(
            row["op"],
            row["seq"],
            row.get("total", row["width"]),
            row["traced_peak_bytes"],
            [round(x, 3) for x in row["median_ms"]],
        )


if __name__ == "__main__":
    main()
