"""Run once per revision with source on PYTHONPATH and BLAS/OpenMP threads set to 1."""

import argparse
import hashlib
import json
import platform
import statistics
import time
import tracemalloc
from pathlib import Path

import numpy as np
import psutil
import torch

import aether
from aether.kernels.native_cpu import NativeCPUKernels
from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.paged_kv_cache import PagedKVPool
from aether.runtime.torch_engine import TorchAEGEngine, TorchHybridAEGEngine


def digest(x):
    """Compare actual result bytes."""
    return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def trial(fn, n=17):
    """Keep Python memory tracing outside timed samples."""
    out = fn()
    fingerprint = digest(out)
    fn()
    samples = []
    for _ in range(n):
        start = time.perf_counter_ns()
        observed = fn()
        samples.append((time.perf_counter_ns() - start) / 1e6)
        assert digest(observed) == fingerprint
        del observed
    tracemalloc.start()
    try:
        observed = fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert digest(observed) == fingerprint
    return {
        "ms": samples,
        "median_ms": statistics.median(samples),
        "traced_peak_bytes": peak,
        "sha256": fingerprint,
    }


def main():
    """Collect CPU evidence for a specified checkout."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("revision")
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = {
        "revision": args.revision,
        "python": platform.python_version(),
        "os": platform.platform(),
        "torch": torch.__version__,
        "numpy": np.__version__,
        "torch_threads": torch.get_num_threads(),
        "scope": "CPU synthetic FP32. No trained weights or device memory measurements.",
    }
    root = Path(aether.__file__).parent
    result["source"] = {
        f: hashlib.sha256((root / f).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for f in (
            "runtime/hybrid_engine.py",
            "runtime/torch_engine.py",
            "runtime/cpu_engine.py",
            "runtime/paged_kv_cache.py",
            "kernels/native_cpu.py",
        )
    }
    rng = np.random.default_rng(42)
    g, u = rng.normal(size=(2, 256, 4096)).astype(np.float32)
    kernels = NativeCPUKernels.reference()
    result["numpy_swiglu"] = trial(lambda: kernels.swiglu(g, u))
    e = object.__new__(TorchAEGEngine)
    e.torch, e.ffn_is_gelu = torch, False
    gt, ut = torch.from_numpy(g), torch.from_numpy(u)
    with torch.no_grad():
        result["torch_swiglu"] = trial(lambda: e._activation(gt, ut).numpy())
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
        ) as prof:
            e._activation(gt, ut)
        result["torch_swiglu"]["positive_self_allocations"] = {
            a.key: a.self_cpu_memory_usage
            for a in prof.key_averages()
            if a.self_cpu_memory_usage > 0
        }
    pool = PagedKVPool(4, 4, 64, 16, 64, dtype="float32")
    assert pool._pool is not None
    result["page_storage"] = {
        str(pool._np_pool.ctypes.data == pool._pool.data_ptr()): pool.pool_bytes()
    }
    result["unique_pool_bytes"] = pool.pool_bytes() + (
        0
        if pool._np_pool.ctypes.data == pool._pool.data_ptr()
        else pool._pool.untyped_storage().nbytes()
    )

    def fill():
        pool.allocate_sequence("p")
        for i in range(128):
            pool.append_kv("p", 0, g[i, :256], u[i, :256])
        k, v = pool.get_kv("p", 0, as_torch=False)
        pool.free_sequence("p")
        return np.stack([k, v])

    result["page_write_read"] = trial(fill)
    host = load_engine_from_path(args.artifact, allow_uncertified=True)
    result["manifest"] = hashlib.sha256((args.artifact / "manifest.json").read_bytes()).hexdigest()
    # Keep the compiled two-block recurrence and widen only vocabulary (synthetic).
    from dataclasses import replace

    host.weights = replace(
        host.weights,
        embedding=rng.standard_normal((8192, 8), dtype=np.float32) * 0.02,
        lm_head=rng.standard_normal((8192, 8), dtype=np.float32) * 0.02,
    )
    ids = np.arange(64) % 16
    for name, engine in (
        ("hybrid_numpy", host),
        ("hybrid_torch_cpu", TorchHybridAEGEngine(host, "cpu")),
    ):
        full, _ = engine.forward(ids)

        def generate(engine=engine):
            return np.array(list(engine.generate_iter(ids, max_tokens=8, temperature=0.0)))

        row = trial(generate, 9)
        row["ids"] = generate().tolist()
        row["full_logits_sha256"] = digest(full)
        row["ttft_ms"], row["inter_token_ms"] = [], []
        for _ in range(9):
            start = time.perf_counter_ns()
            marks = [
                time.perf_counter_ns()
                for _ in engine.generate_iter(ids, max_tokens=8, temperature=0.0)
            ]
            row["ttft_ms"].append((marks[0] - start) / 1e6)
            row["inter_token_ms"].append((np.diff(marks) / 1e6).tolist())
        result[name] = row
    result["end_rss_bytes"] = psutil.Process().memory_info().rss
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
