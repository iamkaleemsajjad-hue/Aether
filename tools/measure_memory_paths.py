"""Measure dense prefill and retained state. Run once per source tree in a fresh process."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
import tracemalloc
from pathlib import Path
from typing import Any

import numpy as np

from aether.kernels.native_cpu import NativeCPUKernels
from aether.runtime.cpu_engine import CPUExecutionEngine, LayerWeights, ModelWeights


def fixture(kv_heads: int, vocab: int = 8192) -> CPUExecutionEngine:
    """One FP32 decoder block with eight query heads and deterministic weights."""
    rng = np.random.default_rng(197)
    width = 128

    def matrix(rows: int, cols: int = width) -> np.ndarray:
        return rng.standard_normal((rows, cols), dtype=np.float32) * np.float32(0.025)

    layer = LayerWeights(
        attention_norm=np.ones(width, np.float32),
        q_proj=matrix(width),
        k_proj=matrix(kv_heads * 16),
        v_proj=matrix(kv_heads * 16),
        o_proj=matrix(width),
        ffn_norm=np.ones(width, np.float32),
        gate_proj=matrix(256),
        up_proj=matrix(256),
        down_proj=matrix(width, 256),
    )
    weights = ModelWeights(
        embedding=matrix(vocab),
        layers=[layer],
        lm_head=matrix(vocab),
        final_norm=np.ones(width, np.float32),
        rope_theta=10000.0,
        norm_eps=1e-5,
    )
    return CPUExecutionEngine(weights, 8, kv_heads, kernels=NativeCPUKernels.reference())


def measure(call: Any) -> dict[str, Any]:
    """Keep tracing out of the wall-clock samples. Include outputs in the peak."""
    expected = call()
    call()
    times, peaks = [], []
    for _ in range(9):
        start = time.perf_counter_ns()
        actual = call()
        times.append((time.perf_counter_ns() - start) / 1e6)
        np.testing.assert_array_equal(actual, expected)
        del actual
    for _ in range(3):
        tracemalloc.start()
        try:
            actual = call()
            peaks.append(tracemalloc.get_traced_memory()[1])
        finally:
            tracemalloc.stop()
        del actual
    return {
        "times_ms": times,
        "median_ms": statistics.median(times),
        "traced_peaks_bytes": peaks,
        "output_sha256": hashlib.sha256(np.ascontiguousarray(expected).tobytes()).hexdigest(),
    }


def run(include_torch: bool) -> dict[str, Any]:
    """Collect real attention, full decoder, generation and cache measurements."""
    result: dict[str, Any] = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "source_sha256": {},
        "scope": "synthetic one-layer FP32, 8 x 16, vocab 8192, NumPy reference kernels",
    }
    import aether.kernels.native_cpu as native
    import aether.runtime.cpu_engine as cpu

    result["source_sha256"]["native_cpu"] = hashlib.sha256(
        Path(native.__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()

    result["source_sha256"]["cpu_engine"] = hashlib.sha256(
        Path(cpu.__file__).read_bytes().replace(b"\r\n", b"\n")
    ).hexdigest()
    ids = np.arange(256, dtype=np.int64)
    for heads in (8, 2, 1):
        engine = fixture(heads)
        rng = np.random.default_rng(81)
        q = rng.standard_normal((512, 8, 16), dtype=np.float32)
        k, v = rng.standard_normal((2, 512, heads, 16), dtype=np.float32)
        result[f"attention_kv{heads}"] = measure(
            lambda e=engine, q=q, k=k, v=v: e._attention(q, k, v, 0)
        )
    engine = fixture(2)
    result["forward_step"] = measure(lambda: engine.forward_step(ids)[0])
    result["generate_8"] = measure(
        lambda: np.array(list(engine.generate_iter(ids, max_tokens=8, temperature=0.0)))
    )
    full, _ = engine.forward(ids)
    result["last_logit_error"] = float(np.max(np.abs(full[-1] - engine.forward_step(ids)[0])))
    result["full_top1"] = int(full[-1].argmax())
    result["generation"] = list(map(int, engine.generate_iter(ids, max_tokens=8, temperature=0.0)))
    if include_torch:
        import torch

        from aether.runtime import torch_engine

        torch.set_num_threads(1)
        result["torch"] = torch.__version__
        result["source_sha256"]["torch_engine"] = hashlib.sha256(
            Path(torch_engine.__file__).read_bytes().replace(b"\r\n", b"\n")
        ).hexdigest()
        device_engine = torch_engine.TorchAEGEngine(engine, "cpu")
        output, state = device_engine.forward(ids)
        np.testing.assert_allclose(output, full, atol=1e-5, rtol=1e-5)
        result["torch_max_error"] = float(np.max(np.abs(output - full)))
        result["torch_logits_storage_bytes"] = state.last_logits.untyped_storage().nbytes()
        result["torch_logits_row_bytes"] = (
            state.last_logits.numel() * state.last_logits.element_size()
        )
        result["torch_generate_8"] = measure(
            lambda: np.array(list(device_engine.generate_iter(ids, max_tokens=8, temperature=0.0)))
        )
    return result


def main() -> None:
    """Emit raw samples and source identities as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--torch", action="store_true")
    args = parser.parse_args()
    args.output.write_text(json.dumps(run(args.torch), indent=2) + "\n", encoding="utf8")


if __name__ == "__main__":
    main()
