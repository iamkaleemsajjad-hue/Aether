"""Paired CPU operator study for the single-query GQA benchmark variant.

Run as python -m benchmark.grouped_decode_study --out NEW.csv. These are
generated inputs under the real head geometries, not checkpoint validation.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import platform
import statistics
import time
from pathlib import Path

import torch
from torch.nn.functional import scaled_dot_product_attention

from benchmark.research_t4.grouped_attention import grouped_decode


@torch.inference_mode()
def probe(heads, kv, width, length, batch, dtype, repeats):
    """Run the native operator, the layout candidate and the native operator again."""
    gen = torch.Generator().manual_seed(1234)
    kwargs = {"dtype": dtype, "generator": gen}
    q = torch.randn(batch, 1, heads + 2 * kv, width, **kwargs)[:, :, :heads]
    k, v = [torch.randn(batch, length + 8, kv, width, **kwargs)[:, :length] for _ in range(2)]
    scale = width**-0.5

    def native():
        return scaled_dot_product_attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            scale=scale,
            enable_gqa=True,
        ).transpose(1, 2)

    def grouped():
        return grouped_decode(torch, q, k, v, scale)

    oracle = native()
    if not torch.isfinite(oracle).all():
        raise ValueError("invalid operator reference")
    for name, call in (("before", native), ("grouped", grouped), ("after", native)):
        for _ in range(3):
            result = call()
        if result.shape != oracle.shape or not torch.isfinite(result).all():
            raise ValueError("invalid operator output")
        error = (oracle.float() - result.float()).abs()
        if name != "grouped" and error.max().item() != 0:
            raise ValueError("control changed")
        samples = []
        for _ in range(repeats):
            start = time.perf_counter_ns()
            call()
            samples.append((time.perf_counter_ns() - start) / 1000)
        # Self allocation volume counts temporary churn. It is not peak RSS.
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU], profile_memory=True
        ) as profile:
            call()
        allocations = sum(max(0, op.self_cpu_memory_usage) for op in profile.events())
        yield {
            "torch": torch.__version__,
            "cpu": platform.processor(),
            "threads": torch.get_num_threads(),
            "dtype": str(dtype),
            "batch": batch,
            "queries": heads,
            "kv": kv,
            "width": width,
            "history": length,
            "variant": name,
            "max_abs": error.max().item(),
            "mae": error.mean().item(),
            "equal": torch.equal(oracle, result),
            "positive_self_cpu_bytes": allocations,
            "median_us": statistics.median(samples),
            "elapsed_us": samples,
        }


def main():
    """Retain individual samples for all trials and fail on invalid references."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=21)
    args = parser.parse_args()
    if args.repeats < 3:
        parser.error("use at least three repeats")
    torch.set_num_threads(2)
    shapes = [(9, 3, 64), (16, 8, 128), (8, 1, 64)]
    with args.out.open("x", newline="", encoding="utf8") as stream:
        writer = None
        for shape, length, batch, dtype in itertools.product(
            shapes, (32, 256, 1024, 2048), (1, 4), (torch.float32, torch.float16)
        ):
            for row in probe(*shape, length, batch, dtype, args.repeats):
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()


if __name__ == "__main__":
    main()
