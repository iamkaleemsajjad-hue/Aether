"""Bounded T5 projection reuse compared with the uncached calculation, CPU only."""

import argparse
import json
import random
import statistics
import time
from pathlib import Path
from unittest.mock import patch

import numpy as np
import psutil
import torch

from aether.runtime import seq2seq_engine as native
from aether.runtime import torch_transformer_engine as portable


def model(width, depth):
    """Construct one deterministic T5-shaped CPU fixture."""
    rng = np.random.default_rng(605)

    def matrix(*shape):
        return rng.normal(0, 0.02, shape or (width, width)).astype(np.float32)

    def mlp():
        return matrix(3 * width, width), matrix(width, 3 * width), matrix(32, 4)

    scale = np.ones(width, dtype=np.float32)
    enc = [
        native.Seq2SeqLayer(scale, matrix(), matrix(), matrix(), matrix(), scale, *mlp())
        for _ in range(depth)
    ]
    dec = [
        native.Seq2SeqDecoderLayer(
            scale,
            matrix(),
            matrix(),
            matrix(),
            matrix(),
            scale,
            matrix(),
            matrix(),
            matrix(),
            matrix(),
            scale,
            *mlp(),
        )
        for _ in range(depth)
    ]
    return native.Seq2SeqExecutionEngine(
        matrix(1024, width),
        enc,
        dec,
        scale,
        scale,
        matrix(1024, width),
        num_heads=4,
        head_dim=width // 4,
    )


def measure(engine, module, width, length, rounds):
    """Alternate the real planner with a zero-slot control at the same precision."""
    budget = native._cross_projection_slots
    allocated = budget(length, engine.num_heads, engine.head_dim, len(engine.decoder_layers), 12)
    ids = np.arange(length)
    examples = []
    rng = random.Random(161)
    first = None
    for i in range(rounds + 2):
        if i % 2 == 0:
            order = rng.sample([False, True], 2)
        else:
            order.reverse()
        for enabled in order:
            with patch.object(
                module, "_cross_projection_slots", budget if enabled else lambda *_: 0
            ):
                start = time.perf_counter_ns()
                tokens = engine.generate(ids, max_tokens=12)
                elapsed = (time.perf_counter_ns() - start) / 1e6
            if first is None:
                first = tokens
            if tokens != first or len(tokens) != 12:
                raise ValueError("output mismatch")
            examples.append({"iteration": i - 2, "cache": enabled, "ms": elapsed})
    times = [
        statistics.median(r["ms"] for r in examples if r["iteration"] >= 0 and r["cache"] == use)
        for use in (False, True)
    ]
    return {
        "executor": type(engine).__name__,
        "width": width,
        "layers": len(engine.decoder_layers),
        "length": length,
        "tokens": first,
        "slots": allocated,
        "retained_bytes": allocated * length * width * 8,
        "median_ms_off_on": times,
        "samples": examples,
    }


def main():
    """Collect paired timing samples and preserve every generated token."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("choose a fresh output file")
    psutil.Process().cpu_affinity(args.cores)
    torch.set_num_threads(len(args.cores))
    report = {
        "cores": psutil.Process().cpu_affinity(),
        "numpy": np.__version__,
        "torch": torch.__version__,
        "synthetic": True,
        "cases": [],
    }
    for width, layers, length in [(32, 2, 32), (128, 3, 128), (256, 4, 256)]:
        cpu = model(width, layers)
        for engine, module in (
            (cpu, native),
            (portable.TorchSeq2SeqAEGEngine(cpu, "cpu"), portable),
        ):
            row = measure(engine, module, width, length, 20)
            print(row["executor"], width, row["slots"], row["median_ms_off_on"], flush=True)
            report["cases"].append(row)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2)


if __name__ == "__main__":
    main()
