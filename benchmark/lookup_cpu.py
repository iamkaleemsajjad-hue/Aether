"""Compare serial and target-verified prompt lookup without another draft model."""

from __future__ import annotations

import argparse
import random
import statistics
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np

from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.cpu_engine import CPUExecutionEngine
from aether.runtime.prompt_lookup import generate_lookup
from benchmark.research_t4.protocol import data, digest, save
from benchmark.trained_cpu import _distribution, _memory


def main():
    """Run ordinary and repetitive prompts separately with randomized order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--workload", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--length", type=int, default=24)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--torch", action="store_true")
    args = parser.parse_args()
    if args.rounds < 10 or args.length < 8:
        parser.error("use at least 10 rounds and 8 generated tokens")
    if args.out.exists():
        raise FileExistsError(args.out)
    workload = data(args.workload)
    original = workload.get("workload", workload)["prompt"]
    host = load_engine_from_path(args.artifact, prepare_native_kernels=not args.torch)
    if type(host) is not CPUExecutionEngine:
        raise ValueError("requires a dense decoder")
    engine = host
    if args.torch:
        import torch

        from aether.runtime.torch_engine import TorchAEGEngine

        torch.set_num_threads(2)
        engine = TorchAEGEngine(host, "cpu")
        if engine.compute_dtype != torch.float32:
            raise ValueError("requires FP32")
    result = {
        "engine": type(engine).__name__,
        "manifest": digest(args.artifact / "manifest.json"),
        "loaded": _memory(),
        "workloads": {},
    }
    rng = random.Random(127)
    for kind, prompt in (("text", original), ("repetition", original[:4] * 8)):
        expected = list(map(int, engine.generate_iter(np.asarray(prompt), max_tokens=args.length)))
        row = {"prompt": prompt, "expected": expected, "runs": [], "status": "incomplete"}
        result["workloads"][kind] = row
        for trial in range(-1, args.rounds):
            for size in rng.sample([1, 6], 2):
                start = time.perf_counter()
                ids, stats = generate_lookup(engine, prompt, args.length, block_size=size)
                elapsed = time.perf_counter() - start
                row["runs"].append(
                    {
                        "trial": trial,
                        "block": size,
                        "ids": ids,
                        "seconds": elapsed,
                        "ids_equal": ids == expected,
                        "stats": asdict(stats),
                        "acceptance_rate": stats.acceptance_rate,
                    }
                )
            save(args.out, result)
        row["status"] = "passed" if all(r["ids_equal"] for r in row["runs"]) else "failed"
        for size in (1, 6):
            runs = [r for r in row["runs"] if r["block"] == size and r["trial"] >= 0]
            issued = sum(r["stats"]["proposed"] for r in runs)
            timings = [r["seconds"] for r in runs]
            row[str(size)] = {
                "seconds": _distribution(timings),
                "median_tps": args.length / statistics.median(timings),
                "accepted": sum(r["stats"]["accepted"] for r in runs),
                "issued": issued,
                "backoffs": sum(bool(r["stats"]["disabled"]) for r in runs),
                "peak_fork_bytes": max(r["stats"]["peak_fork_bytes"] for r in runs),
                "peak_logit_bytes": max(r["stats"]["peak_logit_bytes"] for r in runs),
            }
        print(
            kind,
            row["status"],
            row["1"]["median_tps"],
            row["6"]["median_tps"],
            row["6"]["accepted"],
            row["6"]["issued"],
            flush=True,
        )
    result["after"] = _memory()
    save(args.out, result)
    if not all(x["status"] == "passed" for x in result["workloads"].values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
