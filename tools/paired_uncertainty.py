"""Describe order sensitivity in a balanced interleaved CPU comparison.

The unit is one matched pair. Resample whole pairs within start order.
Bounds reflect the observed worker only. They cannot estimate variation
between machines, runs, checkpoints or independent processes.
"""

from __future__ import annotations

import argparse
import math
import random
import statistics as stats
from pathlib import Path

from tools.trained_cpu_report import read, write


def summarize(workload: dict, *, seed: int = 913, draws: int = 10000) -> dict:
    """Reject partial runs and keep equal representation of both start orders."""
    samples = workload["samples"]
    cap = workload["captures"]
    n = len(samples)
    if (
        workload["status"] != "passed"
        or n < 10
        or len(cap) != 2
        or cap[0] != cap[1]
        or not workload["prompt"]
        or not workload["count"]
        or len(cap[0]["hashes"]) != workload["count"]
        or len(cap[0]["ids"]) != workload["count"]
        or workload.get("source_ids") not in (None, cap[0]["ids"])
    ):
        raise ValueError("incomplete or divergent paired workload")
    by_order = [[], []]
    # Original paired_storage used array position. Newer runs also record it.
    numbered = any("trial" in s for s in samples)
    for i, sample in enumerate(samples):
        first = sample["first"]
        if (
            (numbered and sample.get("trial") != i)
            or type(first) is not int
            or first not in (0, 1)
            or not all(
                type(t) in (float, int) and math.isfinite(t) and t > 0
                for t in (sample["plain_ms"], sample["packed_ms"])
            )
        ):
            raise ValueError("invalid or missing pair")
        by_order[first].append(sample["plain_ms"] / sample["packed_ms"])
    a, b = by_order
    if len(a) != len(b) or draws < 1000:
        raise ValueError("balanced first arms and at least 1,000 draws required")
    rng = random.Random(seed)
    ratios = a + b
    distribution = sorted(
        stats.median(rng.choices(a, k=len(a)) + rng.choices(b, k=len(b))) for _ in range(draws)
    )
    leave_one_out = [stats.median(ratios[:i] + ratios[i + 1 :]) for i in range(n)]
    return {
        "input": len(workload["prompt"]),
        "output": workload["count"],
        "pairs": n,
        "wins": sum(r > 1 for r in ratios),
        "median_ratio": stats.median(ratios),
        "plain_first_median": stats.median(a),
        "packed_first_median": stats.median(b),
        "drop_one_min": min(leave_one_out),
        "drop_one_max": max(leave_one_out),
        "resample_p025": distribution[math.ceil(draws * 0.025) - 1],
        "resample_p975": distribution[math.ceil(draws * 0.975) - 1],
        "draws": draws,
        "seed": seed,
    }


def analyze(pairs: dict):
    """Produce one descriptor per layout and shape without combining model results."""
    if not pairs:
        raise ValueError("no paired observations")
    for name, arm in pairs.items():
        if not arm.get("packed", {}).get("gemv_calls") or not arm["workloads"]:
            raise ValueError(f"missing packed path in {name}")
        for row in arm["workloads"]:
            yield {
                "experiment": name,
                "engine": arm["engine"],
                "manifest": arm["binding"]["manifest"],
                "runtime": arm["runtime"],
                **summarize(row),
            }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pairs", type=Path, help="mapping of run name to paired_storage results")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    write(args.out, list(analyze(read(args.pairs))))
