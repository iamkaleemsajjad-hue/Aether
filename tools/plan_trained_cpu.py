"""Compare Aether CPU plans using local, measured workload and memory constraints.

This is an offline replay of the supplied observations. It cannot dispatch an
executor on a different machine or certify a hard memory limit.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from pathlib import Path

from tools.trained_cpu_report import projections, read, replay
from tools.verify_paired_continuations import _trajectory


def _paired(job, pair, engine, expected, *, capture):
    """Require same runtime, shape, reference IDs and complete matched pairs."""
    if (
        pair.get("runtime") != job["runtime_sha256"]
        or pair.get("binding") != job["binding"]
        or pair.get("threads") != job["threads"]
        or pair.get("seed") != job["seed"]
        or pair.get("engine") != engine
        or not pair.get("packed", {}).get("gemv_calls")
    ):
        return "missing or incompatible paired evidence"
    matches = [
        r
        for r in pair.get("workloads", [])
        if r["prompt"] == job["prompt"] and r["count"] == len(expected)
    ]
    if len(matches) != 1:
        return "no unique matching workload"
    matched = matches[0]
    probes = matched.get("captures", [])
    if (
        matched.get("status") != "passed"
        or matched.get("source_ids") != expected
        or len(probes) != 2
        or probes[0] != probes[1]
        or probes[0] != capture
        or probes[0].get("ids") != expected
        or len(probes[0].get("hashes", [])) != len(expected)
    ):
        return "missing or unequal paired logits"
    samples = matched.get("samples", [])
    if len(samples) < 10 or sum(s["first"] == 0 for s in samples) * 2 != len(samples):
        return "insufficient balanced pairs"
    numbered = any("trial" in s for s in samples)
    if any(
        s["first"] not in (0, 1)
        or (numbered and s.get("trial") != i)
        or not all(_valid(s[k]) for k in ("plain_ms", "packed_ms"))
        for i, s in enumerate(samples)
    ):
        return "invalid paired trial"
    # Require a strict paired majority and an improvement in both start orders.
    for order in (0, 1):
        deltas = [s["plain_ms"] - s["packed_ms"] for s in samples if s["first"] == order]
        if statistics.median(deltas) <= 0 or sum(v > 0 for v in deltas) * 2 <= len(deltas):
            return "packing did not improve both pair orders"
    return None


def _valid(x):
    return type(x) in (int, float) and x > 0 and math.isfinite(x)


def cost(row, requests, peak_bytes):
    """Use the observed loading and generation high water marks and first call."""
    loads = row.get("loaded", {}).get("peak_rss")
    end = row.get("after_timing", {}).get("peak_rss")
    if not all(_valid(x) for x in (loads, end, row.get("load_seconds"))):
        return {"reason": "missing process peak or load time"}
    peak = max(loads, end)
    if peak > peak_bytes:
        return {"peak_bytes": peak, "reason": "observed peak exceeds budget"}
    warm = statistics.median(c["ms"] for c in row["calls"] if c["tag"] == "timed")
    first = next(c["ms"] for c in row["calls"] if c["tag"] == "first")
    return {
        "peak_bytes": peak,
        "load_s": row["load_seconds"],
        "first_ms": first,
        "warm_ms": warm,
        "estimated_total_ms": row["load_seconds"] * 1000 + first + (requests - 1) * warm,
    }


def plan(folder: Path, pairs: dict, requests: int, peak_bytes: int) -> dict:
    """Evaluate only the exact source, artifact, shape and build in a measured job."""
    job = read(folder / "job.json")
    results = read(folder / "summary.json")
    if (
        not _valid(requests)
        or not _valid(peak_bytes)
        or type(requests) is not int
        or not job.get("runtime_sha256")
        or not job.get("benchmark_sha256")
        or job["batch"] != 1
        or job["dtype"] != "float32"
    ):
        raise ValueError("requires a valid budget and a bound batch-one FP32 job")
    ref = read(folder / "manual/quality.json")
    expected = ref.get("reference_ids", [])
    count = len(job["labels"])
    if replay(folder, job, "manual", results.get("manual", {}), expected)[0] != "passed":
        raise ValueError("missing qualified reference")
    info = {}
    candidates = []
    for engine in ("native", "torch_cpu", "native_packed", "torch_packed"):
        row = results.get(engine, {})
        status, _ = replay(folder, job, engine, row, expected)
        if status != "passed":
            info[engine] = {"reason": status}
            continue
        details = cost(row, requests, peak_bytes)
        info[engine] = details
        if "reason" in details:
            continue
        if engine.endswith("_packed"):
            parent = "native" if engine == "native_packed" else "torch_cpu"
            if projections(folder, engine, count) != (3 * count, 3 * count):
                details["reason"] = "missing or unequal stored arrays"
                continue
            try:
                stored = _trajectory(folder / parent, count)
            except (ValueError, OSError, KeyError, IndexError):
                details["reason"] = "invalid ordinary FP32 trajectory"
                continue
            issue = _paired(job, pairs.get(parent, {}), parent, expected, capture=stored)
            if issue:
                details["reason"] = issue
                continue
        candidates.append((details["estimated_total_ms"], engine))
    return {
        "block": folder.name,
        "manifest": job["binding"]["manifest"],
        "runtime": job["runtime_sha256"],
        "requests": requests,
        "budget_bytes": peak_bytes,
        "threads": job["threads"],
        "input": len(job["prompt"]),
        "output": count,
        "candidates": info,
        "suggestion": min(candidates)[1] if candidates else None,
    }


def main():
    """Print decisions for a measured CPU job without modifying any defaults."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--requests", type=int, required=True)
    parser.add_argument("--peak-mib", type=int, required=True)
    parser.add_argument("--native-pairs", type=Path)
    parser.add_argument("--torch-pairs", type=Path)
    args = parser.parse_args()
    pairs = {
        k: read(path)
        for k, path in (("native", args.native_pairs), ("torch_cpu", args.torch_pairs))
        if path
    }
    print(
        json.dumps(
            plan(args.job, pairs, args.requests, args.peak_mib * 2**20), indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
