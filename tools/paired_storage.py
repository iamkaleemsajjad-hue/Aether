"""Interleave plain and packed CPU requests for an existing local trained_cpu job.

This experiment measures latency with both implementations resident. Use the
isolated trained_cpu workers for memory. Only read local jobs that you trust.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import statistics
import time
from pathlib import Path

import numpy as np
from benchmark.paired_runtime import tree_id
from benchmark.research_t4.protocol import ROOT, data, digest, save
from benchmark.trained_cpu import _distribution


def load(artifact, torch_cpu, packed):
    """Require both implementations, with no benchmark fallback."""
    from aether.runtime.aeg_loader import load_engine_from_path
    from aether.runtime.cpu_engine import CPUExecutionEngine

    if torch_cpu and packed:
        from aether.runtime.packed_decode import load_packed_decoder

        engine = load_packed_decoder(artifact)
        if engine is None:
            raise ValueError("no eligible packed CPU projection")
        return engine
    host = load_engine_from_path(artifact, prepare_native_kernels=not torch_cpu)
    if type(host) is not CPUExecutionEngine:
        raise ValueError("requires the ordinary dense CPU decoder")
    if torch_cpu:
        from aether.runtime.torch_engine import TorchAEGEngine

        engine = TorchAEGEngine(host, "cpu")
        if engine.compute_dtype != engine.torch.float32:
            raise ValueError("expected CPU FP32")
        engine.release_host_weights()
        return engine
    if packed:
        from aether.runtime.native_projection import prepare_native_head

        reason = prepare_native_head(host)
        if reason:
            raise ValueError(reason)
    return host


def capture(engine, prompt, count):
    """Collect every greedy logit digest outside timing."""
    cache, hashes, ids = None, [], []
    for _ in range(count):
        logits, cache = engine.forward_step(np.asarray(ids[-1:] or prompt, dtype=np.int64), cache)
        scores = np.asarray(logits).reshape(-1)
        if scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise ValueError("expected finite FP32 logits")
        hashes.append(hashlib.sha256(scores.tobytes()).hexdigest())
        ids.append(int(scores.argmax()))
    return {"hashes": hashes, "ids": ids}


def request(engine, torch_cpu, prompt, count):
    """Time the same generation APIs as the independent workers."""
    if torch_cpu:
        return engine.generate_batch(
            [prompt], max_tokens=count, temperature=0, top_k=0, top_p=1.0, eos_token_id=None
        )[0]
    return list(
        map(
            int,
            engine.generate_iter(
                np.asarray(prompt, dtype=np.int64),
                max_tokens=count,
                temperature=0,
                eos_token_id=None,
            ),
        )
    )


def experiment(engines, torch_cpu, prompt, count, rounds, seed, expected=None):
    """Run matched requests and reject even a single changed output."""
    proof = [capture(e, prompt, count) for e in engines]
    row = {
        "prompt": prompt,
        "count": count,
        "captures": proof,
        "source_ids": expected,
        "samples": [],
        "status": "failed",
    }
    if proof[0] != proof[1] or (expected is not None and proof[0]["ids"] != expected):
        return row
    rng = random.Random(seed)
    orders = [i % 2 for i in range(rounds)]
    rng.shuffle(orders)
    for trial, first in enumerate([0, *orders], start=-1):
        trial_ms = [None, None]
        for index in (first, 1 - first):
            start = time.perf_counter_ns()
            ids = request(engines[index], torch_cpu, prompt, count)
            trial_ms[index] = (time.perf_counter_ns() - start) / 1e6
            if ids != proof[0]["ids"]:
                row["mismatch"] = {"trial": trial, "arm": index, "ids": ids}
                return row
        if trial >= 0:
            row["samples"].append(
                {"first": first, "plain_ms": trial_ms[0], "packed_ms": trial_ms[1]}
            )
    for name in ("plain", "packed"):
        values = [s[name + "_ms"] for s in row["samples"]]
        row[name] = {
            "latency_ms": _distribution(values),
            "tps": 1000 * count / statistics.median(values),
        }
    ratios = [s["plain_ms"] / s["packed_ms"] for s in row["samples"]]
    row.update(
        paired_speed_ratio=_distribution(ratios), wins=sum(v > 1 for v in ratios), status="passed"
    )
    return row


def main():
    """Run one backend and artifact per process."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="trusted trained_cpu results directory")
    parser.add_argument("--torch", action="store_true")
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.rounds < 10 or args.rounds % 2:
        parser.error("at least ten paired trials, even for balanced order")
    if args.out.exists():
        raise FileExistsError(args.out)
    job = data(args.job / "job.json")
    manifest = Path(job["artifact"]) / "manifest.json"
    if (
        digest(manifest) != job["binding"]["manifest"]
        or job["dtype"] != "float32"
        or tree_id(ROOT / "src/aether", "*.py") != job["runtime_sha256"]
    ):
        raise ValueError("runtime or AEG differs from the original CPU job")
    quality = data(args.job / "manual/quality.json")
    if not quality["passed"] or len(quality["reference_ids"]) != len(job["labels"]):
        raise ValueError("no valid source IDs")
    if args.torch:
        import torch

        torch.set_num_threads(job["threads"])
        torch.set_num_interop_threads(1)
        torch.manual_seed(job["seed"])
    engines = [load(manifest.parent, args.torch, packed) for packed in (False, True)]
    result = {
        "engine": "torch_cpu" if args.torch else "native",
        "binding": job["binding"],
        "runtime": job["runtime_sha256"],
        "threads": job["threads"],
        "seed": job["seed"],
        "workloads": [],
    }
    for copies, count in [(1, len(job["labels"])), (4, 16)]:
        row = experiment(
            engines,
            args.torch,
            job["prompt"] * copies,
            count,
            args.rounds,
            job["seed"],
            quality["reference_ids"] if copies == 1 else None,
        )
        result["workloads"].append(row)
        plan = engines[1]._packed_decode if args.torch else engines[1]._column_head
        result["packed"] = plan.report()
        if not result["packed"]["gemv_calls"]:
            row["status"] = "failed"
        save(args.out, result)
        print(
            args.job.name,
            result["engine"],
            len(row["prompt"]),
            row["status"],
            row.get("wins"),
            row.get("paired_speed_ratio", {}).get("median"),
            flush=True,
        )
    if any(r["status"] != "passed" for r in result["workloads"]):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
