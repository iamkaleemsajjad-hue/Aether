"""Compare CPU projections and attention on one strictly admitted decoder AEG.

The prior file must be trusted. Only _linear, _attention_block, its optional
_mha_decode_scores helper and _gelu differ between arms. The artifact, loader,
kernel provider and greedy loop are shared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import time
import tracemalloc
from pathlib import Path
from types import MethodType

import numpy as np

from aether.runtime import cpu_engine
from aether.runtime.aeg_loader import load_engine_from_path

from .cpu_workspace import _baseline


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _trial(engine, prompt, count, capture=False):
    ids = []
    hashes = []
    pending, cache = prompt, None
    started = time.perf_counter_ns()
    for i in range(count):
        logits, cache = engine.forward_step(pending, cache)
        token = int(logits.argmax())
        ids.append(token)
        if i == 0:
            first = time.perf_counter_ns()
        if capture:
            if logits.ndim != 1 or logits.dtype != np.float32 or not np.isfinite(logits).all():
                raise ValueError("expected a finite FP32 next-token vector")
            hashes.append(hashlib.sha256(logits.tobytes()).hexdigest())
        pending = [token]
    end = time.perf_counter_ns()
    return {
        "ids": ids,
        "logit_hashes": hashes,
        "total_ms": (end - started) / 1e6,
        "first_ms": (first - started) / 1e6,
        "decode_ms": (end - first) / 1e6,
    }


def _paired(engine, baseline, prompt, count, rounds):
    names = ("_linear", "_attention_block", "_gelu")
    if hasattr(baseline, "_mha_decode_scores"):
        names += ("_mha_decode_scores",)
    originals = {key: getattr(engine, key) for key in names}
    prior = {key: MethodType(getattr(baseline, key), engine) for key in names}

    def select(index):
        for key, method in (prior if index == 0 else originals).items():
            setattr(engine, key, method)

    result = {"prompt": prompt, "methods": names, "samples": [[], []], "traced_peak_bytes": []}
    try:
        for arm in range(2):
            select(arm)
            check = _trial(engine, prompt, count, capture=True)
            for key in ("ids", "logit_hashes"):
                if result.setdefault(key, check[key]) != check[key]:
                    raise ValueError(f"unequal {key} with {len(prompt)} prompt tokens")
        for i in range(rounds):
            for arm in (0, 1) if i % 2 == 0 else (1, 0):
                select(arm)
                sample = _trial(engine, prompt, count)
                if sample["ids"] != result["ids"]:
                    raise ValueError("warm greedy IDs changed")
                result["samples"][arm].append(
                    {k: v for k, v in sample.items() if k.endswith("_ms")}
                )
        for arm in range(2):
            select(arm)
            tracemalloc.start()
            try:
                measured = _trial(engine, prompt, count)
                result["traced_peak_bytes"].append(tracemalloc.get_traced_memory()[1])
            finally:
                tracemalloc.stop()
            if measured["ids"] != result["ids"]:
                raise ValueError("instrumented greedy IDs changed")
        return result
    finally:
        select(1)


def main() -> None:
    """Replay the supplied token IDs with an independent cache per request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument(
        "--workload",
        type=Path,
        required=True,
        help="JSON with a prompt ID list, or the recorded Pythia result",
    )
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--lengths", nargs="+", type=int, default=[32, 1024])
    parser.add_argument("--outputs", type=int, default=8)
    parser.add_argument(
        "--reference-kernels",
        action="store_true",
        help="Use NumPy kernels in both arms to measure fallback paths separately.",
    )
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2 or args.outputs < 2 or min(args.lengths) <= 0:
        parser.error("use positive lengths, at least two outputs and even paired rounds")
    if args.out.exists():
        parser.error("use a fresh output path")
    data = json.loads(args.workload.read_bytes())
    ids = data.get("workload", data)["prompt"]
    if not ids or any(type(t) is not int or t < 0 for t in ids):
        parser.error("need an integer token sequence")
    engine = load_engine_from_path(args.artifact, prepare_native_kernels=not args.reference_kernels)
    if type(engine) is not cpu_engine.CPUExecutionEngine:
        parser.error("only CPUExecutionEngine decoder artifacts are eligible")
    if args.reference_kernels:
        from aether.kernels.native_cpu import NativeCPUKernels

        engine.kernels = NativeCPUKernels.reference()
    baseline = _baseline(args.baseline)
    results = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "native_kernels": engine.kernels.is_native,
        "manifest_sha256": _digest(args.artifact / "manifest.json"),
        "engine_sha256": [_digest(args.baseline), _digest(Path(cpu_engine.__file__))],
        "arms": ["baseline", "candidate"],
        "records": [],
    }
    for length in args.lengths:
        prompt = (ids * ((length + len(ids) - 1) // len(ids)))[:length]
        row = _paired(engine, baseline, prompt, args.outputs, args.rounds)
        results["records"].append(row)
        print(
            length,
            row["traced_peak_bytes"],
            [
                round(args.outputs * 1000 / statistics.median(v["total_ms"] for v in samples), 2)
                for samples in row["samples"]
            ],
            flush=True,
        )
    args.out.parent.mkdir(exist_ok=True, parents=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
