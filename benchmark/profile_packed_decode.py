"""Compare a dense AEG with optional packed CPU decoding in separate workers.

Use one already verified AEG and its raw prompt IDs for both paths. Reject
unsupported plans and differing logits before reporting a speed ratio.
"""

from __future__ import annotations

import argparse
import hashlib
import math
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .paired_runtime import ROOT, environment, tree_id
from .research_t4.protocol import data, digest, save


def _worker(folder: Path, name: str) -> None:
    import numpy as np
    import psutil
    import torch

    from aether.runtime import packed_decode
    from aether.runtime.aeg_loader import load_engine_from_path
    from aether.runtime.cpu_engine import CPUExecutionEngine
    from aether.runtime.torch_engine import TorchAEGEngine

    config = data(folder / "config.json")
    target = folder / f"{name}.json"
    artifact = Path(config["aeg"])
    expected = ROOT / "src/aether/runtime/packed_decode.py"
    if Path(packed_decode.__file__).resolve() != expected.resolve():
        raise RuntimeError("unexpected runtime source")
    torch.set_num_threads(config["threads"])
    torch.set_num_interop_threads(1)
    torch.manual_seed(1234)
    prompt, count = config["prompt"], config["tokens"]
    proc = psutil.Process()
    row = {
        "status": "loading",
        "torch": str(torch.__version__),
        "threads": torch.get_num_threads(),
        "source": tree_id(ROOT / "src/aether", "*.py"),
        "python": sys.version,
        "manifest": digest(artifact / "manifest.json"),
        "calls": [],
    }
    save(target, row)
    if row["manifest"] != config["manifest"] or row["source"] != config["source"]:
        raise ValueError("source or artifact changed during trial")
    start = time.perf_counter()
    if name.startswith("packed"):
        engine = packed_decode.load_packed_decoder(artifact, allow_uncertified=config["diagnostic"])
    else:
        host = load_engine_from_path(
            artifact, prepare_native_kernels=False, allow_uncertified=config["diagnostic"]
        )
        engine = TorchAEGEngine(host, "cpu") if type(host) is CPUExecutionEngine else None
    if engine is None:
        save(target, {**row, "status": "unsupported"})
        return
    row.update(load_s=time.perf_counter() - start, status="timing")
    if engine.compute_dtype != torch.float32 or engine.device.type != "cpu":
        raise ValueError("not a CPU FP32 comparison")
    row["weight_bytes"] = engine.memory_census()["device_weight_bytes"]

    def generate(limit):
        return engine.generate_batch(
            [prompt], max_tokens=limit, temperature=0.0, top_k=0, top_p=1.0, eos_token_id=None
        )[0]

    for i in range(config["repeats"] + 1):
        start = time.perf_counter()
        ids = generate(count)
        elapsed = time.perf_counter() - start
        if len(ids) != count:
            raise RuntimeError("unexpected output length")
        row["calls"].append(
            {"warmup": i == 0, "ids": ids, "ms": elapsed * 1000, "rss": proc.memory_info().rss}
        )
        save(target, row)
    # Isolate prefill and each cached step outside end-to-end timing.
    # Use the caller's exact prompt and greedy IDs. A differing history
    # disqualifies the entire comparison, even if the final token matches.
    row.update(status="checking", plan=engine.projection_report(), steps=[])
    save(target, row)
    cache = None
    for i in range(count):
        tokens = np.asarray(prompt if i == 0 else [ids[i - 1]], dtype=np.int64)
        start = time.perf_counter()
        logits, cache = engine.forward_step(tokens, cache)
        elapsed = time.perf_counter() - start
        scores = np.asarray(logits).reshape(-1)
        if scores.dtype != np.float32 or not np.isfinite(scores).all():
            raise ValueError("invalid logits")
        row["steps"].append(
            {
                "ms": elapsed * 1000,
                "argmax": int(scores.argmax()),
                "sha256": hashlib.sha256(scores.tobytes()).hexdigest(),
            }
        )
    save(target, {**row, "status": "ok"})


def summarize(config: dict, records: list[dict]) -> dict:
    """Return qualified medians only for verified, complete, bitwise equal pairs."""
    if len(records) != 2 * config["pairs"]:
        return {"status": "incomplete"}
    if any(r.get("status") in ("failed", "timeout") for r in records):
        return {"status": "failed"}
    if any(r.get("status") == "unsupported" for r in records):
        return {"status": "unsupported"}
    baseline = None
    medians = {"dense": [], "packed": []}
    workers = {"dense": [], "packed": []}
    for i, row in enumerate(records):
        side = ("dense", "packed")[i % 2]
        calls, steps = row.get("calls", []), row.get("steps", [])
        if (
            row.get("status") != "ok"
            or len(calls) != config["repeats"] + 1
            or len(steps) != config["tokens"]
            or row.get("manifest") != config["manifest"]
            or row.get("source") != config["source"]
            or row.get("threads") != config["threads"]
            or not row.get("torch")
            or not row.get("python")
            or type(row.get("weight_bytes")) is not int
            or row["weight_bytes"] <= 0
            or type(row.get("load_s")) not in (int, float)
            or not math.isfinite(row["load_s"])
            or row["load_s"] < 0
            or any(type(c.get("rss")) is not int or c["rss"] <= 0 for c in calls)
        ):
            return {"status": "incomplete"}
        packed = row.get("plan", {}).get("packed_decode", {})
        if side == "dense" and packed:
            return {"status": "mismatch"}
        if side == "packed" and (
            type(packed.get("gemv_calls")) is not int or packed["gemv_calls"] <= 0
        ):
            return {"status": "inactive"}
        hashes = [s.get("sha256") for s in steps]
        ids = [s.get("argmax") for s in steps]
        if (
            any(not isinstance(h, str) or not re.fullmatch("[0-9a-f]{64}", h) for h in hashes)
            or any(type(token) is not int or token < 0 for token in ids)
            or any(c.get("warmup") is not (j == 0) for j, c in enumerate(calls))
            or any(
                type(s.get("ms")) not in (int, float) or not math.isfinite(s["ms"]) or s["ms"] <= 0
                for s in steps + calls
            )
        ):
            return {"status": "incomplete"}
        signature = (hashes, ids, row["torch"], row["python"])
        if baseline is None:
            baseline = signature
        if signature != baseline or any(
            c.get("ids") != ids or any(type(t) is not int for t in c["ids"]) for c in calls
        ):
            return {"status": "mismatch"}
        elapsed = statistics.median(c["ms"] for c in calls[1:])
        medians[side].append(elapsed)
        workers[side].append(
            {
                "load_s": row["load_s"],
                "first_request_ms": calls[0]["ms"],
                "warm_tokens_per_s": 1000 * config["tokens"] / elapsed,
                "replay_prefill_ms": steps[0]["ms"],
                "replay_median_cached_ms": statistics.median(s["ms"] for s in steps[1:]),
                "weight_bytes": row["weight_bytes"],
                "rss_after_warm_bytes": calls[-1]["rss"],
            }
        )
    ratios = [a / b for a, b in zip(medians["dense"], medians["packed"], strict=True)]
    return {
        "status": "diagnostic" if config["diagnostic"] else "matched",
        "median_ms_per_worker": medians,
        "workers": workers,
        "paired_speedups": ratios,
        "median_speedup": statistics.median(ratios),
    }


def main() -> None:
    """Start a new run. Each pair reverses the previous execution order."""
    if len(sys.argv) == 4 and sys.argv[1] == "_worker":
        _worker(Path(sys.argv[2]), sys.argv[3])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--aeg", type=Path, required=True)
    parser.add_argument("--prompt-json", type=Path, required=True, help="JSON array of token IDs")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=2)
    parser.add_argument("--tokens", type=int, default=32)
    parser.add_argument("--threads", type=int, choices=(1, 2), default=2)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument(
        "--diagnostic", action="store_true", help="explicitly allow uncertified AEGs"
    )
    args = parser.parse_args()
    prompt = data(args.prompt_json)
    if (
        not isinstance(prompt, list)
        or not prompt
        or any(type(t) is not int or t < 0 for t in prompt)
        or min(args.pairs, args.repeats) < 1
        or args.tokens < 2
    ):
        parser.error("provide raw IDs, positive pair/repeat counts, and at least two output tokens")
    folder = args.out.resolve()
    folder.mkdir(parents=True, exist_ok=False)
    config = {
        "aeg": str(args.aeg.resolve()),
        "prompt": prompt,
        "manifest": digest(args.aeg / "manifest.json"),
        "source": tree_id(ROOT / "src/aether", "*.py"),
        "pairs": args.pairs,
        "tokens": args.tokens,
        "diagnostic": args.diagnostic,
        "repeats": args.repeats,
        "threads": args.threads,
    }
    save(folder / "config.json", config)
    records = []
    sides = ("dense", "packed")
    for i in range(args.pairs):
        for side in sides[::-1] if i % 2 else sides:
            name = f"{side}-{i}"
            env = environment(ROOT / "src", folder, name)
            env.update(
                OMP_NUM_THREADS=str(args.threads),
                MKL_NUM_THREADS=str(args.threads),
                AETHER_DECODE_CALIBRATION="0",
            )
            with (folder / f"{name}.log").open("x", encoding="utf8") as stream:
                try:
                    command = [
                        sys.executable,
                        "-m",
                        "benchmark.profile_packed_decode",
                        "_worker",
                        str(folder),
                        name,
                    ]
                    subprocess.run(
                        command,
                        env=env,
                        cwd=ROOT,
                        check=True,
                        timeout=900,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                    )
                except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
                    failure = "timeout" if isinstance(exc, subprocess.TimeoutExpired) else "failed"
                    save(folder / f"{name}.failure.json", {"status": failure, "error": str(exc)})
        for side in sides:
            failure_path = folder / f"{side}-{i}.failure.json"
            records.append(
                data(failure_path if failure_path.exists() else folder / f"{side}-{i}.json")
            )
    report = summarize(config, records)
    save(folder / "summary.json", report)
    print(report)
    if report["status"] not in ("matched", "diagnostic"):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
