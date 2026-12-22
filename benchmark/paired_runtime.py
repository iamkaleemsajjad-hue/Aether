"""Compare two CPU runtimes on the same fresh, synthetic architecture fixtures.

The controller never imports Torch. Compile in one process, then keep two
isolated runtimes resident and alternate which one goes first. Only one runs
at a time. This measures warm requests, not compilation or trained accuracy.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .research_t4.protocol import data, digest, save

ROOT = Path(__file__).resolve().parents[1]
PREFIX = "@aether-pair@"
SIDES = ("before", "after")


def tree_id(folder: Path, pattern="*") -> str:
    files = {
        p.relative_to(folder).as_posix(): digest(p)
        for p in sorted(folder.rglob(pattern))
        if p.is_file()
    }
    if not files:
        raise ValueError(f"No files under {folder}")
    return hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()


def prepare(out: Path, only: list[str] | None) -> None:
    import torch

    from aether import Compiler, CompilerConfig
    from aether.core.model_families import MODEL_FAMILIES

    from .architecture_matrix import IDS, fixture

    torch.set_num_threads(1)
    jobs = {}
    if only and set(only) - {f.key for f in MODEL_FAMILIES}:
        raise ValueError("Unknown registry family in --only")
    for family in MODEL_FAMILIES:
        key = family.key
        if only and key not in only:
            continue
        record = jobs[key] = dict(
            level=family.level.value, kind=family.kind.value, status="unsupported"
        )
        if family.level.value != "unsupported":
            folder = out / key
            folder.mkdir()
            source, aeg = folder / "src", folder / "model.aeg"
            try:
                record["status"] = "fixture_failed"
                fixture(key, source)
                record["source_hashes"] = {
                    p.name: digest(p) for p in source.iterdir() if p.is_file()
                }
                record["status"] = "compile_failed"
                model = Compiler(
                    CompilerConfig(
                        targets=["cpu_avx2"],
                        precision="FP32",
                        quality_mode="diagnostic",
                        cache_dir=str(folder / "cache"),
                    )
                ).compile(str(source), output_path=aeg)
                model.verify_integrity()
                record.update(status="ready", artifact_sha256=tree_id(aeg))
            except Exception:
                record["error"] = traceback.format_exc()
            gc.collect()
        print(key, record["status"], flush=True)
        save(out / "fixtures.json", {"ids": IDS, "families": jobs})


def workload(engine, kind, backend, ids):
    if backend == "torch_cpu":
        from aether.runtime.torch_engine import TorchAEGEngine
        from aether.runtime.torch_state_engine import TorchMamba2AEGEngine, TorchMambaAEGEngine
        from aether.runtime.torch_transformer_engine import (
            TorchEncoderAEGEngine,
            TorchSeq2SeqAEGEngine,
        )

        wrapper = {
            "CPUExecutionEngine": TorchAEGEngine,
            "EncoderExecutionEngine": TorchEncoderAEGEngine,
            "Seq2SeqExecutionEngine": TorchSeq2SeqAEGEngine,
            "MambaExecutionEngine": TorchMambaAEGEngine,
            "Mamba2ExecutionEngine": TorchMamba2AEGEngine,
        }[type(engine).__name__]
        engine = wrapper(engine, "cpu")
    if kind == "encoder":
        return type(engine).__name__, lambda: engine.encode(ids)
    return type(engine).__name__, lambda: engine.generate(ids, max_tokens=8, temperature=0.0)


def worker(out: Path, src: Path) -> None:
    import numpy as np
    import torch

    import aether
    from aether.runtime.aeg_loader import load_engine_from_path

    if Path(aether.__file__).resolve().parent != src / "aether":
        raise RuntimeError("Unexpected Aether installation")
    torch.set_num_threads(1)
    torch.manual_seed(0)
    fixtures = data(out / "fixtures.json")
    ids = np.array(fixtures["ids"], dtype=np.int64)
    active = None
    call = None
    for line in sys.stdin:
        try:
            key, backend, repetitions = json.loads(line)
            if (key, backend) != active:
                active = call = None
                gc.collect()
                artifact = out / key / "model.aeg"
                record = fixtures["families"][key]
                if tree_id(artifact) != record["artifact_sha256"]:
                    raise ValueError("Artifact changed since compilation")
                executor, call = workload(
                    load_engine_from_path(artifact, allow_uncertified=True),
                    record["kind"],
                    backend,
                    ids,
                )
                active = (key, backend)
            with torch.inference_mode():
                start = time.perf_counter_ns()
                result = call()
                for _ in range(repetitions - 1):
                    result = call()
                ms = (time.perf_counter_ns() - start) / (1e6 * repetitions)
            array = np.asarray(result)
            if not np.isfinite(array).all() or not array.size:
                raise ValueError("Empty or non-finite output")
            reply = dict(
                executor=executor,
                ms=ms,
                shape=array.shape,
                dtype=str(array.dtype),
                digest=hashlib.sha256(array.tobytes()).hexdigest(),
            )
            if record["kind"] != "encoder":
                if array.shape != (8,):
                    raise ValueError("Generation ended early")
                reply["ids"] = array.tolist()
        except Exception:
            reply = {"error": traceback.format_exc()}
        print(PREFIX + json.dumps(reply), flush=True)


def environment(src: Path, out: Path, side: str) -> dict:
    return dict(
        os.environ,
        PYTHONPATH=str(src),
        PYTHONDONTWRITEBYTECODE="1",
        PYTHONUTF8="1",
        AETHER_CACHE_DIR=str(out / (side + "-cache")),
        CUDA_VISIBLE_DEVICES="",
        AETHER_TORCH_DTYPE="float32",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )


@contextlib.contextmanager
def start_worker(src, out, side):
    with (out / f"{side}.log").open("w", encoding="utf8") as log:
        command = [
            sys.executable,
            "-u",
            "-m",
            "benchmark.paired_runtime",
            "_worker",
            str(out),
            "--src",
            str(src),
        ]
        with subprocess.Popen(
            command,
            cwd=ROOT,
            env=environment(src, out, side),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=log,
            text=True,
            encoding="utf8",
            errors="replace",
        ) as proc:

            def invoke(request):
                proc.stdin.write(json.dumps(request) + "\n")
                proc.stdin.flush()
                for line in proc.stdout:
                    if line.startswith(PREFIX):
                        return json.loads(line[len(PREFIX) :])
                    log.write(line)
                raise RuntimeError(f"{side} worker exited. See {log.name}")

            try:
                yield invoke
            finally:
                proc.stdin.close()


def summarize(row):
    """Keep failed, incomplete or divergent observations out of timing claims."""
    pairs = row["pairs"]
    if len(pairs) != row["rounds"] or len(pairs) < 2:
        return {"status": "incomplete"}
    trials = [p.get(side, {}) for p in [row.get("warmup", {}), *pairs] for side in SIDES]
    if any("error" in x for x in trials):
        return {"status": "failed"}
    if any(
        list(pair) != (list(pairs[0]) if i % 2 == 0 else list(reversed(pairs[0])))
        for i, pair in enumerate(pairs)
    ):
        return {"status": "incomplete"}
    for x in trials:
        if (
            not x.get("digest")
            or not x.get("executor")
            or not x.get("shape")
            or not x.get("dtype")
            or not isinstance(x.get("ms"), (int, float))
            or not math.isfinite(x["ms"])
            or x["ms"] <= 0
        ):
            return {"status": "incomplete"}
    if any(x["executor"] != trials[0]["executor"] for x in trials):
        return {"status": "different_executor"}
    if any(
        any(x.get(k) != trials[0].get(k) for k in ("shape", "dtype", "digest", "ids"))
        for x in trials
    ):
        return {"status": "output_changed"}
    ratios = [p["before"]["ms"] / p["after"]["ms"] for p in pairs]
    return dict(
        status="matched",
        before_ms=statistics.median(p["before"]["ms"] for p in pairs),
        after_ms=statistics.median(p["after"]["ms"] for p in pairs),
        median_speedup=statistics.median(ratios),
        faster_pairs=sum(x > 1 for x in ratios),
    )


def compare(out: Path, before: Path, after: Path, rounds: int) -> None:
    from importlib.metadata import version

    if rounds < 2 or rounds % 2:
        raise ValueError("Use an even number of rounds >= 2 for balanced order")
    result = out / "paired.json"
    if result.exists():
        raise FileExistsError(result)
    fixtures = data(out / "fixtures.json")
    report = dict(
        machine=platform.platform(),
        cpu=platform.processor(),
        python=platform.python_version(),
        packages={p: version(p) for p in ("torch", "numpy", "transformers")},
        precision="FP32",
        threads=1,
        target="cpu_avx2",
        ids=fixtures["ids"],
        source={side: tree_id(src / "aether", "*.py") for side, src in zip(SIDES, (before, after))},
        fixtures=digest(out / "fixtures.json"),
        harness=digest(Path(__file__)),
        families={},
    )
    with start_worker(before, out, "before") as old, start_worker(after, out, "after") as new:
        workers = dict(before=old, after=new)
        for index, (key, job) in enumerate(fixtures["families"].items()):
            rec = report["families"][key] = dict(build=job["status"])
            if job["status"] == "ready":
                for backend in ("cpu", "torch_cpu"):
                    row = rec[backend] = dict(rounds=rounds, pairs=[], status="incomplete")
                    try:
                        # Matching warmups and verification outside every timing pair.
                        row["warmup"] = {side: workers[side]([key, backend, 2]) for side in SIDES}
                        if any("error" in x for x in row["warmup"].values()):
                            row["status"] = "failed"
                        else:
                            for iteration in range(rounds):
                                order = SIDES if (index + iteration) % 2 == 0 else SIDES[::-1]
                                pair = {side: workers[side]([key, backend, 1]) for side in order}
                                row["pairs"].append(pair)
                            row.update(summarize(row))
                    except Exception:
                        row.update(status="failed", error=traceback.format_exc())
                    print(key, backend, row["status"], row.get("median_speedup"), flush=True)
                    save(result, report)
            else:
                save(result, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("prepare", "compare", "_worker"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--src", type=Path, default=ROOT / "src")
    parser.add_argument("--before", type=Path)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    out, src = args.out.resolve(), args.src.resolve()
    if args.operation == "prepare":
        out.mkdir(parents=True, exist_ok=False)
        prepare(out, args.only)
    elif args.operation == "compare":
        if args.before is None:
            parser.error("compare requires --before pointing to a baseline src directory")
        compare(out, args.before.resolve(), src, args.rounds)
    else:
        worker(out, src)


if __name__ == "__main__":
    main()
