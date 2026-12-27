"""Compare verified AEG host loading in alternating, fresh CPU processes.

This benchmark excludes Python startup and forward execution. It makes no
assumption about the OS file cache. Run the numerical suite separately.
"""

from __future__ import annotations

import argparse
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

from .paired_runtime import ROOT, SIDES, tree_id
from .research_t4.protocol import data, digest, save


def _sample(src: Path, package: Path, destination: Path, diagnostic: bool) -> None:
    import numpy as np
    import psutil

    from aether.runtime import aeg_loader

    expected = src / "aether/runtime/aeg_loader.py"
    if Path(aeg_loader.__file__).resolve() != expected.resolve():
        raise RuntimeError("AEG loader did not resolve to the requested checkout")
    proc = psutil.Process()
    info = proc.memory_info()
    start = time.perf_counter_ns()
    engine = aeg_loader.load_engine_from_path(
        package, prepare_native_kernels=False, allow_uncertified=diagnostic
    )
    elapsed = time.perf_counter_ns() - start
    end = proc.memory_info()
    peak = getattr(end, "peak_wset", None)
    if sys.platform in ("linux", "darwin"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        if sys.platform == "linux":
            peak *= 1024
    save(
        destination,
        {
            "executor": type(engine).__qualname__,
            "numpy": np.__version__,
            "psutil": psutil.__version__,
            "manifest": digest(package / "manifest.json"),
            "loader": digest(expected),
            "load_ms": elapsed / 1e6,
            "rss_before": info.rss,
            "rss_loaded": end.rss,
            "peak_rss": peak,
            "peak_commit": getattr(end, "peak_pagefile", None),
        },
    )


def summarize(run):
    """Return load metrics only for balanced trials with matching evidence."""
    pairs = run["pairs"]
    if run["rounds"] < 2 or run["rounds"] % 2 or len(pairs) != run["rounds"]:
        return {"status": "incomplete"}
    executors = set()
    for index, pair in enumerate(pairs):
        if tuple(pair) != (SIDES[::-1] if index % 2 else SIDES):
            return {"status": "incomplete"}
        for side, row in pair.items():
            if "error" in row:
                return {"status": "failed"}
            if row.get("manifest") != run["manifest"] or row.get("loader") != run["loaders"][side]:
                return {"status": "source_changed"}
            if not row.get("executor") or not row.get("numpy"):
                return {"status": "incomplete"}
            executors.add((row["executor"], row["numpy"]))
            for key in ("load_ms", "rss_before", "rss_loaded", "peak_rss", "peak_commit"):
                value = row.get(key)
                if key in ("peak_rss", "peak_commit") and value is None:
                    continue
                if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
                    return {"status": "incomplete"}
    if len(executors) != 1:
        return {"status": "different_runtime"}

    def middle(side, key):
        values = [pair[side].get(key) for pair in pairs]
        if any(v is None for v in values):
            return None
        return statistics.median(values)

    return {
        "status": "load_only",
        "medians": {
            side: {
                key: middle(side, key)
                for key in ("load_ms", "rss_loaded", "peak_rss", "peak_commit")
            }
            for side in SIDES
        },
        "paired_ratio": statistics.median(
            p["before"]["load_ms"] / p["after"]["load_ms"] for p in pairs
        ),
    }


def main():
    """Collect independent process high-water marks in a new output directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("package", type=Path, help="Extracted AEG directory")
    parser.add_argument("out", type=Path, help="New directory for this run")
    parser.add_argument("--before", type=Path, required=True, help="Original src directory")
    parser.add_argument("--after", type=Path, default=ROOT / "src")
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--diagnostic", action="store_true", help="Permit explicitly uncertified artifacts"
    )
    args = parser.parse_args()
    if args.rounds < 2 or args.rounds % 2:
        parser.error("Use an even number of pairs, at least two")
    package, out = args.package.resolve(), args.out.resolve()
    roots = {"before": args.before.resolve(), "after": args.after.resolve()}
    if out.is_relative_to(package) or any(out.is_relative_to(p) for p in roots.values()):
        parser.error("Keep results outside both source trees and the input package")
    run = {
        "platform": platform.platform(),
        "python": sys.version,
        "cpu": platform.processor(),
        "diagnostic": args.diagnostic,
        "rounds": args.rounds,
        "pairs": [],
        "status": "started",
        "manifest": digest(package / "manifest.json"),
        "sources": {k: tree_id(p / "aether", "*.py") for k, p in roots.items()},
        "loaders": {k: digest(p / "aether/runtime/aeg_loader.py") for k, p in roots.items()},
    }
    out.mkdir(parents=True, exist_ok=False)
    report = out / "measurements.json"
    save(report, run)
    for index in range(args.rounds):
        pair = {}
        run["pairs"].append(pair)
        for side in SIDES[::-1] if index % 2 else SIDES:
            src = roots[side]
            dest = out / f"{index}-{side}.json"
            command = [
                sys.executable,
                "-B",
                "-m",
                "benchmark.profile_aeg_load",
                "_sample",
                str(src),
                str(package),
                str(dest),
                str(int(args.diagnostic)),
            ]
            env = dict(
                os.environ,
                PYTHONPATH=str(src),
                PYTHONDONTWRITEBYTECODE="1",
                CUDA_VISIBLE_DEVICES="",
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                MKL_NUM_THREADS="1",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            with dest.with_suffix(".log").open("xb") as log:
                process = subprocess.run(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT
                )
            if process.returncode or not dest.exists():
                pair[side] = {"error": "worker failed", "exit_code": process.returncode}
            else:
                pair[side] = data(dest)
            save(report, run)
            print(index, side, pair[side], flush=True)
    result = summarize(run)
    if digest(package / "manifest.json") != run["manifest"] or any(
        tree_id(p / "aether", "*.py") != run["sources"][k] for k, p in roots.items()
    ):
        result = {"status": "source_changed"}
    run.update(result)
    save(report, run)
    if run["status"] != "load_only":
        raise SystemExit(run["status"])


if __name__ == "__main__":
    if sys.argv[1:2] == ["_sample"]:
        if Path(sys.argv[4]).exists():
            raise FileExistsError(sys.argv[4])
        _sample(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), sys.argv[5] == "1")
    else:
        main()
