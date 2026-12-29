"""Profile fresh packed CPU loads in separate processes without timing generation."""

from __future__ import annotations

import argparse
import cProfile
import os
import pstats
import subprocess
import sys
import time
from pathlib import Path

from benchmark.paired_runtime import tree_id
from benchmark.research_t4.protocol import ROOT, data, digest, save
from benchmark.trained_cpu import _adapter, _memory
from tools.compare_cpu_revisions import _job, _pin


def worker(folder, src):
    """Measure the same adapter boundary as the isolated worker, with cProfile active."""
    import aether

    if Path(aether.__file__).resolve().parent != src / "aether":
        raise RuntimeError("incorrect source tree")
    manifest = data(folder.parent / "input.json")
    job = data(folder.parent / "job.json")
    row = {
        "status": "INCOMPLETE",
        "engine": "torch_packed",
        "affinity": _pin(manifest["cores"]),
        "tree": tree_id(src / "aether", "*.py"),
    }
    record = folder / "profile.json"
    save(record, row)
    try:
        row["initial"] = _memory()
        profile = cProfile.Profile()
        start = time.perf_counter()
        with profile:
            adapter = _adapter(job, row)
        row["load_s"] = time.perf_counter() - start
        row["loaded"] = _memory()
        stats = pstats.Stats(profile).strip_dirs().stats
        row["stages"] = [
            {"file": path, "method": name, "calls": count, "self_s": own, "inclusive_s": total}
            for (path, _line, name), (_, count, own, total, _) in stats.items()
            if (
                path == "packed_decode.py"
                and name
                in {
                    "load_packed_decoder",
                    "prepare_owned_cpu_decoder",
                    "_pack_exact",
                    "qualify",
                    "_gemv",
                }
            )
            or (path == "torch_engine.py" and name == "__init__")
            or (path == "aeg_loader.py" and name == "load_engine_from_path")
        ]
        with (folder / "callers.txt").open("x", encoding="utf8") as stream:
            pstats.Stats(profile, stream=stream).strip_dirs().sort_stats("cumulative").print_stats(
                80
            )
        expected = manifest["ids"]
        if adapter.generate(job["prompt"], len(expected), 1) != [expected]:
            raise ValueError("different greedy output")
        row.update(status="PASS", ids=expected)
    except Exception as exc:
        row.update(status="FAIL", error=str(exc))
        raise
    finally:
        save(record, row)


def main():
    """Use a fixed ABBA order and retain unsuccessful attempts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args.out, args.worker)
        return
    root = args.out.resolve()
    if root.is_relative_to(args.inputs.resolve()):
        parser.error("choose a fresh study directory outside the source evidence")
    job = _job(args.inputs, 10, args.cores)
    ids = data(args.inputs / "manual" / "traces" / "ids.json")["ids"]
    if len(ids) != len(job["labels"]):
        raise ValueError("reference output length mismatch")
    sources = {"before": args.baseline_src.resolve(), "after": ROOT / "src"}
    root.mkdir(parents=True, exist_ok=False)
    order = ["before", "after", "after", "before"]
    manifest = {
        "ids": ids,
        "order": order,
        "cores": args.cores,
        "runner": digest(Path(__file__)),
        "trees": {key: tree_id(src / "aether", "*.py") for key, src in sources.items()},
        "binding": job["binding"],
        "versions": job["versions"],
        "prompt": job["prompt"],
    }
    save(root / "input.json", manifest)
    save(root / "job.json", job)
    for i, name in enumerate(order):
        src = sources[name]
        folder = root / f"{i}-{name}"
        folder.mkdir()
        env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(src), os.getenv("PYTHONPATH", "")]))
        cmd = [
            sys.executable,
            "-B",
            str(Path(__file__).resolve()),
            str(args.inputs),
            str(folder),
            "--baseline-src",
            str(args.baseline_src),
            "--worker",
            str(src),
            "--cores",
            *(str(v) for v in args.cores),
        ]
        with (folder / "worker.log").open("xb") as log:
            subprocess.run(
                cmd, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=240, check=True
            )
        row = data(folder / "profile.json")
        if row["status"] != "PASS" or row["tree"] != manifest["trees"][name]:
            raise ValueError("failed or unexpected worker")
        print(folder.name, row["load_s"], row["stages"], flush=True)


if __name__ == "__main__":
    main()
