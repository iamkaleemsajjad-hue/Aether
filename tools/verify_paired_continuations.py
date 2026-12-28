"""Replay a longer paired CPU workload against the original HF model.

This is a numerical audit, outside timing. Only use trusted local trained_cpu
directories. Bind both paired captures to the fresh step logits, and compare
teacher-forced, free-running and fresh-prefix rows on the same histories.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np
from benchmark.paired_runtime import tree_id
from benchmark.research_t4.equivalence import capture, compare
from benchmark.research_t4.protocol import ROOT, data, digest, save
from benchmark.trained_cpu import _adapter, _inputs

ENGINES = ("manual", "native", "torch_cpu")


def _long_job(job):
    if job["batch"] != 1 or job["dtype"] != "float32" or job["threads"] < 1:
        raise ValueError("expected batch-one FP32")
    if not job["prompt"] or len(job["labels"]) < 2:
        raise ValueError("missing original history")
    # These are synthetic continuations, not an independent corpus PPL test.
    return {**job, "prompt": job["prompt"] * 4, "labels": (job["labels"] * 8)[:16]}


def _binding(job):
    if (
        tree_id(ROOT / "src/aether", "*.py") != job["runtime_sha256"]
        or tree_id(ROOT / "benchmark", "*.py") != job["benchmark_sha256"]
        or _inputs(Path(job["source"]), Path(job["artifact"]), job) != job["binding"]
    ):
        raise ValueError("runtime, benchmark, source or AEG changed")


def _worker(out, name):
    job = data(out / "job.json")
    _binding(job)
    row = {"engine": name}
    engine = _adapter(job, row)
    save(out / name / "backend.json", row)
    capture(engine, job["prompt"], job["labels"], out / name / "traces")


def matches(job, name, pair, fresh):
    """Require the two saved trajectories to equal the newly captured FP32 bytes."""
    if (
        pair.get("runtime") != job["runtime_sha256"]
        or pair.get("binding") != job["binding"]
        or pair.get("engine") != name
        or pair.get("threads") != job["threads"]
        or pair.get("seed") != job["seed"]
        or not pair.get("packed", {}).get("gemv_calls")
    ):
        return False
    workloads = [
        w
        for w in pair["workloads"]
        if w["prompt"] == job["prompt"] and w["count"] == len(job["labels"])
    ]
    return (
        len(workloads) == 1
        and workloads[0]["status"] == "passed"
        and len(fresh["ids"]) == len(fresh["hashes"]) == len(job["labels"])
        and workloads[0].get("captures") == [fresh, fresh]
    )


def _trajectory(folder, count):
    paths = folder / "traces"
    ids = data(paths / "ids.json")["ids"]
    hashes = []
    for i in range(count):
        scores = np.load(paths / f"free{i}.npy", allow_pickle=False)
        if (
            scores.dtype != np.float32
            or scores.ndim != 1
            or not np.isfinite(scores).all()
            or scores.argmax() != ids[i]
        ):
            raise ValueError(f"invalid cached greedy logits at position {i}")
        hashes.append(hashlib.sha256(scores.tobytes()).hexdigest())
    return {"ids": ids, "hashes": hashes}


def audit(folder, pairs, out):
    """Run independent workers, retaining errors and unqualified results."""
    out.mkdir(parents=True, exist_ok=False)
    job = _long_job(data(folder / "job.json"))
    save(out / "job.json", job)
    _binding(job)
    result = {
        "original_job": digest(folder / "job.json"),
        "verifier": digest(Path(__file__)),
        "binding": job["binding"],
        "runtime": job["runtime_sha256"],
        "benchmark": job["benchmark_sha256"],
        "prompt": job["prompt"],
        "labels": job["labels"],
        "workers": {},
        "status": "incomplete",
    }
    count = len(job["labels"])
    for name in ENGINES:
        target = out / name
        target.mkdir()
        row = result["workers"][name] = {"status": "incomplete"}
        save(out / "verification.json", result)
        threads = str(job["threads"])
        env = dict(
            os.environ,
            CUDA_VISIBLE_DEVICES="",
            AETHER_TORCH_DTYPE="float32",
            AETHER_CACHE_DIR=str(target / "cache"),
            AETHER_DECODE_CALIBRATION=job.get("decode_calibration_env") or "0",
            OMP_NUM_THREADS=threads,
            OPENBLAS_NUM_THREADS=threads,
            MKL_NUM_THREADS=threads,
        )
        with (target / "worker.log").open("x", encoding="utf8") as log:
            row["exit"] = subprocess.call(
                [
                    sys.executable,
                    "-m",
                    "tools.verify_paired_continuations",
                    "_worker",
                    str(out),
                    name,
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        try:
            if row["exit"]:
                row["status"] = "failed"
            elif name == "manual" or result["workers"]["manual"]["status"] == "passed":
                quality = compare(out / "manual/traces", target / "traces")
                save(target / "quality.json", quality)
                row["fresh_capture"] = _trajectory(target, count)
                row["reference_ids"] = quality["reference_ids"]
                row["ids_equal"] = quality["ids_equal"]
                row["first_divergence"] = quality["first_divergence"]
                row["metrics"] = {
                    key: {k: v for k, v in report.items() if k != "positions"}
                    for key, report in quality["reports"].items()
                }
                ok = quality["passed"]
                if name != "manual":
                    row["pairs_sha256"] = digest(pairs[name])
                    row["saved_arms_equal"] = matches(
                        job, name, data(pairs[name]), row["fresh_capture"]
                    )
                    ok = ok and row["saved_arms_equal"]
                row["status"] = "passed" if ok else "failed"
        except Exception:
            row.update(status="failed", error=traceback.format_exc())
        save(out / "verification.json", result)
        print(name, row["status"], "IDs", row.get("ids_equal"), flush=True)
    _binding(job)
    ok = all(w["status"] == "passed" for w in result["workers"].values())
    result["status"] = "passed" if ok else "failed"
    save(out / "verification.json", result)
    return ok


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_worker" and sys.argv[3] in ENGINES:
        _worker(Path(sys.argv[2]), sys.argv[3])
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("folder", type=Path)
        parser.add_argument("--native-pairs", type=Path, required=True)
        parser.add_argument("--torch-pairs", type=Path, required=True)
        parser.add_argument("--out", type=Path, required=True)
        args = parser.parse_args()
        inputs = {"native": args.native_pairs, "torch_cpu": args.torch_pairs}
        if not audit(args.folder, inputs, args.out.resolve()):
            raise SystemExit(1)
