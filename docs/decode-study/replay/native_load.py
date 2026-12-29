"""Compare native AEG startup in fresh processes with matched executable bytes."""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from benchmark.paired_runtime import tree_id
from benchmark.research_t4.equivalence import metrics
from benchmark.research_t4.protocol import ROOT, data, digest, save
from benchmark.trained_cpu import _memory
from summarize import sensitivity
from tools.compare_cpu_revisions import _job, _pairs, _pin


def worker(args):
    """Time AEG load only, then independently replay the full cached trajectory."""
    import numpy as np

    import aether
    from aether.kernels import native_cpu
    from aether.runtime.aeg_loader import load_engine_from_path

    folder = args.out
    src = args.worker / "aether"
    if Path(aether.__file__).resolve().parent != src or native_cpu._INSTANCE is not None:
        raise RuntimeError("unexpected source or pre-existing native provider")
    job = data(folder.parent / "job.json")
    reference = args.inputs / "manual" / "traces"
    ids = data(reference / "ids.json")["ids"]
    if len(ids) != len(job["labels"]):
        raise ValueError("incomplete reference")
    record = {
        "status": "INCOMPLETE",
        "affinity": _pin(args.cores),
        "initial": _memory(),
        "tree": tree_id(src, "*.py"),
    }
    receipt = folder / "record.json"
    save(receipt, record)
    try:
        path = Path(job["artifact"])
        start = time.perf_counter_ns()
        host = load_engine_from_path(path, prepare_native_kernels=True)
        record["load_ms"] = (time.perf_counter_ns() - start) / 1e6
        record["loaded"] = _memory()
        record["provider_discovered"] = native_cpu._INSTANCE is not None
        k = host.kernels
        if (
            not k.is_native
            or not k.library_path
            or not k.library_path.name.startswith("aether_packaged_")
        ):
            raise RuntimeError("native AEG library not active")
        record["library"] = digest(k.library_path)
        record["executor"] = type(host).__name__
        prompt = np.asarray(job["prompt"], dtype=np.int64)
        generated = list(
            map(
                int,
                host.generate_iter(prompt, max_tokens=len(ids), temperature=0, eos_token_id=None),
            )
        )
        if generated != ids:
            raise ValueError("greedy output does not match")
        record["ids"] = generated
        cache = None
        logits_digest = hashlib.sha256()
        checks = []
        for i, target in enumerate(ids):
            step = prompt if i == 0 else np.array([ids[i - 1]], dtype=np.int64)
            values, cache = host.forward_step(step, cache)
            logits = np.asarray(values).reshape(-1)
            if logits.dtype != np.float32 or int(logits.argmax()) != target:
                raise ValueError("different dtype or cached token")
            logits_digest.update(logits.tobytes())
            oracle = np.load(reference / f"free{i}.npy", allow_pickle=False)
            checks.append(metrics(oracle.reshape(-1), logits, job["labels"][i]))
        record.update(status="PASS", logits=logits_digest.hexdigest(), comparisons=checks)
    except Exception as exc:
        record.update(status="FAIL", error=str(exc))
        raise
    finally:
        save(receipt, record)


def compare(args, inputs, folder):
    """Alternate the same job in new workers and check for silent fallback."""
    src = {"before": args.baseline_src.resolve(), "after": ROOT / "src"}
    job = _job(inputs, args.rounds, args.cores)
    folder.mkdir()
    save(folder / "job.json", job)
    raw = {
        "runner": digest(Path(__file__)),
        "input": job["binding"],
        "sources": {name: tree_id(path / "aether", "*.py") for name, path in src.items()},
        "order": list(_pairs("before", "after", args.rounds, 4711)),
        "status": "INCOMPLETE",
        "records": [],
    }
    receipt = folder / "results.json"
    save(receipt, raw)
    reference = None
    try:
        for i, order in enumerate(raw["order"]):
            for arm in order:
                stage = folder / f"{i}-{arm}"
                stage.mkdir()
                env = dict(
                    os.environ,
                    PYTHONPATH=os.pathsep.join([str(src[arm]), os.getenv("PYTHONPATH", "")]),
                )
                cmd = [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    str(inputs),
                    str(stage),
                    "--worker",
                    str(src[arm]),
                    "--baseline-src",
                    str(args.baseline_src),
                    "--cores",
                    *(str(v) for v in args.cores),
                ]
                with (stage / "worker.log").open("xb") as stream:
                    subprocess.run(
                        cmd,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        check=True,
                        timeout=180,
                        env=env,
                    )
                record = data(stage / "record.json")
                if record["tree"] != raw["sources"][arm] or record["status"] != "PASS":
                    raise RuntimeError("failed or mismatched worker")
                match = {key: record[key] for key in ("library", "executor", "ids", "logits")}
                if reference is None:
                    reference = match
                if match != reference:
                    raise ValueError("different native library, executor, token IDs or logits")
                if record["provider_discovered"] != (arm == "before"):
                    raise ValueError("expected dispatch change was not exercised")
                raw["records"].append({"arm": arm, "round": i, **record})
                save(receipt, raw)
            print(inputs.name, i, flush=True)
        summary = {
            "case": inputs.name,
            "kernel_sha256": reference["library"],
            "logits_sha256": reference["logits"],
        }
        durations = {}
        for arm in src:
            rows = [r for r in raw["records"] if r["arm"] == arm]
            times = durations[arm] = [r["load_ms"] for r in rows]
            summary.update(
                {
                    arm + "_median_ms": statistics.median(times),
                    arm + "_mean_ms": statistics.mean(times),
                    arm + "_sd_ms": statistics.stdev(times),
                    arm + "_p95_ms": sorted(times)[(95 * len(times) + 99) // 100 - 1],
                    arm + "_median_loaded_mib": statistics.median(r["loaded"]["rss"] for r in rows)
                    / 2**20,
                    arm + "_median_peak_mib": statistics.median(
                        r["loaded"]["peak_rss"] for r in rows
                    )
                    / 2**20,
                }
            )
        # Sensitivity reports inverse time. Also show actual latency reduction separately.
        spread = sensitivity(durations["after"], durations["before"])
        summary["pairs"] = spread["pairs"]
        summary["faster_pairs"] = spread["lower_latency_pairs"]
        summary["latency_reduction_pct"] = round(
            100 * (1 - summary["after_median_ms"] / summary["before_median_ms"]), 2
        )
        summary["max_abs_vs_pytorch"] = max(
            v["max_abs"] for r in raw["records"] for v in r["comparisons"]
        )
        summary["max_kl_vs_pytorch"] = max(
            v["kl"] for r in raw["records"] for v in r["comparisons"]
        )
        raw.update(status="PASS", summary=summary, rate_sensitivity=spread)
        return summary
    except Exception as exc:
        raw.update(status="FAIL", error=str(exc))
        raise
    finally:
        save(receipt, raw)


def main():
    """Replay all selected trusted jobs, keeping errors and partial records."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--cores", type=int, nargs="+", required=True)
    parser.add_argument("--cases", nargs="+", default=["p14-b", "tiny-b", "final70"])
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker(args)
        return
    if (
        args.rounds < 10
        or args.rounds % 2
        or args.out.resolve().is_relative_to(args.inputs.resolve())
    ):
        parser.error("specify an even count of at least 10 rounds and a separate destination")
    args.out.mkdir(parents=True, exist_ok=False)
    errors = {}
    with (args.out / "comparison.csv").open("x", encoding="utf8", newline="") as stream:
        writer = None
        for key in args.cases:
            if key in (".", "..") or Path(key).name != key:
                parser.error("case must be a single folder name")
            try:
                row = compare(args, args.inputs / key, args.out / key)
            except Exception as exc:
                errors[key] = str(exc)
                save(args.out / "errors.json", errors)
                print(key, exc, flush=True)
                continue
            if writer is None:
                writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            stream.flush()
    if errors:
        raise SystemExit("one or more native studies failed")


if __name__ == "__main__":
    main()
