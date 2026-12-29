"""Replay trusted trained_cpu jobs with two source trees and the same llama.cpp build.

The control tree only supplies src/aether. The runner, AEG, workload and
external library must stay fixed. The revision comparison isolates each arm.
The optional interleaved comparison alternates two resident processes. Keep
all failures and raw arrays under --out and never write to the old run.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import multiprocessing
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path

from benchmark.llama_cpu import binding
from benchmark.paired_runtime import tree_id
from benchmark.research_t4.equivalence import capture, compare
from benchmark.research_t4.protocol import ROOT, data, digest, revision, save
from benchmark.trained_cpu import _adapter, _inputs, _worker


def _validate(job):
    source, artifact = Path(job["source"]), Path(job["artifact"])
    if _inputs(source, artifact, job) != job["binding"]:
        raise ValueError("mismatched checkpoint, tokenizer or AEG")
    control = job["llama"]
    if (
        binding(Path(control["model"]).parent, Path(control["bridge"]), job["binding"]["source"])
        != control
    ):
        raise ValueError("llama.cpp conversion or library changed")
    if job["batch"] != 1 or job["dtype"] != "float32":
        raise ValueError("expected a batch-one FP32 job")


def _pin(cores):
    import psutil

    process = psutil.Process()
    if cores:
        if not set(cores).issubset(process.cpu_affinity()):
            raise ValueError("requested processors unavailable")
        process.cpu_affinity(cores)
    observed = process.cpu_affinity() if hasattr(process, "cpu_affinity") else None
    if cores and sorted(observed) != sorted(cores):
        raise ValueError("affinity mismatch")
    return observed


def _run_arm(folder, name, src, cores):
    import aether

    if Path(aether.__file__).resolve().parent != src / "aether":
        raise RuntimeError(f"unexpected runtime {aether.__file__}")
    observed = _pin(cores)
    save(folder / "source.json", {"affinity": observed, "tree": tree_id(src / "aether", "*.py")})
    _worker(folder, name)


def _job(path, rounds, cores):
    original = path / "job.json"
    job = data(original)
    _validate(job)
    versions = {k: importlib.metadata.version(k) for k in ("torch", "transformers", "numpy")}
    if job["versions"] != versions:
        raise ValueError("framework versions differ from the source job")
    if cores and (len(set(cores)) != job["threads"] or len(set(cores)) != len(cores)):
        raise ValueError("CPU mask and worker thread budget disagree")
    for unused in ("graphs", "reverse", "inductor_cache_specified"):
        job.pop(unused, None)
    return dict(
        job,
        rounds=rounds,
        original_job=digest(original),
        git=revision(),
        runtime_sha256=tree_id(ROOT / "src/aether", "*.py"),
        benchmark_sha256=tree_id(ROOT / "benchmark", "*.py"),
        runner_sha256=digest(Path(__file__)),
        host=platform.platform(),
        python=platform.python_version(),
        decode_calibration_env=os.getenv("AETHER_DECODE_CALIBRATION"),
    )


def _pairs(left, right, rounds, seed):
    """Randomize the first order of each pair of rounds, then reverse it."""
    rng = random.Random(seed)
    for i in range(rounds):
        if i % 2 == 0:
            order = rng.sample([left, right], 2)
        else:
            order.reverse()
        yield tuple(order)


def _serve(job, arm, out, channel):
    """Keep independent OpenMP runtimes in different processes. Time only generation."""
    with channel:
        try:
            os.environ.update(
                AETHER_TORCH_DTYPE="float32",
                AETHER_CACHE_DIR=str(out / "cache" / arm),
                OPENBLAS_NUM_THREADS=str(job["threads"]),
                OMP_NUM_THREADS=str(job["threads"]),
                MKL_NUM_THREADS=str(job["threads"]),
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
            )
            _pin(job["affinity"] or [])
            src = Path(job["baseline_src"]) if arm.startswith("before-") else ROOT / "src"
            sys.path.insert(0, str(src))
            import aether

            if Path(aether.__file__).resolve().parent != src / "aether":
                raise RuntimeError("worker imported unexpected source")
            if tree_id(src / "aether", "*.py") != job["executor_trees"][arm]:
                raise ValueError("source changed before load")
            rec = {"engine": arm.removeprefix("before-")}
            engine = _adapter(job, rec)
            channel.send(rec["backend"])
            while True:
                request = channel.recv()
                if request == "stop":
                    return
                if request == "capture":
                    capture(engine, job["prompt"], job["labels"], out / arm / "traces")
                    if arm.endswith("_packed"):
                        rec["backend"]["packed"] = engine.packed_report()
                    channel.send(rec["backend"])
                    continue
                if request != "generate":
                    raise ValueError("unknown request")
                start = time.perf_counter_ns()
                ids = engine.generate(job["prompt"], len(job["labels"]), 1)[0]
                elapsed = time.perf_counter_ns() - start
                channel.send({"ms": elapsed / 1e6, "ids": ids})
        except EOFError:
            return
        except Exception:
            channel.send({"error": traceback.format_exc()})
            raise


@contextmanager
def _resident(job, arm, out):
    ctx = multiprocessing.get_context("spawn")
    channel, child = ctx.Pipe()
    proc = ctx.Process(target=_serve, args=(job, arm, out, child))
    proc.start()
    child.close()

    def call(request=None):
        if request is not None:
            channel.send(request)
        if not channel.poll(300):
            raise TimeoutError(f"{arm} worker timed out")
        reply = channel.recv()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply

    try:
        yield call
    finally:
        if proc.is_alive():
            with suppress(OSError):
                channel.send("stop")
        channel.close()
        proc.join(10)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if proc.exitcode:
        raise RuntimeError(f"{arm} worker exited with {proc.exitcode}")


def interleave(path, out, name, rounds, seed, cores, settle_ms=0, baseline=None):
    """Time two resident adapters on alternating requests. No per-arm RSS claims."""
    job = _job(path, rounds, cores)
    reference = path / "manual" / "traces"
    expected = data(reference / "ids.json")
    if expected["prompt"] != job["prompt"] or expected["labels"] != job["labels"]:
        raise ValueError("reference histories changed")
    if len(expected["ids"]) != len(job["labels"]) or not expected["raw"]:
        raise ValueError("incomplete control")
    control = f"before-{name}" if baseline else "llama_cpp"
    sources = {name: ROOT / "src", control: baseline or ROOT / "src"}
    trees = {key: tree_id(src / "aether", "*.py") for key, src in sources.items()}
    if baseline:
        job["baseline_src"] = str(baseline)
    out.mkdir(parents=True, exist_ok=False)
    job.update(
        order=[name, control],
        executor_trees=trees,
        affinity=_pin(cores),
        replay_seed=seed,
        settle_ms=settle_ms,
        reference_sha256=tree_id(reference),
    )
    save(out / "job.json", job)
    report = {"status": "incomplete", "backends": {}, "samples": []}
    save(out / "results.json", report)
    try:
        with ExitStack() as stack:
            engines = {}
            for arm in job["order"]:
                engines[arm] = stack.enter_context(_resident(job, arm, out))
                report["backends"][arm] = engines[arm]()
            for i, order in enumerate(_pairs(name, control, rounds + 4, seed)):
                for arm in order:
                    # Other OpenMP pools can keep spinning after the previous
                    # request. Keep any cooldown outside both worker timers.
                    if settle_ms:
                        time.sleep(settle_ms / 1000)
                    reply = engines[arm]("generate")
                    report["samples"].append(dict(iteration=i - 4, engine=arm, **reply))
                    if reply["ids"] != expected["ids"]:
                        raise ValueError(f"{arm} generated different IDs in round {i}")
            for arm in engines:
                report["backends"][arm] = engines[arm]("capture")
                if data(out / arm / "traces/ids.json")["ids"] != expected["ids"]:
                    raise ValueError(f"{arm} capture and timed IDs differ")
        if baseline:
            report["bitwise_replay"] = _compare_bits(
                out / control / "traces", out / name / "traces", len(job["labels"])
            )
            if not all(report["bitwise_replay"].values()):
                raise ValueError("revision changed FP32 logits")
        medians = {}
        for arm in engines:
            if arm.endswith("_packed") and not report["backends"][arm]["packed"]["gemv_calls"]:
                raise ValueError("packed kernel never executed")
            traces = out / arm / "traces"
            quality = compare(reference, traces)
            save(out / arm / "quality.json", quality)
            if not quality["passed"] or not quality["full_logits_available"]:
                raise ValueError(f"{arm} failed numerical qualification")
            times = [
                x["ms"] for x in report["samples"] if x["iteration"] >= 0 and x["engine"] == arm
            ]
            medians[arm] = len(job["labels"]) * 1000 / statistics.median(times)
        _validate(job)
        if job["reference_sha256"] != tree_id(reference) or any(
            tree_id(src / "aether", "*.py") != trees[key] for key, src in sources.items()
        ):
            raise ValueError("reference or runtime changed during run")
        report.update(status="passed", median_tps=medians)
        print(path.name, medians, flush=True)
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        save(out / "results.json", report)


def _compare_bits(old, new, count):
    """All raw FP32 rows, including full-prefix and forced histories."""
    rows = {}
    for tag in ("free", "teacher", "fresh"):
        for i in range(count):
            name = f"{tag}{i}.npy"
            rows[name] = digest(old / name) == digest(new / name)
    return rows


def replay(path, out, baseline, engines, rounds, blocks, seed, cores):
    """Compare fresh processes in reversed blocks and qualify raw FP32 trajectories."""
    job = _job(path, rounds, cores)
    arms = [(label, name) for name in engines for label in ("before", "after")]
    arms += [("control", "llama_cpp"), ("reference", "manual")]
    random.Random(seed).shuffle(arms)
    sources = {"before": baseline, "after": ROOT / "src"}
    trees = {key: tree_id(src / "aether", "*.py") for key, src in sources.items()}
    results = []
    out.mkdir(parents=True, exist_ok=False)
    for block in range(blocks):
        folder = out / str(block)
        order = arms if block % 2 == 0 else arms[::-1]
        spec = dict(job, order=order, executor_trees=trees, replay_seed=seed, block=block)
        save(folder / "job.json", spec)
        records = {}
        for side, name in order:
            label = f"{side}-{name}"
            dest = folder / label
            dest.mkdir()
            src = sources.get(side, ROOT / "src")
            env = dict(
                os.environ,
                PYTHONPATH=os.pathsep.join([str(src), str(ROOT), os.environ.get("PYTHONPATH", "")]),
                OMP_NUM_THREADS=str(job["threads"]),
                OPENBLAS_NUM_THREADS=str(job["threads"]),
                MKL_NUM_THREADS=str(job["threads"]),
                AETHER_TORCH_DTYPE="float32",
                HF_HUB_OFFLINE="1",
                TRANSFORMERS_OFFLINE="1",
                AETHER_CACHE_DIR=str(out / "cache" / side),
            )
            command = [
                sys.executable,
                "-B",
                "-m",
                "tools.compare_cpu_revisions",
                "--worker",
                str(dest),
                name,
                str(src),
                ",".join(map(str, cores)),
            ]
            with (dest / "worker.log").open("x", encoding="utf8") as log:
                try:
                    code = subprocess.call(
                        command, cwd=ROOT, env=env, stdout=log, stderr=log, timeout=900
                    )
                except subprocess.TimeoutExpired:
                    code = None
            receipt = dest / "record.json"
            row = data(receipt) if receipt.is_file() else {"status": "incomplete"}
            if code is None:
                row.update(status="incomplete", reason="worker exceeded 900 s")
            elif code or row["status"] != "measured":
                row.update(status="failed", exit_code=code)
            else:
                actual = data(dest / "source.json")
                if actual["tree"] != trees.get(side, trees["after"]):
                    raise ValueError("worker loaded a different source tree")
            records[label] = row
            print(path.name, block, label, row["status"], row.get("median_tps"), flush=True)
        reference_ready = records["reference-manual"]["status"] == "measured"
        for label, row in records.items():
            if row["status"] != "measured":
                continue
            if not reference_ready:
                row.update(status="incomplete", reason="manual control unavailable")
                continue
            try:
                traces = folder / label / "traces"
                quality = compare(folder / "reference-manual/traces", traces)
                save(folder / label / "quality.json", quality)
                row["status"] = (
                    "passed" if quality["passed"] and quality["full_logits_available"] else "failed"
                )
                if label.startswith("after-"):
                    identical = _compare_bits(
                        folder / ("before-" + row["engine"]) / "traces", traces, len(job["labels"])
                    )
                    row["bitwise_replay"] = identical
                    if not all(identical.values()):
                        row["status"] = "failed"
            except (OSError, ValueError, KeyError) as exc:
                row.update(status="incomplete", reason=str(exc))
        _validate(job)
        if any(tree_id(src / "aether", "*.py") != trees[key] for key, src in sources.items()):
            raise ValueError("source changed during benchmark")
        results.append(records)
        save(out / "results.json", results)
    return all(row["status"] == "passed" for block in results for row in block.values())


def main():
    """Run a comparison, or a single worker when launched by the controller."""
    if sys.argv[1:2] == ["--worker"]:
        folder, engine, source, processors = sys.argv[2:]
        _run_arm(Path(folder), engine, Path(source), [int(c) for c in processors.split(",") if c])
        return 0
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path, help="trusted trained_cpu directory with job.json")
    parser.add_argument("--baseline-src", type=Path)
    parser.add_argument(
        "--interleave",
        choices=["native", "native_packed", "torch_cpu", "torch_packed"],
        help="alternate this executor with the baseline source if supplied, otherwise llama.cpp",
    )
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument(
        "--settle-ms", type=int, default=0, help="idle time before each interleaved request"
    )
    parser.add_argument("--blocks", type=int, default=2)
    parser.add_argument("--seed", type=int, default=2174)
    parser.add_argument("--cores", nargs="+", type=int, default=[])
    parser.add_argument(
        "--engines",
        nargs="+",
        default=["torch_cpu", "torch_packed", "native_packed"],
        choices=["native", "native_packed", "torch_cpu", "torch_packed"],
    )
    args = parser.parse_args()
    if not args.baseline_src and not args.interleave:
        parser.error("provide --baseline-src or --interleave")
    if args.rounds < 10 or args.blocks < 1 or len(set(args.engines)) != len(args.engines):
        parser.error("use unique engines, at least ten rounds and at least one block")
    if args.settle_ms < 0 or (args.settle_ms and not args.interleave):
        parser.error("--settle-ms requires --interleave and a nonnegative duration")
    if args.interleave:
        if args.rounds % 2:
            parser.error("use an even number of rounds for balanced comparisons")
        interleave(
            args.job.resolve(),
            args.out.resolve(),
            args.interleave,
            args.rounds,
            args.seed,
            args.cores,
            args.settle_ms,
            args.baseline_src.resolve() if args.baseline_src else None,
        )
        return 0
    ok = replay(
        args.job.resolve(),
        args.out.resolve(),
        args.baseline_src.resolve(),
        args.engines,
        args.rounds,
        args.blocks,
        args.seed,
        args.cores,
    )
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
