"""Time an admitted FP32 decoder and its source in separate CPU processes.

Use a local SafeTensors source, the corresponding AEG and a JSON object with
prompt and labels arrays of original token IDs. Only dense causal decoders
using CPUExecutionEngine qualify here. Inductor compiles static-cache decode.
Use --transformers and --llama-dir with --llama-bridge for all six engines.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
import platform
import random
import statistics
import subprocess
import sys
import time
import traceback
from pathlib import Path

from .paired_runtime import tree_id
from .research_t4.protocol import ROOT, data, digest, revision, save

ENGINES = ("manual", "native", "torch_cpu", "inductor")
OPTIONAL_ENGINES = (
    "llama_cpp",
    "transformers",
    "onnxruntime",
    "openvino",
    "torch_packed",
    "native_packed",
)


def _inputs(source: Path, artifact: Path, workload: dict) -> dict:
    import aether
    from aether.compiler.numerical_admission import source_binding
    from aether.core.aeg_format import AEGPackage
    from aether.core.quality_gate import read_gate

    if not Path(aether.__file__).resolve().is_relative_to(ROOT / "src"):
        raise RuntimeError("install Aether from this checkout")
    package = AEGPackage(artifact).load()
    package.verify_integrity()
    gate = read_gate(package)
    if not gate or gate["reference"].get("task") != "causal":
        raise ValueError("an admitted causal checkpoint is required")
    binding = source_binding(source)
    if binding != gate["source"]:
        raise ValueError("source differs from the admitted checkpoint")
    files = {k: v["sha256"].removeprefix("sha256:") for k, v in binding["files"].items()}
    if workload.get("files", files) != files:
        raise ValueError("recorded workload and checkpoint hashes differ")
    if files["tokenizer.json"] != digest(artifact / "tokenizer/tokenizer.json"):
        raise ValueError("tokenizer differs from the source")
    index = data(artifact / "weights/quantized/weight_index.json")
    if {w["precision"] for w in index["tensors"]} != {"FP32"}:
        raise ValueError("expected FP32 AEG weights")
    vocab = package.manifest.architecture.vocab_size
    for name, minimum in (("prompt", 1), ("labels", 2)):
        ids = workload[name]
        if (
            not isinstance(ids, list)
            or len(ids) < minimum
            or any(type(t) is not int or not 0 <= t < vocab for t in ids)
        ):
            raise ValueError(f"invalid {name} token IDs")
    return {"source": binding["digest"], "manifest": digest(artifact / "manifest.json")}


def _memory() -> dict:
    import psutil

    mem = psutil.Process().memory_info()
    peak = getattr(mem, "peak_wset", None)
    if sys.platform.startswith("linux"):
        import resource

        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    return {
        "rss": mem.rss,
        "peak_rss": peak,
        "private_commit": getattr(mem, "private", None),
        "available": psutil.virtual_memory().available,
    }


def _step_profile(engine, prompt, expected, rounds):
    """Separate pass through the common CPU step API, including host logits and argmax."""
    import numpy as np

    runs = []
    for _ in range(rounds):
        cache, ids, times = None, [], []
        for index in range(len(expected)):
            start = time.perf_counter_ns()
            logits, cache = engine.step(prompt if not index else ids[-1:], cache)
            ids.append(int(np.argmax(logits)))
            times.append((time.perf_counter_ns() - start) / 1e6)
            if not np.isfinite(logits).all():
                raise ValueError("nonfinite incremental logits")
        runs.append({"step_ms": times, "ids_equal": ids == expected})
    first = [row["step_ms"][0] for row in runs]
    rest = [row["step_ms"][1:] for row in runs]
    return {
        "runs": runs,
        "passed": all(row["ids_equal"] for row in runs),
        "first_ms": _distribution(first),
        "input_tps": _distribution([1000 * len(prompt) / t for t in first]),
        "decode_tps": _distribution([1000 * len(r) / sum(r) for r in rest]) if rest[0] else None,
        "inter_token_ms": _distribution([x for r in rest for x in r]) if rest[0] else None,
    }


def _distribution(values: list[float]) -> dict:
    """Untrimmed observations with a nearest-rank p95."""
    return {
        "n": len(values),
        "median": statistics.median(values),
        "mean": statistics.mean(values),
        "sd": statistics.stdev(values) if len(values) > 1 else None,
        "p95": sorted(values)[math.ceil(len(values) * 0.95) - 1],
    }


def _adapter(job: dict, row: dict):
    import numpy as np

    np.random.seed(job["seed"])
    name = row["engine"]
    if name in ("onnxruntime", "openvino"):
        from .graph_cpu import GraphCPU

        adapter = GraphCPU(job, name)
        row["backend"] = adapter.metadata
        return adapter
    if name == "llama_cpp":
        from .llama_cpu import LlamaCPU

        adapter = LlamaCPU(job)
        row["backend"] = adapter.metadata
        return adapter
    native = name in ("native", "native_packed")
    if not native:
        import torch

        torch.set_num_threads(job["threads"])
        torch.set_num_interop_threads(1)
        torch.manual_seed(job["seed"])
    if name in ("manual", "inductor", "transformers"):
        from .research_t4.adapters import HF

        capacity = len(job["prompt"]) + len(job["labels"]) if name == "inductor" else None
        adapter = HF(job["source"], "cpu", variant=name, static_capacity=capacity)
        row["backend"] = adapter.metadata()
        if row["backend"]["precision"] != "float32":
            raise ValueError("reference precision mismatch")
        return adapter

    from aether.runtime.aeg_loader import load_engine_from_path
    from aether.runtime.cpu_engine import CPUExecutionEngine

    if name == "torch_packed":
        from aether.runtime.packed_decode import load_packed_decoder

        engine = load_packed_decoder(Path(job["artifact"]))
        if engine is None:
            raise ValueError("no admitted lossless packed CPU projections")
        row["backend"] = {
            "executor": type(engine).__name__,
            "packed": engine._packed_decode.report(),
        }
    else:
        host = load_engine_from_path(Path(job["artifact"]), prepare_native_kernels=native)
        if type(host) is not CPUExecutionEngine:
            raise ValueError(f"unsupported executor for this comparison: {type(host).__name__}")
        row["backend"] = {"native_kernels": host.kernels.is_native, "executor": type(host).__name__}
        if native:
            engine = host
            if name == "native_packed":
                from aether.runtime.native_projection import prepare_native_head

                refusal = prepare_native_head(host)
                if refusal:
                    raise ValueError(refusal)
                row["backend"]["packed"] = engine._column_head.report()
        else:
            from aether.runtime.torch_engine import TorchAEGEngine

            engine = TorchAEGEngine(host, "cpu")
            if engine.compute_dtype != torch.float32 or engine.device.type != "cpu":
                raise ValueError("unexpected Torch execution policy")
            engine.release_host_weights()
            row["backend"]["executor"] = type(engine).__name__

    class Decoder:
        def packed_report(self):
            if native:
                return engine._column_head.report()
            return engine._packed_decode.report()

        def generate(self, prompt, count, batch):
            if native:
                if batch != 1:
                    raise ValueError("the native CPU comparison requires batch one")
                ids = engine.generate_iter(
                    np.asarray(prompt, dtype=np.int64),
                    max_tokens=count,
                    temperature=0,
                    eos_token_id=None,
                )
                return [list(map(int, ids))]
            return engine.generate_batch(
                [prompt] * batch,
                max_tokens=count,
                temperature=0,
                top_k=0,
                top_p=1.0,
                eos_token_id=None,
            )

        def step(self, ids, cache=None):
            logits, state = engine.forward_step(np.asarray(ids, dtype=np.int64), cache)
            return np.asarray(logits).reshape(-1).copy(), state

    return Decoder()


def _steady(before: dict, after: dict) -> None:
    if (
        before["graphs"] < 1
        or before["calls"] < 1
        or before["breaks"]
        or after["breaks"]
        or before["graphs"] != after["graphs"]
        or before["calls"] != after["calls"]
    ):
        raise ValueError("missing, broken or retraced Inductor graph")


def _measure(job: dict, row: dict, folder: Path) -> None:
    from .research_t4.equivalence import capture

    prompt, labels = job["prompt"], job["labels"]
    row["initial"] = _memory()
    start = time.perf_counter()
    engine = _adapter(job, row)
    row["load_seconds"] = time.perf_counter() - start
    row["loaded"] = _memory()
    compiled = row["engine"] == "inductor"
    calls = row["calls"] = []

    def request(tag, n):
        start = time.perf_counter()
        ids = engine.generate(prompt, n, 1)[0]
        elapsed = time.perf_counter() - start
        calls.append({"tag": tag, "ms": elapsed * 1000, "ids": ids})
        if len(ids) != n or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError("invalid token sequence")
        if ids != calls[0]["ids"][:n]:
            raise ValueError("greedy IDs changed between requests")

    for phase in ("first", "warmup"):
        request(phase, len(labels))
        save(folder / "record.json", row)
    if compiled:
        row["warm_graphs"] = engine.compilation()
    for _ in range(job["rounds"]):
        request("timed", len(labels))
    if compiled:
        row["timed_graphs"] = engine.compilation()
        _steady(row["warm_graphs"], row["timed_graphs"])
    for _ in range(job["rounds"]):
        request("one", 1)
    row["after_timing"] = _memory()
    if row["engine"] in ("torch_packed", "native_packed"):
        row["backend"]["packed"] = engine.packed_report()
        if not row["backend"]["packed"]["gemv_calls"]:
            raise ValueError("no packed GEMV observed")
    times = [c["ms"] for c in calls if c["tag"] == "timed"]
    row["request_ms"] = _distribution(times)
    row["throughput"] = _distribution([1000 * len(labels) / ms for ms in times])
    row["ms_per_output"] = _distribution([ms / len(labels) for ms in times])
    row["one_request_ms"] = _distribution([c["ms"] for c in calls if c["tag"] == "one"])
    row["median_tps"] = (
        1000 * len(labels) / statistics.median(c["ms"] for c in calls if c["tag"] == "timed")
    )
    row["one_ms"] = statistics.median(c["ms"] for c in calls if c["tag"] == "one")
    save(folder / "record.json", row)
    row["step_profile"] = _step_profile(engine, prompt, calls[0]["ids"], job["rounds"])
    if compiled:
        _steady(row["timed_graphs"], engine.compilation())
    if not row["step_profile"]["passed"]:
        raise ValueError("incremental step and generation IDs differ")
    capture(engine, prompt, labels, folder / "traces")
    if data(folder / "traces/ids.json")["ids"] != calls[0]["ids"]:
        raise ValueError("instrumented and timed IDs differ")


def _worker(folder: Path, engine: str) -> None:
    row = {"engine": engine, "status": "incomplete"}
    try:
        if engine == "inductor" and os.name == "nt":
            _msvc_paths()
        _measure(data(folder.parent / "job.json"), row, folder)
        row["status"] = "measured"
    except Exception:
        row.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        save(folder / "record.json", row)


def _msvc_paths() -> None:
    """Avoid splitting unquoted paths in the Windows Inductor compiler command."""
    import ctypes
    import sysconfig

    def compact(path):
        if " " not in path:
            return path
        buf = ctypes.create_unicode_buffer(32768)
        size = ctypes.windll.kernel32.GetShortPathNameW(str(path), buf, len(buf))
        if 0 < size < len(buf) and os.path.samefile(buf.value, path):
            return buf.value
        return path

    cache = os.getenv("TORCHINDUCTOR_CACHE_DIR")
    if cache:
        Path(cache).mkdir(parents=True, exist_ok=True)
        os.environ["TORCHINDUCTOR_CACHE_DIR"] = compact(cache)
    cfg = sysconfig.get_config_vars()
    cfg["installed_base"] = compact(cfg["installed_base"])


def _qualify(out: Path, records: dict) -> None:
    from .research_t4.equivalence import compare

    for name in ("manual", *[n for n in records if n != "manual"]):
        row = records[name]
        if row["status"] != "measured":
            continue
        if name != "manual" and records["manual"]["status"] != "passed":
            row.update(status="incomplete", error="no qualified manual source")
            continue
        try:
            result = compare(out / "manual/traces", out / name / "traces")
            save(out / name / "quality.json", result)
            row["status"] = "passed" if result["passed"] else "failed"
        except Exception:
            row.update(status="failed", error=traceback.format_exc())


def main() -> int:
    """Check a trained artifact, run isolated workers and qualify each timing."""
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "artifact", "workload", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--reverse", action="store_true", help="reverse the seeded worker order")
    parser.add_argument("--transformers", action="store_true", help="also run HF generate")
    parser.add_argument("--packed", action="store_true", help="also test lossless packed CPU")
    parser.add_argument("--onnx-dir", type=Path, help="output of benchmark.graph_cpu")
    parser.add_argument(
        "--openvino", action="store_true", help="also use OpenVINO CPU on that pair"
    )
    parser.add_argument("--llama-dir", type=Path, help="output of benchmark.llama_cpu")
    parser.add_argument("--llama-bridge", type=Path, help="compiled llama_cpu_bridge library")
    args = parser.parse_args()
    if args.openvino and not args.onnx_dir:
        parser.error("--openvino requires --onnx-dir")
    if args.rounds < 3 or args.threads < 1 or not 0 <= args.seed < 2**32:
        parser.error("use at least three trials, positive threads and a uint32 seed")
    if bool(args.llama_dir) != bool(args.llama_bridge):
        parser.error("--llama-dir and --llama-bridge must be supplied together")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    workload = data(args.workload)
    workload = workload.get("workload", workload)
    evidence = _inputs(args.source, args.artifact, workload)
    order = list(ENGINES)
    graphs = None
    if args.onnx_dir:
        from .graph_cpu import binding as graph_binding

        capacity = len(workload["prompt"]) + len(workload["labels"]) - 1
        graphs = graph_binding(args.onnx_dir, evidence["manifest"], capacity)
        order.append("onnxruntime")
        if args.openvino:
            order.append("openvino")
    if args.packed:
        order.extend(("torch_packed", "native_packed"))
    llama = None
    if args.llama_dir:
        from .llama_cpu import binding

        llama = binding(args.llama_dir, args.llama_bridge, evidence["source"])
        order.append("llama_cpp")
    if args.transformers:
        order.append("transformers")
    random.Random(args.seed).shuffle(order)
    if args.reverse:
        order.reverse()
    runtime_digest = tree_id(ROOT / "src/aether", "*.py")
    runner_digest = tree_id(ROOT / "benchmark", "*.py")
    save(
        out / "job.json",
        {
            "git": revision(),
            "runtime_sha256": runtime_digest,
            "benchmark_sha256": runner_digest,
            "runner_sha256": digest(Path(__file__)),
            "host": platform.platform(),
            "python": platform.python_version(),
            "source": str(args.source.resolve()),
            "artifact": str(args.artifact.resolve()),
            "binding": evidence,
            "llama": llama,
            "graphs": graphs,
            "versions": {
                k: importlib.metadata.version(k) for k in ("torch", "transformers", "numpy")
            },
            "prompt": workload["prompt"],
            "labels": workload["labels"],
            "order": order,
            "threads": args.threads,
            "rounds": args.rounds,
            "seed": args.seed,
            "reverse": args.reverse,
            "inductor_cache_specified": bool(os.environ.get("TORCHINDUCTOR_CACHE_DIR")),
            "decode_calibration_env": os.environ.get("AETHER_DECODE_CALIBRATION"),
            "batch": 1,
            "dtype": "float32",
        },
    )
    records = {}
    for name in order:
        folder = out / name
        folder.mkdir()
        env = dict(os.environ)
        env.update(
            CUDA_VISIBLE_DEVICES="",
            AETHER_TORCH_DTYPE="float32",
            AETHER_CACHE_DIR=str(folder / "cache"),
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TOKENIZERS_PARALLELISM="false",
            OMP_NUM_THREADS=str(args.threads),
            OPENBLAS_NUM_THREADS=str(args.threads),
            MKL_NUM_THREADS=str(args.threads),
        )
        print(name, flush=True)
        with (folder / "worker.log").open("x", encoding="utf8") as log:
            code = subprocess.call(
                [sys.executable, "-m", "benchmark.trained_cpu", "_worker", str(folder), name],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        path = folder / "record.json"
        row = data(path) if path.exists() else {"status": "incomplete"}
        if code and row["status"] == "measured":
            row["status"] = "failed"
        row["returncode"] = code
        records[name] = row
        save(out / "summary.json", records)
    if _inputs(args.source, args.artifact, workload) != evidence:
        raise RuntimeError("source or admitted artifact changed during the experiment")
    if runtime_digest != tree_id(ROOT / "src/aether", "*.py") or runner_digest != tree_id(
        ROOT / "benchmark", "*.py"
    ):
        raise RuntimeError("runtime or benchmark source changed during the experiment")
    if llama and binding(args.llama_dir, args.llama_bridge, evidence["source"]) != llama:
        raise RuntimeError("llama.cpp files changed during the experiment")
    if graphs and graph_binding(args.onnx_dir, evidence["manifest"], capacity) != graphs:
        raise RuntimeError("graph files changed during the experiment")
    _qualify(out, records)
    save(out / "summary.json", records)
    for name, row in records.items():
        print(name, row["status"], round(row["median_tps"], 3) if "median_tps" in row else None)
    return int(any(row["status"] != "passed" for row in records.values()))


if __name__ == "__main__":
    if (
        len(sys.argv) == 4
        and sys.argv[1] == "_worker"
        and sys.argv[3] in ENGINES + OPTIONAL_ENGINES
    ):
        _worker(Path(sys.argv[2]), sys.argv[3])
    else:
        raise SystemExit(main())
