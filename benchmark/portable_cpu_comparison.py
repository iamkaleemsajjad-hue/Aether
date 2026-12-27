"""Paired CPU replay for local fixtures. Use one fresh process per model.

Run on the files created by benchmark.paired_runtime prepare. The optional
before directory is a trusted local src snapshot. Only its torch_engine.py is
imported into this process, so the ablation holds all dependencies constant.
These workloads are execution diagnostics on random weights.
"""

from __future__ import annotations

import argparse
import importlib.util
import os
import platform
import random
import statistics
import sys
import time
import traceback
from pathlib import Path

from .paired_runtime import tree_id
from .research_t4.protocol import data, digest, revision, save

WORKLOADS = ((1, 8, 8), (1, 96, 32), (4, 32, 16))


def previous_engine(source: Path):
    """Load a trusted earlier executor against the current shared definitions."""
    path = source / "aether/runtime/torch_engine.py"
    name = "aether.runtime._comparison_baseline"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ValueError(f"cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module.TorchAEGEngine


def measure(functions, rounds, seed, row, compilation=None):
    """Pair timings with a randomized order and its reversal. Keep all IDs."""
    rng = random.Random(seed)
    row["order"] = []
    trials = row["trials"] = {}
    for name, generate in functions.items():
        trial = trials[name] = {"ms": []}
        start = time.perf_counter()
        ids = generate()
        trial["first_ms"] = (time.perf_counter() - start) * 1e3
        trial["ids"] = ids
        second = generate()
        trial["stable"] = second == ids
        if not trial["stable"]:
            trial["differences"] = {"warmup": second}
    if compilation is not None:
        row["warmed_compilation"] = compilation()
    order = list(functions)
    for block in range(rounds):
        if block % 2 == 0:
            rng.shuffle(order)
        else:
            order.reverse()
        row["order"].append(order.copy())
        for name in order:
            trial = trials[name]
            start = time.perf_counter_ns()
            result = functions[name]()
            trial["ms"].append((time.perf_counter_ns() - start) / 1e6)
            if result != trial["ids"]:
                trial["stable"] = False
                trial.setdefault("differences", {})[str(block)] = result
    expected = trials["manual"]["ids"]
    for trial in trials.values():
        times = trial["ms"]
        trial.update(
            median_ms=statistics.median(times),
            mean_ms=statistics.mean(times),
            sd_ms=statistics.stdev(times),
            ids_match=trial["ids"] == expected,
        )
    row["same_tokens"] = all(x["stable"] and x["ids_match"] for x in trials.values())
    if compilation is not None:
        row["compilation"] = status = compilation()
        if status["graphs"] < 1 or status["breaks"] or not status["calls"]:
            raise RuntimeError("missing or incomplete Inductor capture")
        if status["graphs"] != row["warmed_compilation"]["graphs"]:
            raise RuntimeError("Inductor recompiled during the timed requests")


def generation_calls(manual, compiled, runtime, prompt, output, batch):
    """Bind the same prompt and stopping policy for every engine in a block."""
    return {
        "manual": lambda: manual.generate(prompt, output, batch),
        **(
            {"inductor": lambda: compiled.generate(prompt, output, batch)}
            if compiled is not None else {}
        ),
        **{
            name: lambda engine=engine: engine.generate_batch(
                [prompt] * batch, max_tokens=output, temperature=0.0, eos_token_id=None
            )
            for name, engine in runtime.items()
        },
    }


def run(args, report):
    """Measure each shape and save the warmed compiler counters with its samples."""
    import aether
    import torch
    import transformers
    from aether.runtime.aeg_loader import load_engine_from_path
    from aether.runtime.torch_engine import TorchAEGEngine

    from .research_t4.adapters import HF, dynamic_cache_reason

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(0)
    folder = args.fixtures / args.family
    meta = data(args.fixtures / "fixtures.json")["families"][args.family]
    src, path = folder / "src", folder / "model.aeg"
    if tree_id(path) != meta["artifact_sha256"] or meta["source_hashes"] != {
        p.name: digest(p) for p in src.iterdir() if p.is_file()
    }:
        raise ValueError("fixture or artifact digest mismatch")
    report.update(
        fixture=meta,
        family=args.family,
        torch=torch.__version__,
        transformers=transformers.__version__,
        cpu=platform.processor(),
        python=platform.python_version(),
        threads=torch.get_num_threads(),
        runtime=tree_id(Path(aether.__file__).parent, "*.py"),
        script_sha256=digest(Path(__file__)),
        revision=revision(),
        calibration=os.environ.get("AETHER_DECODE_CALIBRATION"),
        precision="FP32",
        device="cpu",
        settings="fixed greedy, EOS disabled, empty logical KV at request start, fresh Aether KV",
        rounds=args.rounds,
        seed=0,
        rows=[],
    )
    manual = HF(src, "cpu", variant="manual")
    reason = dynamic_cache_reason(manual.model.config)
    report["dynamic_cache_reason"] = reason
    compiled = None
    if args.control != "manual":
        if args.capture_dynamic_ops:
            from torch._dynamo import config as dynamo_config

            dynamo_config.capture_dynamic_output_shape_ops = True
        capacity = None if reason or args.control == "dynamic" else 128
        compiled = HF(src, "cpu", variant="inductor", static_capacity=capacity)
    report.update(
        manual=manual.metadata(),
        inductor=compiled.metadata() if compiled is not None else None,
    )
    engines = {"aether": TorchAEGEngine}
    if args.before:
        engines["before"] = previous_engine(args.before)
        report["before_source"] = digest(args.before / "aether/runtime/torch_engine.py")
    runtime = {
        name: cls(load_engine_from_path(path, allow_uncertified=True), "cpu")
        for name, cls in engines.items()
    }
    if any(e.compute_dtype != torch.float32 or e.device.type != "cpu" for e in runtime.values()):
        raise ValueError("comparison requires CPU FP32")
    with torch.inference_mode():
        for batch, length, output in WORKLOADS:
            prompt = list(range(1, length + 1))
            row = dict(batch=batch, prompt=prompt, output=output)
            report["rows"].append(row)
            functions = generation_calls(manual, compiled, runtime, prompt, output, batch)
            measure(functions, args.rounds, 0, row, compiled.compilation if compiled else None)
            if any(
                len(t["ids"]) != batch or any(len(ids) != output for ids in t["ids"])
                for t in row["trials"].values()
            ):
                raise ValueError("wrong generation shape")
            row["projection"] = {name: e.projection_report() for name, e in runtime.items()}
            save(args.out, report)
    report["status"] = (
        "matched_ids" if all(r["same_tokens"] for r in report["rows"]) else "diverged"
    )


def main():
    """Run one family in a fresh process without overwriting an existing record."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("family")
    parser.add_argument("out", type=Path)
    parser.add_argument("--before", type=Path)
    parser.add_argument("--rounds", type=int, default=16)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument(
        "--control", choices=("auto", "dynamic", "manual"), default="auto",
        help="Use the standard comparison, a separate dynamic forward trial, or manual only",
    )
    parser.add_argument(
        "--capture-dynamic-ops", action="store_true",
        help="Allow data-dependent output sizes in a separate full-graph Inductor trial",
    )
    args = parser.parse_args()
    if args.control == "manual" and args.capture_dynamic_ops:
        parser.error("dynamic capture requires an Inductor control")
    if args.rounds < 2 or args.rounds % 2 or args.threads < 1:
        parser.error("use a positive even number of rounds and at least one thread")
    if args.out.exists():
        raise FileExistsError(args.out)
    report = {
        "status": "started",
        "scope": "random local fixtures, warm CPU requests",
        "control": args.control,
        "capture_dynamic_ops": args.capture_dynamic_ops,
    }
    save(args.out, report)
    try:
        run(args, report)
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        save(args.out, report)


if __name__ == "__main__":
    main()
