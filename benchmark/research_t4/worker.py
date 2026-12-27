"""A single model and engine in a fresh interpreter. Failures are evidence."""

from __future__ import annotations

import os
import random
import sys
import traceback
from pathlib import Path

from .recovery import experiment_lock, trace_digest
from .protocol import (
    BASE,
    HF_ENGINES,
    MATRIX,
    SEED,
    check_device,
    compile_fresh,
    data,
    digest,
    revision,
    save,
    snapshot,
    verify,
    verified_inference,
)


def run(job, record, commit):
    import numpy as np
    import torch

    from . import telemetry as t
    from .adapters import HF, Aether, Optimized, audit_generation
    from .equivalence import capture

    cpu = job["cpu"]
    work = Path(job["work"])
    out = Path(job["out"])
    device = "cpu" if cpu else "cuda:0"
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    if not cpu:
        record["hardware"] = check_device()
        torch.cuda.set_device(0)
        torch.cuda.synchronize()
    elif torch.cuda.is_available():
        raise RuntimeError("CPU study must not see CUDA")
    model, stage, engine = job["model"], job["stage"], job["engine"]
    source = out / "sources" / (model + ".json")
    if stage == "download":
        meta = snapshot(model, work)
        save(source, meta)
        record["revision"] = meta["revision"]
        return
    meta = data(source)
    record["revision"] = meta["revision"]
    record["source_digest"] = digest(source)
    if record["source_digest"] != job["source_digest"]:
        raise ValueError("source metadata changed after scheduling")
    src = verify(model, work, meta)
    artifact = work / "aeg" / (model + ".aeg")
    old = engine == "prior"
    ablate = engine if stage == "ablation" and engine != "aether" else None
    if engine in {"aether", "prior"} or ablate:
        import aether

        root = Path(os.environ["AETHER_EXPECTED_SRC"])
        if not Path(aether.__file__).resolve().is_relative_to(root.resolve()):
            raise RuntimeError("unexpected Aether import")
        record["aether_revision"] = BASE if old else commit
    if stage == "compile":
        artifact.parent.mkdir(parents=True, exist_ok=True)
        monitor = t.Meter()
        try:
            with monitor:
                record["compilation"] = compile_fresh(src, artifact, meta, cpu)
                record["artifact_digest"] = digest(artifact / "manifest.json")
        finally:
            record["compilation_memory"] = monitor.result
        return
    if engine not in HF_ENGINES and engine != "vllm":
        if not artifact.exists():
            raise RuntimeError("no admitted AEG for this model")
        record["artifact_digest"] = digest(artifact / "manifest.json")
        if record["artifact_digest"] != job["artifact_digest"]:
            raise ValueError("artifact changed after scheduling")
        from aether.core.aeg_format import AEGPackage
        from aether.core.quality_gate import read_gate

        package = AEGPackage(artifact).load()
        package.verify_integrity()
        if (read_gate(package) or {}).get("status") != "passed":
            raise ValueError("artifact has no passed admission")
        if digest(artifact / "tokenizer/tokenizer.json") != meta["files"]["tokenizer.json"]:
            raise RuntimeError("AEG tokenizer drift")
        del package

    def load():
        if engine in HF_ENGINES:
            return HF(src, device, variant=engine)
        if engine == "vllm":
            return Optimized(src, device)
        return Aether(artifact, device, ablate)

    meter = t.Meter()
    try:
        with meter:
            if stage == "kernel" and not cpu:
                path = out / "kernel_profiles" / f"{model}-{engine}"
                impl, record["load_profile"] = t.profile(load, path / "load.json")
            else:
                impl = load()
    finally:
        record["loading"] = meter.result
    record["engine_info"] = impl.metadata()
    if record["engine_info"]["precision"] != ("float32" if cpu else "float16"):
        raise ValueError("precision mismatch")
    if record["engine_info"]["device"] != device:
        raise RuntimeError(f"Expected {device}, got {record['engine_info']['device']}")
    save(job["record"], record)
    if record["engine_info"].get("in_process") is False:
        record["incomplete_allocator"] = True
    try:
        measure(job, record, impl, meta, out, t, capture, torch)
        if not cpu:
            record["generation_device"] = audit_generation(impl, meta["prompts"]["32"]["ids"])
            if not verified_inference(record, record["hardware"]["uuid"]):
                raise RuntimeError("Unverified GPU execution or changed device")
    finally:
        if hasattr(impl, "engine") and hasattr(impl.engine, "projection_report"):
            record["projection_strategies"] = impl.engine.projection_report()
        if engine == "inductor":
            record["compilation_graphs"] = impl.compilation()


def measure(job, record, impl, meta, out, t, capture, torch):
    model, stage, engine, cpu = job["model"], job["stage"], job["engine"], job["cpu"]

    def prompt(length):
        return meta["prompts"][str(length)]["ids"]

    if stage == "quality":
        for n, k in [(32, 8)] if cpu else [(32, 16), (256, 16), (1024, 16)]:
            capture(impl, prompt(n), meta["labels"][:k], out / "traces" / model / engine / str(n))
        record["trace_digest"] = trace_digest(out / "traces" / model / engine)
        return
    if stage == "kernel":
        path = out / "kernel_profiles" / f"{model}-{engine}"
        # Warm the exact profiled shape. A smaller prompt measures JIT and
        # calibration work inside the supposed steady-state generation range.
        record["profile_warmup"] = dict(prompt=256, output=8, batch=1)
        impl.generate(prompt(256), 8, 1)
        _, record["profile"] = t.profile(
            lambda: impl.generate(prompt(256), 8, 1), path / "generation.json", impl
        )
        if not cpu:
            try:
                # Sanitized segment/block states only, never user data or memory contents.
                snap = torch.cuda.memory_snapshot()
                save(
                    path / "segments.json",
                    [
                        {
                            k: x.get(k)
                            for k in (
                                "device",
                                "total_size",
                                "allocated_size",
                                "active_size",
                                "segment_type",
                            )
                        }
                        for x in snap
                    ],
                )
            except Exception as e:
                record["snapshot_error"] = str(e)
        record["profile_digest"] = trace_digest(path)
        return
    if stage == "warmup":
        record["calibration_ms"] = [
            t.measured(lambda: impl.generate(prompt(32), 4, 1))[0] for _ in range(3)
        ]
        return
    if stage == "ablation":
        if (engine == "split_gate" and record["engine_info"]["gates"]) or (
            engine == "split_qkv" and record["engine_info"]["qkv"]
        ):
            raise ValueError("ablation did not disable packing")
    matrix = list(MATRIX)
    if cpu:
        matrix = [(1, 32, 8)]
    if stage == "ablation":
        matrix = [(1, 256, 128), (8, 256, 128)]
    random.Random(SEED + job["block"]).shuffle(matrix)
    record["cells"] = []
    for b, p, n in matrix:
        cell = dict(
            batch=b,
            prompt=p,
            output=n,
            samples=[],
            status="running",
            process_first_request=not record["cells"],
        )
        record["cells"].append(cell)

        def timed(count=n, length=p, batch=b):
            ms, rows = t.measured(lambda: impl.generate(prompt(length), count, batch))
            if len(rows) != batch or any(len(r) != count for r in rows):
                raise ValueError("incomplete row(s)")
            return dict(ms=ms, ids=rows)

        before = getattr(getattr(impl, "engine", None), "grouped_calls", 0)
        try:
            if stage == "memory":
                with t.Meter() as cold:
                    cell["cold_shape"] = timed()
                cell["cold_memory"] = cold.result
            else:
                cell["cold_shape"] = timed()
            cell["warmups"] = [timed() for _ in range(1 if cpu else 3)]
            if stage == "memory":
                with t.Meter() as meter:
                    cell["probe"] = timed()
                cell["memory"] = meter.result
                cell["phases"] = t.phase_memory(impl, prompt(p), n, b)
            else:
                graphs = impl.compilation()["graphs"] if engine == "inductor" else None
                if engine == "fused_rotary":
                    rotary_before = impl.engine.rotary_calls
                    layouts = len(impl.engine.rotary_layouts)
                for _ in range(3 if cpu else 10):
                    cell["samples"].append(timed())
                if engine == "fused_rotary":
                    cell["rotary_calls"] = impl.engine.rotary_calls - rotary_before
                    cell["rotary_layouts_checked"] = layouts
                    if not layouts or not cell["rotary_calls"]:
                        raise RuntimeError("Timed generation did not execute fused rotary")
                    if len(impl.engine.rotary_layouts) != layouts:
                        raise RuntimeError("New rotary layout check during warm measurements")
                if graphs is not None and impl.compilation()["graphs"] != graphs:
                    raise ValueError("Inductor compilation occurred during warm timings")
                cell["one_token"] = [timed(1) for _ in range(3 if cpu else 5)]
                # Distinct synchronized probes, not streamed wall-clock milestones.
                if hasattr(impl, "step") and b == 1:
                    pre, (_, cache) = t.measured(lambda length=p: impl.step(prompt(length)))
                    cell["prefill_with_host_logits_ms"] = pre
                    steps = []
                    for token in cell["samples"][0]["ids"][0][:-1]:
                        step, (_, cache) = t.measured(
                            lambda token=token, state=cache: impl.step([token], state)
                        )
                        steps.append(step)
                    cell["cached_step_with_host_logits_ms"] = steps
                    del cache
                if cpu or stage == "ablation":
                    with t.Meter() as meter:
                        cell["probe"] = timed()
                    cell["memory"] = meter.result
                    if cpu:
                        cell["phases"] = t.phase_memory(impl, prompt(p), n, b)
            if hasattr(impl, "engine") and hasattr(impl.engine, "projection_report"):
                report = impl.engine.projection_report()
                cell["active_projections"] = report.get("per_shape", {})
            if engine == "grouped_decode":
                cell["grouped_calls"] = impl.engine.grouped_calls - before
                if impl.engine.num_heads > impl.engine.num_kv_heads and not cell["grouped_calls"]:
                    raise RuntimeError("grouped decode did not execute")
            cell["status"] = "ok"
        except KeyboardInterrupt:
            cell.update(status="interrupted", error=traceback.format_exc())
            raise
        except Exception:
            cell.update(status="failed", error=traceback.format_exc())
        save(job["record"], record)
    if any(c["status"] != "ok" for c in record["cells"]):
        raise RuntimeError("incomplete cells")
    if stage == "ablation":
        from .equivalence import compare

        # All intervention probes follow the timed requests in this process.
        dest = out / "ablation_traces" / model / engine
        capture(impl, prompt(256), meta["labels"][:16], dest)
        oracle = out / "traces" / model / "transformers" / "256"
        record["ablation_quality"] = compare(oracle, dest)
        record["oracle_trace_digest"] = trace_digest(oracle)
        record["trace_digest"] = trace_digest(dest)


def main():
    job = data(sys.argv[1])
    with experiment_lock(Path(job["out"]), worker=True):
        if job != data(sys.argv[1]) or job.get("attempt", "") != os.environ.get(
            "AETHER_ATTEMPT", ""
        ):
            raise RuntimeError("worker superseded before launch")
        run_job(job)


def run_job(job):
    commit = revision()
    record = {**job, "commit": commit, "status": "running", "pid": os.getpid()}
    save(job["record"], record)
    try:
        if commit != job["commit"]:
            raise RuntimeError("source drift")
        run(job, record, commit)
        if job["engine"] == "inductor":
            info = record.get("compilation_graphs", {})
            if not info.get("graphs") or info.get("breaks") or not info.get("calls"):
                raise RuntimeError("no verified full-graph Inductor execution")
        record["status"] = "ok"
    except KeyboardInterrupt:
        record.update(status="interrupted", error=traceback.format_exc())
        raise
    except Exception as e:
        record.update(status="failed", error=traceback.format_exc())
        if (
            job["engine"] == "vllm"
            and "architectures" in str(e).lower()
            and "not supported" in str(e).lower()
        ):
            record["status"] = "unsupported"
        if getattr(e, "details", None):
            record["details"] = str(e.details)
        raise
    finally:
        save(job["record"], record)


if __name__ == "__main__":
    main()
