"""Single-writer experiments and opt-in, whole-worker retries."""

from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
from contextlib import contextmanager
from pathlib import Path
from uuid import uuid4

from .protocol import MATRIX, data, digest, rotary_executed, save, verified_inference


@contextmanager
def experiment_lock(out, *, worker=False):
    """An orphaned worker must finish before another controller can resume."""
    name = ".worker.lock" if worker else ".writer.lock"
    out = out.resolve()
    with (out.parent / ("." + out.name + name)).open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt

            def lock():
                return msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)

            def release():
                return msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            def lock():
                return fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)

            def release():
                return fcntl.flock(stream, fcntl.LOCK_UN)

        try:
            lock()
        except OSError as exc:
            raise RuntimeError("another experiment writer is active") from exc
        try:
            if not worker:
                # Check for an orphan before touching any record or cache.
                with experiment_lock(out, worker=True):
                    pass
            yield
        finally:
            release()


def trace_digest(root):
    """Bind comparisons to the exact ID and logit captures used for this attempt."""
    h = hashlib.sha256()
    found = False
    for path in sorted(root.rglob("*")):
        if path.is_file():
            found = True
            h.update(path.relative_to(root).as_posix().encode() + b"\0")
            h.update(bytes.fromhex(digest(path)))
    return h.hexdigest() if found else None


def validate_sample(sample, b, n):
    """Require a positive duration and the exact requested ID matrix."""
    if not (
        type(sample["ms"]) in (int, float)
        and math.isfinite(sample["ms"])
        and sample["ms"] > 0
        and len(sample["ids"]) == b
        and all(
            len(row) == n and all(type(i) is int and i >= 0 for i in row) for row in sample["ids"]
        )
    ):
        raise ValueError("invalid IDs, row count, timing or generation length")


def validate_timing_cell(cell, batch, output, *, cpu):
    """Apply the same timing contract to candidates, controls and resumed workers."""
    if len(cell["samples"]) != (3 if cpu else 10):
        raise ValueError("wrong repeat count")
    if len(cell["one_token"]) != (3 if cpu else 5) or len(cell["warmups"]) != (1 if cpu else 3):
        raise ValueError("missing first-token or warmup observations")
    for sample in (cell["cold_shape"], *cell["warmups"], *cell["samples"]):
        validate_sample(sample, batch, output)
    for sample in cell["one_token"]:
        validate_sample(sample, batch, 1)


def memory_counters_present(cell):
    """Require both CUDA meters and a separate phase or whole-request observation."""
    for field in ("memory", "cold_memory"):
        meter = cell.get(field, {})
        after = meter.get("after", {})
        peak, reserved = after.get("peak_allocated"), after.get("peak_reserved")
        values = (peak, reserved, meter.get("peak_rss"), meter.get("tree_rss_upper"))
        if not all(type(x) is int and x > 0 for x in values) or reserved < peak:
            return False
    phases = cell.get("phases", {})
    # Engines without a Python forward boundary report the complete request.
    keys = ("whole_request",) if "whole_request" in phases else ("prefill", "decode")
    return all(phases.get(key, {}).get("rss", 0) > 0 for key in keys)


def ablation_traces_match(record, out):
    """Bind the intervention to both sides of its numerical comparison."""
    model = record["model"]
    candidate = out / "ablation_traces" / model / record["engine"]
    oracle = out / "traces" / model / "transformers" / "256"
    return bool(
        record.get("trace_digest")
        and record.get("oracle_trace_digest")
        and record["trace_digest"] == trace_digest(candidate)
        and record["oracle_trace_digest"] == trace_digest(oracle)
    )


def complete(record, out):
    """Check the planned workload, not just a successful process exit."""
    stage, model, engine = (record[k] for k in ("stage", "model", "engine"))
    cpu = record["cpu"]
    if stage == "quality":
        root = out / "traces" / model / engine
        for size in [32] if cpu else [32, 256, 1024]:
            base = root / str(size)
            info = data(base / "ids.json")
            if len(info["ids"]) != (8 if cpu else 16):
                return False
            for index in range(len(info["ids"])):
                for field in ("teacher", "free", "fresh"):
                    if not (base / f"{field}{index}.npy").is_file():
                        return False
        return record.get("trace_digest") == trace_digest(root)
    if stage == "kernel":
        root = out / "kernel_profiles" / f"{model}-{engine}"
        return record.get("profile_digest") == trace_digest(root) and all(
            record.get(key) and (root / filename).is_file()
            for key, filename in (
                [("profile", "generation.json.gz")]
                + ([] if cpu else [("load_profile", "load.json.gz")])
            )
        )
    if stage == "warmup":
        times = record.get("calibration_ms", [])
        return len(times) == 3 and all(math.isfinite(ms) and ms > 0 for ms in times)
    grid = [(1, 32, 8)] if cpu else MATRIX
    if stage == "ablation":
        grid = [(1, 256, 128), (8, 256, 128)]
    cells = record.get("cells", [])
    if sorted((c["batch"], c["prompt"], c["output"]) for c in cells) != sorted(grid):
        return False
    for c in cells:
        if c.get("status") != "ok" or len(c.get("warmups", [])) != (1 if cpu else 3):
            return False
        if stage == "ablation" and record["engine"] == "fused_rotary" and not rotary_executed(c):
            return False
        b, n = c["batch"], c["output"]
        if stage in ("memory", "ablation") or cpu:
            validate_sample(c["probe"], b, n)
        if stage == "memory":
            for sample in (c["cold_shape"], *c["warmups"]):
                validate_sample(sample, b, n)
            if not memory_counters_present(c):
                return False
        else:
            validate_timing_cell(c, b, n, cpu=cpu)
    if stage == "ablation":
        return bool(
            record.get("ablation_quality")
            and ablation_traces_match(record, out)
            and all(c.get("memory") and c.get("probe") for c in cells)
        )
    return True


def prepare(job, *, resume=False, retry_failed=False):
    """Return a reusable record, or archive all previous outputs before rerunning."""
    result, out = Path(job["record"]), Path(job["out"])
    name = result.stem
    config = out / "jobs" / result.name
    paths = [config, result, out / "benchmark_logs" / f"{name}.txt"]
    paths.extend(p.with_suffix(".json.tmp") for p in (config, result))
    if job["stage"] == "quality":
        paths.append(out / "traces" / job["model"] / job["engine"])
    if job["stage"] == "ablation":
        paths.append(out / "ablation_traces" / job["model"] / job["engine"])
    if job["stage"] == "kernel":
        paths.append(out / "kernel_profiles" / f"{job['model']}-{job['engine']}")
    if not any(p.exists() for p in paths):
        return None
    if not resume or job["stage"] in ("download", "compile"):
        raise FileExistsError(f"Existing worker {result}. Use --resume for inference stages.")
    # A corrupt result is recoverable only with an independent, intact job identity.
    original = data(config)
    if any(original.get(k) != v for k, v in job.items()):
        raise ValueError(f"worker identity changed for {name}")
    try:
        rec = data(result)
    except (FileNotFoundError, json.JSONDecodeError, UnicodeDecodeError):
        rec = {}
    if not isinstance(rec, dict):
        rec = {}
    if rec and any(k in rec and rec[k] != v for k, v in original.items()):
        raise ValueError(f"record identity changed for {name}")
    status = rec.get("status")
    if status in {"failed", "unsupported"} and not retry_failed:
        return rec
    if status == "ok" and all(rec.get(k) == v for k, v in original.items()):
        if not job["cpu"] and not verified_inference(rec, os.environ["T4_UUID"]):
            raise ValueError(f"recorded device mismatch for {name}")
        try:
            if complete(rec, out):
                return rec
        except (KeyError, TypeError, FileNotFoundError, ValueError, AttributeError, IndexError):
            pass
    # Preserve the job as the independent identity until the next atomic write.
    # Move the old record out of the live set before publishing a new attempt.
    # Otherwise interruption between the job and record writes strands a valid
    # old result under the replacement's identity and prevents another resume.
    attempt = uuid4().hex
    archive = out / "attempts" / name / attempt
    archive.mkdir(parents=True)
    for path in paths:
        if path.exists():
            dest = archive / path.relative_to(out)
            dest.parent.mkdir(parents=True, exist_ok=True)
            if path == result or path.is_dir():
                path.rename(dest)
            else:
                shutil.copy2(path, dest)
    save(archive / "recovery.json", {"status": status or "incomplete", "replacement": attempt})
    job["attempt"] = attempt
    return None


def inputs(job):
    """Bind the scheduler's identity to the same files checked by the worker."""
    model = job["model"]
    out, work = Path(job["out"]), Path(job["work"])
    fields = {"environment_digest": digest(out / "environment.json")}
    if job["stage"] != "download":
        source = out / "sources" / f"{model}.json"
        fields["source_digest"] = digest(source) if source.exists() else None
    uses_aeg = job["engine"] in {"aether", "prior"} or job["stage"] == "ablation"
    if uses_aeg and job["stage"] not in ("download", "compile"):
        manifest = work / "aeg" / f"{model}.aeg" / "manifest.json"
        fields["artifact_digest"] = digest(manifest) if manifest.exists() else None
    return fields
