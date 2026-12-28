"""Recompute results for independent trained_cpu jobs, preserving missing rows.

Every job is a separate block. No pooling across checkpoints, revisions,
workload lengths, machine states or worker orders. The caller must provide
a fresh output directory. Logit files are checked against their unpacked
counterpart when present, independently of the source tolerance gate.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import statistics
from pathlib import Path


def read(path: Path) -> dict:
    """Read one object, treating a missing record as a gap."""
    if not path.exists():
        return {}
    return json.loads(path.read_bytes())


def projections(folder: Path, engine: str, count: int) -> tuple[int, int] | None:
    """Compare complete .npy files, including dtype and shape headers."""
    base = {"torch_packed": "torch_cpu", "native_packed": "native"}.get(engine)
    if not base:
        return None

    def digests(name):
        return {
            p.name: hashlib.sha256(p.read_bytes()).digest()
            for p in (folder / name / "traces").glob("*.npy")
        }

    left, right = digests(base), digests(engine)
    required = {f"{tag}{i}.npy" for tag in ("free", "teacher", "fresh") for i in range(count)}
    if set(left) != required or set(right) != required:
        return None
    return sum(left[k] == right[k] for k in left), len(left)


def verify(row: dict, quality: dict, expected: list[int], rounds: int, count: int) -> str:
    """An absent request or short run cannot be counted as a pass."""
    status = row.get("status", "incomplete")
    if status in ("failed", "unsupported"):
        return status
    if status != "passed" or not quality or not expected or rounds < 10:
        return "incomplete"
    if len(expected) != count or quality.get("candidate_ids") != expected:
        return "failed"
    if not quality.get("passed") or not quality.get("ids_equal"):
        return "failed"
    if row.get("returncode") != 0 or quality.get("reference_ids") != expected:
        return "failed"
    for tag, n in (("timed", rounds), ("one", rounds), ("first", 1), ("warmup", 1)):
        calls = [c for c in row.get("calls", []) if c["tag"] == tag]
        if len(calls) != n:
            return "incomplete"
        if any(
            c["ids"] != (expected[:1] if tag == "one" else expected)
            or not math.isfinite(c["ms"])
            or c["ms"] <= 0
            for c in calls
        ):
            return "failed"
    return "passed"


def replay(folder: Path, job: dict, name: str, row: dict, expected: list[int]) -> tuple[str, dict]:
    """Reconstruct quality from raw arrays instead of trusting a saved pass flag."""
    from benchmark.research_t4.equivalence import compare

    count = len(job["labels"])
    quality = read(folder / name / "quality.json")
    status = verify(row, quality, expected, job["rounds"], count)
    if status != "passed":
        return status, quality
    if not job.get("benchmark_sha256") or not job.get("runtime_sha256"):
        return "incomplete", quality
    if row.get("engine") != name:
        return "failed", quality
    # The parent owns qualification and the process exit code. It has no
    # authority to replace the worker's observations with different values.
    worker = read(folder / name / "record.json")
    if not worker:
        return "incomplete", quality
    if worker.get("status") != "measured" or {**worker, "status": "passed", "returncode": 0} != row:
        return "failed", quality
    if name in ("native", "native_packed"):
        backend = worker.get("backend", {})
        if (
            backend.get("native_kernels") is not True
            or backend.get("executor") != "CPUExecutionEngine"
        ):
            return "incomplete", quality
    profile = row.get("step_profile", {})
    runs = profile.get("runs", [])
    if len(runs) != job["rounds"]:
        return "incomplete", quality
    if not profile.get("passed") or any(
        not s.get("ids_equal")
        or len(s.get("step_ms", [])) != count
        or any(not math.isfinite(t) or t <= 0 for t in s["step_ms"])
        for s in runs
    ):
        return "failed", quality
    if name == "inductor":
        warm, measured = row.get("warm_graphs"), row.get("timed_graphs")
        if not warm or not measured:
            return "incomplete", quality
        if (
            warm != measured
            or warm.get("breaks") != 0
            or warm.get("graphs", 0) < 1
            or warm.get("calls", 0) < 1
        ):
            return "failed", quality
    if name in ("native_packed", "torch_packed") and not row.get("backend", {}).get(
        "packed", {}
    ).get("gemv_calls"):
        return "incomplete", quality
    path = folder / name / "traces"
    ids = read(path / "ids.json")
    if not ids or not ids.get("raw"):
        return "incomplete", quality
    if ids.get("prompt") != job["prompt"] or ids.get("labels") != job["labels"]:
        return "failed", quality
    try:
        measured = compare(folder / "manual/traces", path)
    except FileNotFoundError:
        return "incomplete", quality
    except (ValueError, OSError, EOFError, OverflowError, KeyError):
        return "failed", quality
    if (
        not measured["passed"]
        or measured["reference_ids"] != expected
        or measured["candidate_ids"] != expected
        or measured.get("capture_issue")
        or [step["candidate_top"] for step in measured["reports"]["free"]["positions"]] != expected
    ):
        return "failed", measured
    return "passed", measured


def _step_medians(profile: dict, prompt_size: int) -> dict:
    """Recompute from individual steps, independent of stored aggregate fields."""
    runs = [row["step_ms"] for row in profile["runs"]]
    first = [run[0] for run in runs]
    rest = [run[1:] for run in runs]
    return {
        "first_ms": statistics.median(first),
        "input_tps": statistics.median(1000 * prompt_size / ms for ms in first),
        "decode_tps": (
            statistics.median(1000 * len(r) / sum(r) for r in rest) if rest[0] else None
        ),
        "inter_token_ms": statistics.median(ms for r in rest for ms in r) if rest[0] else None,
    }


def write(path: Path, records: list[dict]) -> None:
    """Write a CSV with explicit blanks wherever the measurement was absent."""
    fields = dict.fromkeys(k for row in records for k in row)
    with path.open("x", encoding="utf8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def report(jobs: list[Path], destination: Path) -> None:
    """Write block summaries, raw requests, numerical metrics and step traces."""
    if len({p.name for p in jobs}) != len(jobs):
        raise ValueError("each input must have a distinct block name")
    destination.mkdir(parents=True, exist_ok=False)
    summary, trials, metrics, steps = [], [], [], []
    for folder in jobs:
        job = read(folder / "job.json")
        order = job.get("order", [])
        if not order or "manual" not in order or len(order) != len(set(order)):
            raise ValueError(f"invalid or missing job order in {folder}")
        results = read(folder / "summary.json")
        reference = read(folder / "manual/quality.json")
        count = len(job["labels"])
        expected = reference.get("reference_ids", [])
        source = replay(folder, job, "manual", results.get("manual", {}), expected)
        for index, name in enumerate(order):
            key = {"block": folder.name, "engine": name}
            row = results.get(name, {})
            status, quality = (
                source if name == "manual" else replay(folder, job, name, row, expected)
            )
            if status == "passed" and source[0] != "passed":
                status = "incomplete"
            compare = projections(folder, name, count)
            if status == "passed" and name in ("native_packed", "torch_packed"):
                if not compare:
                    status = "incomplete"
                elif compare[0] != compare[1]:
                    status = "failed"
            calls = row.get("calls", [])
            for number, c in enumerate(calls):
                trials.append(
                    dict(**key, ordinal=number, tag=c["tag"], ms=c["ms"], ids=json.dumps(c["ids"]))
                )
            for kind, q in quality.get("reports", {}).items():
                metrics.append(
                    dict(
                        **key,
                        probe=kind,
                        ids_equal=quality.get("ids_equal"),
                        **{k: v for k, v in q.items() if k != "positions"},
                    )
                )
            profile = row.get("step_profile", {})
            for number, s in enumerate(profile.get("runs", [])):
                steps.append(
                    dict(
                        **key,
                        trial=number,
                        ids_equal=s["ids_equal"],
                        step_ms=json.dumps(s["step_ms"]),
                    )
                )
            timing = [c["ms"] for c in calls if c["tag"] == "timed"]
            packed = row.get("backend", {}).get("packed") or {}
            rec = dict(
                **key,
                order=index,
                model=Path(job["source"].replace("\\", "/")).name,
                manifest=job["binding"]["manifest"],
                runtime=job["runtime_sha256"],
                harness=job.get("benchmark_sha256"),
                status=status,
                trials=len(timing),
                packed_equal=compare[0] if compare else None,
                packed_checked=compare[1] if compare else None,
                bytes_saved=packed.get("weight_bytes_saved"),
                gemv_calls=packed.get("gemv_calls"),
                load_s=row.get("load_seconds"),
                load_peak_rss=row.get("loaded", {}).get("peak_rss"),
                **{
                    k: row.get("after_timing", {}).get(k)
                    for k in ("rss", "peak_rss", "private_commit")
                },
            )
            if status == "passed":
                median = statistics.median(timing)
                rec.update(
                    tps=count * 1000 / median,
                    median_ms=median,
                    mean_ms=statistics.mean(timing),
                    sd_ms=statistics.stdev(timing),
                    p95_ms=sorted(timing)[math.ceil(len(timing) * 0.95) - 1],
                    cold_ms=next(c["ms"] for c in calls if c["tag"] == "first"),
                    one_ms=statistics.median(c["ms"] for c in calls if c["tag"] == "one"),
                    **_step_medians(profile, len(job["prompt"])),
                )
            summary.append(rec)
    for name, rows in (
        ("blocks", summary),
        ("requests", trials),
        ("numerics", metrics),
        ("steps", steps),
    ):
        write(destination / f"{name}.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("jobs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    report(args.jobs, args.out)
