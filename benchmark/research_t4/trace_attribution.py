"""Attribute Kineto kernels to their launching CPU regions without timing new work."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import defaultdict
from pathlib import Path


def events(stream):
    """Stream the flat traceEvents array. Some Inductor traces exceed host RAM."""
    decoder = json.JSONDecoder()
    header = ""
    while '"traceEvents"' not in header:
        chunk = stream.read(65536)
        if not chunk or len(header) > 2**24:
            raise ValueError("missing Kineto event array")
        header += chunk
    buf = header.split('"traceEvents"', 1)[1]
    while "[" not in buf:
        more = stream.read(65536)
        if not more:
            raise ValueError("missing traceEvents array")
        buf += more
    buf = buf.split("[", 1)[1]
    pos = 0
    while True:
        while pos < len(buf) and buf[pos] in " \r\n\t,":
            pos += 1
        if pos < len(buf) and buf[pos] == "]":
            return
        try:
            event, pos = decoder.raw_decode(buf, pos)
        except json.JSONDecodeError as error:
            more = stream.read(65536)
            if not more or len(buf) - pos > 2**24:
                raise ValueError("incomplete or oversized Kineto event") from error
            buf = buf[pos:] + more
            pos = 0
            continue
        yield event


def attribute(source):
    """Correlate asynchronous work by launch ID. Leave ambiguous events unassigned."""
    regions, launches, kernels = defaultdict(list), defaultdict(list), []
    for e in source:
        if e.get("ph") != "X":
            continue
        name, category = e.get("name", ""), e.get("cat")
        key = e.get("args", {}).get("correlation")
        if category == "kernel":
            kernels.append((key, name, e["dur"]))
        elif category == "user_annotation" and name.startswith("aether-study/"):
            regions[e["pid"], e["tid"]].append((e["ts"], e["ts"] + e["dur"], name.split("/", 1)[1]))
        elif category in {"cuda_runtime", "cuda_driver"} and key is not None:
            launches[key].append(((e["pid"], e["tid"]), e["ts"]))
    # Assign a single phase and innermost scope to each launch. A kernel
    # completing after its Python context exits still belongs to that launch.
    boundaries = {}
    for thread, scopes in regions.items():
        count = 0
        stamps = []
        for start, end, tag in sorted(scopes):
            if tag == "decode":
                count += 1
            label = f"decode_{count}" if tag == "decode" else tag
            stamps.append((start, end, label))
        boundaries[thread] = stamps
    timeline = defaultdict(list)
    for key, group in launches.items():
        if len(group) == 1:
            thread, ts = group[0]
            timeline[thread].append((ts, key))
    labels = {}
    for thread, calls in timeline.items():
        scopes = iter(boundaries.get(thread, []))
        current = next(scopes, None)
        active = []
        for ts, key in sorted(calls):
            while current and current[0] <= ts:
                active.append(current)
                current = next(scopes, None)
            active = [x for x in active if ts < x[1]]
            phases = [
                label for _, _, label in active if label == "prefill" or label.startswith("decode_")
            ]
            if len(phases) == 1:
                labels[key] = (phases[0], min(active, key=lambda x: x[1] - x[0])[2])
    summary = defaultdict(lambda: [0, 0.0])
    for key, name, duration in kernels:
        phase, scope = labels.get(key, ("unassigned", "unassigned"))
        row = summary[phase, scope, name]
        row[0] += 1
        row[1] += duration
    return [
        {"phase": phase, "scope": scope, "kernel": name, "calls": count, "sum_us": total}
        for (phase, scope, name), (count, total) in sorted(summary.items())
    ]


def main():
    """Reconcile observed launches with recorded generation kernel counts."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(args.evidence.resolve()):
        parser.error("choose an output outside the evidence tree")
    traces = sorted((args.evidence / "kernel_profiles").glob("*/generation.json.gz"))
    if not traces:
        parser.error("no generation traces")
    with args.out.open("x", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(
            file, fieldnames=["model", "engine", "phase", "scope", "kernel", "calls", "sum_us"]
        )
        writer.writeheader()
        for path in traces:
            model, engine = path.parent.name.split("-", 1)
            with gzip.open(path, "rt", encoding="utf8", errors="replace") as f:
                rows = attribute(events(f))
            count = sum(r["calls"] for r in rows)
            record = args.evidence / "records" / f"{model}-kernel-{engine}-0.json"
            expected = json.loads(record.read_bytes())["profile"]["events"].get("kernel", 0)
            if count != expected:
                raise ValueError(f"kernel count mismatch for {path.parent.name}")
            for row in rows:
                writer.writerow(dict(model=model, engine=engine, **row))
            file.flush()
            print(path.parent.name, count, flush=True)


if __name__ == "__main__":
    main()
