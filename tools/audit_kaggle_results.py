"""Cross-check the executed September three-engine report without running notebook code."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

NOTEBOOK = Path("benchmark/results/benchmark_results.ipynb")
ENGINES = ("aether", "pytorch_native", "transformers")
WORKLOADS = {(b, 256, 128) for b in (1, 2, 4, 8, 16)} | {
    (1, 32, 128),
    (1, 1024, 128),
    (1, 256, 32),
    (1, 256, 512),
}


def tables(markdown: str) -> list[list[str]]:
    """Read the report's plain pipe tables."""
    return [
        [part.strip(" `") for part in line.strip("|").split("|")]
        for line in markdown.splitlines()
        if line.startswith("|") and line.endswith("|")
    ]


def audit(path: Path) -> dict[str, Any]:
    """Recover 81 medians and check reported throughputs against the specified workload."""
    raw = path.read_bytes()
    notebook = json.loads(raw)
    reports = [
        (idx, cell["execution_count"], "".join(output["data"]["text/markdown"]))
        for idx, cell in enumerate(notebook["cells"])
        if cell.get("execution_count") is not None
        for output in cell.get("outputs", [])
        if "text/markdown" in output.get("data", {})
        and "## Statistical quality" in "".join(output["data"]["text/markdown"])
    ]
    if len(reports) != 1:
        raise ValueError("expected one executed benchmark report")
    index, execution, md = reports[0]
    section = md.split("## Model-by-model results", 1)[1].split("## Headline", 1)[0]
    rates: dict[tuple[str, str, int, int, int], float] = {}
    primary = {}
    for part in section.split("\n### ")[1:]:
        name = part.splitlines()[0].split("/")[-1]
        for row in tables(part):
            if row[0] not in ENGINES:
                continue
            if len(row) == 10 and row[1] == "MEASURED":
                if f"{name}/{row[0]}" in primary:
                    raise ValueError("duplicate primary measurement")
                primary[f"{name}/{row[0]}"] = {
                    "tokens_s": float(row[2]),
                    "ttft_s": float(row[5][:-1]),
                    "latency_s": float(row[7][:-1]),
                    "reserved_GiB": float(row[8].split()[0]),
                }
                continue
            if len(row) == 8 and row[2] == "SUPPORTED":
                batch, prompt, output = int(row[1]), 256, 128
                rate = row[3]
            elif len(row) == 7 and row[3] == "MEASURED":
                batch, prompt, output = 1, int(row[1]), int(row[2])
                rate = row[4]
            else:
                continue
            key = (name, row[0], batch, prompt, output)
            value = float(rate.replace(",", ""))
            if not math.isfinite(value) or value <= 0 or rates.setdefault(key, value) != value:
                raise ValueError(f"conflicting throughput for {key}")
    models = {key[0] for key in rates}
    expected = {
        (model, engine, *workload)
        for model in models
        for engine in ENGINES
        for workload in WORKLOADS
    }
    if len(models) != 3 or set(rates) != expected:
        raise ValueError("incomplete workload grid")
    if set(primary) != {f"{model}/{engine}" for model in models for engine in ENGINES}:
        raise ValueError("incomplete primary measurements")
    stats = md.split("## Statistical quality", 1)[1].split("## Final rankings", 1)[0]
    cells = []
    verified = set()
    for row in tables(stats):
        if row[0] not in ENGINES:
            continue
        match = re.fullmatch(r"b(\d+) p(\d+) o(\d+)", row[2])
        if not match:
            raise ValueError(row)
        b, p, o = map(int, match.groups())
        key = (row[1], row[0], b, p, o)
        if key in verified:
            raise ValueError(f"duplicate timing for {key}")
        verified.add(key)
        latency = float(row[5].removesuffix("s"))
        if key not in rates or int(row[3]) != 10 or not math.isfinite(latency) or latency <= 0:
            raise ValueError(f"unexpected timing or repetition count for {key}")
        rate = rates[key]
        if (b, p, o) == (1, 256, 128):
            summary = primary[f"{row[1]}/{row[0]}"]
            # The primary table rounds to milliseconds, the statistical table to 0.1 ms.
            if rate != summary["tokens_s"] or abs(latency - summary["latency_s"]) > 0.00055:
                raise ValueError(f"primary table differs from workload tables for {key}")
        cells.append(
            {
                "model": row[1],
                "engine": row[0],
                "batch": b,
                "prompt": p,
                "output": o,
                "n": int(row[3]),
                "latency_median_s": latency,
                "latency_cv": float(row[9]),
                "aggregate_tokens_s": rate,
                "implied_vs_requested_percent": round(100 * (rate * latency / (b * o) - 1), 4),
            }
        )
    if verified != expected:
        raise ValueError("incomplete three-engine tables")
    for name in ("host", "device"):
        ranked = set()
        rank = md.split(f"### Lowest peak {name} memory", 1)[1].split("\n### ", 1)[0]
        for row in tables(rank):
            if len(row) == 4 and row[1] in ENGINES:
                label = f"{row[2]}/{row[1]}"
                if label not in primary or label in ranked:
                    raise ValueError(f"unexpected {name} memory ranking for {label}")
                ranked.add(label)
                target = primary[label]
                value = float(row[3].split()[0])
                if not math.isfinite(value) or value <= 0 or not row[3].endswith(" GiB"):
                    raise ValueError(f"invalid {name} memory measurement for {label}")
                if name == "host":
                    target["rss_GiB"] = value
                elif value != target["reserved_GiB"]:
                    raise ValueError("reservation differs between tables")
        if ranked != set(primary):
            raise ValueError(f"incomplete {name} memory ranking")
    pairs = {
        other: [
            rate / rates[model, other, b, p, o]
            for (model, engine, b, p, o), rate in rates.items()
            if engine == "aether"
        ]
        for other in ENGINES[1:]
    }
    return {
        "sha256": hashlib.sha256(raw).hexdigest(),
        "cell_index": index,
        "execution_count": execution,
        "source": "Executed tables with independently rounded time and rate medians.",
        "primary": primary,
        "comparisons": {
            name: {
                "pairs": len(ratios),
                "ahead": sum(r > 1 for r in ratios),
                "min_ratio": min(ratios),
                "median_ratio": statistics.median(ratios),
                "max_ratio": max(ratios),
            }
            for name, ratios in pairs.items()
        },
        "cells": cells,
    }


def main() -> None:
    """Write the audit as a standalone, machine-readable evidence file."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--notebook", type=Path, default=NOTEBOOK)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.notebook)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
