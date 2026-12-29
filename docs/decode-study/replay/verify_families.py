"""Cross-check family observations, paired timings and reduction ablation results."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
from pathlib import Path

from summarize import sensitivity


def rows(path):
    """Read a family table and reject ambiguous labels."""
    with path.open(encoding="utf8", newline="") as stream:
        records = list(csv.DictReader(stream))
    table = {row["family"]: row for row in records}
    if not table or len(table) != len(records):
        raise ValueError(f"missing or repeated rows in {path}")
    return table


def check_times(samples, expected):
    """A truncated or invalid run cannot support a median."""
    if [s["iteration"] for s in samples] != list(range(-2, expected)):
        raise ValueError("incomplete request history")
    if not all(math.isfinite(s["ms"]) and s["ms"] > 0 for s in samples):
        raise ValueError("invalid request duration")


def check_summary(row, a, b):
    """Recalculate the order-balanced resampling from the raw requests."""
    for field, value in sensitivity(a, b).items():
        if float(row[field]) != value:
            raise ValueError(f"incorrect {field} for {row['family']}")
    return row["median_throughput_change_pct"]


def verify(folder):
    """Require the same executor and observable in the independent studies."""
    cases = rows(folder / "families.csv")
    trace = rows(folder / "dispatch.csv")
    isolated = rows(folder / "family-latency" / "comparison.csv")
    if cases.keys() != trace.keys() or cases.keys() != isolated.keys():
        raise ValueError("family registry mismatch")
    runs = {}
    shared = {}
    for name in ("family-pairs", "family-pairs-repeat", "reduction", "reduction-repeat"):
        root = folder / name
        raw = json.loads((root / "requests.json").read_bytes())
        for field in ("core", "index", "measurement"):
            if raw[field] != shared.setdefault(field, raw[field]):
                raise ValueError(f"mismatched {field}")
        if name.startswith("reduction"):
            if raw["source"] != shared["sources"]["after"]:
                raise ValueError("different ablation runtime")
        elif raw["sources"] != shared.setdefault("sources", raw["sources"]):
            raise ValueError("different source revisions")
        if cases.keys() != raw["families"].keys():
            raise ValueError(f"missing families in {name}")
        summaries = rows(root / "comparison.csv")
        expected = {
            k for k, r in cases.items() if r["status"] == "PASS"
            and (not name.startswith("reduction") or isolated[k]["task"] != "encoder")
        }
        if summaries.keys() != expected:
            raise ValueError(f"missing or extra timings in {name}")
        runs[name] = raw, summaries

    for key, case in cases.items():
        item = {
            "family": key,
            "fixture": case["status"],
            "executor": case["executor"],
            "row_max_calls": trace[key]["row_max"],
            "signed_rotation_calls": trace[key]["signed_rotation"],
            "observable_sha256": trace[key]["observable_sha256"],
        }
        if (case["status"] not in {"PASS", "UNSUPPORTED"}
                or trace[key]["status"] != case["status"]
                or isolated[key]["status"] != case["status"]
                or isolated[key]["observable_sha256"] != item["observable_sha256"]):
            raise ValueError(f"inconsistent fixture for {key}")
        for name, (raw, summaries) in runs.items():
            record = raw["families"][key]
            expected = case["status"]
            if name.startswith("reduction") and isolated[key]["task"] == "encoder":
                expected = "NOT_APPLICABLE"
            if record["status"] != expected:
                raise ValueError(f"unexpected {name} status for {key}")
            field = name.replace("-", "_") + "_change_pct"
            item[field] = ""
            if expected != "PASS":
                continue
            n = raw["rounds"]
            summary = summaries[key]
            if summary["executor"] != case["executor"]:
                raise ValueError(f"unexpected executor for {key}")
            if name.startswith("reduction"):
                observations = [record]
                samples = record["samples"]
                check_times(samples, 2 * n)
                timings = [
                    [s["ms"] for s in samples[2:] if s["arm"] == arm]
                    for arm in ("candidate", "argmax")
                ]
                order = [s["arm"] for s in samples[2::2]]
                arms = {"candidate", "argmax"}
                fields = ("candidate_ms", "argmax_ms")
                if any({a["arm"], b["arm"]} != {"candidate", "argmax"}
                       for a, b in zip(samples[2::2], samples[3::2], strict=True)):
                    raise ValueError("invalid reduction pair")
            else:
                observations = [record["after"], record["before"]]
                timings = []
                for obs in observations:
                    check_times(obs["samples"], n)
                    values = [s["ms"] for s in obs["samples"][2:]]
                    if statistics.median(values) != obs["median_ms"]:
                        raise ValueError("incorrect median")
                    timings.append(values)
                order = record["first_arm"][2:]
                arms = {"before", "after"}
                fields = ("after_ms", "before_ms")
            for column, values in zip(fields, timings, strict=True):
                if statistics.median(values) != float(summary[column]):
                    raise ValueError(f"incorrect {column} for {key}")
            if len(order) != n or any(
                {a, b} != arms for a, b in zip(order[::2], order[1::2], strict=True)
            ):
                raise ValueError("unbalanced pair order")
            for obs in observations:
                if (obs["executor"] != case["executor"] or obs["status"] != "PASS"
                        or obs["observable"] != item["observable_sha256"]):
                    raise ValueError(f"executor or output mismatch for {name} {key}")
            item[field] = check_summary(summary, *timings)
        yield item


def main():
    """Write one combined table only after every cross-check passes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    records = list(verify(args.folder))
    with args.out.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    print(f"Verified {len(records)} registry entries")


if __name__ == "__main__":
    main()
