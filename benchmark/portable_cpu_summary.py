"""Validate the timing and greedy-ID evidence in portable_cpu_comparison records.

Use one filename prefix per experimental protocol. A row-level timing pass
makes no claim about source-logit equivalence, peak memory or model quality.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics
from pathlib import Path

from .portable_cpu_comparison import WORKLOADS
from .research_t4.protocol import data, digest


def _paired_difference(candidate, control):
    # Consecutive requests reverse the engine order. Keep both together.
    delta = [b - a for a, b in zip(candidate, control, strict=True)]
    blocks = [(x + y) / 2 for x, y in zip(delta[::2], delta[1::2], strict=True)]
    return {
        "pairs_faster_than_inductor": sum(x > 0 for x in delta),
        "order_blocks": len(blocks),
        "blocks_faster_than_inductor": sum(x > 0 for x in blocks),
        "median_block_advantage_ms": statistics.median(blocks),
    }


def evaluate(record, index, control="auto"):
    """Validate a complete shape independently of other shapes in the same process."""
    batch, length, count = WORKLOADS[index]
    result = {
        "batch": batch,
        "prompt": length,
        "output": count,
        "outcome": "INCOMPLETE",
        "worker_status": record.get("status"),
        "runtime": record.get("runtime"),
        "artifact": record.get("fixture", {}).get("artifact_sha256"),
        "control": control,
        "capture_dynamic_ops": record.get("capture_dynamic_ops", False),
        "driver_sha256": record.get("script_sha256"),
    }
    if record.get("control", "auto") != control:
        return dict(result, outcome="FAIL", reason="unexpected control")
    if index >= len(record.get("rows", [])):
        return dict(result, reason="worker stopped before this workload")
    row = record["rows"][index]
    if (row.get("batch"), row.get("prompt"), row.get("output")) != (
        batch,
        list(range(1, length + 1)),
        count,
    ):
        return dict(result, outcome="FAIL", reason="workload changed")
    if not result["runtime"] or not result["artifact"] or not record.get("revision"):
        return dict(result, reason="missing runtime, revision or artifact identity")
    if record.get("device") != "cpu" or record.get("precision") != "FP32":
        return dict(result, outcome="FAIL", reason="wrong device or precision")
    rounds = record["rounds"]
    names = {"manual", "aether"}
    if record.get("before_source"):
        names.add("before")
    if control != "manual":
        names.add("inductor")
    trials = row.get("trials", {})
    order = row.get("order", [])
    if set(trials) != names or rounds < 2 or rounds % 2 or len(order) != rounds:
        return dict(result, reason="incomplete set of engines or paired rounds")
    if any(
        sorted(block) != sorted(names) or (i % 2 and order[i - 1] != block[::-1])
        for i, block in enumerate(order)
    ):
        return dict(result, outcome="FAIL", reason="unexpected timing order")
    if "inductor" in names:
        compiled = row.get("compilation", {})
        warm = row.get("warmed_compilation", {})
        if not compiled or not warm:
            return dict(result, reason="missing compiler counters")
        result.update(
            scope=compiled.get("scope"),
            graphs=compiled.get("graphs"),
            breaks=compiled.get("breaks"),
        )
        if (
            compiled.get("backend") != "inductor"
            or compiled.get("fullgraph") is not True
            or compiled.get("graphs", 0) < 1
            or compiled.get("breaks") != 0
            or compiled.get("calls", 0) <= 0
            or compiled["graphs"] != warm.get("graphs")
            or (
                control == "dynamic"
                and (not compiled.get("dynamic") or compiled.get("scope") != "forward")
            )
        ):
            return dict(result, outcome="FAIL", reason="invalid capture or timed recompilation")
    elif record.get("inductor") is not None or "compilation" in row:
        return dict(result, outcome="FAIL", reason="manual control mixed with compiled evidence")
    same = row.get("same_tokens") is True
    for name, trial in trials.items():
        values = trial.get("ms", [])
        ids = trial.get("ids", [])
        if len(values) != rounds or len(ids) != batch or any(len(seq) != count for seq in ids):
            return dict(result, reason="incomplete samples or generation")
        if any(not math.isfinite(x) or x <= 0 for x in values):
            return dict(result, outcome="FAIL", reason="invalid time")
        if any(type(token) is not int or token < 0 for seq in ids for token in seq):
            return dict(result, outcome="FAIL", reason="invalid token IDs")
        median = statistics.median(values)
        if trial.get("median_ms") != median:
            return dict(result, outcome="FAIL", reason="median does not match raw samples")
        result[name + "_ms"] = median
        result[name + "_sd_ms"] = statistics.stdev(values)
        same &= (
            trial.get("stable") is True
            and ids == trials["manual"]["ids"]
            and not trial.get("differences")
        )
    if not same:
        return dict(result, outcome="FAIL", reason="missing, different or unstable greedy IDs")
    for name in sorted(names - {"aether"}):
        result["speedup_vs_" + name] = result[name + "_ms"] / result["aether_ms"]
    if "inductor" in names:
        result.update(_paired_difference(trials["aether"]["ms"], trials["inductor"]["ms"]))
    result["outcome"] = "PASS"
    return result


def summarize_folder(inventory, folder, prefix, control):
    """Retain missing, rejected and partial records under their original family."""
    for family, fixture in inventory.items():
        if fixture["kind"] != "decoder" or fixture["status"] != "ready":
            continue
        source = folder / f"{prefix}-{family}.json"
        error = None
        try:
            record = data(source) if source.exists() else None
        except (ValueError, OSError) as exc:
            record, error = None, str(exc)
        source_hash = digest(source) if source.is_file() else None
        for i, (batch, prompt, output) in enumerate(WORKLOADS):
            result = {
                "family": family,
                "batch": batch,
                "prompt": prompt,
                "output": output,
                "control": control,
                "record": source_hash,
                "outcome": "INCOMPLETE" if source.exists() else "NOT MEASURED",
            }
            if error:
                result["reason"] = error
            elif record:
                try:
                    if record.get("family") != family:
                        result["reason"] = "missing or mismatched family"
                    elif record.get("fixture") != fixture:
                        result.update(
                            outcome="FAIL", reason="source or artifact differs from inventory"
                        )
                    else:
                        result.update(evaluate(record, i, control))
                except (KeyError, TypeError, AttributeError, ValueError) as exc:
                    result.update(outcome="INCOMPLETE", reason=str(exc))
            yield result


def main():
    """Summarize one explicitly named experiment, without overwriting results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inventory", type=Path, help="paired_runtime fixtures.json")
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--control", choices=["auto", "dynamic", "manual"], default="auto")
    args = parser.parse_args()
    rows = list(
        summarize_folder(data(args.inventory)["families"], args.folder, args.prefix, args.control)
    )
    if not rows:
        parser.error("no decoder fixtures in inventory")
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with args.out.open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    if any(row["outcome"] != "PASS" for row in rows):
        raise SystemExit("Some workloads did not qualify. Inspect the saved table.")


if __name__ == "__main__":
    main()
