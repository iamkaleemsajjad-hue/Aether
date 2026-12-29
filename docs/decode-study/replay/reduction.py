"""Isolate greedy reduction cost on each generative fixture in one loaded executor."""

from __future__ import annotations

import argparse
import csv
import statistics
from pathlib import Path

import psutil
import torch
from benchmark.paired_runtime import tree_id
from benchmark.portable_replay import read_index, select_device
from benchmark.research_t4.protocol import ROOT, digest, save
from family_latency import measure
from summarize import sensitivity
from tools.compare_cpu_revisions import _pairs

from aether.runtime import torch_engine, torch_state_engine, torch_transformer_engine


def argmax(module, logits, *, batched=False):
    """Original reduction, using the same call boundary as the candidate."""
    return module.argmax(logits, dim=-1) if batched else module.argmax(logits)


def compare(folder, entry, device, rounds, seed):
    """Hold weights, model, prompt and rotation strategy fixed. Swap outside timing."""
    modules = (torch_engine, torch_state_engine, torch_transformer_engine)
    original = torch_engine._greedy_token_ids
    if not all(module._greedy_token_ids is original for module in modules):
        raise RuntimeError("unexpected reduction hooks")
    methods = {"argmax": argmax, "candidate": original}
    order = ["argmax", "candidate"]
    for pair in _pairs("argmax", "candidate", rounds, seed):
        order.extend(pair)

    def choose(index):
        for module in modules:
            module._greedy_token_ids = methods[order[index + 2]]

    try:
        result = measure(folder, entry, device, 2 * rounds, choose)
    finally:
        for module in modules:
            module._greedy_token_ids = original
    times = {k: [] for k in methods}
    for sample, label in zip(result["samples"], order, strict=True):
        sample["arm"] = label
        if sample["iteration"] >= 0:
            times[label].append(sample["ms"])
    # The parent measurement's pooled latency has no meaning for a two-arm experiment.
    del result["median_ms"]
    comparison = {
        "family": folder.name,
        "executor": result["executor"],
        "argmax_ms": statistics.median(times["argmax"]),
        "candidate_ms": statistics.median(times["candidate"]),
        **sensitivity(times["candidate"], times["argmax"]),
    }
    return result, comparison


def main():
    """Run each eligible family and retain every measured request."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--core", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=48)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args()
    in_bundle = args.out.resolve().is_relative_to(args.bundle.resolve())
    if args.rounds < 10 or args.rounds % 2 or in_bundle:
        parser.error("require at least ten even rounds outside the original bundle")
    entries = read_index(args.bundle, args.index_sha256)["families"]
    args.out.mkdir(parents=True, exist_ok=False)
    psutil.Process().cpu_affinity([args.core])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    _, target, _ = select_device("cpu", torch)
    runtime = ROOT / "src" / "aether"
    if not Path(torch_engine.__file__).resolve().is_relative_to(runtime):
        raise RuntimeError("incorrect runtime")
    raw = {
        "source": tree_id(runtime, "*.py"),
        "index": args.index_sha256,
        "core": args.core,
        "torch": torch.__version__,
        "rounds": args.rounds,
        "runner": digest(Path(__file__)),
        "measurement": digest(Path(__file__).with_name("family_latency.py")),
        "families": {k: {"status": "INCOMPLETE"} for k in entries},
    }
    target_json = args.out / "requests.json"
    save(target_json, raw)
    with torch.inference_mode(), (args.out / "comparison.csv").open(
        "x", encoding="utf8", newline=""
    ) as stream:
        writer = None
        for i, (key, entry) in enumerate(entries.items()):
            try:
                if entry["fixture_status"] != "PASS":
                    raw["families"][key] = {"status": entry["fixture_status"]}
                    continue
                if entry["registry"]["kind"] == "encoder":
                    raw["families"][key] = {"status": "NOT_APPLICABLE"}
                    continue
                record, row = compare(args.bundle / key, entry, target, args.rounds, 979 + i)
                raw["families"][key] = record
                if writer is None:
                    writer = csv.DictWriter(stream, fieldnames=list(row), lineterminator="\n")
                    writer.writeheader()
                writer.writerow(row)
                stream.flush()
                print(key, row["median_throughput_change_pct"], flush=True)
            except Exception as exc:
                raw["families"][key] = {"status": "FAIL", "error": str(exc)}
                raise
            finally:
                save(target_json, raw)
    if raw["source"] != tree_id(runtime, "*.py"):
        raise RuntimeError("source changed during measurement")


if __name__ == "__main__":
    main()
