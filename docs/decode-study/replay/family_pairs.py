"""Alternate two pinned single-thread CPU revisions on the same fixture requests."""

from __future__ import annotations

import argparse
import csv
import multiprocessing
import os
import sys
from contextlib import ExitStack, contextmanager
from pathlib import Path

from benchmark.paired_runtime import tree_id
from benchmark.research_t4.protocol import ROOT, data, digest, save
from family_latency import measure
from summarize import sensitivity
from tools.compare_cpu_revisions import _pairs


def worker(args, source, connection):
    """Wait before each timed request. Keep IPC and verification outside the timer."""
    sys.path.insert(0, str(source))
    os.environ.update(
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        AETHER_TORCH_DTYPE="float32",
    )
    import psutil
    import torch
    from benchmark.portable_replay import read_index, select_device

    import aether

    if Path(aether.__file__).resolve().parent != source / "aether":
        raise RuntimeError("incorrect import path")
    psutil.Process().cpu_affinity([args.core])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    _, target, _ = select_device("cpu", torch)
    entries = read_index(args.bundle, args.index_sha256)["families"]

    def ready(i):
        connection.send(i)
        if connection.recv() != i:
            raise RuntimeError("controller out of sequence")

    with torch.inference_mode(), connection:
        connection.send(tree_id(source / "aether", "*.py"))
        while True:
            key = connection.recv()
            if key is None:
                return
            try:
                record = measure(args.bundle / key, entries[key], target, args.rounds, ready)
            except Exception as exc:
                connection.send({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"})
                return
            connection.send(record)


@contextmanager
def process(args, source):
    """Own exactly one worker and clean it up even on a failed parity check."""
    ctx = multiprocessing.get_context("spawn")
    pipe, child = ctx.Pipe()
    proc = ctx.Process(target=worker, args=(args, source, child))
    proc.start()
    child.close()
    try:
        yield pipe
    finally:
        pipe.close()
        proc.join(8)
        if proc.is_alive():
            proc.terminate()
            proc.join()
    if proc.exitcode:
        raise RuntimeError(f"worker exited with {proc.exitcode}")


def receive(pipe):
    """Refuse missing replies and propagate a failed worker's diagnostic."""
    if not pipe.poll(180):
        raise TimeoutError("worker unresponsive")
    value = pipe.recv()
    if isinstance(value, dict) and value.get("status") == "FAIL":
        raise RuntimeError(value["error"])
    return value


def main():
    """Record independent request durations, revision identity and exact observable hashes."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--baseline-src", type=Path, required=True)
    parser.add_argument("--core", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=24)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args()
    if args.rounds < 10 or args.rounds % 2 or args.bundle.resolve() in args.out.resolve().parents:
        parser.error("require ten or more even rounds and an output outside the fixture bundle")
    if digest(args.bundle / "index.json") != args.index_sha256:
        parser.error("index mismatch")
    entries = data(args.bundle / "index.json")["families"]
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {"before": args.baseline_src.resolve(), "after": ROOT / "src"}
    trees = {k: tree_id(src / "aether", "*.py") for k, src in sources.items()}
    report = {
        "sources": trees,
        "index": args.index_sha256,
        "core": args.core,
        "rounds": args.rounds,
        "runner": digest(Path(__file__)),
        "measurement": digest(Path(__file__).with_name("family_latency.py")),
        "families": {
            k: {
                "status": "INCOMPLETE"
                if entry["fixture_status"] == "PASS"
                else entry["fixture_status"]
            }
            for k, entry in entries.items()
        },
    }
    raw = args.out / "requests.json"
    save(raw, report)
    table = []
    with ExitStack() as stack:
        peers = {k: stack.enter_context(process(args, v)) for k, v in sources.items()}
        if {k: receive(p) for k, p in peers.items()} != trees:
            raise RuntimeError("unexpected runtime")
        for number, (family, row) in enumerate(report["families"].items()):
            if row["status"] != "INCOMPLETE":
                continue
            try:
                for pipe in peers.values():
                    pipe.send(family)
                if any(receive(p) != -2 for p in peers.values()):
                    raise RuntimeError("load failed")
                orders = list(_pairs("before", "after", args.rounds + 2, 1691 + number))
                row["first_arm"] = [order[0] for order in orders]
                for i, order in enumerate(orders, -2):
                    for arm in order:
                        peers[arm].send(i)
                        value = receive(peers[arm])
                        if i == args.rounds - 1:
                            row[arm] = value
                        elif value != i + 1:
                            raise RuntimeError("lost worker synchronization")
                a, b = row["after"], row["before"]
                if a["observable"] != b["observable"] or a["executor"] != b["executor"]:
                    raise ValueError("different executor or output")
                comparison = sensitivity(
                    *[[v["ms"] for v in r["samples"] if v["iteration"] >= 0] for r in (a, b)]
                )
                table.append(
                    {
                        "family": family,
                        "executor": a["executor"],
                        "before_ms": b["median_ms"],
                        "after_ms": a["median_ms"],
                        **comparison,
                    }
                )
                row["status"] = "PASS"
                print(family, row["status"], flush=True)
            except Exception as exc:
                row.update(status="FAIL", error=str(exc))
                raise
            finally:
                save(raw, report)
        for pipe in peers.values():
            pipe.send(None)
    if trees != {k: tree_id(src / "aether", "*.py") for k, src in sources.items()}:
        raise RuntimeError("source changed during measurement")
    with (args.out / "comparison.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(table[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(table)


if __name__ == "__main__":
    main()
