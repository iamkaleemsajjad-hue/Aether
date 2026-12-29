"""Measure diagnostic family fixtures on two independent CPU source trees.

Timings are for regression triage, never a trained checkpoint ranking.
Run from the repository root using the same dependencies as portable_replay.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import os
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from benchmark.paired_runtime import tree_id
from benchmark.research_t4.protocol import ROOT, data, digest, save


def measure(folder, entry, target, rounds, before_request=None):
    """Time only encode or generate, checking the observable after every call."""
    import numpy as np
    import torch
    from benchmark.architecture_matrix import IDS, compare_array, decoder_adapter
    from benchmark.portable_replay import checked_inputs

    from aether.core.aeg_format import load_aeg_package
    from aether.runtime.aeg_loader import load_engine_from_package
    from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine, TorchSeq2SeqAEGEngine

    path, reference = checked_inputs(folder, entry)
    package = load_aeg_package(path)
    package.verify_integrity()
    if not (
        package.supports_runtime_target(target) and package.supports_portable_backend("pytorch")
    ):
        raise ValueError("missing CPU or portable Torch contract")
    host = load_engine_from_package(package, prepare_native_kernels=False, allow_uncertified=True)
    if type(host).__name__ != entry["executor"]:
        raise ValueError("unexpected host executor")
    kind = entry["registry"]["kind"]
    adapters = {"encoder": TorchEncoderAEGEngine, "encoder_decoder": TorchSeq2SeqAEGEngine}
    engine = (adapters.get(kind) or decoder_adapter(host))(host, "cpu")
    if engine.embedding.device.type != "cpu" or engine.embedding.dtype != torch.float32:
        raise ValueError("unexpected placement or precision")
    ids = np.array(IDS, dtype=np.int64)
    samples = []
    fingerprint = None
    for i in range(-2, rounds):
        if before_request is not None:
            before_request(i)
        start = time.perf_counter_ns()
        if kind == "encoder":
            result = engine.encode(ids)
        else:
            result = engine.generate(ids, max_tokens=8, temperature=0.0)
        elapsed = (time.perf_counter_ns() - start) / 1e6
        if kind == "encoder":
            values = np.asarray(result)[0]
            check = compare_array(reference, values)
            if not check["argmax_equal"] or not check["max_abs"] <= 1e-5:
                raise ValueError("encoder observable diverged")
        else:
            values = np.asarray(result, dtype=np.int64)
            if len(result) != 8:
                raise ValueError("invalid length")
            if kind == "encoder_decoder":
                if int(result[0]) != int(reference[0].argmax()):
                    raise ValueError("seq2seq first ID diverged")
            elif list(result) != entry["source_ids"]:
                raise ValueError("greedy trajectory diverged")
        observed = hashlib.sha256(values.tobytes()).hexdigest()
        if fingerprint and fingerprint != observed:
            raise ValueError("observable changed across requests")
        fingerprint = observed
        samples.append({"iteration": i, "ms": elapsed})
    if tree_id(path) != entry["artifact_sha256"]:
        raise ValueError("artifact changed during run")
    return {
        "kind": kind,
        "executor": type(engine).__name__,
        "observable": fingerprint,
        "median_ms": statistics.median(s["ms"] for s in samples if s["iteration"] >= 0),
        "samples": samples,
        "status": "PASS",
    }


def worker(args):
    """Run a single revision in an isolated process with one pinned CPU thread."""
    import psutil
    import torch
    from benchmark.portable_replay import read_index, select_device

    import aether

    src = Path(aether.__file__).resolve().parent
    if src != args.worker.resolve() / "aether":
        raise RuntimeError("unexpected runtime")
    psutil.Process().cpu_affinity([args.core])
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    _, target, _ = select_device("cpu", torch)
    index = read_index(args.bundle, args.index_sha256)
    entries = index["families"]
    order = list(entries)
    random.Random(1701).shuffle(order)
    if args.reverse:
        order.reverse()
    report = {
        "runtime": tree_id(src, "*.py"),
        "index": args.index_sha256,
        "torch": torch.__version__,
        "target": target,
        "core": args.core,
        "runner": digest(Path(__file__)),
        "families": {key: {"status": "INCOMPLETE"} for key in order},
    }
    save(args.out, report)
    with torch.inference_mode():
        for key in order:
            entry = entries[key]
            if entry["fixture_status"] == "PASS":
                try:
                    row = measure(args.bundle / key, entry, target, args.rounds)
                except Exception as error:
                    row = {"status": "FAIL", "error": f"{type(error).__name__}: {error}"}
            else:
                row = {"status": entry["fixture_status"]}
            report["families"][key] = row
            save(args.out, report)
    if tree_id(src, "*.py") != report["runtime"]:
        raise RuntimeError("runtime changed during measurement")


def compare(args):
    """Reverse source order for a second block. Keep failures and unsupported rows."""
    args.out.mkdir(parents=True, exist_ok=False)
    sources = {"before": args.baseline_src.resolve(), "after": ROOT / "src"}
    records = []
    for index, arm in enumerate(("before", "after", "after", "before")):
        src = sources[arm]
        out = args.out / f"{index}-{arm}.json"
        env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((str(src), str(ROOT), os.environ.get("PYTHONPATH", ""))),
            OMP_NUM_THREADS="1",
            OPENBLAS_NUM_THREADS="1",
            MKL_NUM_THREADS="1",
            AETHER_TORCH_DTYPE="float32",
        )
        cmd = [
            sys.executable,
            "-B",
            __file__,
            str(args.bundle),
            str(out),
            "--index-sha256",
            args.index_sha256,
            "--worker",
            str(src),
            "--core",
            str(args.core),
            "--rounds",
            str(args.rounds),
        ]
        if index > 1:
            cmd.append("--reverse")
        subprocess.run(cmd, env=env, check=True)
        run = data(out)
        if run["runtime"] != tree_id(src / "aether", "*.py"):
            raise ValueError("worker source mismatch")
        records.append(run["families"])
        print(index, arm, run["runtime"], flush=True)
    failed = False
    with (args.out / "comparison.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "family",
                "status",
                "task",
                "executor",
                "before_0_ms",
                "after_0_ms",
                "after_1_ms",
                "before_1_ms",
                "observable_sha256",
            )
        )
        for key in sorted(records[0]):
            rows = [block[key] for block in records]
            states = {r["status"] for r in rows}
            if states == {"UNSUPPORTED"}:
                writer.writerow([key, "UNSUPPORTED"] + [""] * 7)
            elif (
                states == {"PASS"}
                and len({(r["observable"], r["executor"], r["kind"]) for r in rows}) == 1
            ):
                writer.writerow(
                    [
                        key,
                        "PASS",
                        rows[0]["kind"],
                        rows[0]["executor"],
                        *(r["median_ms"] for r in rows),
                        rows[0]["observable"],
                    ]
                )
            else:
                writer.writerow([key, "FAIL"] + [""] * 7)
                failed = True
    if failed:
        raise SystemExit("one or more family failures")


def main():
    """Run two blocks against a trusted, independently hashed fixture bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--core", type=int, required=True)
    parser.add_argument("--rounds", type=int, default=12)
    parser.add_argument("--baseline-src", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--reverse", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.rounds < 10 or args.out.exists() or args.bundle.resolve() in args.out.resolve().parents:
        parser.error("require ten rounds or more and a fresh path outside the bundle")
    if args.worker:
        worker(args)
    elif args.baseline_src:
        compare(args)
    else:
        parser.error("specify --baseline-src")


if __name__ == "__main__":
    main()
