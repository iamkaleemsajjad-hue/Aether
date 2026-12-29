"""Count actual fast-path calls in a separate untimed fixture replay."""

from __future__ import annotations

import argparse
import csv
import sys
from collections import Counter
from pathlib import Path

import torch
from benchmark.portable_replay import read_index, select_device
from family_latency import measure

from aether.runtime.seq2seq_engine import _cross_projection_slots
from aether.runtime.torch_engine import TorchAEGEngine, _greedy_token_ids


def profile(folder, entry, target):
    """Use code identity so imported aliases are observed without replacing operations."""
    counts = Counter()

    def record(frame, event, value):
        code = frame.f_code
        if code is _greedy_token_ids.__code__:
            if event == "call":
                counts["greedy"] += 1
            elif event == "c_call" and value.__name__ == "max":
                counts["row_max"] += 1
        elif code is TorchAEGEngine._signed_half_rope.__code__ and event == "call":
            counts["signed_rotation"] += 1
        elif code is _cross_projection_slots.__code__ and event == "return":
            counts["cross_pairs"] += value

    previous = sys.getprofile()
    try:
        sys.setprofile(record)
        observed = measure(folder, entry, target, 1)
    finally:
        sys.setprofile(previous)
    return [
        observed["observable"],
        len(observed["samples"]),
        *(counts[k] for k in ("greedy", "row_max", "signed_rotation", "cross_pairs")),
    ]


def main():
    """Run outside timing. Check fixture identity and replay accuracy as usual."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args()
    if args.bundle.resolve() in args.out.resolve().parents:
        parser.error("choose a new output file outside the original bundle")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.set_float32_matmul_precision("highest")
    _, target, _ = select_device("cpu", torch)
    index = read_index(args.bundle, args.index_sha256)
    with args.out.open("x", encoding="utf8", newline="") as stream, torch.inference_mode():
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(
            (
                "family",
                "status",
                "observable_sha256",
                "requests",
                "greedy",
                "row_max",
                "signed_rotation",
                "cross_pairs",
            )
        )
        for key, entry in index["families"].items():
            if entry["fixture_status"] != "PASS":
                writer.writerow([key, entry["fixture_status"]] + [""] * 6)
                continue
            writer.writerow([key, "PASS", *profile(args.bundle / key, entry, target)])


if __name__ == "__main__":
    main()
