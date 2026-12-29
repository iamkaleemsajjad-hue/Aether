"""Compare every saved final revision probe, independent of worker-reported verdicts."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path

import numpy as np

MODELS = {"p14-b": "Pythia-14M", "tiny-b": "Tiny-LLM", "final70": "Pythia-70M"}


def comparisons(study):
    """Identify the trained paired and isolated arms explicitly, excluding failed trials."""
    for key, model in MODELS.items():
        for trial, tokens in (("revision", 8), ("long-revision", 16)):
            yield model, trial, tokens, study / "final" / trial / key, "torch_packed"
        name = key if key != "final70" else "final70-repeat"
        for block in ("0", "1"):
            root = study / "final" / "long" / name / block
            yield model, "long-block-" + block, 16, root, "after-torch_packed"


def check(study):
    """Reject absent, nonfinite, truncated or nonidentical saved trajectories."""
    for model, trial, count, root, name in comparisons(study):
        before = root / "before-torch_packed" / "traces"
        after = root / name / "traces"
        expected = {f"{kind}{i}.npy" for i in range(count) for kind in ("free", "teacher", "fresh")}
        for folder in (before, after):
            if {p.name for p in folder.glob("*.npy")} != expected:
                raise ValueError(f"incomplete or unexpected trajectories in {folder}")
        original = json.loads((before / "ids.json").read_bytes())["ids"]
        new = json.loads((after / "ids.json").read_bytes())["ids"]
        if original != new or len(new) != count:
            raise ValueError(f"greedy mismatch for {model} in {trial}")
        for probe in sorted(expected):
            left = np.load(before / probe, allow_pickle=False)
            right = np.load(after / probe, allow_pickle=False)
            if not (
                left.dtype == right.dtype == np.float32 and left.shape == right.shape
                and left.size and np.isfinite(left).all() and left.tobytes() == right.tobytes()
            ):
                raise ValueError(f"invalid logits for {model} in {trial} at {probe}")
            yield {
                "model": model,
                "trial": trial,
                "probe": probe,
                "elements": left.size,
                "identical_fp32_sha256": hashlib.sha256(left.tobytes()).hexdigest(),
            }


def main():
    """Export checksums of the FP32 data excluding file headers."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    rows = list(check(args.study))
    with args.out.open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"Matched {len(rows)} arrays, {sum(r['elements'] for r in rows)} FP32 values")


if __name__ == "__main__":
    main()
