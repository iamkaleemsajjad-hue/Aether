"""Recheck all hidden and pooler outputs of an admitted BERT encoder on the CPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from benchmark.paired_runtime import tree_id
from benchmark.research_t4.protocol import ROOT, digest
from transformers import AutoModel

from aether.compiler.numerical_admission import source_binding
from aether.core.aeg_format import AEGPackage
from aether.core.quality_gate import _check_hidden, read_gate
from aether.evaluation.admission_worker import _hidden_errors
from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine


def main():
    """Use only the pinned local SafeTensors files, IDs and measured runtime."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("provide a new output file")
    torch.set_num_threads(2)
    package = AEGPackage(args.artifact).load()
    package.verify_integrity()
    gate = read_gate(package)
    if not gate or gate["status"] != "passed" or gate["reference"]["task"] != "encoder":
        raise ValueError("expected a validated encoder")
    if source_binding(args.source) != gate["source"]:
        raise ValueError("source files changed")
    reference = AutoModel.from_pretrained(
        args.source,
        local_files_only=True,
        use_safetensors=True,
        trust_remote_code=False,
        attn_implementation="eager",
        dtype=torch.float32,
    ).eval()
    if reference.config.model_type != "bert" or not getattr(reference, "pooler", None):
        raise ValueError("requires a BERT encoder and pooler")
    ids = [
        token
        for sample in gate["samples"]
        for key in ("prompt_ids", "continuation_ids")
        for token in sample["input"][key]
    ]
    native = load_engine_from_path(args.artifact)
    portable = TorchEncoderAEGEngine(native, "cpu")
    report = {
        "runtime": tree_id(ROOT / "src/aether", "*.py"),
        "device": "cpu",
        "manifest": digest(args.artifact / "manifest.json"),
        "source": gate["source"]["digest"],
        "input_cycle": ids,
        "metrics": [],
    }
    with torch.inference_mode():
        for n in (32, 128, 256, 512):
            prompt = (ids * ((n + len(ids) - 1) // len(ids)))[:n]
            target = reference(torch.tensor([prompt]))
            for engine in (native, portable):
                hidden = _hidden_errors(
                    target.last_hidden_state[0].numpy(), engine.encode(prompt)[0]
                )
                pool = _hidden_errors(target.pooler_output.numpy(), engine.pooled(prompt))
                _check_hidden(hidden, n, reference.config.hidden_size)
                _check_hidden(pool, 1, reference.config.hidden_size)
                report["metrics"].append(
                    {"length": n, "engine": type(engine).__name__, "hidden": hidden, "pool": pool}
                )
                print(n, type(engine).__name__, hidden["max_abs"], pool["max_abs"], flush=True)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


if __name__ == "__main__":
    main()
