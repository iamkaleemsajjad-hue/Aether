"""Verify every learned F32 GGUF tensor used by the CPU control.

Run this against the trusted source, converter checkout and fresh conversion.
Supports the dense Llama shapes below and the benchmark's GPT-NeoX mapping.
Fail closed on other architectures, unrecognized weights or quantized tensors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
from benchmark.llama_cpu import REVISION, _inspect
from benchmark.research_t4.protocol import data, digest

_LAYERS = {
    "input_layernorm": "attn_norm",
    "post_attention_layernorm": "ffn_norm",
    "mlp.gate_proj": "ffn_gate",
    "mlp.up_proj": "ffn_up",
    "mlp.down_proj": "ffn_down",
    "self_attn.q_proj": "attn_q",
    "self_attn.k_proj": "attn_k",
    "self_attn.v_proj": "attn_v",
    "self_attn.o_proj": "attn_output",
}
_ROOTS = {"model.embed_tokens": "token_embd", "model.norm": "output_norm", "lm_head": "output"}


def _mapping(key: str, config: dict) -> tuple[str, int]:
    name, _, kind = key.rpartition(".")
    if kind not in ("weight", "bias"):
        raise ValueError(f"unknown tensor role {key}")
    layer = re.fullmatch(r"model\.layers\.(\d+)\.(.+)", name)
    if layer is None:
        if name not in _ROOTS:
            raise ValueError(f"unknown model parameter {name}")
        return f"{_ROOTS[name]}.{kind}", 0
    if int(layer[1]) >= config["num_hidden_layers"] or layer[2] not in _LAYERS:
        raise ValueError(f"unknown layer parameter {name}")
    role = _LAYERS[layer[2]]
    heads = 0
    if role in ("attn_q", "attn_k"):
        heads = config["num_attention_heads"]
        if role == "attn_k":
            heads = config.get("num_key_value_heads", heads)
        if type(heads) is not int or heads <= 0:
            raise ValueError("invalid head count")
    return f"blk.{layer[1]}.{role}.{kind}", heads


def _blocks(actual, heads):
    """Undo the GGUF interleaving one head at a time for Q/K weights and biases."""
    if not heads:
        for start in range(0, len(actual), 512):
            yield start, actual[start : start + 512]
        return
    if len(actual) % (2 * heads):
        raise ValueError("unpaired rotary channels")
    width = len(actual) // heads
    for start in range(0, len(actual), width):
        head = actual[start : start + width]
        yield start, head.reshape(width // 2, 2, *head.shape[1:]).swapaxes(0, 1).reshape(head.shape)


def _compare(expected, actual: np.ndarray, heads: int) -> str:
    if list(actual.shape) != list(expected.get_shape()) or actual.dtype != np.float32:
        raise ValueError("wrong tensor geometry or dtype")
    checksum = hashlib.sha256()
    for start, block in _blocks(actual, heads):
        ref = expected[start : start + len(block)]
        if not ref.is_floating_point() or ref.element_size() > 4:
            raise ValueError("reference is not a supported floating weight")
        values = ref.float().numpy()
        if not np.isfinite(values).all() or not np.array_equal(values.view("u4"), block.view("u4")):
            raise ValueError(f"GGUF value mismatch starting at row {start}")
        checksum.update(block.tobytes())
    return checksum.hexdigest()


def verify(source: Path, converted: Path) -> dict:
    """Verify source binding, model identity, mapping and complete tensor coverage."""
    from gguf import GGUFReader
    from safetensors import safe_open

    from aether.compiler.numerical_admission import source_binding
    from aether.compiler.stage1_ingestion.safetensors_loader import SafeTensorsLoader

    gguf = converted / "model.gguf"
    receipt = data(converted / "conversion.json")
    config = data(source / "config.json")
    binding = source_binding(source)["digest"]
    if (
        receipt["source"] != binding
        or receipt["revision"] != REVISION
        or digest(gguf) != receipt["gguf_sha256"]
    ):
        raise ValueError("conversion provenance mismatch")
    proof = _inspect(source, gguf)
    if config["model_type"] == "llama" and proof["architecture"] == "llama":
        tensors = {t.name: t.data for t in GGUFReader(str(gguf)).tensors}
        checked = {}
        for shard in SafeTensorsLoader(source).discover_files():
            with safe_open(shard, framework="pt", device="cpu") as archive:
                for key in sorted(archive.keys()):
                    target, heads = _mapping(key, config)
                    if key in checked or target not in tensors:
                        raise ValueError(f"missing or duplicate parameter {key}")
                    actual = tensors.pop(target)
                    check = _compare(archive.get_slice(key), actual, heads)
                    checked[key] = {
                        "name": target,
                        "sha256_fp32_unpermuted": check,
                        "elements": int(actual.size),
                    }
        if tensors or not checked:
            raise ValueError("unaccounted GGUF weights")
        proof.update(
            verified_tensors=len(checked),
            verified_elements=sum(r["elements"] for r in checked.values()),
            weights=checked,
        )
    elif config["model_type"] != "gpt_neox":
        raise ValueError("unverified GGUF architecture")
    if digest(gguf) != receipt["gguf_sha256"] or source_binding(source)["digest"] != binding:
        raise ValueError("model changed during verification")
    return {**proof, "source": binding, "gguf_sha256": receipt["gguf_sha256"], "revision": REVISION}


def main():
    """Write the separate proof only after verifying the entire model."""
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("source", "converted", "checkout", "out"):
        parser.add_argument("--" + field, type=Path, required=True)
    args = parser.parse_args()
    git = ["git", "-C", str(args.checkout)]
    if subprocess.check_output(
        [*git, "rev-parse", "HEAD"], text=True
    ).strip() != REVISION or subprocess.check_output(
        [*git, "status", "--porcelain", "--", "gguf-py"]
    ):
        parser.error("expected a clean pinned GGUF reader")
    sys.path.insert(0, str(args.checkout.resolve() / "gguf-py"))
    result = verify(args.source, args.converted)
    with args.out.open("x", encoding="utf8") as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
    print(result["verified_tensors"], result["verified_elements"], result["gguf_sha256"])


if __name__ == "__main__":
    main()
