"""Prepare an FP32 GGUF from a local checkpoint and run the pinned llama.cpp CPU API."""

from __future__ import annotations

import argparse
import ctypes as ct
import os
import re
import subprocess
import sys
import time
import weakref
from pathlib import Path

import numpy as np

from .research_t4.protocol import data, digest, save

REVISION = "96585a55b40f7262bffabb0093e13ed3de24f4e7"  # b13741
I32 = ct.c_int32
INTS = ct.POINTER(I32)
FLOATS = ct.POINTER(ct.c_float)


class LlamaCPU:
    """Native greedy generation, independent cached and fresh-prefix logit checks."""

    def __init__(self, job: dict):
        settings = job["llama"]
        bridge = Path(settings["bridge"])
        model = Path(settings["model"])
        self._dll_dir = os.add_dll_directory(str(bridge.parent)) if os.name == "nt" else None
        self.lib = ct.CDLL(str(bridge))
        self.lib.bench_open.argtypes = [ct.c_char_p, ct.c_char_p, I32, I32, INTS]
        self.lib.bench_open.restype = ct.c_void_p
        self.lib.bench_close.argtypes = [ct.c_void_p]
        self.lib.bench_close.restype = None
        self.lib.bench_run.argtypes = [ct.c_void_p, I32, I32, INTS, I32, I32, INTS, FLOATS]
        self.lib.bench_run.restype = ct.c_int
        info = (I32 * 4)()
        capacity = len(job["prompt"]) + len(job["labels"])
        self.handle = self.lib.bench_open(
            os.fsencode(bridge.parent), os.fsencode(model), capacity, job["threads"], info
        )
        if not self.handle:
            raise RuntimeError("llama.cpp CPU context failed, inspect worker.log")
        self.close = weakref.finalize(self, self.lib.bench_close, self.handle)
        self.vocab, context, batch, ubatch = info
        if self.vocab != settings["vocab"] or context < capacity:
            raise ValueError("unexpected llama.cpp vocabulary or context capacity")
        self.metadata = {
            "executor": "llama.cpp",
            "device": "cpu",
            "threads": job["threads"],
            "weights": "F32",
            "kv": "F32",
            "gpu_layers": 0,
            "flash_attention": False,
            "context": context,
            "n_batch": batch,
            "n_ubatch": ubatch,
            "vocab": self.vocab,
            "revision": settings["revision"],
            "gguf_sha256": settings["gguf_sha256"],
        }
        self._last_slot = 0
        self._generation = [0, 0]

    def _run(self, ids, count, slot, past, logits=None):
        tokens = (I32 * len(ids))(*ids)
        output = (I32 * count)()
        code = self.lib.bench_run(
            self.handle,
            slot,
            past,
            tokens,
            len(ids),
            count,
            output,
            None if logits is None else logits.ctypes.data_as(FLOATS),
        )
        if code:
            raise RuntimeError(f"llama.cpp decode failed with bridge status {code}")
        self._last_slot = slot
        self._generation[slot] += 1
        return list(output)

    def generate(self, prompt, count, batch=1):
        """Run one request with a logically empty cache and no EOS stopping."""
        if batch != 1:
            raise ValueError("the CPU comparison requires batch one")
        return [self._run(prompt, count, 0, 0)]

    def step(self, ids, cache=None):
        """Keep the teacher cache alive across each independent prefix replay."""
        if cache is None:
            slot, past = 1 - self._last_slot, 0
        else:
            slot, past, generation = cache
            if generation != self._generation[slot]:
                raise ValueError("stale llama.cpp cache")
        row = np.empty(self.vocab, dtype=np.float32)
        self._run(ids, 1, slot, past, row)
        return row, (slot, past + len(ids), self._generation[slot])


def _neox_weights(source: Path, config: dict, tensors: dict) -> dict:
    """Check every learned GPT-NeoX tensor, reversing fused QKV head interleaving."""
    from safetensors import safe_open

    from aether.compiler.stage1_ingestion.safetensors_loader import SafeTensorsLoader

    names = {
        "embed_out": "output",
        "gpt_neox.embed_in": "token_embd",
        "gpt_neox.final_layer_norm": "output_norm",
        "attention.dense": "attn_output",
        "attention.query_key_value": "attn_qkv",
        "input_layernorm": "attn_norm",
        "post_attention_layernorm": "ffn_norm",
        "mlp.dense_4h_to_h": "ffn_down",
        "mlp.dense_h_to_4h": "ffn_up",
    }
    checked = set()
    buffers = []
    elements = 0
    for shard in SafeTensorsLoader(source).discover_files():
        with safe_open(shard, framework="numpy") as f:
            for key in sorted(f.keys()):
                layer = re.fullmatch(r"gpt_neox\.layers\.(\d+)\.(.+)", key)
                suffix = layer[2] if layer else key
                if layer and suffix in {
                    "attention.bias",
                    "attention.masked_bias",
                    "attention.rotary_emb.inv_freq",
                }:
                    buffers.append(key)
                    continue
                base, kind = suffix.rsplit(".", 1)
                name = (f"blk.{layer[1]}." if layer else "") + names[base] + "." + kind
                value = f.get_tensor(key)
                if base == "attention.query_key_value":
                    heads = config["num_attention_heads"]
                    width = config["hidden_size"] // heads
                    value = (
                        value.reshape(heads, 3, width, *value.shape[1:])
                        .swapaxes(0, 1)
                        .reshape(value.shape)
                    )
                actual = tensors[name].data
                if actual.shape != value.shape or name in checked:
                    raise ValueError(f"GGUF shape or mapping mismatch for {key}")
                for start in range(0, len(value), 512):
                    block = value[start : start + 512].astype(np.float32, copy=False)
                    if not np.array_equal(
                        block.view(np.uint32), actual[start : start + 512].view(np.uint32)
                    ):
                        raise ValueError(f"GGUF weight values differ for {key}")
                checked.add(name)
                elements += value.size
    if checked != set(tensors):
        raise ValueError("unaccounted GGUF tensors")
    return {
        "verified_tensors": len(checked),
        "verified_elements": elements,
        "buffers": sorted(buffers),
    }


def _inspect(source: Path, gguf_file: Path) -> dict:
    from gguf import GGMLQuantizationType, GGUFReader

    config = data(source / "config.json")
    reader = GGUFReader(str(gguf_file))
    tensors = {t.name: t for t in reader.tensors}
    if (
        not tensors
        or len(tensors) != len(reader.tensors)
        or any(t.tensor_type != GGMLQuantizationType.F32 for t in tensors.values())
    ):
        raise ValueError("expected unique, unquantized F32 GGUF tensors")
    arch = reader.fields["general.architecture"].contents()
    proof = {"architecture": arch, "vocab": config["vocab_size"], "tensor_count": len(tensors)}
    if config["model_type"] == "gpt_neox":
        if arch != "gptneox":
            raise ValueError("wrong GGUF architecture")
        proof.update(_neox_weights(source, config, tensors))
    return proof


def binding(folder: Path, bridge: Path, source_digest: str) -> dict:
    """Bind both orders to the same verified GGUF, source and native library files."""
    receipt = data(folder / "conversion.json")
    model = folder / "model.gguf"
    if (
        receipt["revision"] != REVISION
        or receipt["source"] != source_digest
        or receipt["gguf_sha256"] != digest(model)
    ):
        raise ValueError("llama.cpp conversion provenance or model digest mismatch")
    if not bridge.is_file():
        raise ValueError("missing llama.cpp benchmark bridge")
    libraries = {
        p.name: digest(p)
        for p in sorted(bridge.parent.iterdir())
        if p.is_file()
        and p.name.startswith(("libggml", "libllama", "ggml", "llama"))
        and (p.suffix in {".dll", ".dylib"} or ".so" in p.suffixes)
    }
    return {
        **receipt,
        "bridge": str(bridge.resolve()),
        "model": str(model.resolve()),
        "bridge_sha256": digest(bridge),
        "libraries": libraries,
    }


def main() -> None:
    """Convert from a fresh local source, preserving the converter log and receipt."""
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "checkout", "out"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    repo, source, out = args.checkout.resolve(), args.source.resolve(), args.out.resolve()
    git = ["git", "-C", str(repo)]
    if subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip() != REVISION:
        parser.error(f"use llama.cpp b13741 at {REVISION}")
    if subprocess.check_output(
        [*git, "status", "--porcelain", "--", "conversion", "gguf-py", "convert_hf_to_gguf.py"]
    ):
        parser.error("modified llama.cpp converter sources")
    sys.path.insert(0, str(repo / "gguf-py"))
    from aether.compiler.numerical_admission import source_binding

    out.mkdir(parents=True, exist_ok=False)
    model = out / "model.gguf"
    before = source_binding(source)
    start = time.monotonic()
    with (out / "conversion.log").open("x", encoding="utf8") as log:
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(repo / "convert_hf_to_gguf.py"),
                str(source),
                "--outtype",
                "f32",
                "--outfile",
                str(model),
            ],
            env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )
    elapsed = time.monotonic() - start
    proof = _inspect(source, model)
    if source_binding(source) != before:
        raise ValueError("source changed during GGUF conversion")
    proof.update(
        revision=REVISION,
        source=before["digest"],
        seconds=elapsed,
        bytes=model.stat().st_size,
        gguf_sha256=digest(model),
        tokenizer_sha256=digest(source / "tokenizer.json"),
    )
    save(out / "conversion.json", proof)
    print(proof)


if __name__ == "__main__":
    main()
