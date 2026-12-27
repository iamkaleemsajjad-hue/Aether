"""Immutable experiment inputs and content-addressed artifact checks."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import sys
from pathlib import Path

MODELS = {
    "smol": (
        "HuggingFaceTB/SmolLM2-135M-Instruct",
        "12fd25f77366fa6b3b4b768ec3050bf629380bac",
        "LlamaForCausalLM",
    ),
    "qwen": ("Qwen/Qwen3-0.6B", "c1899de289a04d12100db370d81485cdf75e47ca", "Qwen3ForCausalLM"),
    "neo": (
        "SummerSigh/GPTNeo350M-Instruct-SFT",
        "41ffbc30deb85c1f54a12f95dccc197642cf8752",
        "GPTNeoForCausalLM",
    ),
}
ENGINES = ("transformers", "manual", "aether", "vllm", "reference", "inductor")
HF_ENGINES = ("manual", "transformers", "reference", "inductor")
MATRIX = [(b, 256, 128) for b in (1, 2, 4, 8, 16)] + [
    (1, 32, 128),
    (1, 1024, 128),
    (1, 256, 32),
    (1, 256, 512),
]
SEED = 1234
PROTOCOL_VERSION = 3
BASE = "e96aaa3b97f7f2bfb15dec604b626bc615bcbbf8"
ROOT = Path(__file__).resolve().parents[2]


def ablation_engines(model, version):
    """Use the same matrix for scheduling and auditing archived evidence."""
    engines = ["aether", "split_qkv", "split_gate", "full_projection", "extra_product"]
    if version >= 2:
        engines.extend(["deferred_readback", "grouped_decode"])
    if version >= 3 and model in {"smol", "qwen"}:
        # GPT-Neo has learned positional embeddings.
        engines.append("fused_rotary")
    return engines


def rotary_executed(cell):
    """Missing or malformed counters cannot qualify an experimental run."""
    return all(
        type(cell.get(key)) is int and cell[key] > 0
        for key in ("rotary_calls", "rotary_layouts_checked")
    )


def read(path):
    return Path(path).read_text(encoding="utf8")


def data(path):
    return json.loads(read(path))


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n", encoding="utf8")
    tmp.replace(path)


def digest(path, git_blob=False):
    h = hashlib.sha1() if git_blob else hashlib.sha256()
    if git_blob:
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(2**20), b""):
            h.update(block)
    return h.hexdigest()


def revision():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def check_device():
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("Worker must see exactly one GPU")
    prop = torch.cuda.get_device_properties(0)
    uuid = str(getattr(prop, "uuid", "")).removeprefix("GPU-").lower()
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    requested = os.environ.get("T4_UUID", mask)
    if (
        not requested.startswith("GPU-")
        or not (mask == requested or mask.isdecimal())
        or requested[4:].lower() != uuid
        or prop.name not in ("Tesla T4", "NVIDIA Tesla T4", "NVIDIA T4")
        or (prop.major, prop.minor) != (7, 5)
        or torch.version.hip
    ):
        raise RuntimeError(f"Expected selected physical T4 UUID {requested}, got {prop}")
    return {
        "name": prop.name,
        "uuid": requested,
        "capacity": prop.total_memory,
        "cuda": torch.version.cuda,
        "torch": torch.__version__,
        "sm": [7, 5],
    }


def verified_inference(record, uuid):
    """Both model residency and observed prefill/decode must bind to this GPU."""
    info = record.get("engine_info", {})
    proof = record.get("generation_device", {})
    rows = proof.get("logits", [])
    return bool(
        uuid
        and record.get("hardware", {}).get("uuid") == uuid == proof.get("uuid")
        and info.get("precision") == "float16"
        and info.get("device") == "cuda:0"
        and info.get("weight_bytes", 0) > 0
        and len(rows) == 2
        and len(proof.get("ids", [])) == 2
        and all(r.get("device") == "cuda:0" and r.get("allocated", 0) > 0 for r in rows)
    )


def snapshot(model, work):
    """Verify each downloaded file against Hub Git blob or LFS identity before use."""
    from huggingface_hub import HfApi, hf_hub_download
    from transformers import AutoTokenizer

    from benchmark.prompts import make_prompt

    repo, sha, arch = MODELS[model]
    info = HfApi().model_info(repo, revision=sha, files_metadata=True)
    if info.sha != sha:
        raise ValueError("snapshot revision drift")
    dest = work / "sources" / model
    dest.mkdir(parents=True, exist_ok=False)
    hashes = {}
    for f in info.siblings:
        name = f.rfilename
        if "/" in name or not (
            name.endswith((".safetensors", ".json", ".model")) or name == "merges.txt"
        ):
            continue
        path = Path(hf_hub_download(repo, name, revision=sha, local_dir=dest))
        actual = digest(path)
        if f.lfs:
            if actual != f.lfs.sha256:
                raise ValueError(f"LFS mismatch: {name}")
        elif digest(path, True) != f.blob_id:
            raise ValueError(f"Git blob mismatch: {name}")
        hashes[name] = actual
    if not any(n.endswith(".safetensors") for n in hashes) or "tokenizer.json" not in hashes:
        raise ValueError("Missing exact SafeTensors or tokenizer.json")
    config = data(dest / "config.json")
    if config.get("architectures") != [arch]:
        raise ValueError(f"Architecture mismatch: {config.get('architectures')}")
    tok = AutoTokenizer.from_pretrained(dest, local_files_only=True, trust_remote_code=False)
    prompts = {}
    for n in (32, 256, 1024):
        text, _ = make_prompt(tok, n)
        ids = tok(text, add_special_tokens=False).input_ids
        if len(ids) != n:
            raise ValueError(f"prompt drift for length {n}")
        prompts[str(n)] = {"text": text, "ids": ids}
    labels = tok(
        " The results can be verified by repeating the measurements on the same hardware with the same input sequence.",
        add_special_tokens=False,
    ).input_ids
    if len(labels) < 16:
        raise ValueError("short labels")
    return dict(
        repo=repo,
        revision=sha,
        architecture=arch,
        files=hashes,
        prompts=prompts,
        labels=labels[:16],
        config=config,
    )


def verify(model, work, record):
    path = work / "sources" / model
    if (record["repo"], record["revision"], record["architecture"]) != MODELS[model]:
        raise ValueError("unexpected source")
    names = {p.name for p in path.iterdir() if p.is_file()}
    if names != set(record["files"]) or any(
        digest(path / k) != v for k, v in record["files"].items()
    ):
        raise ValueError("source corruption or replacement")
    return path


def compile_fresh(src, path, record, cpu):
    import time

    from aether import Compiler, CompilerConfig
    from aether.core.quality_gate import read_gate

    target = "cpu_avx2" if cpu else "cuda_sm70"
    cfg = CompilerConfig(
        targets=[target],
        precision="FP32" if cpu else "FP16",
        quality_mode="require_hf",
        quality_worker_timeout_s=1800,
        cache_dir=str(path.parent / (path.name + "-compiler-cache")),
    )
    if path.exists():
        raise FileExistsError(path)
    start = time.perf_counter()
    aeg = Compiler(cfg).compile(str(src), output_path=path)
    elapsed = time.perf_counter() - start
    aeg.verify_integrity()
    gate = read_gate(aeg)
    if not gate or gate["status"] != "passed" or not aeg.supports_runtime_target(target):
        raise ValueError("admission or selected target missing")
    if digest(path / "tokenizer/tokenizer.json") != record["files"]["tokenizer.json"]:
        raise ValueError("artifact tokenizer differs")
    idx = data(path / "weights/quantized/weight_index.json")
    if not idx["tensors"] or len(idx["tensors"]) != idx["tensor_count"]:
        raise ValueError("invalid tensor index")
    storage = sorted({str(t["precision"]) for t in idx["tensors"]})
    if storage != [cfg.precision]:
        raise ValueError(f"expected uniform {cfg.precision} AEG storage, got {storage}")
    return dict(
        seconds=elapsed,
        target=target,
        admission=gate,
        manifest=data(path / "manifest.json"),
        storage=storage,
        tensors=idx["tensor_count"],
        weight_index_sha256=digest(path / "weights/quantized/weight_index.json"),
        bytes=sum(p.stat().st_size for p in path.rglob("*") if p.is_file()),
    )


def environment(cpu):
    import psutil
    import torch

    import aether

    expected = ROOT / "src" if not os.environ.get("OLD_AETHER") else Path(os.environ["OLD_AETHER"])
    if not Path(aether.__file__).resolve().is_relative_to(expected.resolve()):
        raise RuntimeError("wrong Aether checkout")
    return dict(
        commit=revision(),
        source=str(aether.__file__),
        python=sys.version,
        os=platform.platform(),
        cpu=platform.processor(),
        ram=psutil.virtual_memory().total,
        threads=torch.get_num_threads(),
        torch=torch.__version__,
        gpu=None if cpu else check_device(),
        packages=subprocess.check_output(
            [sys.executable, "-m", "pip", "freeze"], text=True
        ).splitlines(),
    )
