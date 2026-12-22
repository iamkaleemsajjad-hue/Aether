"""Isolate CPU projection storage, first-use calibration and warm decode.

Run this script in separate Python processes with each checkout's src on PYTHONPATH.
Use --aeg and --request to replay eight reference IDs on an existing dense model.
The default synthetic fixture cannot establish trained accuracy or GPU savings.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import statistics
from pathlib import Path
from time import perf_counter

import numpy as np
import psutil
import torch


def _fixture(args):
    from aether.runtime.cpu_engine import CPUExecutionEngine, LayerWeights, ModelWeights

    rng = np.random.default_rng(10)

    def weights(n, k=64):
        return rng.normal(0, 0.05, (n, k)).astype(np.float32)

    layers = [
        LayerWeights(
            attention_norm=np.ones(64, np.float32),
            q_proj=weights(64),
            k_proj=weights(16 * args.kv_heads),
            v_proj=weights(16 * args.kv_heads),
            o_proj=weights(64),
            ffn_norm=np.ones(64, np.float32),
            gate_proj=weights(128),
            up_proj=weights(128),
            down_proj=weights(64, 128),
        )
        for _ in range(3)
    ]
    return CPUExecutionEngine(
        ModelWeights(
            embedding=weights(args.vocab),
            layers=layers,
            final_norm=np.ones(64, np.float32),
            lm_head=weights(args.vocab),
            context_length=args.context + 16,
        ),
        num_heads=4,
        num_kv_heads=args.kv_heads,
    )


def _storage(host, engine):
    """Count live CPU projection payloads separately from process memory."""
    slots = {
        "qkv_weight": ("q_proj", "k_proj", "v_proj"),
        "gate_up_weight": ("gate_proj", "up_proj"),
        **{name: (name,) for name in (
            "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
        )},
    }
    groups = {}
    for layer, converted in zip(host.weights.layers, engine.layers, strict=True):
        for slot, names in slots.items():
            tensor = converted.get(slot)
            if tensor is None:
                continue
            array = tensor.detach().numpy()
            item = groups.setdefault(slot, {"total_bytes": 0, "separate_bytes": 0})
            item["total_bytes"] += array.nbytes
            if not all(np.shares_memory(array, getattr(layer, name)) for name in names):
                item["separate_bytes"] += array.nbytes
    return groups


def _request(path):
    data = json.loads(path.read_text(encoding="utf8"))
    for field in ("prompt", "expected"):
        ids = data[field]
        if not isinstance(ids, list) or not ids or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError(f"{field} must be a nonempty list of original token IDs")
    if len(data["expected"]) != 8:
        raise ValueError("expected must contain exactly eight reference token IDs")
    return data["prompt"], data["expected"]


def main():
    """Measure one isolated CPU process and save the original samples."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument("--context", type=int, default=128)
    parser.add_argument("--vocab", type=int, default=16384)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--kv-heads", type=int, choices=(1, 2, 4), default=2)
    parser.add_argument("--aeg", type=Path, help="Existing dense AEG directory")
    parser.add_argument("--request", type=Path, help="JSON containing prompt and expected IDs")
    parser.add_argument(
        "--diagnostic", action="store_true", help="Allow an uncertified research AEG"
    )
    args = parser.parse_args()
    if bool(args.aeg) != bool(args.request) or (args.diagnostic and not args.aeg):
        parser.error("provide both --aeg and --request for a trained replay")
    if args.repeats < 1 or args.batch < 1:
        parser.error("batch and repeats must be positive")
    if args.out.exists():
        raise FileExistsError(args.out)
    os.environ["AETHER_CACHE_DIR"] = str(args.out.resolve()) + ".cache"
    os.environ["AETHER_TORCH_DTYPE"] = "float32"
    torch.set_num_threads(2)
    import aether
    from aether.runtime.aeg_loader import load_engine_from_path
    from aether.runtime.kernel_strategy import CALIBRATION_VERSION
    from aether.runtime.torch_engine import TorchAEGEngine

    process = psutil.Process()

    def peak():
        info = process.memory_info()
        if hasattr(info, "peak_wset"):
            return info.peak_wset
        import resource

        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
            1 if platform.system() == "Darwin" else 1024
        )

    def memory():
        info = process.memory_info()
        return {"rss": info.rss, "peak_rss": peak(), "private": getattr(info, "private", None)}

    memory_samples = {"before": memory()}
    expected = None
    if args.aeg:
        prompt, expected = _request(args.request)
        manifest = hashlib.sha256((args.aeg / "manifest.json").read_bytes()).hexdigest()
        host = load_engine_from_path(
            args.aeg, prepare_native_kernels=False, allow_uncertified=args.diagnostic
        )
        fixture = f"AEG manifest sha256 {manifest}"
    else:
        host = _fixture(args)
        prompt = list(range(args.context))
        fixture = "seed10 / FP32 / 3 layers / width 64"
    memory_samples["host"] = memory()
    engine = TorchAEGEngine(host, "cpu")
    if engine.compute_dtype != torch.float32 or engine.device.type != "cpu":
        raise RuntimeError("expected CPU FP32 execution")
    memory_samples["promoted"] = memory()
    storage = _storage(host, engine)
    prompts = [prompt] * args.batch

    def run(count):
        start = perf_counter()
        ids = engine.generate_batch(prompts, max_tokens=count)
        return (perf_counter() - start) * 1000, ids

    initial = peak()
    first, ids = run(8)
    high = peak()
    memory_samples["first"] = memory()
    samples = []
    single = []
    warm_ids = []
    first_ids = []
    for _ in range(args.repeats):
        ms, outputs = run(8)
        warm_ids.append(outputs)
        samples.append(ms)
        ms, outputs = run(1)
        first_ids.append(outputs)
        single.append(ms)
    stable = (
        len(ids) == args.batch and all(len(row) == 8 for row in ids)
        and all(batch == ids for batch in warm_ids)
        and all(batch == [row[:1] for row in ids] for batch in first_ids)
    )
    memory_samples["warm"] = memory()
    tokens = torch.tensor(prompts)
    logits, _ = engine._forward_device(tokens[0], None, logits="last")
    result = {
        "source": str(aether.__file__),
        "version": CALIBRATION_VERSION,
        "torch": torch.__version__,
        "system": platform.platform(),
        "cpu": platform.processor(),
        "threads": torch.get_num_threads(),
        "fixture": fixture,
        "allow_uncertified": args.diagnostic,
        "projection_storage": storage,
        "process_bytes": memory_samples,
        "prompt_ids": prompt,
        "expected_ids": expected,
        "ids_equal": (stable and ids == [expected] * args.batch) if expected is not None else None,
        "stable": stable,
        "warm_ids": warm_ids,
        "one_token_ids": first_ids,
        "batch": args.batch,
        "prompt": len(prompt),
        "kv_heads": engine.num_kv_heads,
        "vocab": int(host.weights.embedding.shape[0]),
        "peak_before": initial,
        "peak_after": high,
        "delta_peak": high - initial,
        "first_ms": first,
        "samples_ms": samples,
        "one_token_ms": single,
        "warm_ms": statistics.median(samples),
        "ids": ids,
        "prefill_sha256": hashlib.sha256(logits.detach().numpy().tobytes()).hexdigest(),
        "calibration": engine.projection_report(),
    }
    with args.out.open("x", encoding="utf8") as f:
        json.dump(result, f, indent=2)
    if not stable or result["ids_equal"] is False:
        raise ValueError(f"greedy ID mismatch, inspect {args.out}")
    print(args.out, first, high - initial, result["warm_ms"], result["prefill_sha256"][:12])


if __name__ == "__main__":
    main()
