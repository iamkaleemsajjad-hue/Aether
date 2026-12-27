"""Replay a trusted architecture_matrix bundle on one explicitly selected device.

No source model, network, recompilation, precision changes or CPU substitution.
The portable Torch adapter is exercised directly, including on CPU.
"""

from __future__ import annotations

import argparse
import os
import platform
from pathlib import Path

import numpy as np

from .architecture_matrix import IDS, compare_array, decoder_adapter, fixture_status
from .paired_runtime import tree_id
from .research_t4.equivalence import metrics, summarize
from .research_t4.protocol import data, digest, revision, save


def select_device(kind, torch):
    """Verify a single FP32 device before deserializing any model weights."""
    from aether.backends.hardware_detector import _cuda_target_id, _rocm_cap_from_torch, detect_cpu

    if kind == "cpu":
        target = detect_cpu().target_id
        device, model = torch.device("cpu"), platform.processor()
    elif kind == "mps":
        if not torch.backends.mps.is_available() or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "1":
            raise RuntimeError("MPS unavailable or automatic CPU fallback enabled")
        target, device, model = "metal", torch.device("mps:0"), platform.machine()
    else:
        if bool(torch.version.hip) != (kind == "rocm"):
            raise RuntimeError(f"Torch build does not match requested backend {kind}")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
            raise RuntimeError("Expose exactly one available CUDA or HIP device")
        device = torch.device("cuda:0")
        props = torch.cuda.get_device_properties(0)
        model = props.name
        target = (
            _rocm_cap_from_torch(0, model, torch).target_id
            if kind == "rocm"
            else _cuda_target_id(props.major, props.minor)
        )
    probe = torch.ones((4, 4), dtype=torch.float32, device=device)
    out = probe @ probe
    if out.device != device or out[0, 0].item() != 4:
        raise RuntimeError("FP32 execution probe failed")
    return device, target, model


def read_index(folder, expected):
    """Require an independently supplied index hash and known registry keys."""
    from aether.core.model_families import MODEL_FAMILIES

    path = folder / "index.json"
    if digest(path) != expected:
        raise ValueError("index SHA-256 mismatch")
    index = data(path)
    keys = {f.key: f.kind.value for f in MODEL_FAMILIES}
    if index["precision"] != "FP32" or index["ids"] != IDS or not index["families"]:
        raise ValueError("incompatible or empty fixture index")
    for key, entry in index["families"].items():
        if key not in keys or entry["registry"]["kind"] != keys[key]:
            raise ValueError(f"unknown or mismatched family {key}")
        if entry["fixture_status"] != fixture_status(entry, index["check_batches"]):
            raise ValueError(f"inconsistent source results for {key}")
    return index


def checked_inputs(folder, entry):
    """Authenticate the local copies against the pinned inventory."""
    path = folder / "model.aeg"
    ref = folder / "reference.npy"
    if tree_id(path) != entry["artifact_sha256"] or digest(ref) != entry["reference_sha256"]:
        raise ValueError("artifact or source array SHA-256 mismatch")
    return path, np.load(ref, allow_pickle=False)


def check_tokens(engine, reference, entry, evidence, device):
    """Compare every prompt position and repeat the frozen generation workloads."""
    ids = np.asarray(IDS, dtype=np.int64)
    prefill, state = engine.forward(ids)
    if state.last_logits.device != device or state.length != len(ids):
        raise ValueError("prefill returned misplaced or incomplete state")
    state = None
    cached = []
    for i in range(len(ids)):
        score, state = engine.forward(ids[i : i + 1], state)
        if state.last_logits.device != device or state.length != i + 1:
            raise ValueError("cached step returned misplaced or incomplete state")
        cached.append(np.asarray(score)[-1].copy())
    expected = entry["source_ids"]
    labels = [*IDS[1:], expected[0]]
    replay = np.stack(cached)
    evidence["ids"] = list(map(int, engine.generate(ids, max_tokens=8, temperature=0.0)))
    evidence["ids_equal"] = evidence["ids"] == expected
    evidence["cache"] = compare_array(prefill, replay)
    passed = (
        evidence["ids_equal"]
        and evidence["cache"]["argmax_equal"]
        and evidence["cache"]["max_abs"] < 0.002
    )
    for name, observed in (("prefill", prefill), ("cached", replay)):
        item = evidence[name] = compare_array(reference, observed)
        item["metrics"] = summarize(
            [metrics(a, b, label) for a, b, label in zip(reference, observed, labels, strict=True)]
        )
        passed &= item["argmax_equal"] and item["metrics"]["passed"]
    if "batches" in entry:
        evidence["batches"] = []
        for group in entry["batches"]:
            prompts = [r["prompt"] for r in group["rows"]]
            actual = engine.generate_batch(prompts, max_tokens=group["output"], temperature=0.0)
            match = actual == [r["source_ids"] for r in group["rows"]]
            evidence["batches"].append({"ids": actual, "ids_equal": match})
            passed &= match
    return passed


def replay(folder, entry, evidence, device, target):
    """Load one diagnostic artifact with its declared portable executor."""
    import torch

    from aether.core.aeg_format import load_aeg_package
    from aether.runtime.aeg_loader import load_engine_from_package
    from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine, TorchSeq2SeqAEGEngine

    path, reference = checked_inputs(folder, entry)
    package = load_aeg_package(path)
    package.verify_integrity()
    if not package.supports_runtime_target(target) or not package.supports_portable_backend(
        "pytorch"
    ):
        raise ValueError(f"no portable Torch contract for {target}")
    source = load_engine_from_package(package, prepare_native_kernels=False, allow_uncertified=True)
    if type(source).__name__ != entry["executor"]:
        raise ValueError("loader class changed")
    kind = entry["registry"]["kind"]
    adapter = {"encoder": TorchEncoderAEGEngine, "encoder_decoder": TorchSeq2SeqAEGEngine}.get(kind)
    engine = (adapter or decoder_adapter(source))(source, str(device))
    if engine.embedding.device != device or engine.embedding.dtype != torch.float32:
        raise ValueError("weight placement or dtype mismatch")
    evidence.update(executor=type(engine).__name__, weights_device=str(engine.embedding.device))
    if adapter:
        ids = np.asarray(IDS, dtype=np.int64)
        if kind == "encoder":
            result = engine._encode_device(ids, None, None)[0]
        else:
            encoded = engine._encode(torch.as_tensor(ids, device=device))
            if encoded.device != device:
                raise ValueError("encoder output on wrong device")
            result = engine._decode(torch.tensor([0], device=device), encoded)
        if result.device != device:
            raise ValueError("output on wrong device")
        scores = evidence["observable"] = compare_array(reference, result.cpu().numpy())
        passed = scores["argmax_equal"] and scores["max_abs"] <= 1e-5
    else:
        passed = check_tokens(engine, reference, entry, evidence, device)
    evidence["output_device"] = str(device)
    if tree_id(path) != entry["artifact_sha256"]:
        raise ValueError("artifact changed during execution")
    return "PASS" if passed else "FAIL"


def main():
    """Record failures and interrupted families outside the read-only bundle."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--index-sha256", required=True)
    parser.add_argument("--device", choices=("cpu", "cuda", "rocm", "mps"), required=True)
    args = parser.parse_args()
    if args.out.exists() or args.bundle.resolve() in args.out.resolve().parents:
        parser.error("choose an unused output path outside the bundle")
    os.environ["AETHER_TORCH_DTYPE"] = "float32"
    import torch

    import aether

    torch.set_num_threads(1)
    torch.set_float32_matmul_precision("highest")
    index = read_index(args.bundle, args.index_sha256)
    report = {
        "index_sha256": args.index_sha256,
        "compiler_sha256": index["source_sha256"],
        "compiled_for": index["target"],
        "revision": revision(),
        "script_sha256": digest(Path(__file__)),
        "runtime_sha256": tree_id(Path(aether.__file__).parent, "*.py"),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "os": platform.platform(),
        "precision": "FP32",
        "requested": args.device,
        "families": {
            k: {
                "status": "UNSUPPORTED" if r["fixture_status"] == "UNSUPPORTED" else "INCOMPLETE",
                "source_status": r["fixture_status"],
                "artifact_sha256": r.get("artifact_sha256"),
            }
            for k, r in index["families"].items()
        },
    }
    try:
        device, target, model = select_device(args.device, torch)
        report.update(device=str(device), target=target, model=model)
        if device.type == "cuda":
            report.update(
                uuid=str(getattr(torch.cuda.get_device_properties(0), "uuid", "")),
                cuda=torch.version.cuda,
                hip=torch.version.hip,
            )
    except Exception as exc:
        report.update(error=str(exc))
        save(args.out, report)
        raise
    save(args.out, report)
    with torch.inference_mode():
        for key, row in report["families"].items():
            if row["source_status"] != "PASS":
                continue
            try:
                row["status"] = replay(
                    args.bundle / key, index["families"][key], row, device, target
                )
            except Exception as exc:
                row.update(status="FAIL", error=f"{type(exc).__name__}: {exc}")
            save(args.out, report)
            print(key, row["status"], row.get("error", ""), flush=True)
    statuses = {item["status"] for item in report["families"].values()}
    if "PASS" not in statuses or statuses & {"INCOMPLETE", "FAIL"}:
        raise SystemExit("Replay did not qualify. Inspect the saved report.")


if __name__ == "__main__":
    main()
