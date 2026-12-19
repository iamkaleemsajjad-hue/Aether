"""Measure scheduled layer parameters on a local Jamba AEG (no network access)."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import fields
from pathlib import Path

import numpy as np

from aether.runtime.aeg_loader import load_engine_from_path
from aether.runtime.hybrid_engine import HybridExecutionEngine
from aether.runtime.torch_engine import TorchHybridAEGEngine


def main() -> None:
    """Count layer tensors once and compare full versus incremental inference."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    engine = load_engine_from_path(args.artifact, allow_uncertified=True)
    if not isinstance(engine, HybridExecutionEngine):
        raise ValueError("expected hybrid weights")
    portable = TorchHybridAEGEngine(engine, "cpu")
    arrays = {}
    for layer in engine.weights.layers:
        for block in (layer.transformer, layer.mamba):
            if block is None:
                continue
            for item in fields(block):
                value = getattr(block, item.name)
                if isinstance(value, np.ndarray):
                    arrays[id(value)] = value.nbytes
    storage = {}
    for device_layer in portable.layers:
        for tensor in device_layer.values():
            if tensor is not None:
                buf = tensor.untyped_storage()
                storage[buf.data_ptr()] = buf.nbytes()
    result = {
        "manifest_sha256": hashlib.sha256(
            (args.artifact / "manifest.json").read_bytes()
        ).hexdigest(),
        "schedule": engine.layer_types,
        "numpy_layer_parameter_bytes": sum(arrays.values()),
        "torch_cpu_layer_storage_bytes": sum(storage.values()),
        "scope": "Per-layer parameters only. CPU and Torch may alias. Do not sum columns.",
    }
    ids = np.array([1, 2, 3], dtype=np.int64)
    reference, _ = engine.forward(ids)
    for label, runner in (("numpy", engine), ("torch_cpu", portable)):
        full, _ = runner.forward(ids)
        _, cache = runner.forward(ids[:-1])
        step, _ = runner.forward(ids[-1:], cache)
        np.testing.assert_allclose(reference, full, atol=2e-5, rtol=2e-5)
        np.testing.assert_allclose(full[-1], step[-1], atol=2e-5, rtol=2e-5)
        result[label] = {
            "full_sha256": hashlib.sha256(full.tobytes()).hexdigest(),
            "max_step_error": float(np.max(np.abs(full[-1] - step[-1]))),
            "greedy": int(full[-1].argmax()),
        }
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf8", newline="\n")


if __name__ == "__main__":
    main()
