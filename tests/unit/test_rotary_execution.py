"""Run the experimental kernel in the complete decoder, including cached steps."""

import os

import numpy as np
import pytest
from cpu_family_fixtures import engine_for_family


def test_rotary_generation_and_cache(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("triton")
    from aether.runtime.torch_engine import TorchAEGEngine
    from benchmark.research_t4.rotary import RotaryExperiment

    if os.environ.get("TRITON_INTERPRET") == "1":
        device = "cpu"
    elif torch.cuda.is_available():
        device = "cuda:0"
        monkeypatch.setenv("AETHER_TORCH_DTYPE", "float16")
    else:
        pytest.skip("No GPU or explicitly enabled Triton interpreter")

    class Experimental(RotaryExperiment, TorchAEGEngine):
        pass

    host = engine_for_family("dense")
    baseline = TorchAEGEngine(host, device)
    candidate = Experimental(host, device)
    first = np.array([1, 3, 5, 2], dtype=np.int64)
    with torch.inference_mode():
        reference_cache = trial_cache = None
        for ids in (first, np.array([1]), np.array([2])):
            reference, reference_cache = baseline.forward(ids, reference_cache)
            trial, trial_cache = candidate.forward(ids, trial_cache)
            assert trial.tobytes() == reference.tobytes()
        rows = [first, first[-2:]]
        expected, _ = baseline.forward_batch(rows)
        actual, _ = candidate.forward_batch(rows)
        assert torch.equal(actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8))
        count = candidate.rotary_calls
        assert candidate.generate(first, max_tokens=4) == baseline.generate(first, max_tokens=4)
        assert candidate.rotary_calls > count and len(candidate.rotary_layouts) >= 3
