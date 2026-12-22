"""Regression checks for CPU storage accounting and reference-ID replay."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from benchmark.projection_study import _request, _storage  # noqa: E402


def test_cpu_storage_probe_distinguishes_shared_and_separate_weights():
    """Equal bytes in distinct allocations must still count toward memory use."""
    matrix = np.ones((10, 8), dtype=np.float32)
    host_layer = SimpleNamespace(q_proj=matrix[:6], k_proj=matrix[6:8], v_proj=matrix[8:])
    host = SimpleNamespace(weights=SimpleNamespace(layers=[host_layer]))
    for packed, extra in ((matrix, 0), (matrix.copy(), matrix.nbytes)):
        engine = SimpleNamespace(layers=[{"qkv_weight": torch.from_numpy(packed)}])
        report = _storage(host, engine)
        assert report["qkv_weight"] == {"total_bytes": matrix.nbytes, "separate_bytes": extra}


def test_request_requires_original_ids_and_fixed_length(tmp_path):
    """Reject text, booleans, invalid IDs and responses with the wrong length."""
    path = tmp_path / "request.json"
    expected = list(range(8))
    path.write_text(json.dumps({"prompt": [0], "expected": expected}))
    assert _request(path) == ([0], expected)
    for prompt, ids in (([], expected), ([True], expected), ([1], [1.0] * 8),
                        ([2], expected[:7]), ([-1], expected)):
        path.write_text(json.dumps({"prompt": prompt, "expected": ids}))
        with pytest.raises(ValueError):
            _request(path)
