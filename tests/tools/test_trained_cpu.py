"""Protect checkpoint comparisons against retracing and invalid reference runs."""

from __future__ import annotations

import json

import numpy as np
import pytest
from benchmark import trained_cpu


@pytest.mark.parametrize(
    ("graphs", "calls", "breaks"),
    [(0, 0, 0), (2, 12, 0), (1, 12, 1), (1, 13, 0), (1, 0, 0)],
)
def test_graph_counter_change_disqualifies_warm_timing(graphs, calls, breaks):
    """Reject missing graphs, breaks and any retracing in the timed block."""
    warm = {"graphs": 1, "calls": 12, "breaks": 0}
    trained_cpu._steady(warm, warm)
    with pytest.raises(ValueError, match="graph"):
        trained_cpu._steady(warm, {"graphs": graphs, "calls": calls, "breaks": breaks})


class _ConstantModel:
    def __init__(self, mismatch=False):
        self.mismatch = mismatch

    def generate(self, prompt, count, batch):
        return [[1] * count for _ in range(batch)]

    def step(self, ids, cache=None):
        # Greedy IDs can agree even when the score distribution is wrong.
        score = 20 if self.mismatch else 1
        return np.array([0, score, -1], dtype=np.float32), len(ids)


def test_quality_rejects_changed_distributions_with_identical_greedy_ids(tmp_path, monkeypatch):
    """A top-one match alone must not qualify an engine."""
    records = {}
    for name in ("native", "manual", "torch_cpu"):
        folder = tmp_path / name
        folder.mkdir()
        model = _ConstantModel(mismatch=name == "native")
        monkeypatch.setattr(trained_cpu, "_adapter", lambda *_args, model=model: model)
        row = {"engine": name, "status": "measured"}
        trained_cpu._measure({"prompt": [2], "labels": [1, 2], "rounds": 3}, row, folder)
        assert len(row["calls"]) == 8
        records[name] = row
    trained_cpu._qualify(tmp_path, records)
    assert records["manual"]["status"] == records["torch_cpu"]["status"] == "passed"
    assert records["native"]["status"] == "failed"
    evidence = json.loads((tmp_path / "native/quality.json").read_bytes())
    assert evidence["ids_equal"] is True
    assert evidence["reports"]["teacher"]["passed"] is False


def test_missing_reference_leaves_raw_timings_incomplete(tmp_path):
    """Preserve raw measurements without promoting them to qualified results."""
    records = {
        "native": {"status": "measured", "median_tps": 42},
        "manual": {"status": "failed"},
        "inductor": {"status": "incomplete"},
    }
    trained_cpu._qualify(tmp_path, records)
    assert records["native"]["status"] == "incomplete"
    assert records["native"]["median_tps"] == 42
    assert records["manual"]["status"] == "failed"
    assert records["inductor"]["status"] == "incomplete"
