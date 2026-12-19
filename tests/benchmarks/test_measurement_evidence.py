"""Verify that reports do not infer evidence from missing or transformed measurements."""

from __future__ import annotations

import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest
from benchmark import runner
from benchmark.suite import analysis, worker
from benchmark.suite.engines.aether_engine import _weight_storage


def test_missing_device_measurement_is_unknown():
    """Partial telemetry cannot win a memory comparison."""
    devices = [{"index": 0, "peak_reserved_bytes": 19}, {"index": 1}]
    cell = {"measurement": {"gpu_peak": {"devices": devices}}}
    assert analysis._peak_device_bytes(cell) is None
    devices[1]["peak_reserved_bytes"] = 32
    assert analysis._peak_device_bytes(cell) == 51
    assert analysis._peak_device_bytes(cell, "peak_allocated_bytes") is None
    assert (
        runner._inference_delta(
            {"available": True, "devices": [{"index": 0, "allocated_bytes": 100}]},
            {"available": True, "devices": [{"index": 1, "peak_allocated_bytes": 130}]},
        )
        is None
    )


def test_encoded_weight_widths_are_read_from_artifact(tmp_path):
    """Mixed codecs must not be reported as the default precision."""
    assert _weight_storage(tmp_path) == ("unknown", None, None)
    directory = tmp_path / "weights" / "quantized"
    directory.mkdir(parents=True)
    tensor = {"precision": "BF16", "bits": 16}
    path = directory / "weight_index.json"
    path.write_text(json.dumps({"tensor_count": 1, "tensors": [tensor]}))
    assert _weight_storage(tmp_path) == ("bf16", 16, False)
    path.write_text(
        json.dumps({"tensor_count": 2, "tensors": [tensor, {"precision": "Q4_K_M", "bits": 4}]})
    )
    assert _weight_storage(tmp_path) == ("bf16+q4_k_m", None, True)


@pytest.mark.parametrize("source", ["engine output", "re-encoded from decoded text"])
def test_id_provenance_limits_correctness_claim(source):
    """Keep full text evidence when the runtime only returns text."""
    sample = {"status": "MEASURED", "text": "test", "token_ids": [1, 2]}
    payload = {
        "runs": [
            {"model": "m", "engine": analysis.REFERENCE, "correctness_sample": sample},
            {
                "model": "m",
                "engine": "aether",
                "correctness_sample": {**sample, "token_ids_source": source},
            },
        ]
    }
    case = analysis.correctness(payload, greedy=True)["cases"][0]
    expected = analysis.EXACT_MATCH if source == "engine output" else analysis.TEXT_MATCH
    assert case["classification"] == expected


def test_unequal_batches_count_real_work(monkeypatch):
    """Sum every iteration's rows, including short completions."""

    @contextmanager
    def timed(values):
        values.append(2.0)
        yield

    monkeypatch.setattr(runner.metrics, "timed", timed)
    monkeypatch.setattr(runner.gpu_monitor, "reset_peak_stats", lambda: None)
    monkeypatch.setattr(runner.gpu_monitor, "memory_snapshot", dict)
    rows = iter([[8, 8], [8, 2], [8, 4], [8, 8]])

    def generate(*args, **kwargs):
        return SimpleNamespace(
            prompt_tokens=10,
            completion_tokens=8,
            text="test",
            backend_metrics={"row_completion_tokens": next(rows)},
        )

    result = runner.measure_generation(
        SimpleNamespace(generate=generate),
        "example",
        max_new_tokens=8,
        temperature=0,
        top_p=1,
        top_k=0,
        seed=1,
        batch_size=2,
        warmup_iters=0,
        measure_iters=2,
        gpu_interval_s=0.05,
    )
    assert result["tokens_per_s"]["median"] == 5.5
    assert not result["completion_tokens_consistent"]
    assert worker._derive(result, 2, 0.01, None)["tpot_ms"] is None
    assert analysis.comparability({"uniform_work": False}, {})[0] == analysis.WORK_DIFFERENCE
