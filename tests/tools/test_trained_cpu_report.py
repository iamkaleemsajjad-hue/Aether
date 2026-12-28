"""Regression tests for the trained-checkpoint evidence gates."""

from __future__ import annotations

import json

import numpy as np
import pytest

from tools import paired_storage, plan_trained_cpu, trained_cpu_report


def _evidence():
    ids = [1, 3]
    calls = [
        {"tag": tag, "ms": 1.0, "ids": ids[:1] if tag == "one" else ids}
        for tag, n in (("first", 1), ("warmup", 1), ("timed", 10), ("one", 10))
        for _ in range(n)
    ]
    row = {"status": "passed", "calls": calls, "returncode": 0}
    gate = {"passed": True, "reference_ids": ids, "candidate_ids": ids, "ids_equal": True}
    return row, gate


@pytest.mark.parametrize("change", ["missing", "short", "nan", "diverged", "failed", "absent"])
def test_recompute_preserves_bad_or_missing_observations(change):
    """Missing or inconsistent calls cannot enter a throughput ranking."""
    row, gate = _evidence()
    verify = trained_cpu_report.verify
    assert verify(row, gate, [1, 3], 10, 2) == "passed"
    if change == "missing":
        row["calls"].pop()
    elif change == "short":
        row["calls"][3]["ids"] = [1]
    elif change == "nan":
        row["calls"][3]["ms"] = float("nan")
    elif change == "diverged":
        row["calls"][3]["ids"] = [1, 2]
    elif change == "failed":
        row["status"] = "failed"
    else:
        gate.clear()
    assert verify(row, gate, [1, 3], 10, 2) == (
        "incomplete" if change in ("missing", "absent") else "failed"
    )


def test_require_all_three_trace_streams(tmp_path):
    """Include fresh prefixes and array headers in the equality test."""
    folders = [tmp_path / name / "traces" for name in ("native", "native_packed")]
    for path in folders:
        path.mkdir(parents=True)
        for prefix in ("teacher", "free"):
            np.save(path / (prefix + "0.npy"), np.ones(2, np.float32))
    check = trained_cpu_report.projections
    assert check(tmp_path, "native_packed", 1) is None
    for path in folders:
        np.save(path / "fresh0.npy", np.ones(2, np.float32))
    assert check(tmp_path, "native_packed", 1) == (3, 3)
    np.save(folders[1] / "fresh0.npy", np.ones(2, np.float64))
    assert check(tmp_path, "native_packed", 1) == (2, 3)


def test_replay_detects_missing_or_tampered_raw_logits(tmp_path):
    """Invalidate an unchanged JSON summary if the actual observations disagree."""
    row, gate = _evidence()
    job = {
        "prompt": [2],
        "labels": [1, 3],
        "rounds": 10,
        "runtime_sha256": "tree",
        "benchmark_sha256": "runner",
    }
    step = {"ids_equal": True, "step_ms": [0.5, 0.5]}
    row.update(engine="native", step_profile={"passed": True, "runs": [step] * 10})
    row["backend"] = {"native_kernels": True, "executor": "CPUExecutionEngine"}
    for engine in ("manual", "native"):
        folder = tmp_path / engine
        traces = folder / "traces"
        traces.mkdir(parents=True)
        (folder / "quality.json").write_text(json.dumps(gate))
        (traces / "ids.json").write_text(json.dumps({**job, "raw": True, "ids": [1, 3]}))
        for i, top in enumerate([1, 3]):
            for kind in ("free", "teacher", "fresh"):
                np.save(traces / f"{kind}{i}.npy", np.eye(4, dtype=np.float32)[top])

    def status():
        return trained_cpu_report.replay(tmp_path, job, "native", row, [1, 3])[0]

    assert status() == "incomplete"
    record = tmp_path / "native/record.json"
    observed = {k: v for k, v in row.items() if k != "returncode"}
    observed["status"] = "measured"
    record.write_text(json.dumps(observed))
    assert status() == "passed"
    row["calls"][0]["ms"] = 0.001
    assert status() == "failed"
    row["calls"][0]["ms"] = 1.0
    row["backend"]["native_kernels"] = False
    record.write_text(json.dumps(observed))
    assert status() == "incomplete"
    row["backend"]["native_kernels"] = True
    record.write_text(json.dumps(observed))
    assert status() == "passed"
    missing = tmp_path / "native/traces/teacher1.npy"
    missing.unlink()
    assert status() == "incomplete"
    np.save(missing, np.array([0, 0, 0, 18], dtype=np.float32))
    assert status() == "failed"


def test_report_recomputes_each_step_metric_from_raw_times():
    """Copied scalar statistics must never override the individual observations."""
    result = trained_cpu_report._step_medians(
        {"first_ms": {"median": 999}, "runs": [{"step_ms": [5, 2, 8]}, {"step_ms": [10, 1, 4]}]},
        32,
    )
    assert result == {"first_ms": 7.5, "input_tps": 4800, "decode_tps": 300, "inter_token_ms": 3}


class _Decoder:
    def __init__(self, value=1.0):
        self.value = value

    def forward_step(self, ids, cache):
        return np.array([0, self.value], dtype=np.float32), len(ids)

    def generate_iter(self, ids, *, max_tokens, **kwargs):
        return [1] * max_tokens


def test_balanced_order_and_bitwise_gate():
    """A near miss in logits fails even when the greedy decisions agree."""

    def run(candidate):
        return paired_storage.experiment(
            [_Decoder(), candidate], False, [0, 1], 2, 10, 2026, [1, 1]
        )

    result = run(_Decoder())
    assert result["status"] == "passed"
    assert sum(s["first"] for s in result["samples"]) == 5
    assert run(_Decoder(1.00001))["status"] == "failed"


def test_export_binding_detects_graph_edits_and_capacity(tmp_path):
    """Verify the graph set, source identity and context before dispatch."""
    from benchmark.graph_cpu import FILES, binding
    from benchmark.research_t4.protocol import digest

    for name in FILES:
        (tmp_path / name).write_bytes(b"payload")
    contract = {"arithmetic_precision": "fp32", "max_context": 8}
    (tmp_path / "contract.json").write_text(json.dumps(contract))
    receipt = {"aeg_manifest": "original", "files": {n: digest(tmp_path / n) for n in FILES}}
    (tmp_path / "export.json").write_text(json.dumps(receipt))
    binding(tmp_path, "original", 8)
    with pytest.raises(ValueError):
        binding(tmp_path, "original", 9)
    with pytest.raises(ValueError):
        binding(tmp_path, "another", 8)
    (tmp_path / "decode.onnx").write_bytes(b"new")
    with pytest.raises(ValueError):
        binding(tmp_path, "original", 8)


def test_plan_counts_cold_start_once_and_respects_conversion_peak():
    """Low warm RSS cannot excuse a conversion that exceeds the budget."""
    row, _ = _evidence()
    row.update(loaded={"peak_rss": 400}, after_timing={"peak_rss": 200}, load_seconds=0.5)
    row["calls"][0]["ms"] = 12.5
    assert "reason" in plan_trained_cpu.cost(row, 10, 399)
    assert plan_trained_cpu.cost(row, 10, 400)["estimated_total_ms"] == 521.5
    row["loaded"].clear()
    assert "reason" in plan_trained_cpu.cost(row, 10, 400)


def test_plan_rejects_order_bias_stale_build_and_changed_logits():
    """A faster pooled median cannot qualify a stale or order-dependent plan."""
    job = {
        "runtime_sha256": "tree",
        "binding": {"manifest": "id"},
        "threads": 2,
        "prompt": [3],
        "seed": 7,
    }
    samples = [{"first": i % 2, "plain_ms": 5, "packed_ms": 4} for i in range(10)]
    captures = [{"hashes": ["a"], "ids": [2]} for _ in range(2)]
    workload = {
        "prompt": [3],
        "count": 1,
        "captures": captures,
        "status": "passed",
        "source_ids": [2],
        "samples": samples,
    }
    pair = {
        "runtime": "tree",
        "seed": 7,
        "binding": job["binding"],
        "threads": 2,
        "engine": "native",
        "packed": {"gemv_calls": 20},
        "workloads": [workload],
    }

    def check(record):
        return plan_trained_cpu._paired(
            job, record, "native", [2], capture={"hashes": ["a"], "ids": [2]}
        )

    assert check(pair) is None
    assert check({**pair, "runtime": "old"})
    assert check({**pair, "seed": 8})
    for cap in captures:
        cap["hashes"] = ["unrelated"]
    assert "logits" in check(pair)
    for cap in captures:
        cap["hashes"] = ["a"]
    for trial in samples[:6:2]:
        trial["packed_ms"] = 6
    assert "orders" in check(pair)
    captures[1]["hashes"] = ["b"]
    assert "logits" in check(pair)
