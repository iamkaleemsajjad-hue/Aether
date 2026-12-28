"""The longer CPU check must be bound to both saved FP32 trajectories."""

import hashlib

import numpy as np
import pytest
from benchmark.research_t4.protocol import save
from tools.verify_paired_continuations import _long_job, _trajectory, matches


def test_extended_history_does_not_mutate_original_prompt():
    """Construct the shape measured in the paired-storage workload."""
    job = {"batch": 1, "threads": 2, "dtype": "float32", "labels": [2, 1], "prompt": [3]}
    extended = _long_job(job)
    assert extended["prompt"] == [3] * 4
    assert extended["labels"] == [2, 1] * 8
    assert job["prompt"] == [3]
    with pytest.raises(ValueError):
        _long_job(dict(job, dtype="float16"))


def test_saved_incomplete_wrong_or_duplicated_workload_cannot_qualify():
    """Missing steps, mismatched capture and broken bindings must fail."""
    fresh = {"ids": [1, 3], "hashes": ["a", "b"]}
    query = {"prompt": [4, 4], "count": 2, "status": "passed", "captures": [fresh, fresh]}
    job = {
        "runtime_sha256": "r",
        "binding": {"manifest": "a"},
        "threads": 2,
        "seed": 11,
        "prompt": [4, 4],
        "labels": [9, 3],
    }
    pair = {
        "engine": "native",
        "runtime": "r",
        "binding": job["binding"],
        "threads": 2,
        "seed": 11,
        "workloads": [query],
        "packed": {"gemv_calls": 1},
    }
    assert matches(job, "native", pair, fresh)
    assert not matches(job, "native", pair, dict(fresh, hashes=["a", "c"]))
    assert not matches(job, "native", dict(pair, workloads=[query, query]), fresh)
    assert not matches(job, "native", dict(pair, seed=12), fresh)
    assert not matches(job, "native", dict(pair, packed={}), fresh)
    query["captures"] = [fresh, dict(fresh, ids=[1, 2])]
    assert not matches(job, "native", pair, fresh)


def test_replay_checks_logits_before_hashing(tmp_path):
    """Reject nonfinite scores, dtype changes and incorrect greedy decisions."""
    traces = tmp_path / "traces"
    save(traces / "ids.json", {"ids": [1]})
    values = np.array([-1.0, 2.0], dtype="f4")
    np.save(traces / "free0.npy", values)
    assert _trajectory(tmp_path, 1) == {
        "ids": [1],
        "hashes": [hashlib.sha256(values.tobytes()).hexdigest()],
    }
    for bad in (values.astype("f8"), values[::-1], values * np.nan):
        np.save(traces / "free0.npy", bad)
        with pytest.raises(ValueError):
            _trajectory(tmp_path, 1)
