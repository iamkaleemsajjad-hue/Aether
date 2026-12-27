"""Qualification tests for the paired CPU replay."""

from copy import deepcopy

import pytest
from benchmark.profile_packed_decode import summarize


@pytest.fixture
def replay():
    """One complete pair with different cold measurements."""
    config = {
        "source": "src",
        "manifest": "manifest",
        "tokens": 2,
        "pairs": 1,
        "threads": 2,
        "repeats": 1,
        "diagnostic": False,
    }
    dense = {
        "torch": "test",
        "python": "test",
        "source": "src",
        "manifest": "manifest",
        "status": "ok",
        "weight_bytes": 2048,
        "load_s": 0.1,
        "threads": 2,
        "calls": [
            {"ms": 2.0, "warmup": True, "ids": [4, 1], "rss": 4096},
            {"ms": 6.0, "warmup": False, "ids": [4, 1], "rss": 3072},
        ],
        "steps": [
            {"ms": 2.0, "argmax": 4, "sha256": "0" * 64},
            {"ms": 1.0, "argmax": 1, "sha256": "1" * 64},
        ],
    }
    packed = deepcopy(dense)
    packed["plan"] = {"packed_decode": {"gemv_calls": 1}}
    packed["calls"][0]["ms"] = 1000.0
    packed["calls"][1]["ms"] = 4.0
    packed["weight_bytes"] = 1024
    return config, [dense, packed]


def test_ratio_excludes_warmup_and_marks_uncertified(replay):
    """The cold pass never enters a warm speedup."""
    config, rows = replay
    report = summarize(config, rows)
    assert report["median_speedup"] == 1.5
    worker = report["workers"]["packed"][0]
    assert worker["first_request_ms"] == 1000
    assert worker["replay_prefill_ms"] == 2
    assert worker["replay_median_cached_ms"] == 1
    assert worker["warm_tokens_per_s"] == 500
    assert worker["weight_bytes"] == 1024
    assert worker["rss_after_warm_bytes"] == 3072
    config["diagnostic"] = True
    assert summarize(config, rows)["status"] == "diagnostic"


@pytest.mark.parametrize(
    "cause",
    [
        "missing",
        "inactive",
        "ids",
        "scores",
        "changed",
        "unsupported",
        "nan",
        "timeout",
        "load",
        "rss",
        "double_packed",
        "fake_hash",
        "bool_id",
        "counter",
    ],
)
def test_no_speedup_for_invalid_comparison(replay, cause):
    """Do not rank unsupported, partial, invalid or numerically different work."""
    config, rows = replay
    packed = rows[1]
    if cause == "missing":
        rows.pop()
    elif cause == "inactive":
        del packed["plan"]
    elif cause == "counter":
        packed["plan"]["packed_decode"]["gemv_calls"] = -1
    elif cause == "load":
        del packed["load_s"]
    elif cause == "rss":
        del packed["calls"][1]["rss"]
    elif cause == "double_packed":
        rows[0]["plan"] = packed["plan"]
    elif cause == "fake_hash":
        for row in rows:
            row["steps"][0]["sha256"] = "z" * 64
    elif cause == "bool_id":
        packed["calls"][0]["ids"][1] = True
    elif cause == "ids":
        packed["calls"][1]["ids"][0] = 3
    elif cause == "scores":
        packed["steps"][1]["sha256"] = "4" * 64
    elif cause == "changed":
        packed["manifest"] = "different"
    elif cause == "nan":
        packed["calls"][0]["ms"] = float("nan")
    else:
        packed["status"] = cause
    assert "median_speedup" not in summarize(config, rows)
