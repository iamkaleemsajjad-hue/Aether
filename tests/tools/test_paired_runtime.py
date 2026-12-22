"""Only complete, order-balanced, same-output trials may be compared."""

from copy import deepcopy

import pytest
from benchmark.paired_runtime import summarize


def _pair():
    row = {
        "executor": "E",
        "shape": [8],
        "dtype": "int64",
        "ids": list(range(8)),
        "digest": "b" * 64,
        "ms": 4.0,
    }
    return {"before": row, "after": dict(row, ms=2.0)}


def _sample():
    return {"rounds": 2, "warmup": _pair(), "pairs": [_pair(), dict(reversed(_pair().items()))]}


def test_speed_is_paired_and_excludes_warmup():
    row = _sample()
    row["warmup"]["after"]["ms"] = 500
    row["pairs"][1]["before"]["ms"] = 10
    row["pairs"][1]["after"]["ms"] = 10
    assert summarize(row) == {
        "status": "matched",
        "before_ms": 7,
        "after_ms": 6,
        "median_speedup": 1.5,
        "faster_pairs": 1,
    }


@pytest.mark.parametrize(
    "field,value,status",
    [
        ("digest", "a" * 64, "output_changed"),
        ("shape", [4, 2], "output_changed"),
        ("ids", [9] * 8, "output_changed"),
        ("dtype", "int32", "output_changed"),
        ("executor", "Fallback", "different_executor"),
        ("ms", 0, "incomplete"),
        ("ms", float("nan"), "incomplete"),
        ("error", "OOM", "failed"),
    ],
)
def test_anomaly_in_one_request_disqualifies_entire_series(field, value, status):
    row = _sample()
    row["pairs"][1]["after"][field] = value
    assert summarize(row) == {"status": status}


def test_missing_and_unbalanced_observations_have_no_ratios():
    for key in ("warmup", "before", "after", "pair", "order"):
        row = _sample()
        if key == "warmup":
            del row[key]
        elif key == "pair":
            row["pairs"].pop()
        elif key == "order":
            row["pairs"][1] = deepcopy(row["pairs"][0])
        else:
            del row["pairs"][0][key]
        assert summarize(row) == {"status": "incomplete"}
