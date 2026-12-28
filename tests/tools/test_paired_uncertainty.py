"""Start order must be respected in within-worker latency diagnostics."""

import pytest
from tools.paired_uncertainty import summarize


def _workload():
    return {
        "status": "passed",
        "prompt": [4, 5],
        "count": 1,
        "captures": [{"hashes": ["h"], "ids": [9]} for _ in range(2)],
        "samples": [
            {"trial": i, "first": i % 2, "plain_ms": 1 + (i % 2), "packed_ms": 1.0}
            for i in range(10)
        ],
    }


def test_resampling_does_not_confound_order_with_layout():
    """A pure order effect must survive each resample in the same proportion."""
    report = summarize(_workload(), draws=1000)
    assert report["wins"] == 5
    assert report["plain_first_median"] == 1
    assert report["packed_first_median"] == 2
    assert report["drop_one_min"] == 1
    assert report["drop_one_max"] == 2
    assert report["median_ratio"] == report["resample_p025"] == report["resample_p975"] == 1.5


@pytest.mark.parametrize("issue", ["unbalanced", "duplicate", "invalid", "ids", "hash", "short"])
def test_never_compute_ratios_for_a_broken_pair(issue):
    """Invalid, missing and divergent measurements must remain unqualified."""
    w = _workload()
    if issue == "unbalanced":
        w["samples"][0]["first"] = 1
    elif issue == "duplicate":
        w["samples"][0]["trial"] = 1
    elif issue == "invalid":
        w["samples"][0]["plain_ms"] = float("nan")
    elif issue == "ids":
        w["source_ids"] = [6]
    elif issue == "hash":
        w["captures"][0]["hashes"][0] = "x"
    else:
        w["samples"].pop()
    with pytest.raises(ValueError):
        summarize(w, draws=1000)
