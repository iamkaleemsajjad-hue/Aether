"""A loader benchmark must distinguish process memory from unmeasured data."""

from copy import deepcopy

import pytest
from benchmark.profile_aeg_load import summarize


def _trial():
    shared = {
        "manifest": "a",
        "executor": "Decoder",
        "numpy": "2",
        "rss_before": 10,
        "rss_loaded": 90,
        "peak_rss": 100,
    }
    pair = {
        "before": dict(shared, loader="b", load_ms=5.0),
        "after": dict(shared, loader="c", load_ms=4.0),
    }
    return {
        "manifest": "a",
        "loaders": {"before": "b", "after": "c"},
        "rounds": 2,
        "pairs": [pair, deepcopy(dict(reversed(pair.items())))],
    }


def test_load_trials_report_only_available_measurements():
    """A missing commit-charge counter must stay unmeasured."""
    run = _trial()
    run["pairs"][0]["before"].update(load_ms=6.0, peak_commit=120)
    report = summarize(run)
    assert report["status"] == "load_only"
    assert report["medians"]["before"] == {
        "load_ms": 5.5,
        "rss_loaded": 90,
        "peak_rss": 100,
        "peak_commit": None,
    }
    assert report["paired_ratio"] == 1.375


@pytest.mark.parametrize(
    "field,value,status",
    [
        ("loader", "x", "source_changed"),
        ("manifest", "z", "source_changed"),
        ("executor", "Other", "different_runtime"),
        ("numpy", "1", "different_runtime"),
        ("rss_loaded", None, "incomplete"),
        ("peak_commit", -1, "incomplete"),
        ("load_ms", float("nan"), "incomplete"),
        ("error", "worker failed", "failed"),
    ],
)
def test_invalid_load_never_contributes_a_ratio(field, value, status):
    """Disqualify ratios when just one worker changes its inputs or fails."""
    run = _trial()
    run["pairs"][1]["after"][field] = value
    assert summarize(run) == {"status": status}


def test_partial_or_unbalanced_load_series_is_unqualified():
    """Check alternating order and the exact number of paired samples."""
    run = _trial()
    run["pairs"][1] = deepcopy(run["pairs"][0])
    assert summarize(run) == {"status": "incomplete"}
    run["pairs"].pop()
    assert summarize(run) == {"status": "incomplete"}
