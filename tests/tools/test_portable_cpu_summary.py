"""Evidence validation for the paired CPU controls."""

import pytest
from benchmark.portable_cpu_comparison import measure
from benchmark.portable_cpu_summary import evaluate, summarize_folder


def _record():
    row = {"batch": 1, "prompt": list(range(1, 9)), "output": 8}
    capture = {"backend": "inductor", "graphs": 1, "breaks": 0, "calls": 8, "fullgraph": True}
    measure(
        dict.fromkeys(("manual", "inductor", "aether"), lambda: [[8] * 8]),
        4,
        0,
        row,
        lambda: capture.copy(),
    )
    for name, item in row["trials"].items():
        item["ms"] = [1.0, 3.0, 2.0, 2.0] if name == "aether" else [3.0, 2.0, 3.0, 4.0]
        item["median_ms"] = 2 if name == "aether" else 3
    return {
        "status": "failed",
        "device": "cpu",
        "precision": "FP32",
        "revision": "rev",
        "family": "llama",
        "fixture": {"artifact_sha256": "artifact"},
        "runtime": "runtime",
        "rounds": 4,
        "rows": [row],
    }


def test_keeps_completed_workloads_separate_from_worker_failure():
    """A later failure leaves earlier samples and the failure status intact."""
    rec = _record()
    result = evaluate(rec, 0)
    assert result["outcome"] == "PASS" and result["worker_status"] == "failed"
    assert result["speedup_vs_inductor"] == 1.5
    assert result["blocks_faster_than_inductor"] == 2
    assert result["pairs_faster_than_inductor"] == 3
    assert evaluate(rec, 1)["outcome"] == "INCOMPLETE"


@pytest.mark.parametrize(
    "fault", ["recompile", "unstable", "ids", "median", "pair", "short", "nan"]
)
def test_ineligible_run_never_produces_a_speedup(fault):
    """Recheck the evidence even when the worker had recorded an ID match."""
    rec = _record()
    row = rec["rows"][0]
    trial = row["trials"]["aether"]
    if fault == "recompile":
        row["compilation"]["graphs"] += 1
    elif fault == "unstable":
        trial["differences"] = {"1": [[7] * 8]}
    elif fault == "ids":
        trial["ids"][0][-1] = 9
    elif fault == "median":
        trial["median_ms"] = 50
    elif fault == "pair":
        row["order"][1] = row["order"][0]
    elif fault == "short":
        trial["ms"].pop()
    else:
        trial["ms"][0] = float("nan")
    result = evaluate(rec, 0)
    assert result["outcome"] == ("INCOMPLETE" if fault == "short" else "FAIL")
    assert "speedup_vs_inductor" not in result


def test_missing_partial_and_substituted_records(tmp_path):
    """Missing, truncated or mismatched files cannot qualify."""
    fixtures = {"llama": {"kind": "decoder", "status": "ready"}}

    def rows():
        return list(summarize_folder(fixtures, tmp_path, "trial", "auto"))

    assert len(rows()) == 3 and all(r["outcome"] == "NOT MEASURED" for r in rows())
    record = tmp_path / "trial-llama.json"
    record.write_text("{", encoding="utf8")
    assert all(r["outcome"] == "INCOMPLETE" for r in rows())
    record.write_text('{"family":"llama","fixture":{}}', encoding="utf8")
    assert all(r["outcome"] == "FAIL" for r in rows())
