"""Smoke jobs must surface inference failures and retain diagnostic output."""

import json
import sys
from pathlib import Path

import pytest

from benchmarks import bench_suite


@pytest.mark.parametrize("outcome", ["refusal", "empty", "success"])
def test_smoke_status_and_report(
    outcome: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Retain the JSON output even when the CLI exits unsuccessfully."""
    report = tmp_path / "result.json"

    def measure(model_id: str, **kwargs: object) -> dict[str, object]:
        if outcome == "refusal":
            raise ValueError("admission refused")
        return {"model_id": model_id, "completion_tokens": 0 if outcome == "empty" else 4}

    monkeypatch.setattr(bench_suite, "benchmark_model", measure)
    monkeypatch.setattr(sys, "argv", ["bench_suite", "--smoke", "--output", str(report)])
    if outcome == "success":
        bench_suite.main()
    else:
        with pytest.raises(SystemExit) as error:
            bench_suite.main()
        assert error.value.code == 1
    (row,) = json.loads(report.read_text(encoding="utf-8"))
    if outcome == "refusal":
        assert row["error"] == "admission refused"
    else:
        assert row["completion_tokens"] == (0 if outcome == "empty" else 4)
