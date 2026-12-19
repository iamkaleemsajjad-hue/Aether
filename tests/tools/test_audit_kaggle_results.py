"""Check that the published analysis can be regenerated from the saved outputs."""

import json
from pathlib import Path

import pytest
from tools.audit_kaggle_results import NOTEBOOK, audit

ROOT = Path(__file__).resolve().parents[2]


def test_archived_kaggle_results_reproduce_published_evidence():
    """Verify the notebook digest, all timing cells and the published paired ratios."""
    evidence = ROOT / "docs/measurements/kaggle-2026-09-audit.json"
    result = audit(ROOT / NOTEBOOK)
    assert result == json.loads(evidence.read_text(encoding="utf8"))
    assert len(result["cells"]) == 81
    assert sum(cell["n"] for cell in result["cells"]) == 810
    assert max(abs(cell["implied_vs_requested_percent"]) for cell in result["cells"]) <= 0.020


@pytest.mark.parametrize(
    ("old", "new", "error"),
    [
        ("| 1.615 GiB |", "| 1.615 MiB |", "invalid host memory"),
        ("| 0.633 GiB |", "| 0.632 GiB |", "reservation differs"),
        ("| MEASURED | 46.18 |", "| MEASURED | 46.19 |", "primary table differs"),
        ("| b1 p256 o128 | 10 |", "| b1 p256 o128 | 9 |", "repetition count"),
        ("| 16 | SUPPORTED | 674.99 |", "| 16 | UNKNOWN | 674.99 |", "incomplete workload"),
    ],
)
def test_inconsistent_tables_are_rejected(tmp_path, old, new, error):
    """Corrupt a single table entry without executing the notebook."""
    notebook = json.loads((ROOT / NOTEBOOK).read_bytes())
    report = next(
        output["data"]
        for output in notebook["cells"][4]["outputs"]
        if "text/markdown" in output.get("data", {})
    )
    markdown = "".join(report["text/markdown"])
    assert old in markdown
    report["text/markdown"] = markdown.replace(old, new, 1)
    path = tmp_path / "corrupt.ipynb"
    path.write_text(json.dumps(notebook), encoding="utf8")
    with pytest.raises(ValueError, match=error):
        audit(path)
