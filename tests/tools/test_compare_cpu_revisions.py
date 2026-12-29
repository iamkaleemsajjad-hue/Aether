"""Regression checks for trained revision and request-interleaved comparisons."""

from contextlib import contextmanager

import pytest

from tools import compare_cpu_revisions as study


def test_order_balanced_in_adjacent_rounds():
    """Seeded schedule controls the first-worker advantage."""
    orders = list(study._pairs("candidate", "control", 40, 13))
    assert orders == list(study._pairs("candidate", "control", 40, 13))
    assert len(set(orders)) == 2
    assert all(orders[i] == orders[i + 1][::-1] for i in range(0, 40, 2))


def test_require_every_reference_array(tmp_path):
    """A changed teacher row or missing full-prefix capture must be detected."""
    before, after = (tmp_path / name for name in ("before", "after"))
    for path in (before, after):
        path.mkdir()
        for kind in ("free", "teacher", "fresh"):
            for step in range(2):
                (path / f"{kind}{step}.npy").write_bytes(b"test")
    assert all(study._compare_bits(before, after, 2).values())
    (before / "teacher1.npy").write_bytes(b"other")
    assert not study._compare_bits(before, after, 2)["teacher1.npy"]
    (after / "fresh1.npy").unlink()
    with pytest.raises(FileNotFoundError):
        study._compare_bits(before, after, 2)


@pytest.mark.parametrize("problem", ["ids", "logits", "packed", "worker", None])
def test_interleaved_run_keeps_unqualified_results_out_of_medians(tmp_path, monkeypatch, problem):
    """Require real kernel use, matching tokens and complete captured logits."""
    source, out = tmp_path / "base", tmp_path / "trial"
    reference = source / "manual" / "traces"
    expected = {"prompt": [8], "labels": [9, 1], "raw": True, "ids": [2, 1]}
    study.save(reference / "ids.json", expected)
    job = dict(expected, runtime_sha256="runtime")
    monkeypatch.setattr(study, "_job", lambda *_: job)
    monkeypatch.setattr(study, "_validate", lambda *_: None)
    monkeypatch.setattr(study, "_pin", lambda *_: [0, 1])
    monkeypatch.setattr(study, "tree_id", lambda *_: "runtime")
    monkeypatch.setattr(
        study, "compare", lambda *_: {"passed": True, "full_logits_available": problem != "logits"}
    )

    @contextmanager
    def resident(job, name, folder):
        def command(op=None):
            if op == "generate":
                if problem == "worker":
                    raise TimeoutError("timeout")
                return {"ms": 10, "ids": [2, 9] if problem == "ids" else [2, 1]}
            if op == "capture":
                study.save(folder / name / "traces" / "ids.json", expected)
            return {"packed": {"gemv_calls": 0 if problem == "packed" else 5}}

        yield command

    monkeypatch.setattr(study, "_resident", resident)

    def run():
        study.interleave(source, out, "torch_packed", 10, 472, [0, 1])

    if problem:
        with pytest.raises((TimeoutError, ValueError)):
            run()
        report = study.data(out / "results.json")
        assert report["status"] == "failed" and report["error"]
        assert "median_tps" not in report
    else:
        run()
        report = study.data(out / "results.json")
        assert report["status"] == "passed"
        assert report["median_tps"] == {"torch_packed": 200, "llama_cpp": 200}
        assert len(report["samples"]) == 28
    with pytest.raises(FileExistsError):
        run()
