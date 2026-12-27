"""Timing cannot qualify an unstable response or a retraced graph."""

import pytest
from benchmark.architecture_matrix import BATCH_CASES, compare_array, fixture_status
from benchmark.portable_cpu_comparison import generation_calls, measure


@pytest.mark.parametrize("compiled", [True, False])
def test_control_inventory_and_workload_are_explicit(compiled):
    class Control:
        def generate(self, prompt, output, batch):
            assert (prompt, output, batch) == ([1, 2], 3, 2)
            return [[4] * output] * batch

    class Candidate:
        def generate_batch(self, prompts, *, max_tokens, temperature, eos_token_id):
            assert prompts == [[1, 2], [1, 2]]
            assert (max_tokens, temperature, eos_token_id) == (3, 0.0, None)
            return [[4] * max_tokens] * len(prompts)

    calls = generation_calls(
        Control(), Control() if compiled else None, {"aether": Candidate()}, [1, 2], 3, 2
    )
    assert set(calls) == ({"aether", "manual", "inductor"} if compiled else {"aether", "manual"})
    assert all(call() == [[4] * 3] * 2 for call in calls.values())


def _record(kind):
    return {
        "registry": {"kind": kind, "level": "verified"},
        "stage": "executed",
        "integrity_after_replay": True,
        "cpu_compatible": True,
    }


def test_encoder_needs_both_executors_and_finite_source():
    record = _record("encoder")
    record["encoder"] = compare_array([[1, 0]], [[1, 0]])
    assert fixture_status(record, True) == "INCOMPLETE"
    record["portable"] = compare_array([[1, 0]], [[1, 0.1]])
    assert fixture_status(record, True) == "FAIL"
    record["portable"] = record["encoder"]
    assert fixture_status(record, True) == "PASS"
    with pytest.raises(ValueError, match="numerical"):
        compare_array([[float("nan")]], [[0]])


def test_matrix_rechecks_raw_ids_and_batch_coverage():
    record = _record("decoder")
    record["source_ids"] = [1] * 8
    for engine in ("cpu", "torch_cpu"):
        record[engine] = {
            "passed": True,
            "ids": [1] * 8,
            "metrics": {"passed": True},
            "cache_metrics": {"passed": True},
        }
    assert fixture_status(record, False) == "PASS"
    assert fixture_status(record, True) == "INCOMPLETE"
    record["batches"] = [
        {
            "lengths": lengths,
            "output": n,
            "passed": True,
            "rows": [
                {
                    "prompt": [1] * length,
                    "generated_ids": [1] * n,
                    "source_ids": [1] * n,
                    "passed": True,
                    "prefill": {"passed": True},
                }
                for length in lengths
            ],
        }
        for lengths, n in BATCH_CASES
    ]
    assert fixture_status(record, True) == "PASS"
    record["batches"][-1]["rows"][-1]["generated_ids"][-1] = 0
    assert fixture_status(record, True) == "FAIL"
    record["cpu"]["ids"][1] = 0
    assert fixture_status(record, False) == "FAIL"
    record["stage"] = "compile"
    record["error_type"] = "ValueError"
    assert fixture_status(record, False) == "FAIL"


def test_matched_pairs_reverse_order_and_keep_ids():
    row = {}
    measure(dict.fromkeys(("manual", "inductor", "aether"), lambda: [[4, 2]]), 4, 3, row)
    assert row["same_tokens"]
    assert row["order"][0] == row["order"][1][::-1]
    assert row["order"][2] == row["order"][3][::-1]
    for trial in row["trials"].values():
        assert trial["ids"] == [[4, 2]]
        assert len(trial["ms"]) == 4


@pytest.mark.parametrize("failure", ["warmup", "trial", "stable_difference"])
def test_disagreement_is_preserved(failure):
    row = {}
    seq = {"warmup": [1, 2, 1, 1], "trial": [1, 1, 2, 1], "stable_difference": [2] * 4}
    values = iter(seq[failure])
    measure({"manual": lambda: [[1]], "candidate": lambda: [[next(values)]]}, 2, 7, row)
    assert not row["same_tokens"]
    result = row["trials"]["candidate"]
    if failure == "stable_difference":
        assert result["stable"] and not result["ids_match"]
    else:
        assert result["differences"] == {"warmup" if failure == "warmup" else "0": [[2]]}


@pytest.mark.parametrize("graphs,breaks,calls", [(0, 0, 0), (2, 0, 5), (1, 1, 4), (1, 0, 0)])
def test_reject_missing_or_changed_capture(graphs, breaks, calls):
    states = iter(
        [
            {"graphs": 1, "breaks": 0, "calls": 4},
            {"graphs": graphs, "breaks": breaks, "calls": calls},
        ]
    )
    row = {}
    with pytest.raises(RuntimeError, match="Inductor"):
        measure(
            {"manual": lambda: [[1]], "inductor": lambda: [[1]]}, 2, 0, row, lambda: next(states)
        )
    assert len(row["trials"]["inductor"]["ms"]) == 2
    assert row["compilation"]["graphs"] == graphs
