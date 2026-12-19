"""Permanent cross-checks on the matched CPU study, with no model or network dependency."""

import ast
import json
from pathlib import Path

import pytest
from benchmark.research_t4.protocol import ENGINES, MODELS
from benchmark.universal_cpu import SHAPES, compare_brackets

ROOT = Path(__file__).resolve().parents[2]
EVIDENCE = ROOT / "research" / "universal"


def read(p):
    return json.loads(p.read_bytes())


@pytest.mark.parametrize("model", MODELS)
def test_confirmation_preserves_per_trial_identity(model):
    home = EVIDENCE / "evidence" / "50486200119" / model
    jobs = {k: read(home / (k + ".json")) for k in read(home / "order.json")}
    ref = jobs["transformers"]
    assert not read(home / "summary.json")["issues"]
    assert set(jobs) == {"manual", "transformers", "before", "candidate", "repeat"}
    assert len({jobs[k]["artifact"] for k in ("before", "candidate", "repeat")}) == 1
    for label, job in jobs.items():
        assert job["checkpoint"] == MODELS[model][1]
        assert job["source_digest"] == ref["source_digest"]
        assert job["status"] == "ok"
        for (p, n), cell, target in zip(SHAPES, job["cells"], ref["cells"], strict=True):
            assert (cell["prompt"], cell["output"]) == (p, n)
            expected = target["samples"][0]["ids"]
            assert len(expected) == n and all(type(v) is int for v in expected)
            assert len(cell["samples"]) == (7 if (p, n) == (32, 8) else 3)
            for sample in [*cell["samples"], cell["warmup"], cell["cold"], cell["probe"]]:
                assert sample["ids"] == expected and sample["ms"] > 0
            assert cell["memory"]["peak_rss"] > 0
            if "profile" in cell:
                profile = cell["profile"]
                assert profile["ids"] == expected
                assert len(profile["forwards"]) == (n if label == "candidate" else n + 1)
    assert all(v["passed"] for v in read(home / "summary.json")["quality"].values())


def test_registry_snapshot_covers_every_grade():
    from aether.core.model_families import MODEL_FAMILIES

    snapshot = read(EVIDENCE / "architecture_matrix.json")
    assert set(snapshot["families"]) == {f.key for f in MODEL_FAMILIES}
    for f in MODEL_FAMILIES:
        evidence = snapshot["families"][f.key]
        assert evidence["registry"]["level"] == f.level.value
        if f.level.value == "parity_verified":
            for mode in ("cpu", "torch_cpu"):
                assert evidence[mode]["passed"]
                assert evidence[mode]["ids"] == evidence["source_ids"]
        if f.level.value == "unsupported":
            assert evidence["stage"] == "refused_by_registry"


def test_machine_specific_review_does_not_mask_regressions():
    rows = [
        dict(engine=key, prompt=32, output=8, ms=latency, tok_s=8000 / latency, peak_rss=rss)
        for key, latency, rss in (
            ("before", 100, 1000),
            ("candidate", 125, 1040),
            ("repeat", 102, 1001),
        )
    ]
    review = compare_brackets(rows)
    assert {r["metric"] for r in review if r["review"]} == {"ms", "tok_s", "peak_rss"}
    rows[1].update(ms=101, tok_s=8000 / 101, peak_rss=1000)
    assert not any(r["review"] for r in compare_brackets(rows))


def test_fresh_kaggle_protocol():
    assert set(ENGINES) == {"reference", "manual", "transformers", "inductor", "vllm", "aether"}
    cells = read(ROOT / "benchmark" / "Aether-Universal-Optimization.ipynb")["cells"]
    assert len(cells) == 15
    for cell in cells:
        assert cell["cell_type"] == "code" and not cell["outputs"]
        ast.parse("".join(cell["source"]))
    assert "6b48cc1742493920e208c2c460417139017c5e82" in "".join(cells[1]["source"])


def test_notebook_respects_allocation_and_remaps_physical_t4():
    cell = read(ROOT / "benchmark" / "Aether-Universal-Optimization.ipynb")["cells"][0]
    tree = ast.parse("".join(cell["source"]))
    fn, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "select_t4"]
    namespace = {}
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<selection>", "exec"), namespace)
    choose = namespace["select_t4"]
    cards = [["0", "GPU-abc", "Tesla T4"], ["1", "GPU-xyz", "Tesla T4"]]
    assert choose(cards, None, 1) == cards[1]
    assert choose(cards, "1,0", None) == cards[1]
    assert choose(cards, "GPU-xyz", None) == cards[1]
    for mask in ("", "-1", "0", "GPU-abc"):
        with pytest.raises(RuntimeError):
            choose(cards, mask, 1)


@pytest.mark.parametrize("model", MODELS)
def test_fp16_cross_compiled_artifacts(model):
    record = read(EVIDENCE / "fp16-admission" / (model + ".json"))
    assert record["target"] == "cuda_sm70" and record["storage"] == ["FP16"]
    gate = record["admission"]
    assert gate["status"] == "passed"
    assert set(gate["measurements"]) == {"cpu", "torch_cpu"}
    for samples in gate["measurements"].values():
        assert samples
        for sample in samples.values():
            assert sample["tokens"]["agreement_rate"] == 1.0
            assert sample["logits"]["passed"] and sample["perplexity"]["passed"]
