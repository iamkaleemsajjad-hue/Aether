"""Protocol tests use tiny deterministic arrays, with no remote weights or GPU."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from benchmark.research_t4.equivalence import capture, compare, metrics
from benchmark.research_t4.protocol import MATRIX, MODELS, check_device, data, verified_inference
from benchmark.research_t4.report import aggregate, interval, pareto, validate_sample


class Toy:
    """Return only raw token IDs, never expose a tokenizer."""

    def __init__(self, shift=0):
        self.shift = shift

    def generate(self, prompt, count, batch):
        return [[1, self.shift][:count]] * batch

    def step(self, ids, cache=None):
        prefix = (cache or []) + ids
        return np.array([0.0, 1.0, 0.5]) if len(prefix) == 1 else np.array([1.0, 0.2, 0.5]), prefix


def test_trace_and_first_divergence(tmp_path):
    """Count the first differing prediction, not subsequent unpaired histories."""
    for k in (0, 1):
        capture(Toy(k), [0], [1, 2], tmp_path / str(k))
    baseline = tmp_path / "0"
    assert compare(baseline, baseline)["passed"]
    result = compare(baseline, tmp_path / "1")
    assert not result["passed"] and result["first_divergence"] == 1
    np.save(baseline / "fresh1.npy", np.array([3.0, 1.0, 0.0]))
    assert not compare(baseline, baseline)["passed"]


def test_vllm_score_visibility(tmp_path):
    """Normalized distributions cannot certify raw logits or missing cache evidence."""
    capture(Toy(), [0], [1, 2], tmp_path / "ref")
    fallback = SimpleNamespace(generate=Toy().generate, log_probs=lambda ids: Toy().step(ids)[0])
    capture(fallback, [0], [1, 2], tmp_path / "prob")
    result = compare(tmp_path / "ref", tmp_path / "prob")
    assert result["ids_equal"] and not result["passed"] and not result["full_logits_available"]


def test_near_tie_and_invalid_sample():
    """Small KL can conceal a changed argmax."""
    m = metrics([1.0, 1.0 + 1e-7], [1.0, 1.0 - 1e-7], 1)
    assert m["sensitive"] and m["kl"] < 0.0001 and m["ref_top"] != m["candidate_top"]
    with pytest.raises(ValueError):
        metrics([0.0, 1.0], [0.0, np.nan], 0)
    with pytest.raises(ValueError):
        validate_sample({"ms": 1, "ids": [[0], [1, 2]]}, 2, 2)
    assert interval([100, 101, 102]) == interval([100, 101, 102])


def test_pareto_excludes_failed_rows():
    """A fast failing implementation must not dominate valid evidence."""
    rows = [dict(qualified=i != 0, engine=str(i), rss=i + 1, tokens_s=100 - i) for i in range(3)]
    pareto(rows, "rss")
    assert "frontier" not in rows[0] and rows[1]["frontier"] and not rows[2]["frontier"]


def test_t4_uuid_and_visibility(monkeypatch):
    """Refuse a different physical GPU or two visible devices."""
    cuda = SimpleNamespace(
        device_count=lambda: 1,
        get_device_properties=lambda i: SimpleNamespace(
            name="Tesla T4", major=7, minor=5, uuid="abc", total_memory=16
        ),
    )
    monkeypatch.setitem(
        sys.modules,
        "torch",
        SimpleNamespace(
            cuda=cuda, version=SimpleNamespace(hip=None, cuda="test"), __version__="test"
        ),
    )
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-abc")
    assert check_device()["uuid"] == "GPU-abc"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-xyz")
    with pytest.raises(RuntimeError):
        check_device()
    cuda.device_count = lambda: 2
    with pytest.raises(RuntimeError):
        check_device()


def test_matrix_from_archived_notebook():
    """Every stored control workload must have a corresponding new setting."""
    root = Path(__file__).resolve().parents[2]
    notebook = json.loads((root / "benchmark/results/benchmark_results.ipynb").read_bytes())
    text = json.dumps(notebook["cells"][4]["outputs"])
    assert all(repo in text and sha in text and arch in text for repo, sha, arch in MODELS.values())
    old = data(root / "docs/measurements/kaggle-2026-09-audit.json")
    assert len(MATRIX) == 9
    assert set(MATRIX) == {(r["batch"], r["prompt"], r["output"]) for r in old["cells"]}


def test_gpu_audit_requires_two_forwards_on_the_same_card():
    record = dict(
        hardware=dict(uuid="GPU-a"),
        engine_info=dict(weight_bytes=12, device="cuda:0", precision="float16"),
        generation_device=dict(
            uuid="GPU-a",
            ids=[1, 2],
            logits=[dict(device="cuda:0", allocated=123), dict(device="cuda:0", allocated=124)],
        ),
    )
    assert verified_inference(record, "GPU-a")
    proof = record["generation_device"]
    proof["uuid"] = "GPU-b"
    assert not verified_inference(record, "GPU-a")
    proof["uuid"] = "GPU-a"
    proof["logits"][1]["device"] = "cpu"
    assert not verified_inference(record, "GPU-a")
    proof["logits"].pop()
    assert not verified_inference(record, "GPU-a")


def test_cpu_logits_fail_despite_declared_cuda():
    torch = pytest.importorskip("torch")
    from benchmark.research_t4.adapters import audit_generation

    def forward():
        return SimpleNamespace(logits=torch.zeros(1, 3))

    model = SimpleNamespace(forward=forward)

    def generate(*args):
        model.forward()
        return [[1, 2]]

    impl = SimpleNamespace(device="cuda:0", model=model, generate=generate)
    with pytest.raises(RuntimeError, match="CUDA logits"):
        audit_generation(impl, [1])
    assert model.forward is forward


@pytest.mark.cuda
def test_real_t4_probe_on_local_transformer(tmp_path, monkeypatch):
    """Optional execution test on a single visible physical T4, without Hub weights."""
    torch = pytest.importorskip("torch")
    if torch.cuda.device_count() != 1 or torch.cuda.get_device_name(0) not in (
        "Tesla T4",
        "NVIDIA T4",
        "NVIDIA Tesla T4",
    ):
        pytest.skip("requires a single visible T4")
    transformers = pytest.importorskip("transformers")
    from benchmark.research_t4.adapters import HF, audit_generation

    uuid = "GPU-" + str(torch.cuda.get_device_properties(0).uuid).removeprefix("GPU-")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", uuid)
    monkeypatch.setenv("T4_UUID", uuid)
    config = transformers.LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        eos_token_id=None,
    )
    transformers.LlamaForCausalLM(config).save_pretrained(tmp_path)
    for variant in ("manual", "reference", "transformers"):
        impl = HF(tmp_path, "cuda:0", variant=variant)
        prompt = [1, 2, 3]
        ids = impl.generate(prompt, 2)[0]
        proof = audit_generation(impl, prompt)
        assert proof["ids"] == ids == impl.generate(prompt, 2)[0]
        assert verified_inference(
            dict(hardware=check_device(), engine_info=impl.metadata(), generation_device=proof),
            uuid,
        )


def test_restricted_device_mask_and_nvml_identity(monkeypatch):
    from benchmark.gpu_monitor import _visible_handles
    from benchmark.suite.hardware import visible_devices

    for name in (
        "CUDA_VISIBLE_DEVICES",
        "HIP_VISIBLE_DEVICES",
        "AETHER_EXECUTION_DEVICES",
        "AETHER_FORCE_TENSOR_PARALLEL",
    ):
        monkeypatch.setenv(name, "1,0")
    assert visible_devices(1)["CUDA_VISIBLE_DEVICES"] == "1"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert visible_devices(1)["CUDA_VISIBLE_DEVICES"] == ""
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda i: SimpleNamespace(uuid="b"),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(cuda=cuda, version=SimpleNamespace()))
    nvml = SimpleNamespace(nvmlDeviceGetHandleByUUID=lambda u: {"GPU-b": 1}[u])
    assert _visible_handles(nvml) == [1]


def test_archived_jobs_are_reproducible():
    """Include every pinned CPU row, including the prior runtime."""
    base = Path(__file__).resolve().parents[2] / "research/t4/evidence/50467416342/raw"
    for name in MODELS:
        audit, _ = aggregate(base / name)
        assert len(audit["rows"]) == 4
        assert not audit["errors"], audit["errors"]
