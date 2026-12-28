"""Recovery, evidence separation and per-operation comparison regressions."""

from __future__ import annotations

import hashlib
import shutil
from pathlib import Path

import pytest

from benchmark.research_t4.protocol import data, save
from benchmark.research_t4.recovery import experiment_lock, prepare
from benchmark.research_t4.report import aggregate

ARCHIVE = Path(__file__).resolve().parents[2] / "research/t4/evidence/50467416342/raw/smol"


def setup_worker(out, status="running"):
    path = out / "records/smol-warmup-manual-0.json"
    job = dict(
        record=str(path),
        out=str(out),
        model="smol",
        stage="warmup",
        engine="manual",
        cpu=True,
        block=0,
        commit="abc",
        source_digest="weights",
    )
    save(out / "jobs" / path.name, job)
    save(path, dict(**job, status=status, calibration_ms=[2, 3, 4]))
    return job, path


@pytest.mark.parametrize("status", ["running", "launching", "interrupted", "truncated", "short"])
def test_retry_preserves_original_bytes(tmp_path, status):
    job, path = setup_worker(tmp_path, status)
    if status == "truncated":
        path.write_bytes(b'{"model":')
    elif status == "short":
        save(path, dict(**job, status="ok", calibration_ms=[3]))
    log = tmp_path / "benchmark_logs" / (path.stem + ".txt")
    log.parent.mkdir()
    log.write_bytes(b"interrupted")
    original = path.read_bytes()
    with pytest.raises(FileExistsError):
        prepare(job)
    assert prepare(job, resume=True) is None
    attempt = tmp_path / "attempts" / path.stem / job["attempt"]
    save(path, {"status": "launching"})
    assert (attempt / "records" / path.name).read_bytes() == original
    assert (attempt / "benchmark_logs" / log.name).read_bytes() == b"interrupted"


def test_resume_is_restartable_between_job_and_result_writes(tmp_path):
    job, path = setup_worker(tmp_path)
    config = tmp_path / "jobs" / path.name
    previous = {**job, "attempt": "previous"}
    save(config, previous)
    save(path, {**previous, "status": "interrupted"})
    original = path.read_bytes()
    next_job = dict(job)
    assert prepare(next_job, resume=True) is None
    save(config, next_job)
    # The controller stops before publishing the replacement launch record.
    assert not path.exists()
    assert prepare(job, resume=True) is None
    assert job["attempt"] != next_job["attempt"]
    archived = tmp_path / "attempts" / path.stem / next_job["attempt"] / "records" / path.name
    assert archived.read_bytes() == original


@pytest.mark.parametrize("status", ["ok", "unsupported", "failed"])
def test_terminal_worker_retained_unless_failed_retry_requested(tmp_path, status):
    job, path = setup_worker(tmp_path, status)
    assert prepare(job, resume=True) == data(path)
    assert not (tmp_path / "attempts").exists()
    retained = prepare(job, resume=True, retry_failed=True)
    assert (retained is None) == (status != "ok")


def test_recovery_requires_matching_identity_and_single_writer(tmp_path):
    job, path = setup_worker(tmp_path, "ok")
    with pytest.raises(ValueError, match="identity"):
        prepare({**job, "source_digest": "different"}, resume=True)
    save(path, {**data(path), "block": 1})
    with pytest.raises(ValueError, match="identity"):
        prepare(job, resume=True)
    with experiment_lock(tmp_path):
        with pytest.raises(RuntimeError, match="writer"):
            with experiment_lock(tmp_path):
                pytest.fail("writer lock was not exclusive")
    with experiment_lock(tmp_path):
        assert path.exists()


def test_missing_or_wrong_gpu_cannot_be_reused(tmp_path, monkeypatch):
    job, path = setup_worker(tmp_path, "ok")
    job["cpu"] = False
    save(tmp_path / "jobs" / path.name, job)
    save(path, {**data(path), **job, "hardware": {"uuid": "GPU-b"}})
    monkeypatch.setenv("T4_UUID", "GPU-a")
    with pytest.raises(ValueError, match="device"):
        prepare(job, resume=True)


def test_incomplete_memory_worker_cannot_be_reused(tmp_path):
    job, path = setup_worker(tmp_path, "ok")
    job["stage"] = "memory"
    save(tmp_path / "jobs" / path.name, job)
    save(path, dict(**job, status="ok", cells=[]))
    assert prepare(job, resume=True) is None


@pytest.mark.parametrize(
    "change",
    [
        "missing_memory",
        "missing_oracle_memory",
        "stale_capture",
        "truncated",
        "wrong_source",
        "unstable_oracle",
        "invalid_oracle_time",
        "missing_probes",
        "failed_compile",
    ],
)
def test_archive_validation_fails_closed(tmp_path, change):
    out = tmp_path / "experiment"
    shutil.copytree(ARCHIVE, out)
    path = out / "records/smol-time-aether-0.json"
    if change == "stale_capture":
        config = out / "experiment.json"
        save(config, {**data(config), "protocol_version": 2})
    if change in {"unstable_oracle", "missing_oracle_memory", "invalid_oracle_time"}:
        path = out / "records/smol-time-transformers-0.json"
    if change == "failed_compile":
        path = out / "records/smol-compile-aether-0.json"
    rec = data(path)
    if change in {"missing_memory", "missing_oracle_memory"}:
        del rec["cells"][0]["memory"]
    if change == "wrong_source":
        rec["source_digest"] = "different"
    if change == "unstable_oracle":
        rec["cells"][0]["samples"][1]["ids"][0][-1] += 1
    if change == "invalid_oracle_time":
        rec["cells"][0]["samples"][0]["ms"] = -1
    if change == "failed_compile":
        rec["compilation"]["admission"]["status"] = "failed"
    if change == "missing_probes":
        (out / "correctness_results.json").unlink()
    save(path, rec)
    if change == "truncated":
        path.write_bytes(b'{"status":')
    result, _ = aggregate(out)
    row = next(row for row in result["rows"] if row["engine"] == "aether")
    assert not row["qualified"]
    if change == "missing_memory":
        assert row["timing_status"] == row["numerical_status"] == "PASS"
        assert row["memory_status"] == "INCOMPLETE"
    if change == "stale_capture":
        assert row["numerical_status"] == "INCOMPLETE"
    if change == "unstable_oracle":
        assert row["token_status"] == "FAIL"
    if change == "invalid_oracle_time":
        assert not any(r["qualified"] for r in result["rows"])
        assert row["timing_status"] == "PASS"
        assert row["reference_issue"] == "invalid timing evidence"


def test_empty_reexport_replaces_stale_measurements(tmp_path):
    from benchmark.research_t4.report import csv_table

    path = tmp_path / "memory_results.csv"
    csv_table(path, [{"model": "old trial", "rss": 12}])
    csv_table(path, [])
    assert path.read_text().splitlines() == ["model,engine,batch,prompt,output"]
    assert not path.with_suffix(".csv.tmp").exists()


def test_incomplete_plot_preserves_the_old_panel_without_reusing_it(tmp_path):
    pytest.importorskip("matplotlib")
    from benchmark.research_t4.report import plot_results

    result = dict(experiment={"cpu": False, "models": ["neo"]}, rows=[], workers=[], ablations=[])
    old = tmp_path / "figures/numerical_equivalence.png"
    old.parent.mkdir()
    old.write_bytes(b"prior chart")
    plot_results(tmp_path, result)
    ledger = data(tmp_path / "figures/availability.json")
    assert ledger["numerical_equivalence"] == "no applicable measurements"
    assert not old.exists()
    (saved,) = (tmp_path / "attempts/figures").glob("*/numerical_equivalence.png")
    assert saved.read_bytes() == b"prior chart"


def test_ablation_requires_its_original_oracle_and_candidate(tmp_path):
    from benchmark.research_t4.recovery import ablation_traces_match, trace_digest

    record = dict(model="neo", engine="split_qkv")
    assert not ablation_traces_match(record, tmp_path)
    candidate = tmp_path / "ablation_traces/neo/split_qkv"
    oracle = tmp_path / "traces/neo/transformers/256"
    for path in (candidate, oracle):
        save(path / "ids.json", {"ids": [1, 2]})
    record.update(trace_digest=trace_digest(candidate), oracle_trace_digest=trace_digest(oracle))
    assert ablation_traces_match(record, tmp_path)
    for path in (candidate, oracle):
        save(path / "ids.json", {"ids": [1, 3]})
        assert not ablation_traces_match(record, tmp_path)
        save(path / "ids.json", {"ids": [1, 2]})


def test_gpt_neo_operator_probe_checks_actual_block(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    from benchmark.research_t4.neo_diagnostics import inspect_blocks

    config = hf.GPTNeoConfig(
        vocab_size=32,
        hidden_size=16,
        num_layers=2,
        num_heads=2,
        window_size=4,
        max_position_embeddings=32,
        attention_types=[[["global", "local"], 1]],
    )
    config._attn_implementation = "eager"
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        model = hf.GPTNeoForCausalLM(config).eval()
    model.save_pretrained(tmp_path)
    rows = inspect_blocks(tmp_path, list(range(8)), "cpu", torch.float32)
    assert [r["attention"] for r in rows] == ["global", "local"]
    for row in rows:
        assert row["errors"]["layer_norm"]["changed"] == 0
        assert row["errors"]["last_query"]["max_abs"] < 1e-5
        assert row["errors"]["attention"]["max_abs"] < 1e-5
    with pytest.raises(ValueError, match="entire stack"):
        inspect_blocks(tmp_path, list(range(8)), "cpu", torch.float32, 1, isolate_decode=True)
    from benchmark.research_t4 import equivalence

    # Audit the hash of the actual measured bytes, then compare *every*
    # logit against a separate full-model execution. A digest cannot
    # distinguish a last-bit BLAS rounding difference from a broken block.
    captured = []
    metrics = equivalence.metrics

    def capture(reference, candidate, label):
        captured.append(candidate.copy())
        return metrics(reference, candidate, label)

    monkeypatch.setattr(equivalence, "metrics", capture)
    observed = inspect_blocks(tmp_path, list(range(8)), "cpu", torch.float32, isolate_decode=True)
    with torch.inference_mode():
        cache = model(torch.arange(7)[None], use_cache=True).past_key_values
        logits = model(torch.tensor([[7]]), past_key_values=cache, use_cache=True).logits[0, 0]
    variants = observed["next_token"]
    assert set(variants) == {"source", "attention", "gelu", "both"}
    for variant, measured in zip(variants.values(), captured, strict=True):
        assert variant["logits_sha256"] == hashlib.sha256(measured.tobytes()).hexdigest()
    torch.testing.assert_close(torch.from_numpy(captured[0]), logits, rtol=0, atol=1e-6)
    assert int(captured[0].argmax()) == int(logits.argmax())
    assert all(x["max_abs"] < 1e-5 for x in variants.values())


def test_orphaned_worker_prevents_retry(tmp_path):
    with experiment_lock(tmp_path, worker=True):
        with pytest.raises(RuntimeError, match="writer"):
            with experiment_lock(tmp_path):
                pytest.fail("stage started under a live worker")


def test_memory_requires_both_allocator_counters_and_matching_outputs():
    from benchmark.research_t4.report import valid_memory

    ids = [[2, 1]]
    sample = {"ids": ids, "ms": 1.5}
    mem = dict(peak_rss=24, tree_rss_upper=24, after=dict(peak_allocated=10, peak_reserved=12))
    cell = dict(
        memory=mem,
        cold_memory=mem,
        cold_shape=sample,
        warmups=[sample] * 3,
        probe=sample,
        phases={"prefill": {"rss": 11}, "decode": {"rss": 12}},
    )

    def good(**updates):
        return valid_memory({"status": "ok"}, {**cell, **updates}, ids, cpu=False, version=2)

    assert good()
    assert not good(cold_memory={})
    assert not good(memory={**mem, "after": {"peak_reserved": 18}})
    assert not good(memory={**mem, "after": {"peak_allocated": 12, "peak_reserved": 5}})
    assert not good(probe={"ids": [[4, 1]]})
    assert not good(warmups=[])
    assert not good(phases={"decode": {"rss": 12}})
    assert not good(cold_shape={**sample, "ms": 0})
    assert not good(probe={**sample, "ms": True})
    assert good(phases={"whole_request": {"rss": 12}})


def test_worker_records_separate_first_use_and_warm_measurements(tmp_path):
    """Exercise the full scheduler grid with controlled clocks, without a device."""
    from contextlib import contextmanager
    from types import SimpleNamespace

    from benchmark.research_t4.protocol import MATRIX
    from benchmark.research_t4.recovery import complete
    from benchmark.research_t4.worker import measure

    calls = []

    def generate(prompt, count, batch):
        calls.append((batch, len(prompt), count))
        return [[1] * count for _ in range(batch)]

    @contextmanager
    def meter():
        start = len(calls)
        observed = SimpleNamespace()
        yield observed
        assert len(calls) == start + 1
        observed.result = dict(
            request=start,
            peak_rss=24,
            tree_rss_upper=24,
            after={"peak_allocated": 10, "peak_reserved": 12},
        )

    telemetry = SimpleNamespace(
        Meter=meter,
        measured=lambda call: (1.0, call()),
        phase_memory=lambda *_: {"prefill": {"rss": 11}, "decode": {"rss": 12}},
    )
    job = dict(
        model="smol",
        stage="memory",
        engine="manual",
        cpu=False,
        block=0,
        record=str(tmp_path / "record.json"),
    )
    prompts = {str(length): {"ids": [0] * length} for _, length, _ in MATRIX}
    measure(
        job,
        dict(job),
        SimpleNamespace(generate=generate),
        {"prompts": prompts},
        tmp_path,
        telemetry,
        None,
        None,
    )
    result = data(tmp_path / "record.json")
    assert complete(result, tmp_path)
    assert len(calls) == len(MATRIX) * 5
    for i, cell in enumerate(result["cells"]):
        shape = (cell["batch"], cell["prompt"], cell["output"])
        assert calls[5 * i : 5 * i + 5] == [shape] * 5
        assert cell["cold_memory"]["request"] == 5 * i
        assert cell["memory"]["request"] == 5 * i + 4
    del result["cells"][0]["cold_memory"]["after"]["peak_reserved"]
    assert not complete(result, tmp_path)


def test_capture_changed_after_worker_completion(tmp_path):
    from benchmark.research_t4.recovery import complete, trace_digest

    root = tmp_path / "traces/smol/manual"
    path = root / "32"
    save(path / "ids.json", {"ids": list(range(8))})
    for i in range(8):
        for tag in ("teacher", "free", "fresh"):
            (path / f"{tag}{i}.npy").write_bytes(b"mock capture")
    rec = dict(
        stage="quality", cpu=True, model="smol", engine="manual", trace_digest=trace_digest(root)
    )
    assert complete(rec, tmp_path)
    (path / "fresh1.npy").write_bytes(b"truncated")
    assert not complete(rec, tmp_path)


def test_saved_kernel_trace_requires_same_content(tmp_path):
    from benchmark.research_t4.recovery import complete, trace_digest

    root = tmp_path / "kernel_profiles/smol-aether"
    root.mkdir(parents=True)
    trace = root / "generation.json.gz"
    trace.write_bytes(b"complete")
    rec = dict(
        stage="kernel",
        cpu=True,
        model="smol",
        engine="aether",
        profile={"events": {}},
        profile_digest=trace_digest(root),
    )
    assert complete(rec, tmp_path)
    trace.write_bytes(b"other")
    assert not complete(rec, tmp_path)


def test_schedule_rejects_environment_and_protocol_drift(tmp_path, monkeypatch):
    from benchmark.research_t4 import run
    from benchmark.research_t4.protocol import digest, SEED, BASE, PROTOCOL_VERSION

    env = {"commit": "abc", "threads": 2}
    save(tmp_path / "environment.json", env)
    config = dict(
        cpu=True,
        protocol_version=PROTOCOL_VERSION,
        commit="abc",
        models=["smol"],
        work=str(tmp_path.resolve()),
        out=str(tmp_path.resolve()),
        seed=SEED,
        base=BASE,
        environment_digest=digest(tmp_path / "environment.json"),
    )
    save(tmp_path / "experiment.json", config)
    monkeypatch.setattr(run, "revision", lambda: "abc")
    monkeypatch.setattr(run.subprocess, "check_output", lambda *args, **kwargs: b"")
    monkeypatch.setattr(run, "inspect_environment", lambda cpu: {**env, "threads": 3})
    with pytest.raises(ValueError, match="different environment"):
        run.execute("memory", tmp_path, tmp_path, cpu=True, models=["smol"], resume=True)
    save(tmp_path / "experiment.json", {**config, "protocol_version": 1})
    with pytest.raises(ValueError, match="changed experiment"):
        run.execute("memory", tmp_path, tmp_path, cpu=True, models=["smol"], resume=True)
