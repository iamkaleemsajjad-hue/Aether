"""A replay must be bound to the source inventory and run on the selected device."""

from types import SimpleNamespace

import numpy as np
import pytest
from benchmark.architecture_matrix import IDS, export_fixture
from benchmark.paired_runtime import tree_id
from benchmark.portable_replay import check_tokens, checked_inputs, read_index, select_device
from benchmark.research_t4.protocol import digest, save


def test_export_is_standalone_and_binds_both_hashes(tmp_path):
    """Both halves survive source mutation and detect tampering."""
    source = tmp_path / "out.aeg"
    source.mkdir()
    (source / "weights").write_bytes(b"fixture")
    reference = np.eye(3, dtype=np.float32)
    entry = {"artifact_sha256": tree_id(source)}
    folder = tmp_path / "copied"
    export_fixture(tmp_path, folder, entry, reference)
    (source / "weights").write_bytes(b"later change")
    aeg, got = checked_inputs(folder, entry)
    np.testing.assert_array_equal(reference, got)
    with pytest.raises(FileExistsError):
        export_fixture(tmp_path, folder, entry, reference)
    (aeg / "weights").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_inputs(folder, entry)
    (aeg / "weights").write_bytes(b"fixture")
    (folder / "reference.npy").write_bytes(b"modified")
    with pytest.raises(ValueError, match="SHA-256"):
        checked_inputs(folder, entry)


def test_replay_rejects_changed_or_inconsistent_index(tmp_path):
    """A passing label cannot replace source evidence."""
    file = tmp_path / "index.json"
    entry = {
        "registry": {"kind": "decoder", "level": "verified"},
        "stage": "compile",
        "fixture_status": "INCOMPLETE",
    }
    index = {"ids": IDS, "precision": "FP32", "families": {"llama": entry}, "check_batches": True}
    save(file, index)
    trusted = digest(file)
    assert read_index(tmp_path, trusted) == index
    entry["fixture_status"] = "PASS"
    save(file, index)
    with pytest.raises(ValueError, match="index SHA-256"):
        read_index(tmp_path, trusted)
    with pytest.raises(ValueError, match="inconsistent"):
        read_index(tmp_path, digest(file))
    index["families"] = {"../llama": entry}
    save(file, index)
    with pytest.raises(ValueError, match="unknown or mismatched"):
        read_index(tmp_path, digest(file))


@pytest.mark.parametrize(
    ("kind", "hip", "count"),
    [
        ("cuda", None, 0),
        ("cuda", None, 2),
        ("rocm", None, 1),
        ("cuda", "6.2", 1),
    ],
)
def test_replay_rejects_device_substitution(kind, hip, count):
    """CUDA and HIP use the same Torch API but require separate verification."""
    torch = SimpleNamespace(
        version=SimpleNamespace(hip=hip),
        cuda=SimpleNamespace(is_available=lambda: count != 0, device_count=lambda: count),
    )
    with pytest.raises(RuntimeError):
        select_device(kind, torch)


def test_replay_rejects_mps_host_fallback(monkeypatch):
    """An MPS run cannot delegate missing operations to CPU."""
    monkeypatch.setenv("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    mps = SimpleNamespace(is_available=lambda: True)
    with pytest.raises(RuntimeError, match="fallback"):
        select_device("mps", SimpleNamespace(backends=SimpleNamespace(mps=mps)))


def test_replay_checks_cached_logits_actual_ids_and_batch_outputs():
    """Correct prefill alone cannot qualify a corrupted generation."""
    reference = np.zeros((len(IDS), 256), dtype=np.float32)
    reference[:, 7] = 1
    entry = {
        "source_ids": [7] * 8,
        "batches": [
            {"output": 1, "rows": [{"prompt": [7, 9], "source_ids": [7]}]},
        ],
    }

    class Engine:
        device = "cpu"
        cached_token = 7
        batch_token = 7

        def forward(self, ids, state=None):
            logits = reference[: len(ids)].copy()
            if state is not None:
                logits[-1, self.cached_token] = 1.5 if self.cached_token != 7 else 1
            return logits, SimpleNamespace(
                last_logits=SimpleNamespace(device=self.device),
                length=(state.length if state else 0) + len(ids),
            )

        def generate(self, ids, **kwargs):
            return [7] * 8

        def generate_batch(self, prompts, **kwargs):
            return [[self.batch_token]]

    engine = Engine()
    assert check_tokens(engine, reference, entry, {}, "cpu")
    engine.cached_token = 8
    assert not check_tokens(engine, reference, entry, {}, "cpu")
    engine.cached_token = 7
    engine.batch_token = 9
    evidence = {}
    assert not check_tokens(engine, reference, entry, evidence, "cpu")
    assert evidence["batches"][0]["ids"] == [[9]]
    with pytest.raises(ValueError, match="misplaced"):
        check_tokens(engine, reference, entry, {}, "cuda:0")
