"""Decoder shape checks must not turn into a second load of dense weights."""

from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from aether.core.exceptions import AEGFormatError
from aether.core.weight_store import WeightStore
from aether.quantization.formats import quantize_tensor
from aether.runtime.aeg_loader import AEGLoadError, _validate_decoder_vocabulary_contract


def _package(tmp_path, monkeypatch, precision="FP32", *, head=(8, 4)):
    tensors = {
        "embedding": quantize_tensor(np.arange(32, dtype=np.float32).reshape(8, 4), precision)
    }
    if head is not None:
        tensors["lm_head"] = quantize_tensor(np.ones(head, dtype=np.float32), precision)
    WeightStore(tmp_path).save(tensors)
    store = WeightStore(tmp_path)
    store.load_index()
    calls = []
    load = store.load_tensor

    def record(name):
        calls.append(name)
        return load(name)

    monkeypatch.setattr(store, "load_tensor", record)
    return SimpleNamespace(weight_store=lambda: store), calls


@pytest.mark.parametrize("precision", ["FP32", "FP16", "BF16"])
@pytest.mark.parametrize("head", [None, (8, 4)])
def test_dense_vocabulary_uses_checked_index(tmp_path, monkeypatch, precision, head):
    """Read no dense arrays during the separate dimension check."""
    package, calls = _package(tmp_path, monkeypatch, precision, head=head)
    _validate_decoder_vocabulary_contract(package, {"vocab_size": 8, "hidden_size": 4})
    assert calls == []
    # Nothing was removed from the store or pinned in a new cache.
    weights = package.weight_store().load_tensor("embedding")
    assert weights.shape == (8, 4)


@pytest.mark.parametrize("precision", ["INT8", "INT4", "NF4"])
def test_block_vocabulary_still_checks_the_codec(tmp_path, monkeypatch, precision):
    """Require a real codec decode when shape cannot prove the storage layout."""
    package, calls = _package(tmp_path, monkeypatch, precision)
    _validate_decoder_vocabulary_contract(package, {"vocab_size": 8, "hidden_size": 4})
    assert calls == ["embedding", "lm_head"]


@pytest.mark.parametrize(
    "architecture,head,message",
    [
        ({"vocab_size": 7}, (8, 4), "vocabulary invariant"),
        ({"hidden_size": 7}, None, "hidden size invariant"),
        ({}, (4, 8), "LM head invariant"),
        ({}, (32,), "LM head invariant"),
    ],
)
def test_vocabulary_contract_still_rejects_mismatches(
    tmp_path, monkeypatch, architecture, head, message
):
    """Preserve the manifest and head invariants on the index path."""
    package, _ = _package(tmp_path, monkeypatch, head=head)
    with pytest.raises(AEGLoadError, match=message):
        _validate_decoder_vocabulary_contract(package, architecture)


def test_dense_vocabulary_rejects_incomplete_blob(tmp_path, monkeypatch):
    """Reject an in-bounds embedding followed by a truncated LM head."""
    package, _ = _package(tmp_path, monkeypatch)
    store = package.weight_store()
    with store.blob_path.open("r+b") as f:
        f.truncate(store.total_bytes - 1)
    with pytest.raises(AEGFormatError, match="truncated"):
        _validate_decoder_vocabulary_contract(package, {})


@pytest.mark.parametrize("bad", [{"codes_shape": (3, 8)}, {"codes_bytes": 123}])
def test_bad_index_cannot_bypass_payload_validation(tmp_path, monkeypatch, bad):
    """Defer inconsistent storage descriptions to the verified reader."""
    package, calls = _package(tmp_path, monkeypatch)
    store = package.weight_store()
    store.entries["embedding"] = replace(store.entries["embedding"], **bad)
    with pytest.raises((ValueError, AEGFormatError)):
        _validate_decoder_vocabulary_contract(package, {})
    assert calls == ["embedding"]


def test_no_logical_shape_fallback_for_missing_or_wrong_rank_embedding(tmp_path, monkeypatch):
    """Missing or flat token tables must fail before architecture dispatch."""
    package, _ = _package(tmp_path, monkeypatch)
    store = package.weight_store()
    store.entries["embedding"] = replace(store.entries["embedding"], shape=(32,), codes_shape=(32,))
    with pytest.raises(AEGLoadError, match="expected a 2-D table"):
        _validate_decoder_vocabulary_contract(package, {})
    del store.entries["embedding"]
    with pytest.raises(AEGLoadError, match="missing required token embedding"):
        _validate_decoder_vocabulary_contract(package, {})
