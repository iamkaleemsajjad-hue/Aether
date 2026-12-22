"""Storage invariants for CPU views of portable AEG projection matrices."""

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

from aether.core.exceptions import AEGFormatError
from aether.core.weight_store import WeightStore
from aether.quantization.formats import dequantize_tensor, quantize_tensor
from aether.runtime import aeg_loader

torch = pytest.importorskip("torch")

from aether.runtime.torch_engine import TorchAEGEngine  # noqa: E402


def _package(tmp_path, arrays, precision="FP32"):
    store = WeightStore(tmp_path)
    store.save({f"layer_0_{k}": quantize_tensor(v, precision) for k, v in arrays.items()})
    return SimpleNamespace(weight_store=lambda: store)


def _pack(parts, dtype=torch.float32):
    host = SimpleNamespace(torch=torch, device=torch.device("cpu"), compute_dtype=dtype)
    host._host_tensor = lambda value: TorchAEGEngine._host_tensor(host, value)
    return TorchAEGEngine._packed_tensor(host, parts)


@pytest.mark.parametrize("heads", [1, 2, 4])
@pytest.mark.parametrize("precision", ["FP32", "FP16", "BF16", "INT8"])
def test_projection_groups_are_shared_after_decode(tmp_path, heads, precision):
    """Check the exact decoded values and allocation boundaries for MQA, GQA and MHA."""
    rng = np.random.default_rng(80)
    arrays = {name: rng.standard_normal((width, 64)).astype(np.float32) for name, width in (
        ("q_proj", 64), ("k_proj", 16 * heads), ("v_proj", 16 * heads),
        ("gate_proj", 96), ("up_proj", 96),
    )}
    pkg = _package(tmp_path, arrays, precision)
    rows = aeg_loader._dequantized_by_key(pkg, portable_hidden=64)
    for group in (("q_proj", "k_proj", "v_proj"), ("gate_proj", "up_proj")):
        parts = [rows[0, k] for k in group]
        expected = np.concatenate([
            dequantize_tensor(pkg.weight_store().load_tensor("layer_0_" + k)) for k in group
        ])
        packed = _pack(parts)
        np.testing.assert_array_equal(packed.numpy(), expected)
        assert all(np.shares_memory(packed.numpy(), part) for part in parts)
        assert all(not np.shares_memory(a, b) for a, b in pairwise(parts))
        assert packed.is_contiguous()
        assert packed.untyped_storage().nbytes() == expected.nbytes


def test_only_exact_ordered_rows_can_share_a_tensor():
    """Reject gaps, overlaps, reordered parts, strides and precision changes."""
    matrix = np.arange(32, dtype=np.float32).reshape(8, 4).copy()
    first, second = matrix[:4], matrix[4:]
    shared = _pack([first, second])
    assert np.shares_memory(shared.numpy(), matrix)
    for parts in ([second, first], [first, first], [first, second[1:]],
                  [first[:, ::2], second[:, ::2]], [first, second.copy()]):
        packed = _pack(parts)
        assert not np.shares_memory(packed.numpy(), matrix)
        np.testing.assert_array_equal(packed.numpy(), np.concatenate(parts))
    half = _pack([first, second], torch.float16)
    assert half.dtype == torch.float16
    assert not np.shares_memory(half.numpy(), matrix)


def test_transposed_ffn_shares_storage_without_changing_logical_shape(tmp_path):
    """Conv1D orientation should be a contiguous transpose view for CPU FP32."""
    gate = np.arange(128, dtype=np.float32).reshape(8, 16)
    arrays = {"gate_proj": gate, "down_proj": gate.T.copy(), "o_proj": gate[:8, :8]}
    pkg = _package(tmp_path, arrays)
    plain = aeg_loader._dequantized_by_key(pkg)
    portable = aeg_loader._dequantized_by_key(pkg, portable_hidden=8)
    for name, width in (("gate_proj", 8), ("down_proj", 16), ("o_proj", 8)):
        value = portable[0, name]
        np.testing.assert_array_equal(plain[0, name], value)
        assert plain[0, name].flags.c_contiguous
        tensor = TorchAEGEngine._orient(torch.from_numpy(value), width, name)
        assert tensor.is_contiguous()
        assert np.shares_memory(tensor.numpy(), value)


def test_adjacent_fp32_reads_validate_lengths_and_ignore_unrelated_rows(tmp_path):
    """Reject a short blob even when every recorded offset looks plausible."""
    array = np.ones((4, 8), dtype=np.float32)
    pkg = _package(tmp_path, {"q_proj": array, "k_proj": array * 2, "v_proj": array * 3})
    store = pkg.weight_store()
    with store.blob_path.open("r+b") as blob:
        blob.truncate(store.total_bytes - 1)
    with pytest.raises(AEGFormatError, match="truncated"):
        aeg_loader._dequantized_by_key(pkg, portable_hidden=8)


def test_passthrough_uses_one_read_per_adjacent_group(tmp_path, monkeypatch):
    """Check allocation reuse without sharing writable bytes between matrices."""
    rows = np.arange(32, dtype=np.float32).reshape(4, 8)
    names = ("q_proj", "k_proj", "v_proj", "gate_proj", "up_proj")
    pkg = _package(tmp_path, {name: rows + i for i, name in enumerate(names)})
    store = pkg.weight_store()
    read = store._read_array
    sizes = []

    def track(blob, offset, size, dtype):
        sizes.append(size)
        return read(blob, offset, size, dtype)

    monkeypatch.setattr(store, "_read_array", track)
    tensors = aeg_loader._dequantized_by_key(pkg, portable_hidden=8)
    assert sizes == [3 * rows.nbytes, 2 * rows.nbytes]
    for i, name in enumerate(names):
        np.testing.assert_array_equal(tensors[0, name], rows + i)
    tensors[0, "k_proj"].fill(-1)
    np.testing.assert_array_equal(tensors[0, "q_proj"], rows)
    np.testing.assert_array_equal(tensors[0, "v_proj"], rows + 2)
    np.testing.assert_array_equal(store.load_tensor("layer_0_k_proj").data, rows + 1)


def test_interleaved_entries_use_codec_before_portable_grouping(tmp_path):
    """A different storage order must preserve key, value and output projections."""
    rows = np.arange(32, dtype=np.float32).reshape(4, 8)
    names = ("q_proj", "o_proj", "v_proj", "k_proj")
    pkg = _package(tmp_path, {name: rows + i for i, name in enumerate(names)})
    qkv = ("q_proj", "k_proj", "v_proj")
    raw = pkg.weight_store()._adjacent_fp32_rows(tuple(f"layer_0_{name}" for name in qkv))
    assert raw is None
    native = aeg_loader._dequantized_by_key(pkg, portable_hidden=0)
    portable = aeg_loader._dequantized_by_key(pkg, portable_hidden=8)
    packed = _pack([portable[0, name] for name in qkv])
    np.testing.assert_array_equal(packed.numpy(), np.concatenate([rows, rows + 3, rows + 2]))
    for name in names:
        np.testing.assert_array_equal(portable[0, name], native[0, name])
        assert np.shares_memory(packed.numpy(), portable[0, name]) == (name in qkv)


def test_missing_member_preserves_complete_individual_tensors(tmp_path):
    """A missing K cannot be inferred from unrelated bytes or another layer."""
    array = np.ones((4, 8), dtype=np.float32)
    pkg = _package(tmp_path, {"q_proj": array, "v_proj": array * 3})
    values = aeg_loader._dequantized_by_key(pkg, portable_hidden=8)
    assert set(values) == {(0, "q_proj"), (0, "v_proj")}
    np.testing.assert_array_equal(values[0, "v_proj"], array * 3)
