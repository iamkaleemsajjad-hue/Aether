"""Fail-closed source and layout checks for the trained CPU benchmark."""

import hashlib
import io

import numpy as np
import pytest
from tools.prepare_trained_cpu import check, inputs, prepare
from tools.verify_gguf_weights import _blocks, _compare, _mapping


@pytest.mark.parametrize("model", ["p14", "p70", "tiny"])
def test_trained_workloads_have_complete_file_bindings(model):
    """Tie each workload to the corresponding complete source record."""
    job, files = inputs(model)
    assert job["files"].keys() == files.keys()
    for name, digest in job["files"].items():
        assert len(bytes.fromhex(digest)) == 32
        assert files[name]["bytes"] > 0


def test_streamed_digest_rejects_size_and_content_changes():
    """Reject partial files, excess bytes and same-size corruption."""
    blob = b"w" * (2**20 + 3)
    expected = {"bytes": len(blob), "sha256": "sha256:" + hashlib.sha256(blob).hexdigest()}
    output = io.BytesIO()
    check(io.BytesIO(blob), expected, output)
    assert output.getvalue() == blob
    for bad in (blob[:-1], blob + b"!", blob[1:] + b"!"):
        with pytest.raises(ValueError):
            check(io.BytesIO(bad), expected)


def test_prepare_preserves_offline_source_and_never_publishes_invalid_workload(
    tmp_path, monkeypatch
):
    """Publish a workload only after all source hashes match."""
    source, out = tmp_path / "source", tmp_path / "proof"
    source.mkdir()
    (source / "config.json").write_bytes(b"bad")
    wrong = {"config.json": {"bytes": 3, "sha256": "sha256:" + "0" * 64}}
    monkeypatch.setattr("tools.prepare_trained_cpu.inputs", lambda _: ({}, wrong))
    with pytest.raises(ValueError, match="mismatch"):
        prepare("tiny", out, source)
    assert (source / "config.json").read_bytes() == b"bad"
    assert not (out / "workload.json").exists()
    with pytest.raises(FileExistsError):
        prepare("tiny", out, source)


def test_gguf_qk_mapping_distinguishes_kv_heads_and_unknown_roles():
    """Do not apply the query-head permutation to the keys of a GQA checkpoint."""
    cfg = {"num_hidden_layers": 2, "num_attention_heads": 6, "num_key_value_heads": 2}
    prefix = "model.layers.1.self_attn."
    assert _mapping(prefix + "q_proj.weight", cfg) == ("blk.1.attn_q.weight", 6)
    assert _mapping(prefix + "k_proj.bias", cfg) == ("blk.1.attn_k.bias", 2)
    assert _mapping(prefix + "v_proj.weight", cfg) == ("blk.1.attn_v.weight", 0)
    for name in ("unknown.bias", "q_proj.scale"):
        with pytest.raises(ValueError):
            _mapping(prefix + name, cfg)
    with pytest.raises(ValueError):
        _mapping("model.layers.2.self_attn.k_proj.weight", cfg)
    with pytest.raises(ValueError):
        _mapping(prefix + "k_proj.weight", dict(cfg, num_key_value_heads=0))
    with pytest.raises(ValueError):
        list(_blocks(np.ones((10, 3)), 2))


@pytest.mark.parametrize("heads,tail", [(1, ()), (2, (7,)), (6, (13,))])
def test_verify_all_rows_after_reversing_gguf_rotary_pairs(heads, tail):
    """Recover original weights and biases across different numbers of heads."""
    original = np.arange(8 * heads * (tail[0] if tail else 1), dtype=np.float32)
    original = original.reshape(8 * heads, *tail)
    interleaved = original.reshape(heads, 2, 4, *tail).swapaxes(1, 2).reshape(original.shape)
    blocks = list(_blocks(interleaved, heads))
    assert [start for start, _ in blocks] == list(range(0, len(original), 8))
    np.testing.assert_array_equal(np.concatenate([block for _, block in blocks]), original)


def test_gguf_comparison_requires_exact_bits_and_finite_values():
    """Reject signed-zero changes, infinities and incompatible storage."""
    torch = pytest.importorskip("torch")
    original = np.zeros((513, 2), dtype="f4")

    class Source:
        def get_shape(self):
            return original.shape

        def __getitem__(self, item):
            return torch.from_numpy(original[item])

    expected = Source()
    actual = original.copy()
    assert _compare(expected, actual, 0) == hashlib.sha256(actual.tobytes()).hexdigest()
    actual[-1, -1] = -0.0
    with pytest.raises(ValueError, match="row 512"):
        _compare(expected, actual, 0)
    actual[-1, -1] = original[-1, -1] = np.inf
    with pytest.raises(ValueError, match="row 512"):
        _compare(expected, actual, 0)
    with pytest.raises(ValueError, match="dtype"):
        _compare(expected, actual.astype("f2"), 0)
