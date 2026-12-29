"""Output selection, masks and scratch space across execution contracts."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
from cpu_family_fixtures import engine_for_family


def _matrix_source():
    rng = np.random.default_rng(83)

    def matrix(*shape):
        return rng.normal(0, 0.08, shape or (16, 16)).astype(np.float32)

    return matrix


def _encoder():
    from aether.runtime.encoder_engine import (
        EncoderExecutionEngine,
        EncoderLayerWeights,
        EncoderModelWeights,
    )

    mat, scale = _matrix_source(), np.ones(16, np.float32)
    layers = [
        EncoderLayerWeights(mat(), mat(), mat(), mat(), scale, mat(32, 16), mat(16, 32), scale)
        for _ in range(2)
    ]
    return EncoderExecutionEngine(
        EncoderModelWeights(
            mat(80, 16), mat(70, 16), mat(2, 16), scale, mat(), layers, position_padding_idx=1
        ),
        4,
    )


def _seq2seq():
    from aether.runtime.seq2seq_engine import (
        Seq2SeqDecoderLayer,
        Seq2SeqExecutionEngine,
        Seq2SeqLayer,
    )

    mat, scale = _matrix_source(), np.ones(16, np.float32)
    encoders = [
        Seq2SeqLayer(scale, mat(), mat(), mat(), mat(), scale, mat(32, 16), mat(16, 32), mat(32, 4))
        for _ in range(3)
    ]
    decoders = [
        Seq2SeqDecoderLayer(
            scale,
            mat(),
            mat(),
            mat(),
            mat(),
            scale,
            mat(),
            mat(),
            mat(),
            mat(),
            scale,
            mat(32, 16),
            mat(16, 32),
            mat(32, 4),
        )
        for _ in range(3)
    ]
    return Seq2SeqExecutionEngine(
        mat(80, 16), encoders, decoders, scale, scale, mat(80, 16), num_heads=4, head_dim=4
    )


def test_cross_projection_budget_caps_complete_pairs():
    from aether.runtime.seq2seq_engine import _cross_projection_slots

    assert _cross_projection_slots(64, 8, 64, 12, 12) == 0
    assert _cross_projection_slots(256, 8, 64, 12, 12) == 2
    assert _cross_projection_slots(256, 8, 64, 1, 12) == 1
    assert _cross_projection_slots(256, 8, 64, 12, 1) == 0
    assert _cross_projection_slots(2048, 8, 64, 12, 12) == 1
    assert _cross_projection_slots(2049, 8, 64, 12, 12) == 0


@pytest.mark.parametrize("torch_backend", [True, False])
@pytest.mark.parametrize("length,retained", [(4, 0), (16, 2), (32, 3)])
def test_seq2seq_projection_reuse_is_per_request_and_bit_exact(
    monkeypatch, torch_backend, length, retained
):
    import weakref

    engine = _seq2seq()
    if torch_backend:
        torch = pytest.importorskip("torch")
        from aether.runtime.torch_transformer_engine import TorchSeq2SeqAEGEngine

        engine = TorchSeq2SeqAEGEngine(engine, "cpu")
    weight_ids = {
        id(layer[name] if torch_backend else getattr(layer, name))
        for layer in engine.decoder_layers
        for name in ("cross_k", "cross_v")
    }
    outputs, projections = [], []
    original = engine._linear

    def observe(x, weight):
        value = original(x, weight)
        if id(weight) in weight_ids:
            projections.append(weakref.ref(value))
        if weight is engine.lm_head:
            outputs.append((value.numpy() if torch_backend else value).copy())
        return value

    monkeypatch.setattr(engine, "_linear", observe)
    for offset in (0, 7):
        prompt = np.arange(length) + offset
        outputs.clear()
        projections.clear()
        ids = engine.generate(prompt, max_tokens=6)
        assert len(ids) == 6
        assert len(projections) == 2 * (retained + (3 - retained) * len(ids))
        assert all(ref() is None for ref in projections)
        actual = outputs.copy()
        outputs.clear()
        projections.clear()
        # Force the original two-argument decoder contract on the same engine.
        method = "_decode" if torch_backend else "decode"
        decode = getattr(engine, method)
        with monkeypatch.context() as control:
            control.setattr(engine, method, lambda x, y: decode(x, y))
            assert engine.generate(prompt, max_tokens=6) == ids
            assert len(projections) == 2 * 3 * len(ids)
        assert len(outputs) == len(ids)
        for first, second in zip(actual, outputs, strict=True):
            np.testing.assert_array_equal(first.view(np.int32), second.view(np.int32))
        assert engine.generate(prompt, max_tokens=6, eos_token_id=ids[0]) == ids[:1]


def test_seq2seq_interleaved_iterators_do_not_share_cross_attention():
    engine = _seq2seq()
    prompts = [np.arange(42), np.arange(15, 53)]
    expected = [engine.generate(prompt, max_tokens=5) for prompt in prompts]
    a, b = (engine.generate_iter(prompt, max_tokens=5) for prompt in prompts)
    pairs = list(zip(a, b, strict=True))
    assert [list(seq) for seq in zip(*pairs)] == expected


@pytest.mark.parametrize("torch_backend", [True, False])
def test_relative_buckets_are_linear_in_sequence_length(monkeypatch, torch_backend):
    engine = _seq2seq()
    if torch_backend:
        torch = pytest.importorskip("torch")
        from aether.runtime.torch_transformer_engine import TorchSeq2SeqAEGEngine

        engine = TorchSeq2SeqAEGEngine(engine, "cpu")
    observed = []
    bucket = engine._relative_bucket

    def count(relative, bidirectional):
        observed.append((tuple(relative.shape), bidirectional))
        return bucket(relative, bidirectional)

    monkeypatch.setattr(engine, "_relative_bucket", count)
    ids = np.arange(71)
    if torch_backend:
        encoded = engine._encode(torch.tensor(ids))
        engine._decode(torch.tensor(ids[:19]), encoded)
    else:
        encoded = engine.encode(ids)
        engine.decode(ids[:19], encoded)
    assert observed == [((141,), True), ((37,), False)]


@pytest.mark.parametrize("length", [1, 8, 17, 32, 129, 257])
@pytest.mark.parametrize("bidirectional", [False, True])
def test_t5_bias_matches_every_entry_and_owns_no_quadratic_table(length, bidirectional):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_transformer_engine import TorchSeq2SeqAEGEngine

    cpu = _seq2seq()
    portable = TorchSeq2SeqAEGEngine(cpu, "cpu")
    positions = np.arange(length)
    relative = positions[None, :] - positions[:, None]
    table = cpu.encoder_layers[0].relative_bias
    bias = cpu._relative_bias(length, table, bidirectional)
    expected = table[cpu._relative_bucket(relative, bidirectional)].transpose(2, 0, 1)
    np.testing.assert_array_equal(bias, expected)
    assert not bias.flags.writeable
    assert abs(bias.strides[1]) == abs(bias.strides[2])
    value = torch.from_numpy(table)
    bands = portable._relative_bias(length, value, bidirectional)
    assert bands.numel() == (2 * length - 1) * cpu.num_heads
    actual = portable._expand_bias(bands, length)
    expected_torch = value[portable._relative_bucket(torch.from_numpy(relative), bidirectional)]
    torch.testing.assert_close(actual, expected_torch.permute(2, 0, 1), atol=0, rtol=0)


@pytest.mark.parametrize("mask", [None, [[1, 1, 0], [0, 0, 0]]])
def test_encoder_pooling_only_reads_back_pooled_rows(monkeypatch, mask):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine

    cpu = _encoder()
    portable = TorchEncoderAEGEngine(cpu, "cpu")
    ids = np.array([[5, 7, 1], [8, 2, 9]])
    expected = cpu.pooled(ids, mask)
    sizes = []
    original = torch.Tensor.cpu

    def transfer(tensor, *args, **kw):
        sizes.append(tuple(tensor.shape))
        return original(tensor, *args, **kw)

    monkeypatch.setattr(torch.Tensor, "cpu", transfer)
    actual = portable.pooled(ids, mask)
    np.testing.assert_allclose(actual, expected, atol=2e-6, rtol=2e-6)
    assert sizes == [(2, 16)]


@pytest.mark.parametrize("length", [1, 7, 8, 9, 103, 151937])
def test_packed_grammar_applies_only_real_tokens(length):
    from aether.runtime.sampling import _grammar_mask

    allowed = np.arange(length) % 3 == 0
    mask = np.packbits(allowed, bitorder="little").tobytes()
    for value in (mask, bytearray(mask), list(mask)):
        actual = _grammar_mask(SimpleNamespace(get_token_mask=lambda value=value: value), length)
        np.testing.assert_array_equal(actual, allowed)
        assert actual.dtype == np.bool_
    with pytest.raises(ValueError, match="smaller"):
        _grammar_mask(SimpleNamespace(get_token_mask=lambda: mask[:-1]), length)


def test_grammar_checks_tail_bits_before_upload_and_tracks_mutation(monkeypatch):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_state_engine import _apply_torch_grammar_mask

    mask = bytearray([0, 254])
    fsm = SimpleNamespace(get_token_mask=lambda: mask)
    values = torch.arange(9, dtype=torch.float32)
    monkeypatch.setattr(torch, "any", lambda *_: pytest.fail("device reduction for host mask"))
    with pytest.raises(ValueError, match="no valid"):
        _apply_torch_grammar_mask(values, fsm, torch)
    mask[1] = 255
    assert _apply_torch_grammar_mask(values, fsm, torch).argmax() == 8
    mask[:] = bytes([2, 254])
    assert _apply_torch_grammar_mask(values, fsm, torch).argmax() == 1


@pytest.mark.parametrize("length", [1, 32])
def test_implicit_causal_attention_never_builds_position_views(monkeypatch, length):
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchAEGEngine

    engine = TorchAEGEngine(engine_for_family("dense"), "cpu")
    q = torch.ones(length, 2, 4)
    k = torch.ones(32, 1, 4)
    positions = torch.arange(32)
    original = torch.Tensor.unsqueeze
    observations = []

    def watch(value, *args):
        if value.dtype == torch.int64:
            observations.append(value.shape)
        return original(value, *args)

    monkeypatch.setattr(torch.Tensor, "unsqueeze", watch)
    out = engine._attention(q, k, k, positions[-length:], positions)
    torch.testing.assert_close(out, torch.ones_like(out))
    assert not observations


@pytest.mark.parametrize("learned", [False, True])
@pytest.mark.parametrize("batch", [1, 2, 4, 8, 16])
def test_sharded_uniform_positions_reuse_one_span(monkeypatch, learned, batch):
    torch = pytest.importorskip("torch")
    from test_learned_position_ceiling import _sharded

    engine = _sharded(16 if learned else None)
    if learned:
        # This prompt crosses the shard boundary. A uniform range needs no
        # position-index routing and no full table on the primary device.
        monkeypatch.setattr(
            engine,
            "_position_lookup",
            lambda *_: pytest.fail("uniform positions used indexed lookup"),
        )
    else:
        original = engine._rope_slice

        def factors(positions, *, local, span=None):
            assert span is not None
            cos, sin = original(positions, local=local, span=span)
            assert cos.untyped_storage().data_ptr() == engine._cos.untyped_storage().data_ptr()
            return cos, sin

        monkeypatch.setattr(engine, "_rope_slice", factors)
    ids = np.arange(11) % 8
    expected = engine.generate(ids, max_tokens=3)
    torch.testing.assert_close(
        engine.generate_batch([ids] * batch, max_tokens=3), [expected] * batch
    )


def test_sharded_mixed_lengths_still_use_individual_position_indices(monkeypatch):
    pytest.importorskip("torch")
    from test_learned_position_ceiling import _sharded

    engine = _sharded(16)
    prompts = [np.arange(9), np.arange(4)]
    expected = [engine.generate(ids, max_tokens=3) for ids in prompts]
    observed = []
    original = engine._position_lookup

    def lookup(positions):
        observed.append(positions.tolist())
        return original(positions)

    monkeypatch.setattr(engine, "_position_lookup", lookup)
    assert engine.generate_batch(prompts, max_tokens=3) == expected
    assert observed[0] == [list(range(9)), [0] * 5 + list(range(4))]
