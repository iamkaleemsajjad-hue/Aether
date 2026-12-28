"""Runtime consumption tests for persisted Pass 8 sparse attention plans."""

from __future__ import annotations

import numpy as np

from aether.runtime.cpu_engine import CPUExecutionEngine, LayerWeights, ModelWeights


def _engine(
    plan: dict | None = None,
    semantic_plan: dict | None = None,
    cross_layer_plan: dict | None = None,
    num_layers: int = 1,
) -> CPUExecutionEngine:
    rng = np.random.default_rng(123)
    hidden = 8
    intermediate = 16
    layer = LayerWeights(
        attention_norm=np.ones(hidden, dtype=np.float32),
        q_proj=rng.normal(size=(hidden, hidden)).astype(np.float32),
        k_proj=rng.normal(size=(hidden // 2, hidden)).astype(np.float32),
        v_proj=rng.normal(size=(hidden // 2, hidden)).astype(np.float32),
        o_proj=rng.normal(size=(hidden, hidden)).astype(np.float32),
        ffn_norm=np.ones(hidden, dtype=np.float32),
        gate_proj=rng.normal(size=(intermediate, hidden)).astype(np.float32),
        up_proj=rng.normal(size=(intermediate, hidden)).astype(np.float32),
        down_proj=rng.normal(size=(hidden, intermediate)).astype(np.float32),
    )
    return CPUExecutionEngine(
        ModelWeights(
            embedding=rng.normal(size=(32, hidden)).astype(np.float32),
            layers=[layer for _ in range(num_layers)],
            final_norm=np.ones(hidden, dtype=np.float32),
            lm_head=rng.normal(size=(32, hidden)).astype(np.float32),
        ),
        num_heads=2,
        num_kv_heads=1,
        sparse_attention_plan=plan,
        semantic_kv_plan=semantic_plan,
        cross_layer_kv_plan=cross_layer_plan,
    )


def test_single_query_uses_absolute_positions_for_compacted_and_future_keys() -> None:
    engine = _engine()
    query = np.zeros((1, 2, 4), np.float32)
    keys = np.zeros((4, 1, 4), np.float32)
    values = np.broadcast_to(np.array([2, 4, 8, 16], np.float32)[:, None, None], (4, 1, 4)).copy()
    before = values.copy()
    for past, window, expected in [(10, None, 7.5), (9, None, 22 / 3), (9, 3, 9), (10, 1, 8)]:
        result = engine._attention(
            query, keys, values, past, key_positions=np.array([8, 0, 10, 9]),
            query_positions=np.array([past]), window_size=window,
        )
        np.testing.assert_allclose(result, expected, atol=1e-6)
        np.testing.assert_array_equal(values, before)


def test_mha_decode_packs_whole_heads_and_preserves_local_visibility(monkeypatch) -> None:
    engine = _engine()
    engine.num_heads = engine.num_kv_heads = 9
    engine.head_dim = 8
    rng = np.random.default_rng(453)
    q = rng.standard_normal((1, 9, 8), dtype=np.float32)
    keys = rng.standard_normal((257, 9, 8), dtype=np.float32)
    values = rng.standard_normal(keys.shape, dtype=np.float32)
    keys.flags.writeable = values.flags.writeable = False
    positions = np.arange(257) * 2
    positions[-2:] = positions[-2:][::-1]
    args = (q, keys, values, 256, positions, positions[-1:], 129)
    expected = engine._attention(*args)
    # Force two heads per pack and a final one-head tail.
    monkeypatch.setattr(engine, "_KEY_PACK_BYTES", 2 * 257 * 8 * 4)
    original = engine._mha_decode_scores
    seen = []

    def checked(query, k):
        scores = original(query, k)
        contiguous = np.ascontiguousarray(k.transpose(1, 2, 0))
        np.testing.assert_array_equal(scores, query.transpose(1, 0, 2) @ contiguous)
        seen.append(k.shape)
        return scores

    monkeypatch.setattr(engine, "_mha_decode_scores", checked)
    np.testing.assert_array_equal(engine._attention(*args), expected)
    assert seen == [keys.shape]
    engine.reuse_prefill_buffers = False
    np.testing.assert_array_equal(engine._attention(*args), expected)
    assert seen == [keys.shape]


def test_mha_key_transpose_preserves_every_score_at_block_boundaries() -> None:
    # The score contraction needs the packing policy, no model or native compiler.
    engine = object.__new__(CPUExecutionEngine)
    rng = np.random.default_rng(277)
    # At 513 positions the last position block and the last head group
    # both have one entry. The 13-head case uses the ordinary copy.
    for total, heads in ((512, 16), (513, 16), (1024, 8), (1025, 8), (1025, 13)):
        q = rng.standard_normal((1, heads, 64), dtype=np.float32)
        keys = rng.standard_normal((total, heads, 64), dtype=np.float32)
        keys.flags.writeable = False
        packed = np.ascontiguousarray(keys.transpose(1, 2, 0))
        expected = q.transpose(1, 0, 2) @ packed
        actual = engine._mha_decode_scores(q, keys)
        np.testing.assert_array_equal(actual.view(np.uint32), expected.view(np.uint32))


def test_sparse_plan_builds_per_head_causal_masks_and_changes_attention() -> None:
    plan = {
        "version": "sparse_attention/1.0",
        "enabled": True,
        "patterns": [
            {"head": 0, "pattern": "a_shape", "local_window": 1, "sink_tokens": 1},
            {"head": 1, "pattern": "block_sparse", "block_size": 2, "block_stride": 4},
        ],
    }
    sparse = _engine(plan)
    dense = _engine()
    q = np.random.default_rng(5).normal(size=(8, 2, 4)).astype(np.float32)
    k = np.random.default_rng(6).normal(size=(8, 1, 4)).astype(np.float32)
    v = np.random.default_rng(7).normal(size=(8, 1, 4)).astype(np.float32)

    allowed = sparse._sparse_allowed_mask(seq_len=8, total=8, causal_offset=0, heads=2)
    assert allowed is not None
    for head in range(2):
        assert np.all(np.diagonal(allowed[head]))
        assert not np.any(np.triu(allowed[head], k=1))
    sparse_out = sparse._attention(q, k, v, causal_offset=0)
    dense_out = dense._attention(q, k, v, causal_offset=0)
    assert np.isfinite(sparse_out).all()
    assert not np.allclose(sparse_out, dense_out)


def test_disabled_or_missing_plan_preserves_dense_attention() -> None:
    dense = _engine()
    disabled = _engine({"enabled": False, "patterns": []})
    q = np.random.default_rng(8).normal(size=(5, 2, 4)).astype(np.float32)
    k = np.random.default_rng(9).normal(size=(5, 1, 4)).astype(np.float32)
    v = np.random.default_rng(10).normal(size=(5, 1, 4)).astype(np.float32)
    np.testing.assert_allclose(
        disabled._attention(q, k, v, causal_offset=0),
        dense._attention(q, k, v, causal_offset=0),
    )


def test_semantic_kv_plan_compresses_real_cache_and_preserves_positions() -> None:
    plan = {
        "format": "aether_kv_compression_v1",
        "strategy": "chunk",
        "layers": [{"retention_ratio": 0.5, "chunk_size": 2}],
    }
    engine = _engine(semantic_plan=plan)
    # Identical embeddings produce repeated real K/V rows, making the
    # compressor's cosine clustering deterministic and observable.
    engine.weights.embedding[:] = 1.0

    _, cache = engine.forward(np.arange(1, 9, dtype=np.int64))
    assert cache.length == 8
    assert cache.stored_length < cache.length
    assert cache.positions[0] is not None
    assert np.array_equal(cache.positions[0], np.array([0, 7], dtype=np.int64))

    logits, cache = engine.forward(np.array([9], dtype=np.int64), cache)
    assert np.isfinite(logits).all()
    assert cache.length == 9
    assert cache.positions[0] is not None
    assert int(cache.positions[0][-1]) == 8


def test_semantic_kv_plan_rejects_unsupported_sentence_runtime_contract() -> None:
    plan = {
        "format": "aether_kv_compression_v1",
        "strategy": "sentence",
        "layers": [{"retention_ratio": 0.5, "chunk_size": 2}],
    }
    try:
        _engine(semantic_plan=plan)
    except ValueError as exc:
        assert "tokenizer boundary metadata" in str(exc)
    else:
        raise AssertionError("sentence semantic-KV plans must fail closed without boundaries")


def test_cross_layer_kv_plan_aliases_real_cache_arrays() -> None:
    plan = {
        "format": "aether_cross_layer_kv_v1",
        "strategy": "middle_outward",
        "threshold": 0.0,
        "n_layers": 2,
        "sharing_groups": [{"src_layer": 0, "shared_with": [1]}],
    }
    engine = _engine(cross_layer_plan=plan, num_layers=2)
    _, cache = engine.forward(np.asarray([1, 2, 3], dtype=np.int64))
    assert cache.keys[0] is cache.keys[1]
    assert cache.values[0] is cache.values[1]
    assert cache.positions[0] is cache.positions[1]
    assert cache.length == 3
