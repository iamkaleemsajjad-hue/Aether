"""Isolation of grouped-query execution and kernel attribution in the T4 protocol."""

import io
import json

import pytest

from benchmark.research_t4.grouped_attention import GroupedDecodeExperiment, grouped_decode
from benchmark.research_t4.trace_attribution import attribute, events


@pytest.mark.parametrize("batch", [None, 1, 2, 4, 8, 16])
@pytest.mark.parametrize("heads,kv,width", [(9, 3, 16), (14, 2, 32), (8, 1, 64)])
def test_query_rows_against_explicit_head_repetition(batch, heads, kv, width):
    torch = pytest.importorskip("torch")
    shape = [] if batch is None else [batch]
    rng = torch.Generator().manual_seed(42)
    # Nontrivial strides from a packed projection and oversized reserved KV.
    q = torch.randn(*shape, 1, heads + 2 * kv, width, generator=rng)[..., :heads, :]
    k, v = [torch.randn(*shape, 48, kv, width, generator=rng)[..., :33, :, :] for _ in range(2)]
    before = [t.clone() for t in (q, k, v)]
    explicit = [x.repeat_interleave(heads // kv, -2).transpose(-3, -2) for x in (k, v)]
    expected = torch.nn.functional.scaled_dot_product_attention(
        q.transpose(-3, -2), *explicit, scale=0.14
    ).transpose(-3, -2)
    actual = grouped_decode(torch, q, k, v, 0.14)
    torch.testing.assert_close(actual, expected, atol=2e-6, rtol=1e-5)
    for x, y in zip(before, (q, k, v)):
        assert torch.equal(x, y)


@pytest.mark.parametrize("reason", ["ragged", "window", "alibi", "softcap", "prefill", "mha"])
def test_grouped_attention_keeps_original_masked_and_mha_paths(reason):
    torch = pytest.importorskip("torch")

    class Base:
        def _attention(self, *args, **kwargs):
            return "original"

    class Probe(GroupedDecodeExperiment, Base):
        num_heads = 4
        num_kv_heads = 4 if reason == "mha" else 2
        is_alibi = reason == "alibi"
        attn_logit_softcap = 5 if reason == "softcap" else None

    q = torch.zeros((2 if reason == "prefill" else 1, 4, 8))
    op = Probe()
    assert (
        op._attention(
            q,
            None,
            None,
            None,
            None,
            window_size=4 if reason == "window" else None,
            live=True if reason == "ragged" else None,
        )
        == "original"
    )
    assert op.grouped_calls == 0


def test_trace_attributes_async_launch_without_dropping_ambiguous_events():
    spans = [
        dict(
            ph="X",
            pid=1,
            tid=2,
            cat="user_annotation",
            ts=i,
            dur=6 - i,
            name="aether-study/" + name,
        )
        for i, name in enumerate(["decode", "attention"])
    ]
    launch = dict(ph="X", pid=1, tid=2, cat="cuda_runtime", ts=3, name="cudaLaunchKernel")
    kernel = dict(ph="X", pid=0, tid=7, cat="kernel", name="example", ts=30, dur=1.25)
    raw = [
        *spans,
        *[dict(launch, args={"correlation": key}) for key in [1, 2, 2]],
        *[dict(kernel, args={"correlation": key}) for key in [1, 2, 3]],
    ]
    payload = json.dumps({"traceEvents": [dict(padding="x" * 80000), *raw]})
    rows = attribute(events(io.StringIO(payload)))
    assert rows[0] == dict(
        phase="decode_1", scope="attention", kernel="example", calls=1, sum_us=1.25
    )
    assert rows[1]["phase"] == "unassigned" and rows[1]["calls"] == 2
    with pytest.raises(ValueError, match="incomplete"):
        list(events(io.StringIO(payload[:-3])))
