"""Experimental single-token GQA layout. Used only in an explicit ablation."""

from __future__ import annotations


def grouped_decode(torch, q, k, v, scale):
    """Fold adjacent query heads into independent rows of a shared KV head.

    Input is [B, sequence, heads, width], with optional batch dimension. Each
    row attends to the same valid prefix. No causal or positional mask can be
    interpreted along the folded axis. The caller enforces that contract.
    """
    if q.ndim not in (3, 4) or q.shape[-3] != 1 or k.shape != v.shape:
        raise ValueError("expected one query and matching key/value histories")
    if q.shape[:-3] != k.shape[:-3] or q.shape[-1] != k.shape[-1] or not k.shape[-3]:
        raise ValueError("incompatible batch, head width or empty history")
    heads = k.shape[-2]
    if heads <= 0 or q.shape[-2] <= heads or q.shape[-2] % heads:
        raise ValueError("expected an integral group of queries per KV head")
    groups = q.shape[-2] // heads
    batch = q.shape[0] if q.ndim == 4 else 1
    # Unflattening the head axis is a view, including for packed QKV slices.
    rows = q.view(batch, heads, groups, q.shape[-1])
    keys, values = (x if x.ndim == 4 else x.unsqueeze(0) for x in (k, v))
    result = torch.nn.functional.scaled_dot_product_attention(
        rows,
        keys.transpose(1, 2),
        values.transpose(1, 2),
        scale=scale,
        dropout_p=0.0,
        is_causal=False,
    )
    return result.reshape_as(q)


class GroupedDecodeExperiment:
    """Mix into the real Torch executor only when the ablation is requested."""

    grouped_calls = 0

    def _attention(
        self, q, k, v, query_positions, key_positions, window_size=None, scale=None, *, live=None
    ):
        if (
            q.shape[-3] == 1
            and self.num_heads > self.num_kv_heads
            and self.num_heads % self.num_kv_heads == 0
            and live is None
            and not window_size
            and not self.is_alibi
            and not self.attn_logit_softcap
        ):
            result = grouped_decode(
                self.torch, q, k, v, self.base_attention_scale if scale is None else scale
            )
            self.grouped_calls += 1
            return result
        return super()._attention(
            q, k, v, query_positions, key_positions, window_size, scale, live=live
        )
