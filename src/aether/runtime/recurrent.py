"""Shared token validation and output scheduling for token-wise state models."""
from __future__ import annotations

from typing import Any, Protocol, TypeVar

import numpy as np
from numpy.typing import NDArray


class _Cache(Protocol):
    length: int
    last_logits: NDArray[np.float32] | None


_C = TypeVar("_C", bound=_Cache)


def checked_sequence(values: Any, vocab: int) -> NDArray[np.int64]:
    """Check the complete host chunk before any state transition or upload."""
    ids = np.asarray(values, dtype=np.int64).reshape(-1)
    if not ids.size:
        raise ValueError("forward() requires at least one token")
    if int(ids.min()) < 0 or int(ids.max()) >= vocab:
        raise ValueError("token id is outside the compiled vocabulary")
    return ids


def advance_numpy(
    engine: Any, values: Any, cache: _C, *, all_logits: bool,
) -> tuple[NDArray[np.float32], _C]:
    """Run every transition, projecting only states the caller will observe.

    Final normalization and the LM head do not feed the next transition.
    Keep the original single-row matmul even for full-prefix inspection so
    that the reduction order does not change. Public outputs must be writable
    without mutating the continuation stored in the cache.
    """
    weights = engine.weights
    ids = checked_sequence(values, weights.embedding.shape[0])
    outputs = None
    for offset, token in enumerate(ids):
        hidden = weights.embedding[int(token)].astype(np.float32)[None, :]
        for index in range(len(weights.layers)):
            hidden = engine._step(hidden, index, cache)
        cache.length += 1
        if not all_logits and offset + 1 < ids.size:
            continue
        row = engine._output_norm(hidden) @ weights.lm_head.T
        if all_logits and ids.size > 1:
            if outputs is None:
                outputs = np.empty((ids.size, row.shape[1]), dtype=row.dtype)
            outputs[offset] = row[0]
    if outputs is None:
        outputs = np.asarray(row)
    cache.last_logits = outputs[-1].copy()
    return outputs, cache
