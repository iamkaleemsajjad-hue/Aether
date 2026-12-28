"""State updates must preserve every value and the caller's ownership."""

from __future__ import annotations

import numpy as np
import pytest

from aether.hybrid.state import MambaSSM, MambaState
from aether.runtime.mamba2_engine import (
    Mamba2ExecutionEngine,
    Mamba2LayerWeights,
    Mamba2ModelWeights,
)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("batch", [1, 3])
def test_mamba_step_preserves_update_order_and_previous_state(dtype, batch):
    """Compare every state element and retain ownership of the input."""
    rng = np.random.default_rng(27)

    def sample(*shape):
        return rng.standard_normal(shape).astype(dtype)

    inner, width = 32, 7
    scan = MambaSSM(d_state=width, d_inner=inner)
    x, dt = sample(batch, inner), sample(batch, inner)
    a = -np.abs(sample(inner, width))
    b, c, d = sample(batch, width), sample(batch, width), sample(inner)
    state = MambaState(1, sample(batch, width, inner))
    for _ in range(3):
        before = state.h.copy()
        delta = np.logaddexp(0.0, dt.astype(np.float64)).astype(np.float32)
        decay = np.exp(delta[:, :, None] * a[None])
        h = decay * before.transpose(0, 2, 1) + (delta[:, :, None] * b[:, None, :]) * x[:, :, None]
        expected = np.einsum("bds,bs->bd", h, c) + d[None] * x
        output, updated = scan.step(x, state, a, b, c, d, dt)
        np.testing.assert_array_equal(state.h, before)
        np.testing.assert_array_equal(output, expected.astype(np.float32))
        np.testing.assert_array_equal(updated.h, h.transpose(0, 2, 1))
        assert not np.shares_memory(updated.h, state.h)
        assert not np.shares_memory(updated.last_x, x)
        state = updated


@pytest.mark.parametrize("groups", [1, 2, 4])
def test_mamba2_grouped_state_equals_explicit_head_repeat(groups):
    """Compare the broadcast implementation against explicit head expansion."""
    rng = np.random.default_rng(25)

    def sample(*shape):
        return rng.standard_normal(shape, dtype=np.float32) * np.float32(0.125)

    heads, width, size, hidden = 4, 8, 7, 16
    inner = heads * width
    channels = inner + 2 * groups * size
    layer = Mamba2LayerWeights(
        norm=sample(hidden),
        in_proj=sample(inner + channels + heads, hidden),
        conv1d=sample(channels, 3),
        a_log=sample(heads),
        d=sample(heads),
        dt=sample(heads),
        out_proj=sample(hidden, inner),
    )
    weights = Mamba2ModelWeights(sample(32, hidden), [layer], sample(hidden), sample(32, hidden))
    engine = Mamba2ExecutionEngine(
        weights,
        state_size=size,
        inner_size=inner,
        num_heads=heads,
        num_groups=groups,
        conv_kernel=3,
    )
    cache = engine._new_cache()
    previous = sample(1, heads, width, size)
    cache.states[0][:] = previous
    for _ in range(3):
        values = sample(1, hidden)
        projected = engine._norm(values, layer.norm) @ layer.in_proj.T
        z, xbc, dt = np.split(projected, [inner, inner + channels], axis=-1)
        conv, history = engine._conv(xbc, layer, cache.conv_history[0])
        x, b, c = np.split(conv, [inner, inner + groups * size], axis=-1)
        x = x.reshape(1, heads, width)
        b = np.repeat(b.reshape(1, groups, size), heads // groups, axis=1)
        c = np.repeat(c.reshape(1, groups, size), heads // groups, axis=1)
        delta = np.logaddexp(0.0, dt + layer.dt)
        decay = np.exp(delta * -np.exp(layer.a_log))
        previous *= decay[:, :, None, None]
        previous += delta[:, :, None, None] * x[:, :, :, None] * b[:, :, None, :]
        y = np.sum(previous * c[:, :, None, :], axis=-1) + x * layer.d[None, :, None]
        expected = values + (y.reshape(1, inner) * engine._silu(z)) @ layer.out_proj.T
        output = engine._step(values, 0, cache)
        np.testing.assert_array_equal(output, expected)
        np.testing.assert_array_equal(cache.states[0], previous)
        np.testing.assert_array_equal(cache.conv_history[0], history)
