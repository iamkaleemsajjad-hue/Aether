"""Exercise transactional target-only prompt lookup on adversarial histories."""

import numpy as np
import pytest

from aether.runtime import prompt_lookup as lookup
from aether.runtime.cpu_engine import KVCache
from aether.runtime.sampling import SamplingConfig
from aether.runtime.spec_decode import clone_cache


class _Target:
    """A periodic oracle with optional correction that poisons unverified state."""

    def __init__(self, correction=None):
        self.correction = correction
        self.calls = []

    def forward_step(self, tokens, cache, *, return_all_logits):
        cache = KVCache(1) if cache is None else cache
        self.calls.append((list(tokens), cache.length, return_all_logits))
        rows = []
        for token in tokens:
            if cache.length == self.correction and token != 5 and not return_all_logits:
                raise AssertionError("incorrect correction consumed")
            cache.logical_length += 1
            row = np.full(8, -2.0)
            row[5 if cache.length == self.correction else (token + 1) % 3] = 2.5
            rows.append(row)
        cache.last_logits = rows[-1]
        return (np.stack(rows) if return_all_logits else rows[-1]), cache


@pytest.mark.parametrize("correction", [None, 15, 16, 17, 18])
@pytest.mark.parametrize("stop", [None, [5, 6]])
def test_lookup_uses_only_verified_rows(correction, stop):
    """Accepted, rejected and early-ending blocks match one-token generation."""
    prompt = [0, 1, 2] * 4
    options = {"max_tokens": 15, "eos_token_id": stop}
    expected, _ = lookup.generate_lookup(_Target(correction), prompt, **options)
    engine = _Target(correction)
    ids, stats = lookup.generate_lookup(engine, prompt, block_size=6, **options)
    assert ids == expected and prompt == [0, 1, 2] * 4
    assert stats.blocks and 0 <= stats.accepted <= stats.checked <= stats.proposed
    if correction == 15 and stop is None:
        assert stats.replays and any(call == ([2], 14, False) for call in engine.calls)
    if stop and correction:
        assert ids[-1] == 5 and len(ids) == correction - 11


def test_sampling_draws_are_identical_on_equal_target_logits():
    """Guesses consume no random draws, including on rejection."""
    config = SamplingConfig(temperature=1.1, top_p=0.99, top_k=6)
    counts = []
    for seed in range(24):
        kwargs = {"max_tokens": 24, "seed": seed, "sampling": config}
        expected, _ = lookup.generate_lookup(_Target(), [0, 1, 2] * 6, **kwargs)
        result, stats = lookup.generate_lookup(_Target(), [0, 1, 2] * 6, block_size=4, **kwargs)
        assert result == expected
        counts.append(stats.blocks)
    assert sum(counts) > 0


def test_cost_backoff_and_invalid_target(monkeypatch):
    """A costly block stops further attempts even with perfect guesses."""
    clock = [0.0]
    monkeypatch.setattr(lookup.time, "perf_counter", lambda: clock[0])

    class Slow(_Target):
        def forward_step(self, tokens, cache, *, return_all_logits):
            clock[0] += 100 if return_all_logits else 1
            return super().forward_step(tokens, cache, return_all_logits=return_all_logits)

    _, stats = lookup.generate_lookup(Slow(), [0, 1, 2] * 5, 36, block_size=6)
    assert stats.acceptance_rate == 1 and stats.blocks == 1 and stats.disabled
    with pytest.raises(ValueError, match="bounds"):
        lookup.generate_lookup(Slow(), [0], 1, block_size=10000)
    with pytest.raises(ValueError, match="finite"):
        lookup._draw(np.array([1, np.nan]), SamplingConfig(), np.random.default_rng(8))


def test_cache_fork_reserves_just_live_rows_plus_block():
    """A compressed physical layer may have fewer rows than its logical prefix."""
    source = KVCache(2)
    a = np.arange(48, dtype=np.float32).reshape(8, 2, 3)
    source.keys = [a, a]
    source.values = [a.copy(), a.copy()]
    source.positions = [np.arange(8), np.arange(8)]
    source.stored_lengths = [3, 3]
    source.logical_length = 6
    fork = clone_cache(source, append_rows=2)
    assert fork.keys[0] is fork.keys[1] and fork.keys[0].shape[0] == 5
    assert fork.length == 6 and fork.stored_lengths == [3, 3]
    fork.keys[0][0] = 42
    assert source.keys[0][0, 0, 0] == 0
    with pytest.raises(ValueError, match="nonnegative"):
        clone_cache(source, append_rows=-1)


def test_torch_fork_allocates_on_original_device_and_has_owned_rows():
    """Forked tensor state stays isolated, with no change in length."""
    torch = pytest.importorskip("torch")
    from aether.runtime.torch_engine import TorchKVCache

    x = torch.arange(96).reshape(8, 3, 4)
    cache = TorchKVCache([x], [x.clone()], 4, torch.ones(3))
    fork = clone_cache(cache, append_rows=2)
    assert fork.keys[0].shape == (6, 3, 4) and fork.length == 4
    assert torch.equal(fork.values[0][:4], x[:4])
    fork.keys[0][0, 0, 0] = 10
    assert x[0, 0, 0] == 0
