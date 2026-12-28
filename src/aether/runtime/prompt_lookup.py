"""Request-local prompt lookup with target-only sampling.

The first token and every subsequent decision come from the target. A match
only predicts *inputs* for a parallel forward. No draft RNG draws are made.
Multi-row and single-row floating point kernels may differ, so block execution
is explicit and must be qualified on the chosen executor. No serving defaults
or session caches are changed by this experimental entry point.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from .sampling import SamplingConfig, sample_token
from .spec_decode import clone_cache
from .stopping import stop_token_set


@dataclass
class LookupStats:
    """Counts distinguish guesses issued from positions actually checked."""

    proposed: int = 0
    checked: int = 0
    accepted: int = 0
    blocks: int = 0
    replays: int = 0
    ordinary_steps: int = 0
    draft_seconds: float = 0
    verify_seconds: float = 0
    replay_seconds: float = 0
    ordinary_seconds: float = 0
    peak_fork_bytes: int = 0
    peak_logit_bytes: int = 0
    disabled: str | None = None

    @property
    def acceptance_rate(self) -> float | None:
        """Fraction of all issued guesses that became target tokens."""
        return self.accepted / self.proposed if self.proposed else None


def _proposal(history: list[int], limit: int, window: int) -> list[int]:
    """Longest recent suffix, then most recent occurrence. Never read beyond it."""
    lower = max(0, len(history) - window)
    for width in (16, 8, 5, 3):
        if width + 2 > len(history) - lower:
            continue
        suffix = history[-width:]
        for end in range(len(history) - 2, lower + width - 1, -1):
            if history[end - 1] == suffix[-1] and history[end - width : end] == suffix:
                return history[end : end + limit]
    return []


def _fork_bytes(cache: Any) -> int:
    """Logical tensor payload only. Exclude allocator slack and deduplicate aliases."""
    arrays = [*cache.keys, *cache.values, *getattr(cache, "positions", [])]
    arrays.extend([cache.last_logits, getattr(cache, "last_hidden", None)])
    return sum(int(v.nbytes) for v in {id(x): x for x in arrays if x is not None}.values())


def _draw(row: np.ndarray, config: SamplingConfig, rng: np.random.Generator) -> int:
    if row.ndim != 1 or not row.size or not np.isfinite(row).all():
        raise ValueError("expected a finite target logit vector")
    if config.temperature == 0:
        return int(np.argmax(row))
    return sample_token(row, config, rng=rng)


def generate_lookup(
    engine: Any,
    prompt: list[int],
    max_tokens: int,
    *,
    block_size: int = 1,
    window: int = 2048,
    eos_token_id: Any = None,
    sampling: SamplingConfig | None = None,
    seed: int | None = None,
) -> tuple[list[int], LookupStats]:
    """Return fixed-budget IDs and diagnostics, with an optional two-to-sixteen row verifier.

    Requires causal forward_step with an owned append-only dense cache. Use
    block_size=1 for the serial control. There is no persistent prompt index.
    """
    from .cpu_engine import KVCache
    from .torch_engine import TorchKVCache

    if type(max_tokens) is not int or max_tokens < 1:
        raise ValueError("positive token budget required")
    if (
        type(block_size) is not int
        or not 1 <= block_size <= 16
        or type(window) is not int
        or window < 5
    ):
        raise ValueError("invalid lookup bounds")
    if not prompt or any(type(t) is not int or t < 0 for t in prompt):
        raise ValueError("nonempty integer token history required")
    history = prompt.copy()
    rng = np.random.default_rng(seed)
    config = sampling or SamplingConfig()
    stops = stop_token_set(eos_token_id)
    stats = LookupStats()
    logits, cache = engine.forward_step(history, None, return_all_logits=False)
    if type(cache) not in (KVCache, TorchKVCache) or cache.length != len(history):
        raise ValueError("prompt lookup requires a dense append-only target cache")
    token = _draw(np.asarray(logits), config, rng)
    history.append(token)
    end = len(prompt) + max_tokens
    # Cache is always one token behind the generated history. A normal step
    # and a verified block leave exactly the same frontier.
    misses = 0
    while len(history) < end and history[-1] not in stops:
        remaining = end - len(history)
        guess = []
        start = time.perf_counter()
        if block_size > 1 and not stats.disabled and stats.ordinary_steps >= 2 and remaining > 1:
            guess = _proposal(history, min(remaining, block_size), window)
            stats.draft_seconds += time.perf_counter() - start
            if not guess:
                misses += 1
                if misses >= 8:
                    stats.disabled = "no repeated suffix"
        if not guess:
            step_start = time.perf_counter()
            logits, cache = engine.forward_step([history[-1]], cache, return_all_logits=False)
            history.append(_draw(np.asarray(logits), config, rng))
            stats.ordinary_seconds += time.perf_counter() - step_start
            stats.ordinary_steps += 1
        else:
            misses = 0
            stats.proposed += len(guess)
            stats.blocks += 1
            verify_start = time.perf_counter()
            fork = clone_cache(cache, append_rows=len(guess))
            stats.peak_fork_bytes = max(stats.peak_fork_bytes, _fork_bytes(fork))
            inputs = [history[-1], *guess[:-1]]
            rows, fork = engine.forward_step(inputs, fork, return_all_logits=True)
            rows = np.asarray(rows)
            if rows.ndim != 2 or len(rows) != len(guess) or not np.isfinite(rows).all():
                raise ValueError("target did not return all finite verification rows")
            stats.peak_logit_bytes = max(stats.peak_logit_bytes, rows.nbytes)
            consumed = 0
            for row, proposed in zip(rows, guess, strict=True):
                decision = _draw(row, config, rng)
                history.append(decision)
                consumed += 1
                stats.checked += 1
                stats.accepted += int(decision == proposed)
                if decision in stops or decision != proposed:
                    break
            stats.verify_seconds += time.perf_counter() - verify_start
            if consumed == len(inputs):
                cache = fork
            elif history[-1] not in stops:
                # The mismatching token is the next input. Never keep a KV
                # entry computed from a rejected guess or sample that row twice.
                replay = time.perf_counter()
                _, cache = engine.forward_step(inputs[:consumed], cache, return_all_logits=False)
                stats.replays += 1
                stats.replay_seconds += time.perf_counter() - replay
            del fork, row, rows
            if (
                time.perf_counter() - start
                >= consumed * stats.ordinary_seconds / stats.ordinary_steps
            ):
                stats.disabled = "verification cost exceeded serial cost"
        if history[-1] not in stops and cache.length != len(history) - 1:
            raise ValueError("target cache advanced by the wrong number of tokens")
    return history[len(prompt) :], stats
