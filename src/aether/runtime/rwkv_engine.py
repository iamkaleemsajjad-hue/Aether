"""Reference CPU execution for the scalar-channel RWKV-4 time-mix contract.

This is the stable, recurrent WKV formulation used by RWKV checkpoints. The
compiler stores the source parameters under family-neutral ``ssm_*`` keys;
the executor therefore depends on tensor capability, not an RWKV model ID.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np
from aether.runtime.normalization import layer_norm
from aether.runtime.recurrent import advance_numpy
from aether.runtime.stopping import stop_token_set


@dataclass
class RWKVLayerWeights:
    norm: np.ndarray
    ffn_norm: np.ndarray
    time_decay: np.ndarray
    time_first: np.ndarray
    time_mix_k: np.ndarray
    time_mix_v: np.ndarray
    time_mix_r: np.ndarray
    ffn_time_mix_k: np.ndarray
    ffn_time_mix_r: np.ndarray
    key: np.ndarray
    value: np.ndarray
    receptance: np.ndarray
    output: np.ndarray
    ffn_key: np.ndarray
    ffn_value: np.ndarray
    ffn_receptance: np.ndarray
    norm_bias: np.ndarray | None = None
    ffn_norm_bias: np.ndarray | None = None


@dataclass
class RWKVModelWeights:
    embedding: np.ndarray
    layers: list[RWKVLayerWeights]
    final_norm: np.ndarray
    lm_head: np.ndarray
    norm_eps: float = 1e-5
    embedding_norm: np.ndarray | None = None
    embedding_norm_bias: np.ndarray | None = None
    final_norm_bias: np.ndarray | None = None
    rescale_every: int = 0


@dataclass
class RWKVCache:
    aa: list[np.ndarray]
    bb: list[np.ndarray]
    pp: list[np.ndarray]
    previous: list[np.ndarray]
    previous_ffn: list[np.ndarray]
    length: int = 0
    last_logits: np.ndarray | None = None

    def clone(self) -> "RWKVCache":
        return RWKVCache(
            aa=[value.copy() for value in self.aa], bb=[value.copy() for value in self.bb],
            pp=[value.copy() for value in self.pp], previous=[value.copy() for value in self.previous],
            previous_ffn=[value.copy() for value in self.previous_ffn],
            length=self.length, last_logits=None if self.last_logits is None else self.last_logits.copy(),
        )


class RWKVExecutionEngine:
    """Execute the numerically stable scalar-channel WKV recurrence."""

    # Keep one hook for all LayerNorm calls, including biased checkpoints.
    _norm = staticmethod(layer_norm)

    def __init__(self, weights: RWKVModelWeights) -> None:
        self.weights = weights
        hidden = int(weights.embedding.shape[1])
        self.num_heads = 1
        self.num_kv_heads = 1
        self.head_dim = hidden
        self._decay = [-np.exp(np.asarray(layer.time_decay, dtype=np.float32).reshape(-1))
                       for layer in weights.layers]
        period = weights.rescale_every
        # HF divides output and FFN value weights by powers of two at
        # inference. Scale their outputs to keep the artifact immutable.
        self.layer_scales = [2.0 ** -(i // period) if period > 0 else 1.0
                             for i in range(len(weights.layers))]
        self.sparse_attention_plan = None
        self.semantic_kv_plan = None
        self.cross_layer_kv_plan = None

    @staticmethod
    def _linear(value: np.ndarray, weight: np.ndarray) -> np.ndarray:
        return value @ np.asarray(weight, dtype=np.float32).T

    def _new_cache(self) -> RWKVCache:
        hidden = int(self.weights.embedding.shape[1])
        return RWKVCache(
            aa=[np.zeros(hidden, dtype=np.float32) for _ in self.weights.layers],
            bb=[np.zeros(hidden, dtype=np.float32) for _ in self.weights.layers],
            pp=[np.full(hidden, -np.inf, dtype=np.float32) for _ in self.weights.layers],
            previous=[np.zeros(hidden, dtype=np.float32) for _ in self.weights.layers],
            previous_ffn=[np.zeros(hidden, dtype=np.float32) for _ in self.weights.layers],
        )

    def _wkv(self, k: np.ndarray, v: np.ndarray, layer: RWKVLayerWeights, cache: RWKVCache, index: int) -> np.ndarray:
        aa, bb, pp = cache.aa[index], cache.bb[index], cache.pp[index]
        first = np.asarray(layer.time_first, dtype=np.float32).reshape(-1)
        # The current key alone receives the bonus, and only for the read.
        current = k + first
        p = np.maximum(pp, current)
        e1 = np.exp(pp - p)
        e2 = np.exp(current - p)
        result = (e1 * aa + e2 * v) / np.maximum(e1 * bb + e2, 1e-30)
        # Persist the decayed key/value accumulator for the next token.
        decayed = pp + self._decay[index]
        next_p = np.maximum(decayed, k)
        d1 = np.exp(decayed - next_p)
        d2 = np.exp(k - next_p)
        cache.aa[index] = d1 * aa + d2 * v
        cache.bb[index] = d1 * bb + d2
        cache.pp[index] = next_p
        return result

    def _step(self, hidden: np.ndarray, index: int, cache: RWKVCache) -> np.ndarray:
        layer = self.weights.layers[index]
        eps = self.weights.norm_eps
        if index == 0 and self.weights.embedding_norm is not None:
            hidden = self._norm(hidden, self.weights.embedding_norm, eps, self.weights.embedding_norm_bias)
        x = self._norm(hidden, layer.norm, eps, layer.norm_bias)[0]
        previous = cache.previous[index]
        cache.previous[index] = x
        mix_k = np.asarray(layer.time_mix_k).reshape(-1)
        mix_v = np.asarray(layer.time_mix_v).reshape(-1)
        mix_r = np.asarray(layer.time_mix_r).reshape(-1)
        xk = x * mix_k + previous * (1.0 - mix_k)
        xv = x * mix_v + previous * (1.0 - mix_v)
        xr = x * mix_r + previous * (1.0 - mix_r)
        r = 1.0 / (1.0 + np.exp(-np.clip(self._linear(xr[None, :], layer.receptance)[0], -60.0, 60.0)))
        k = self._linear(xk[None, :], layer.key)[0]
        v = self._linear(xv[None, :], layer.value)[0]
        mixed = r * self._wkv(k, v, layer, cache, index)
        scale = self.layer_scales[index]
        output = self._linear(mixed[None, :], layer.output)
        if scale != 1.0:
            output *= scale
        hidden = hidden + output
        ffn_input = self._norm(hidden, layer.ffn_norm, eps, layer.ffn_norm_bias)[0]
        previous_ffn = cache.previous_ffn[index]
        cache.previous_ffn[index] = ffn_input
        ffn_mix_k = np.asarray(layer.ffn_time_mix_k).reshape(-1)
        ffn_mix_r = np.asarray(layer.ffn_time_mix_r).reshape(-1)
        ffn_k = ffn_input * ffn_mix_k + previous_ffn * (1.0 - ffn_mix_k)
        ffn_r = ffn_input * ffn_mix_r + previous_ffn * (1.0 - ffn_mix_r)
        ffn_gate = np.maximum(self._linear(ffn_k[None, :], layer.ffn_key)[0], 0.0) ** 2
        ffn_value = self._linear(ffn_gate[None, :], layer.ffn_value)[0]
        ffn_receptance = 1.0 / (1.0 + np.exp(-np.clip(self._linear(ffn_r[None, :], layer.ffn_receptance)[0], -60.0, 60.0)))
        if scale != 1.0:
            ffn_value *= scale
        hidden = hidden + ffn_receptance[None, :] * ffn_value[None, :]
        if self.weights.rescale_every > 0 and (index + 1) % self.weights.rescale_every == 0:
            hidden *= 0.5
        return hidden

    def _output_norm(self, hidden: np.ndarray) -> np.ndarray:
        return self._norm(hidden, self.weights.final_norm, self.weights.norm_eps, self.weights.final_norm_bias)

    def forward(self, token_ids: np.ndarray, cache: RWKVCache | None = None) -> tuple[np.ndarray, RWKVCache]:
        return advance_numpy(self, token_ids, cache or self._new_cache(), all_logits=True)

    def generate_iter(self, prompt_ids: np.ndarray, max_tokens: int = 16, temperature: float = 0.0,
                      eos_token_id: int | None = None, cache: RWKVCache | None = None,
                      cache_callback: Any | None = None, **_: Any) -> Iterator[int]:
        # Normalized once per request: a checkpoint may declare several stop
        # ids (an instruct model's turn delimiter is often not its eos_token),
        # and every engine must agree on what stopping means.
        stops = stop_token_set(eos_token_id)
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        finish_cache = cache is not None or cache_callback is not None
        logits, cache = advance_numpy(self, prompt_ids, cache or self._new_cache(), all_logits=False)
        for step in range(int(max_tokens)):
            if temperature <= 0:
                token = int(np.argmax(logits[-1]))
            else:
                values = logits[-1].astype(np.float64) / float(temperature)
                values -= values.max(); probs = np.exp(values); probs /= probs.sum()
                token = int(np.random.default_rng().choice(values.size, p=probs))
            yield token
            if token in stops or (not finish_cache and step + 1 == int(max_tokens)):
                break
            logits, cache = advance_numpy(self, [token], cache, all_logits=False)
        if cache_callback is not None:
            cache_callback(cache)

    def generate(self, prompt_ids: np.ndarray, max_tokens: int = 16, **kwargs: Any) -> list[int]:
        return list(self.generate_iter(prompt_ids, max_tokens=max_tokens, **kwargs))
