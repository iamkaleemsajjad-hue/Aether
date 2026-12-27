"""Reference CPU execution for mixed attention/state-space decoders.

Jamba-style checkpoints are neither ordinary transformers nor pure Mamba
models: the block schedule is part of the model contract.  This module keeps
that schedule explicit and executes each block with the corresponding real
checkpoint tensors.  It deliberately reuses the audited transformer and
selective-scan primitives so the hybrid path has the same normalization,
RoPE, GQA, cache, and sampling semantics as the standalone engines.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterator

import numpy as np

from aether.runtime.cpu_engine import CPUExecutionEngine, ExpertWeights, KVCache, LayerWeights, ModelWeights
from aether.kernels.native_cpu import NativeCPUKernels
from aether.runtime.mamba_engine import MambaCache, MambaExecutionEngine, MambaLayerWeights, MambaModelWeights
from aether.runtime.stopping import stop_token_set


@dataclass
class ScanFeedForward:
    """Second residual on a scan block, without any attention weights."""

    norm: np.ndarray
    dense: ExpertWeights | None = None
    router: np.ndarray | None = None
    experts: list[ExpertWeights] | None = None
    num_activated_experts: int = 0


@dataclass
class HybridLayerWeights:
    kind: str
    transformer: LayerWeights | None = None
    mamba: MambaLayerWeights | None = None
    scan_ffn: ScanFeedForward | None = None


@dataclass
class HybridModelWeights:
    embedding: np.ndarray
    layers: list[HybridLayerWeights]
    final_norm: np.ndarray
    lm_head: np.ndarray
    position_embedding: np.ndarray | None = None
    embedding_norm: np.ndarray | None = None
    embedding_norm_bias: np.ndarray | None = None
    final_norm_bias: np.ndarray | None = None
    position_type: str = "RoPE"
    rope_theta: float = 10000.0
    #: The declared ``rope_scaling`` mapping, verbatim, and the two context lengths
    #: LongRoPE needs to read it.  A hybrid checkpoint carries these for the same
    #: reason a dense one does: without them the attention layers of a
    #: context-extended model rotate at the unscaled rate, which is not a crash but
    #: a quality loss that grows with the prompt.  Kept raw and parsed at use, so
    #: this dataclass stays free of the rotary vocabulary.
    rope_scaling: dict[str, Any] | None = None
    original_context_length: int | None = None
    context_length: int | None = None
    norm_eps: float = 1e-5
    norm_type: str = "RMSNorm"
    ffn_type: str = "SwiGLU"
    moe_renormalize_topk: bool = True

    @property
    def hidden_size(self) -> int:
        return int(self.embedding.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.embedding.shape[0])


@dataclass
class HybridCache:
    kv: KVCache
    ssm: MambaCache
    length: int = 0
    last_logits: np.ndarray | None = None
    last_hidden: np.ndarray | None = None

    def clone(self) -> "HybridCache":
        return HybridCache(
            kv=self.kv.clone(),
            ssm=self.ssm.clone(),
            length=self.length,
            last_logits=None if self.last_logits is None else self.last_logits.copy(),
            last_hidden=None if self.last_hidden is None else self.last_hidden.copy(),
        )


class HybridExecutionEngine:
    """Execute a capability-described attention/SSM layer schedule on CPU."""

    def __init__(
        self,
        weights: HybridModelWeights,
        *,
        layer_types: list[str],
        num_heads: int,
        num_kv_heads: int,
        state_size: int,
        inner_size: int,
        dt_rank: int,
        conv_kernel: int,
        kernels: NativeCPUKernels | None = None,
    ) -> None:
        if len(layer_types) != len(weights.layers):
            raise ValueError("hybrid layer schedule length does not match the weight list")
        normalized = [str(value).lower() for value in layer_types]
        if any(value not in {"attention", "ssm"} for value in normalized):
            raise ValueError("hybrid layer schedule entries must be 'attention' or 'ssm'")
        if not any(value == "attention" for value in normalized):
            raise ValueError("hybrid execution requires at least one attention layer")
        if not any(value == "ssm" for value in normalized):
            raise ValueError("hybrid execution requires at least one SSM layer")
        self.weights = weights
        self.layer_types = normalized
        self.num_heads = int(num_heads)
        self.num_kv_heads = int(num_kv_heads)

        # Helpers index real weights densely. Caches retain global schedule
        # indices so an existing hybrid cache can still be handed off unchanged.
        transformer_layers: list[LayerWeights] = []
        mamba_layers: list[MambaLayerWeights] = []
        self._weight_indices: list[int] = []
        for index, (kind, layer) in enumerate(zip(normalized, weights.layers, strict=True)):
            if kind == "attention":
                if layer.transformer is None:
                    raise ValueError(f"hybrid attention layer {index} has no transformer weights")
                self._weight_indices.append(len(transformer_layers))
                transformer_layers.append(layer.transformer)
            else:
                if layer.mamba is None:
                    raise ValueError(f"hybrid SSM layer {index} has no recurrent weights")
                self._weight_indices.append(len(mamba_layers))
                mamba_layers.append(layer.mamba)
        transformer_model = ModelWeights(
            embedding=weights.embedding,
            layers=transformer_layers,
            final_norm=weights.final_norm,
            lm_head=weights.lm_head,
            position_embedding=weights.position_embedding,
            embedding_norm=weights.embedding_norm,
            embedding_norm_bias=weights.embedding_norm_bias,
            final_norm_bias=weights.final_norm_bias,
            position_type=weights.position_type,
            rope_theta=weights.rope_theta,
            # The rotary transform is part of the attention contract, so it travels
            # with the transformer half of the schedule.  Omitting it here was the
            # whole of the defect: the audited engine implements all five schemes,
            # and this constructor simply never told it there was one.
            rope_scaling=weights.rope_scaling,
            original_context_length=weights.original_context_length,
            context_length=weights.context_length,
            norm_eps=weights.norm_eps,
            norm_type=weights.norm_type,
            ffn_type=weights.ffn_type,
            moe_renormalize_topk=weights.moe_renormalize_topk,
        )
        self._transformer = CPUExecutionEngine(
            transformer_model,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            kernels=kernels,
        )

        self._mamba = MambaExecutionEngine(
            MambaModelWeights(
                embedding=weights.embedding,
                layers=mamba_layers,
                final_norm=weights.final_norm,
                lm_head=weights.lm_head,
                norm_eps=weights.norm_eps,
                norm_type=weights.norm_type,
            ),
            state_size=state_size,
            inner_size=inner_size,
            dt_rank=dt_rank,
            conv_kernel=conv_kernel,
        )
        self.num_layers = len(weights.layers)
        self.sparse_attention_plan = None
        self.semantic_kv_plan = None
        self.cross_layer_kv_plan = None

    def _new_cache(self) -> HybridCache:
        return HybridCache(
            kv=KVCache(num_layers=self.num_layers),
            ssm=self._mamba._new_cache(layer_count=self.num_layers),
        )

    def _attention_step(self, hidden: np.ndarray, index: int, cache: HybridCache, past: int) -> np.ndarray:
        weight_index = self._weight_indices[index]
        layer = self.weights.layers[index].transformer
        if layer is None:
            raise ValueError(f"hybrid attention layer {index} has no transformer weights")
        normed = self._transformer._norm(hidden, layer.attention_norm, layer.attention_norm_bias)
        head_dim = self._transformer.head_dim
        q = self._transformer._linear(normed, layer.q_proj, (weight_index, "q_proj"), layer.q_proj_bias)
        q = q.reshape(1, self.num_heads, head_dim)
        if layer.q_norm is not None:
            q = self._transformer.kernels.rmsnorm(q, layer.q_norm, self.weights.norm_eps)
        uses_rope = str(self.weights.position_type or "RoPE").lower() in {
            "rope", "rotary", "rotary_embedding"
        }
        if uses_rope:
            self._transformer._ensure_rope_capacity(past + 1)
            q = self._transformer.kernels.rope(q, self._transformer._cos, self._transformer._sin, position_offset=past)
        k = self._transformer._linear(normed, layer.k_proj, (weight_index, "k_proj"), layer.k_proj_bias)
        v = self._transformer._linear(normed, layer.v_proj, (weight_index, "v_proj"), layer.v_proj_bias)
        k = k.reshape(1, self.num_kv_heads, head_dim)
        v = v.reshape(1, self.num_kv_heads, head_dim)
        if layer.k_norm is not None:
            k = self._transformer.kernels.rmsnorm(k, layer.k_norm, self.weights.norm_eps)
        if uses_rope:
            k = self._transformer.kernels.rope(k, self._transformer._cos, self._transformer._sin, position_offset=past)
        keys, values, positions = cache.kv.append(
            index, k, v, positions=np.asarray([past], dtype=np.int64), update_length=False
        )
        context = self._transformer._attention(
            q, keys, values, causal_offset=past,
            key_positions=positions, query_positions=np.asarray([past], dtype=np.int64),
        )
        output = self._transformer._linear(
            context.reshape(1, self.num_heads * head_dim), layer.o_proj, (weight_index, "o_proj"), layer.o_proj_bias
        )
        hidden = hidden + output
        ffn_norm = self._transformer._norm(hidden, layer.ffn_norm, layer.ffn_norm_bias)
        if layer.experts:
            return hidden + self._transformer._moe_ffn(ffn_norm, layer)
        if layer.gate_proj is None or layer.down_proj is None:
            raise ValueError(f"hybrid attention layer {index} has incomplete FFN weights")
        gate = self._transformer._linear(ffn_norm, layer.gate_proj, (weight_index, "gate_proj"), layer.gate_proj_bias)
        up = (
            self._transformer._linear(ffn_norm, layer.up_proj, (weight_index, "up_proj"), layer.up_proj_bias)
            if layer.up_proj is not None else None
        )
        return hidden + self._transformer._linear(
            self._transformer._ffn_activation(gate, up),
            layer.down_proj, (weight_index, "down_proj"), layer.down_proj_bias,
        )

    def _scan_feed_forward(self, hidden: np.ndarray, ffn: ScanFeedForward) -> np.ndarray:
        executor = self._transformer
        x = executor._norm(hidden, ffn.norm)
        if ffn.experts:
            return hidden + executor._moe_ffn(x, ffn)
        if ffn.dense is None:
            raise ValueError("missing hybrid feed-forward weights")
        gate = executor._linear(x, ffn.dense.gate_proj)
        up = executor._linear(x, ffn.dense.up_proj)
        return hidden + executor._linear(executor._ffn_activation(gate, up), ffn.dense.down_proj)

    def forward(self, token_ids: np.ndarray, cache: HybridCache | None = None, *,
                last_only: bool = False) -> tuple[np.ndarray, HybridCache]:
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            raise ValueError("forward() requires at least one token")
        if int(ids.min()) < 0 or int(ids.max()) >= self.weights.vocab_size:
            raise ValueError("token id is outside the compiled vocabulary")
        cache = cache or self._new_cache()
        # Reject the entire chunk before advancing either part of the cache.
        if self.weights.position_embedding is not None:
            end = cache.length + ids.size
            capacity = self.weights.position_embedding.shape[0]
            if end > capacity:
                raise ValueError(
                    f"sequence end {end} exceeds learned position embedding capacity {capacity}"
                )
        outputs: list[np.ndarray] = []
        for offset, token in enumerate(ids):
            past = cache.length
            hidden = self.weights.embedding[int(token)].astype(np.float32, copy=False)[None, :]
            if self.weights.embedding_norm is not None:
                hidden = self._transformer._norm(hidden, self.weights.embedding_norm, self.weights.embedding_norm_bias)
            if self.weights.position_embedding is not None:
                hidden = hidden + self.weights.position_embedding[past:past + 1]
            for index, layer_type in enumerate(self.layer_types):
                if layer_type == "ssm":
                    hidden = self._mamba._step(
                        hidden, index, cache.ssm, weight_index=self._weight_indices[index]
                    )
                    scan_ffn = self.weights.layers[index].scan_ffn
                    if scan_ffn is not None:
                        hidden = self._scan_feed_forward(hidden, scan_ffn)
                else:
                    hidden = self._attention_step(hidden, index, cache, past)
            cache.kv.advance(1)
            cache.ssm.length += 1
            cache.length += 1
            if last_only and offset + 1 < ids.size:
                continue
            hidden = self._transformer._norm(hidden, self.weights.final_norm, self.weights.final_norm_bias)
            logits = self._transformer._linear(hidden, self.weights.lm_head)
            outputs.append(logits[0])
            cache.last_hidden = hidden[0].copy()
            cache.last_logits = logits[0].copy()
        return np.stack(outputs, axis=0), cache

    @staticmethod
    def _sample(logits: np.ndarray, temperature: float, top_k: int, top_p: float, rng: np.random.Generator) -> int:
        if not 0.0 < top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if temperature <= 0.0:
            return int(np.argmax(logits))
        values = np.asarray(logits, dtype=np.float64) / float(temperature)
        if top_k > 0:
            k = min(int(top_k), values.size)
            values[values < np.partition(values, -k)[-k]] = -np.inf
        values -= np.max(values)
        probabilities = np.exp(values)
        probabilities /= np.maximum(probabilities.sum(), 1e-12)
        if top_p < 1.0:
            order = np.argsort(probabilities)[::-1]
            cumulative = np.cumsum(probabilities[order])
            keep = cumulative <= top_p
            keep[max(0, int(np.searchsorted(cumulative, top_p)))] = True
            mask = np.zeros(values.size, dtype=bool)
            mask[order[keep]] = True
            probabilities[~mask] = 0.0
            probabilities /= np.maximum(probabilities.sum(), 1e-12)
        return int(rng.choice(probabilities.size, p=probabilities))

    def generate_iter(
        self, prompt_ids: np.ndarray, max_tokens: int = 16, temperature: float = 0.0,
        top_k: int = 0, top_p: float = 1.0, eos_token_id: int | None = None,
        seed: int | None = None, cache: HybridCache | None = None,
        cache_callback: Any | None = None, **_: Any,
    ) -> Iterator[int]:
        # Normalized once per request: a checkpoint may declare several stop
        # ids (an instruct model's turn delimiter is often not its eos_token),
        # and every engine must agree on what stopping means.
        stops = stop_token_set(eos_token_id)
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        prompt = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        finish_cache = cache is not None or cache_callback is not None
        if prompt.size:
            logits, cache = self.forward(prompt, cache, last_only=True)
            next_logits = logits[-1]
        elif cache is not None and cache.last_logits is not None:
            next_logits = cache.last_logits
        else:
            raise ValueError("generation requires prompt ids or a populated cache")
        rng = np.random.default_rng(seed)
        for step in range(int(max_tokens)):
            token = self._sample(next_logits, temperature, top_k, top_p, rng)
            yield token
            if token in stops or (not finish_cache and step + 1 == int(max_tokens)):
                break
            _, cache = self.forward(np.asarray([token], dtype=np.int64), cache)
            next_logits = cache.last_logits
        if cache_callback is not None and cache is not None:
            cache_callback(cache)

    def generate(self, prompt_ids: np.ndarray, max_tokens: int = 16, **kwargs: Any) -> list[int]:
        return list(self.generate_iter(prompt_ids, max_tokens=max_tokens, **kwargs))

    def generate_with_cache(
        self, prompt_ids: np.ndarray, max_tokens: int = 16,
        cache: HybridCache | None = None, **kwargs: Any,
    ) -> tuple[list[int], HybridCache]:
        holder: list[HybridCache | None] = [cache]
        result = list(self.generate_iter(
            prompt_ids, max_tokens=max_tokens, cache=cache,
            cache_callback=lambda value: holder.__setitem__(0, value), **kwargs,
        ))
        if holder[0] is None:
            raise RuntimeError("generation completed without a hybrid cache")
        return result, holder[0]

