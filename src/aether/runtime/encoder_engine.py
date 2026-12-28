"""Portable NumPy execution for BERT-style encoder AEG artifacts.

The causal CPU engine cannot execute an encoder graph: encoder attention is
bidirectional, uses LayerNorm/GELU, and exposes pooled embeddings rather than
next-token logits.  This module is deliberately separate so a malformed
decoder artifact can never be interpreted as an encoder (or vice versa).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import numpy as np

from aether.runtime.normalization import layer_norm

__all__ = ["EncoderLayerWeights", "EncoderModelWeights", "EncoderExecutionEngine"]


@dataclass
class EncoderLayerWeights:
    q_proj: np.ndarray
    k_proj: np.ndarray
    v_proj: np.ndarray
    o_proj: np.ndarray
    attention_norm: np.ndarray
    intermediate_proj: np.ndarray
    output_proj: np.ndarray
    output_norm: np.ndarray
    q_bias: np.ndarray | None = None
    k_bias: np.ndarray | None = None
    v_bias: np.ndarray | None = None
    o_bias: np.ndarray | None = None
    intermediate_bias: np.ndarray | None = None
    output_bias: np.ndarray | None = None
    attention_norm_bias: np.ndarray | None = None
    output_norm_bias: np.ndarray | None = None


@dataclass
class EncoderModelWeights:
    embedding: np.ndarray
    position_embedding: np.ndarray
    token_type_embedding: np.ndarray | None
    embedding_norm: np.ndarray
    pooler: np.ndarray | None
    layers: list[EncoderLayerWeights]
    embedding_norm_bias: np.ndarray | None = None
    pooler_bias: np.ndarray | None = None
    norm_eps: float = 1e-12
    position_padding_idx: int | None = None
    gelu_approximate: bool = False
    embedding_projection: np.ndarray | None = None
    embedding_projection_bias: np.ndarray | None = None
    # The order of division and matmul matters in floating point.
    scale_operand: Literal["scores", "query", "key"] = "scores"

    @property
    def hidden_size(self) -> int:
        if self.embedding_projection is not None:
            return int(self.embedding_projection.shape[0])
        return int(self.embedding.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.embedding.shape[0])

    def validate(self) -> None:
        if self.scale_operand not in {"scores", "query", "key"}:
            raise ValueError("invalid encoder attention scaling operand")
        if self.embedding.ndim != 2:
            raise ValueError("encoder embedding must be a 2-D matrix")
        width = self.embedding.shape[1]
        if self.embedding_projection is not None:
            if self.embedding_projection.ndim != 2 or self.embedding_projection.shape[1] != width:
                raise ValueError("invalid encoder embedding projection")
            if self.embedding_projection_bias is None or self.embedding_projection_bias.shape != (self.hidden_size,):
                raise ValueError("invalid encoder embedding projection bias")
        if self.position_embedding.ndim != 2 or self.position_embedding.shape[1] != width:
            raise ValueError("position embedding shape does not match encoder hidden size")
        if self.token_type_embedding is not None and (
            self.token_type_embedding.ndim != 2 or self.token_type_embedding.shape[1] != width
        ):
            raise ValueError("token-type embedding shape does not match encoder hidden size")
        if self.embedding_norm.size != width:
            raise ValueError("embedding LayerNorm size does not match encoder hidden size")
        if self.pooler is not None and self.pooler.shape != (self.hidden_size, self.hidden_size):
            raise ValueError("pooler matrix shape does not match encoder hidden size")
        if self.position_padding_idx is not None and not (
            isinstance(self.position_padding_idx, int)
            and 0 <= self.position_padding_idx < min(self.vocab_size, self.position_embedding.shape[0])
        ):
            raise ValueError("invalid encoder position padding index")
        for index, layer in enumerate(self.layers):
            for name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                value = getattr(layer, name)
                if value.ndim != 2 or value.shape[1] != self.hidden_size:
                    raise ValueError(f"encoder layer {index} {name} has invalid input shape")
            if layer.intermediate_proj.shape[1] != self.hidden_size:
                raise ValueError(f"encoder layer {index} intermediate projection has invalid shape")
            if layer.output_proj.shape[1] != layer.intermediate_proj.shape[0]:
                raise ValueError(f"encoder layer {index} FFN projections do not compose")


class EncoderExecutionEngine:
    """Execute a real BERT-style encoder using persisted AEG tensors."""

    name = "aeg_encoder_cpu"

    def __init__(self, weights: EncoderModelWeights, num_heads: int) -> None:
        if num_heads <= 0 or weights.hidden_size % num_heads:
            raise ValueError("encoder hidden size must be divisible by num_heads")
        self.weights = weights
        self.num_heads = int(num_heads)
        self.head_dim = weights.hidden_size // self.num_heads
        weights.validate()

    @staticmethod
    def _linear(x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
        result = x @ np.asarray(weight, dtype=np.float32).T
        if bias is not None:
            result += np.asarray(bias, dtype=np.float32)
        return result

    def _layer_norm(
        self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None
    ) -> np.ndarray:
        result = layer_norm(
            x, np.asarray(weight, dtype=np.float32), self.weights.norm_eps,
            None if bias is None else np.asarray(bias, dtype=np.float32),
        )
        return result.astype(np.float32, copy=False)

    # Match the decoder's FP32 score budget. The minimum tile is one
    # complete row across the batch and heads. Never split a softmax.
    _SCORE_TILE_ELEMENTS = 1 << 20

    def _attention(self, q: np.ndarray, k: np.ndarray, v: np.ndarray,
                   blocked: np.ndarray | None) -> np.ndarray:
        """Bound bidirectional scores while keeping the key reduction order."""
        batch, sequence, heads, dim = q.shape
        tile = max(1, self._SCORE_TILE_ELEMENTS // (batch * heads * sequence))
        # NumPy 2 preserves the precision of NumPy scalar operands. Keep
        # both the reduction and division in the FP32 execution contract.
        scale = np.float32(np.sqrt(dim))
        if self.weights.scale_operand == "query":
            q /= scale
        elif self.weights.scale_operand == "key":
            k /= scale
        attended = np.empty_like(q)
        for start in range(0, sequence, tile):
            rows = slice(start, start + tile)
            scores = np.einsum("bqhd,bkhd->bhqk", q[:, rows], k)
            if self.weights.scale_operand == "scores":
                scores /= scale
            # The public encoder zeros masked rows. A finite sentinel keeps
            # the softmax finite even on an entirely padded batch member.
            if blocked is not None:
                np.copyto(scores, np.finfo(scores.dtype).min, where=blocked)
            scores -= np.max(scores, axis=-1, keepdims=True)
            np.exp(scores, out=scores)
            scores /= np.maximum(scores.sum(axis=-1, keepdims=True), 1e-12)
            np.einsum("bhqk,bkhd->bqhd", scores, v, out=attended[:, rows])
            del scores
        return attended.reshape(batch, sequence, -1)

    def encode(
        self,
        input_ids: np.ndarray | list[list[int]] | list[int],
        attention_mask: np.ndarray | list[list[int]] | list[int] | None = None,
        token_type_ids: np.ndarray | list[list[int]] | list[int] | None = None,
    ) -> np.ndarray:
        ids = np.asarray(input_ids, dtype=np.int64)
        if ids.ndim == 1:
            ids = ids[None, :]
        if ids.ndim != 2 or not ids.size:
            raise ValueError("input_ids must be a non-empty [batch, sequence] array")
        if ids.min() < 0 or ids.max() >= self.weights.vocab_size:
            raise ValueError("input_ids contain a token outside the AEG vocabulary")
        batch, sequence = ids.shape
        mask = None if attention_mask is None else np.asarray(attention_mask, dtype=bool)
        if mask is not None and mask.shape != (batch, sequence):
            raise ValueError("attention_mask shape must match input_ids")
        blocked = None if mask is None else ~mask[:, None, None, :]
        table = self.weights.token_type_embedding
        if table is None:
            if token_type_ids is not None and (np.shape(token_type_ids) != ids.shape or np.any(token_type_ids)):
                raise ValueError("encoder without token types accepts only matching zero segment ids")
            segments = None
        elif token_type_ids is None:
            if not table.shape[0]:
                raise ValueError("token_type_ids contain an invalid segment id")
            segments = table[0]
        else:
            types = np.asarray(token_type_ids, dtype=np.int64)
            if types.shape != (batch, sequence):
                raise ValueError("token_type_ids shape must match input_ids")
            if types.min() < 0 or types.max() >= table.shape[0]:
                raise ValueError("token_type_ids contain an invalid segment id")
            segments = table[types]
        if sequence > self.weights.position_embedding.shape[0]:
            raise ValueError("sequence length exceeds the compiled position embedding table")

        pad = self.weights.position_padding_idx
        if pad is None:
            positions = self.weights.position_embedding[None, :sequence]
        else:
            nonpad = ids != pad
            indices = np.cumsum(nonpad, axis=1) * nonpad + pad
            if np.any(indices >= self.weights.position_embedding.shape[0]):
                raise ValueError("encoder position exceeds the compiled position table")
            positions = self.weights.position_embedding[indices]
        hidden = self.weights.embedding[ids]
        if segments is not None:
            hidden += segments
        del segments
        hidden += positions
        hidden = self._layer_norm(hidden, self.weights.embedding_norm, self.weights.embedding_norm_bias)
        if self.weights.embedding_projection is not None:
            hidden = self._linear(hidden, self.weights.embedding_projection, self.weights.embedding_projection_bias)
        for layer in self.weights.layers:
            q = self._linear(hidden, layer.q_proj, layer.q_bias).reshape(batch, sequence, self.num_heads, self.head_dim)
            k = self._linear(hidden, layer.k_proj, layer.k_bias).reshape(batch, sequence, self.num_heads, self.head_dim)
            v = self._linear(hidden, layer.v_proj, layer.v_bias).reshape(batch, sequence, self.num_heads, self.head_dim)
            # Only the V contraction needs a dense per-head key run. Moving
            # Q/K as well changes the score strides and softmax reduction.
            # Pay for this copy only when it fits in the removed score copy.
            if sequence > self.head_dim and self.num_heads > 1:
                v = np.ascontiguousarray(v.swapaxes(1, 2)).swapaxes(1, 2)
            attended = self._attention(q, k, v, blocked)
            del q, k, v
            attention_output = self._linear(attended, layer.o_proj, layer.o_bias)
            hidden = self._layer_norm(hidden + attention_output, layer.attention_norm, layer.attention_norm_bias)
            intermediate = self._linear(hidden, layer.intermediate_proj, layer.intermediate_bias)
            if self.weights.gelu_approximate:
                intermediate = 0.5 * intermediate * (
                    1.0 + np.tanh(np.sqrt(2.0 / np.pi) * (intermediate + 0.044715 * intermediate**3))
                )
            else:
                from .cpu_engine import _erf_gelu
                intermediate = _erf_gelu(intermediate)
            output = self._linear(intermediate, layer.output_proj, layer.output_bias)
            hidden = self._layer_norm(hidden + output, layer.output_norm, layer.output_norm_bias)
        return hidden if mask is None else hidden * mask[:, :, None]

    def pooled(self, input_ids: Any, attention_mask: Any = None, token_type_ids: Any = None) -> np.ndarray:
        if self.weights.pooler is None:
            raise ValueError("This encoder has no trained pooler. Use encode() for token representations.")
        sequence = self.encode(input_ids, attention_mask, token_type_ids)
        pooled = self._linear(sequence[:, 0, :], self.weights.pooler, self.weights.pooler_bias)
        return np.tanh(pooled).astype(np.float32, copy=False)

    def embed(self, input_ids: Any, attention_mask: Any = None, token_type_ids: Any = None) -> list[list[float]]:
        return self.pooled(input_ids, attention_mask, token_type_ids).tolist()
