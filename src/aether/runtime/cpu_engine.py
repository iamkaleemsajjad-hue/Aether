"""
Reference CPU execution engine for compiled AEG models.

Runs a real transformer forward pass on numpy arrays, dispatching the hot
primitives to the natively compiled kernels in
:mod:`aether.kernels.native_cpu` when a host compiler is available.

This is a *reference* engine: correctness and portability come first, and it
exists so a compiled ``.aeg`` artifact can actually produce logits on any machine
without a GPU. It implements the standard decoder-only stack used by Llama, Qwen
and Mistral:

    embed -> [RMSNorm -> GQA attention -> residual
              -> RMSNorm -> SwiGLU FFN -> residual] x L
          -> RMSNorm -> LM head

Grouped-query attention, RoPE, and an incremental KV cache are supported, so
decode reuses past projections. Dense attention still reads the visible history.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import Any

import numpy as np

from aether.kernels.native_cpu import NativeCPUKernels, get_native_kernels
from aether.runtime.normalization import layer_norm
from aether.runtime.positional import alibi_slopes
from aether.utils.logging import get_logger
from aether.runtime.routing import routed_inputs
from aether.runtime.sampling import _grammar_mask
from aether.runtime.stopping import stop_token_set

logger = get_logger(__name__)

__all__ = [
    "ExpertWeights", "LayerWeights", "ModelWeights", "KVCache",
    "CPUExecutionEngine",
]


# NumPy's optimized two-input einsum changed its reduction order. Preserve
# the implementation used by the original optimize=True path on each series.
# Unknown versions retain that path until their rounding has been checked.
_NUMPY_SERIES = np.lib.NumpyVersion(np.__version__)
_GROUPED_BMM = (2, 4) <= (_NUMPY_SERIES.major, _NUMPY_SERIES.minor) <= (2, 5)
_GROUPED_PLAIN = (_NUMPY_SERIES.major, _NUMPY_SERIES.minor) < (2, 3)
_QUANT_PRECISIONS = frozenset({"int8", "fp8", "fp8_e4m3", "nf4", "int4", "w4a16", "w8a16"})


def _grouped_decode(left: np.ndarray, cache: np.ndarray, *, context: bool) -> np.ndarray:
    """Compute grouped QK or PV without expanding or replanning KV heads."""
    if _GROUPED_BMM:
        # NumPy contracts the second operand first. Preserve that order
        # (and the transpose of the output) even for a single KV head.
        matrix = cache.transpose(1, 2, 0) if context else cache.transpose(1, 0, 2)
        return np.matmul(matrix, left.swapaxes(1, 2)).swapaxes(1, 2)
    equation = "hrt,thd->hrd" if context else "hrd,thd->hrt"
    return np.einsum(equation, left, cache, optimize=not _GROUPED_PLAIN)


def _erf(x: np.ndarray) -> np.ndarray:
    """Vectorized error function for the exact GELU form.

    Abramowitz & Stegun 7.1.26, whose maximum absolute error is 1.5e-7 — below
    float32 resolution for the activation magnitudes involved.  NumPy has no
    ``erf`` and SciPy is not a runtime dependency, so the series is evaluated
    directly rather than pulling in an optional package on the hot path.
    """
    arr = np.asarray(x, dtype=np.float32)
    sign = np.sign(arr)
    absolute = np.abs(arr)
    t = 1.0 / (1.0 + np.float32(0.3275911) * absolute)
    poly = t * (
        np.float32(0.254829592)
        + t * (
            np.float32(-0.284496736)
            + t * (
                np.float32(1.421413741)
                + t * (np.float32(-1.453152027) + t * np.float32(1.061405429))
            )
        )
    )
    return (sign * (1.0 - poly * np.exp(-absolute * absolute))).astype(np.float32)


def _erf_gelu(x: np.ndarray) -> np.ndarray:
    """Apply the existing erf polynomial in bounded, independent FP32 tiles.

    The operation order within an element is unchanged. Retain the original
    expression for small inputs, strided views and non-FP32 callers.
    """
    divisor = np.float32(np.sqrt(2.0))
    tile = 16_384
    if x.size < 4 * tile or x.dtype != np.float32 or not x.flags.c_contiguous:
        return 0.5 * x * (1.0 + _erf(x / divisor))
    flat = x.reshape(-1)
    result = np.empty_like(flat)
    for start in range(0, flat.size, tile):
        part = flat[start:start + tile]
        result[start:start + tile] = 0.5 * part * (1.0 + _erf(part / divisor))
    return result.reshape(x.shape)


@dataclass
class ExpertWeights:
    """One routed expert's SwiGLU projections.

    Matrices use the same ``(out_features, in_features)`` orientation as the
    dense transformer projections.  This is the executable representation of
    the top-k MoE contract described by Switch/Mixtral-style models.
    """

    gate_proj: np.ndarray
    up_proj: np.ndarray
    down_proj: np.ndarray
    gate_proj_bias: np.ndarray | None = None
    up_proj_bias: np.ndarray | None = None
    down_proj_bias: np.ndarray | None = None

    def validate(self, layer_index: int, expert_index: int, hidden_size: int) -> None:
        if self.gate_proj.ndim != 2 or self.gate_proj.shape[1] != hidden_size:
            raise ValueError(
                f"layer {layer_index} expert {expert_index}: invalid gate projection"
            )
        if self.up_proj.shape != self.gate_proj.shape:
            raise ValueError(
                f"layer {layer_index} expert {expert_index}: gate/up shapes differ"
            )
        if self.down_proj.ndim != 2 or self.down_proj.shape[1] != self.gate_proj.shape[0]:
            raise ValueError(
                f"layer {layer_index} expert {expert_index}: invalid down projection"
            )


@dataclass
class LayerWeights:
    """Weight matrices for one transformer layer.

    All projections are stored in ``(out_features, in_features)`` orientation,
    matching the HuggingFace checkpoint convention.
    """

    attention_norm: np.ndarray
    q_proj: np.ndarray
    k_proj: np.ndarray
    v_proj: np.ndarray
    o_proj: np.ndarray
    ffn_norm: np.ndarray
    gate_proj: np.ndarray | None
    up_proj: np.ndarray | None
    down_proj: np.ndarray | None
    attention_norm_bias: np.ndarray | None = None
    ffn_norm_bias: np.ndarray | None = None
    q_proj_bias: np.ndarray | None = None
    k_proj_bias: np.ndarray | None = None
    v_proj_bias: np.ndarray | None = None
    o_proj_bias: np.ndarray | None = None
    gate_proj_bias: np.ndarray | None = None
    up_proj_bias: np.ndarray | None = None
    down_proj_bias: np.ndarray | None = None
    q_norm: np.ndarray | None = None
    k_norm: np.ndarray | None = None
    #: Output normalization for the attention sublayer.  Populated only by
    #: ``sandwich``-normalized architectures (Gemma-2/3, EXAONE-4), which
    #: normalize both the input and the output of every sublayer.
    post_attention_norm: np.ndarray | None = None
    post_attention_norm_bias: np.ndarray | None = None
    #: Output normalization for the feed-forward sublayer (``sandwich`` only).
    post_ffn_norm: np.ndarray | None = None
    post_ffn_norm_bias: np.ndarray | None = None
    router: np.ndarray | None = None
    experts: list[ExpertWeights] = field(default_factory=list)
    num_activated_experts: int = 1
    #: Per-projection quantization metadata: maps projection name
    #: (e.g. ``"q_proj"``) to a tuple of ``(precision, scales, zeros)``.
    #: Applies only when the corresponding projection array holds encoded
    #: values. When present,
    #: :meth:`~CPUExecutionEngine._linear` uses the stored precision/scales to
    #: dispatch to :class:`~aether.kernels.quantized_linear.QuantizedLinear`
    #: without the caller needing to specify precision explicitly.
    quant_meta: "dict[str, tuple[str, Any, Any]] | None" = None
    #: Original AEG storage format/scales/zeroes for already decoded projection
    #: matrices. This is provenance, not an instruction to decode them again.
    #: The artifact retains the complete codec/block layout; execution tensors
    #: are materialized once by the loader and use ordinary CPU SGEMM.
    storage_quant_meta: "dict[str, tuple[str, Any, Any]] | None" = None

    def validate(self, layer_index: int, hidden_size: int) -> None:
        """Check that the projections compose into a valid layer."""
        if self.q_proj.shape[1] != hidden_size:
            msg = (
                f"layer {layer_index}: q_proj expects input {self.q_proj.shape[1]}, "
                f"but hidden_size is {hidden_size}"
            )
            raise ValueError(msg)
        if self.k_proj.shape != self.v_proj.shape:
            msg = (
                f"layer {layer_index}: k_proj {self.k_proj.shape} and "
                f"v_proj {self.v_proj.shape} must match"
            )
            raise ValueError(msg)
        if self.experts:
            if self.router is None or self.router.ndim != 2 or self.router.shape[1] != hidden_size:
                raise ValueError(f"layer {layer_index}: MoE router must have shape (experts, hidden)")
            if not 0 < self.num_activated_experts <= len(self.experts):
                raise ValueError(f"layer {layer_index}: invalid MoE top-k")
            for expert_index, expert in enumerate(self.experts):
                expert.validate(layer_index, expert_index, hidden_size)
            return
        if self.gate_proj is None or self.down_proj is None:
            raise ValueError(f"layer {layer_index}: dense FFN projections are incomplete")
        if self.up_proj is not None and self.gate_proj.shape != self.up_proj.shape:
            msg = (
                f"layer {layer_index}: gate_proj {self.gate_proj.shape} and "
                f"up_proj {self.up_proj.shape} must match"
            )
            raise ValueError(msg)
        if self.q_norm is not None and self.q_norm.ndim != 1:
            raise ValueError(f"layer {layer_index}: q_norm must be a vector")
        if self.k_norm is not None and self.k_norm.ndim != 1:
            raise ValueError(f"layer {layer_index}: k_norm must be a vector")


@dataclass
class ModelWeights:
    """All tensors needed to run a decoder-only transformer."""

    embedding: np.ndarray
    layers: list[LayerWeights]
    final_norm: np.ndarray
    lm_head: np.ndarray
    position_embedding: np.ndarray | None = None
    embedding_norm: np.ndarray | None = None
    embedding_norm_bias: np.ndarray | None = None
    final_norm_bias: np.ndarray | None = None
    position_type: str = "RoPE"
    #: RoPE base frequency.
    rope_theta: float = 10000.0
    #: RMSNorm epsilon.
    norm_eps: float = 1e-5
    #: Decoder normalization family.
    norm_type: str = "RMSNorm"
    #: FFN activation family.
    ffn_type: str = "SwiGLU"
    #: Whether attention and FFN branches share one pre-norm input.
    parallel_residual: bool = False
    attention_layers: list[str] | None = None
    attention_window: int | None = None

    # ── Execution numerics (see aether.core.types.ModelArchitecture) ────────
    # These carry the source architecture's scalar constants and structural
    # placements.  Defaults reproduce the standard Llama-style block, so an
    # older artifact keeps its previous behaviour.
    #: Explicit softmax scale; ``None`` means ``1/sqrt(head_dim)``.
    attention_scale: float | None = None
    #: Divide attention scores additionally by ``layer_index + 1``.
    attention_scale_by_layer_index: bool = False
    #: Multiplier applied to the token embedding output.
    embedding_scale: float | None = None
    #: Multiplier applied to each sublayer output before the residual add.
    residual_scale: float | None = None
    #: Multiplier applied to the final logits.
    logit_scale: float | None = None
    #: ``cap * tanh(scores / cap)`` applied to attention logits.
    attn_logit_softcap: float | None = None
    #: ``cap * tanh(logits / cap)`` applied to output logits.
    final_logit_softcap: float | None = None
    #: RMSNorm scales by ``(1 + weight)`` instead of ``weight``.
    norm_offset_one: bool = False
    #: Number of leading head channels RoPE rotates; ``None`` rotates all.
    rope_partial_dim: int | None = None
    #: Pair adjacent channels (GPT-J) instead of the two halves.
    rope_interleaved: bool = False
    #: Separate RoPE base used by sliding-window layers.
    rope_local_theta: float | None = None
    #: The model's declared ``rope_scaling`` mapping, verbatim.  Kept as the raw
    #: mapping rather than a parsed object so the AEG contract stays JSON, and so a
    #: scheme added later needs no format change.  ``None`` means the standard
    #: unscaled frequencies.  See :mod:`aether.runtime.rope_scaling`.
    rope_scaling: dict[str, Any] | None = None
    #: Context length the checkpoint was *pretrained* at, when it differs from
    #: ``context_length``.  A top-level config field for the Phi family, and
    #: LongRoPE needs it both to choose its factor table and to set its attention
    #: temperature.
    original_context_length: int | None = None
    #: ``pre`` | ``post`` | ``sandwich`` block normalization placement.
    norm_placement: str = "pre"
    #: ``head`` | ``full`` scope of the Q/K normalization weights.
    qk_norm_scope: str = "head"
    #: Layer indices that apply no positional rotation at all.
    no_rope_layers: list[int] | None = None
    #: Whether a GELU activation uses the tanh approximation.
    gelu_approximate: bool = True
    #: Whether routed-MoE top-k weights are renormalized to sum to one.
    moe_renormalize_topk: bool = True
    #: Declared maximum sequence length, used to bound position-indexed tables.
    context_length: int | None = None
    clip_qkv: float | None = None

    @property
    def hidden_size(self) -> int:
        return int(self.embedding.shape[1])

    @property
    def vocab_size(self) -> int:
        return int(self.embedding.shape[0])

    @property
    def num_layers(self) -> int:
        return len(self.layers)

    def validate(self) -> None:
        """Verify the weights are mutually consistent before execution."""
        if self.embedding.ndim != 2:
            msg = f"embedding must be 2-D (vocab, hidden), got shape {self.embedding.shape}"
            raise ValueError(msg)
        if self.lm_head.shape[1] != self.hidden_size:
            msg = (
                f"lm_head input dim {self.lm_head.shape[1]} does not match "
                f"hidden_size {self.hidden_size}"
            )
            raise ValueError(msg)
        if self.final_norm.size != self.hidden_size:
            msg = (
                f"final_norm has {self.final_norm.size} elements, "
                f"expected hidden_size {self.hidden_size}"
            )
            raise ValueError(msg)
        if self.position_embedding is not None and (
            self.position_embedding.ndim != 2
            or self.position_embedding.shape[1] != self.hidden_size
        ):
            raise ValueError(
                "position_embedding must have shape (context_length, hidden_size)"
            )
        if self.embedding_norm is not None and self.embedding_norm.size != self.hidden_size:
            raise ValueError("embedding_norm must have hidden_size elements")
        if self.embedding_norm_bias is not None and self.embedding_norm_bias.size != self.hidden_size:
            raise ValueError("embedding_norm_bias must have hidden_size elements")
        if self.final_norm_bias is not None and self.final_norm_bias.size != self.hidden_size:
            raise ValueError(
                f"final_norm_bias has {self.final_norm_bias.size} elements, "
                f"expected hidden_size {self.hidden_size}"
            )
        for index, layer in enumerate(self.layers):
            layer.validate(index, self.hidden_size)


@dataclass
class KVCache:
    """Incremental key/value cache for one model.

    Stores per-layer keys and values as ``(seq, kv_heads, head_dim)`` and grows by
    appending. Without this, each decode step would recompute the whole prefix.
    """

    num_layers: int
    keys: list[np.ndarray | None] = field(default_factory=list)
    values: list[np.ndarray | None] = field(default_factory=list)
    positions: list[np.ndarray | None] = field(default_factory=list)
    #: Logical (uncompressed) sequence length.  Stored KV rows may be fewer
    #: when a verified semantic-KV plan is active, but RoPE and causal masks
    #: must continue to use the original token positions.
    logical_length: int = 0
    #: Logits for the final cached position.  This allows a session to append
    #: an empty suffix without recomputing the entire prefix.
    last_logits: np.ndarray | None = None
    #: Final normalized hidden state for an optional MTP drafter.
    last_hidden: np.ndarray | None = None
    #: Allocated capacity and logical row count are tracked separately so
    #: decode does not concatenate the complete KV history every token.
    stored_lengths: list[int] = field(default_factory=list)
    reserve_length: int = 0
    # Transient execution policy. Dataclass fields form the v1 wire format,
    # so this default must stay outside the serialized cache state. Only a
    # private, non-resumable generator overrides it on its own instance.
    _retain_outputs = True

    def __post_init__(self) -> None:
        if not self.keys:
            self.keys = [None] * self.num_layers
            self.values = [None] * self.num_layers
        if not self.positions:
            self.positions = [None] * self.num_layers
        if not self.stored_lengths:
            self.stored_lengths = [0] * self.num_layers
        elif len(self.stored_lengths) != self.num_layers:
            raise ValueError("stored_lengths must match num_layers")

    @property
    def length(self) -> int:
        """Logical number of cached positions, including compressed tokens."""
        return self.logical_length

    @property
    def stored_length(self) -> int:
        """Number of physically stored KV rows in the first layer."""
        return self.stored_lengths[0] if self.stored_lengths else 0

    def reserve(self, length: int) -> None:
        """Request a future capacity without changing the logical cache."""
        if length < 0:
            raise ValueError("cache reserve length must be non-negative")
        self.reserve_length = max(self.reserve_length, int(length))

    def layer_view(self, layer: int) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Return valid KV rows, excluding geometric spare capacity."""
        key = self.keys[layer]
        value = self.values[layer]
        positions = self.positions[layer]
        if key is None or value is None or positions is None:
            return None, None, None
        length = self.stored_lengths[layer]
        return key[:length], value[:length], positions[:length]

    def append(
        self,
        layer: int,
        key: np.ndarray,
        value: np.ndarray,
        positions: np.ndarray | None = None,
        *,
        update_length: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Append this step's key/value and return values plus token positions.

        ``update_length=False`` is used by the transformer, which appends one
        layer at a time and advances the shared logical length only after all
        layers have completed.  This prevents a compressed cache from treating
        each layer as additional sequence tokens.
        """
        key = np.ascontiguousarray(key, dtype=np.float32)
        value = np.ascontiguousarray(value, dtype=np.float32)
        if key.shape[0] != value.shape[0]:
            raise ValueError("KV key/value sequence lengths must match")
        if positions is None:
            start = self.logical_length
            positions = np.arange(start, start + key.shape[0], dtype=np.int64)
        else:
            positions = np.ascontiguousarray(positions, dtype=np.int64).reshape(-1)
            if positions.size != key.shape[0]:
                raise ValueError("KV position count must match key/value sequence length")
        current = self.stored_lengths[layer]
        required = current + key.shape[0]
        if self.keys[layer] is None:
            capacity = max(required, self.reserve_length)
            self.keys[layer] = np.empty((capacity, *key.shape[1:]), dtype=np.float32)
            self.values[layer] = np.empty((capacity, *value.shape[1:]), dtype=np.float32)
            self.positions[layer] = np.empty(capacity, dtype=np.int64)
        elif required > self.keys[layer].shape[0]:
            capacity = max(required, max(1, self.keys[layer].shape[0] * 2))
            old_key, old_value, old_positions = self.layer_view(layer)
            if old_key is None or old_value is None or old_positions is None:
                raise ValueError("KV cache has incomplete layer state")
            new_key = np.empty((capacity, *key.shape[1:]), dtype=np.float32)
            new_value = np.empty((capacity, *value.shape[1:]), dtype=np.float32)
            new_positions = np.empty(capacity, dtype=np.int64)
            new_key[:current] = old_key
            new_value[:current] = old_value
            new_positions[:current] = old_positions
            self.keys[layer], self.values[layer], self.positions[layer] = (
                new_key, new_value, new_positions
            )
        if self.keys[layer] is None or self.values[layer] is None or self.positions[layer] is None:
            raise ValueError("KV cache allocation failed")
        self.keys[layer][current:required] = key
        self.values[layer][current:required] = value
        self.positions[layer][current:required] = positions
        self.stored_lengths[layer] = required
        if update_length:
            self.logical_length = max(
                self.logical_length,
                int(positions[-1]) + 1 if positions.size else self.logical_length,
            )
        stored_positions = self.positions[layer]
        if stored_positions is None:
            raise ValueError("KV cache append did not produce token positions")
        stored_key, stored_value, stored_positions = self.layer_view(layer)
        if stored_key is None or stored_value is None or stored_positions is None:
            raise ValueError("KV cache append did not produce stored positions")
        return stored_key, stored_value, stored_positions

    def replace_layer(
        self,
        layer: int,
        key: np.ndarray,
        value: np.ndarray,
        positions: np.ndarray,
    ) -> None:
        """Replace one layer with a validated compressed KV representation."""
        key = np.ascontiguousarray(key, dtype=np.float32)
        value = np.ascontiguousarray(value, dtype=np.float32)
        positions = np.ascontiguousarray(positions, dtype=np.int64).reshape(-1)
        if key.shape[0] != value.shape[0] or key.shape[0] != positions.size:
            raise ValueError("compressed KV rows and positions must have matching lengths")
        if positions.size and np.any(np.diff(positions) <= 0):
            raise ValueError("compressed KV positions must remain strictly increasing")
        self.keys[layer] = key
        self.values[layer] = value
        self.positions[layer] = positions
        self.stored_lengths[layer] = int(positions.size)

    def advance(self, token_count: int) -> None:
        """Advance the shared logical sequence length after a forward pass."""
        if token_count < 0:
            raise ValueError("token_count must be non-negative")
        self.logical_length += int(token_count)

    def clone(self) -> "KVCache":
        """Copy cache state so multiple requests can safely diverge from a prefix."""
        def copy_rows(arrays: list[np.ndarray | None]) -> list[np.ndarray | None]:
            # A compressed layer can have fewer physical rows than logical positions.
            return [
                None if value is None else value[:count].copy()
                for value, count in zip(arrays, self.stored_lengths, strict=True)
            ]

        return KVCache(
            num_layers=self.num_layers,
            keys=copy_rows(self.keys),
            values=copy_rows(self.values),
            positions=copy_rows(self.positions),
            logical_length=self.logical_length,
            last_logits=None if self.last_logits is None else self.last_logits.copy(),
            last_hidden=None if self.last_hidden is None else self.last_hidden.copy(),
            stored_lengths=list(self.stored_lengths),
            reserve_length=self.reserve_length,
        )

    def reset(self) -> None:
        """Drop all cached state."""
        self.keys = [None] * self.num_layers
        self.values = [None] * self.num_layers
        self.positions = [None] * self.num_layers
        self.stored_lengths = [0] * self.num_layers
        self.reserve_length = 0
        self.logical_length = 0
        self.last_logits = None
        self.last_hidden = None


class CPUExecutionEngine:
    """Executes a decoder-only transformer on CPU.

    Args:
        weights: The model tensors.
        num_heads: Number of query heads.
        num_kv_heads: Number of key/value heads; equals ``num_heads`` for MHA and
            is smaller for grouped-query attention.
        kernels: Kernel provider; defaults to the shared native instance.
    """

    def __init__(
        self,
        weights: ModelWeights,
        num_heads: int,
        num_kv_heads: int | None = None,
        kernels: NativeCPUKernels | None = None,
        lora_adapters: dict[str, dict[tuple[int, str], tuple[np.ndarray, np.ndarray, float]]] | None = None,
        active_lora_adapter: str | None = None,
        sparse_attention_plan: dict[str, Any] | None = None,
        semantic_kv_plan: dict[str, Any] | None = None,
        cross_layer_kv_plan: dict[str, Any] | None = None,
    ) -> None:
        weights.validate()
        self.weights = weights
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads or num_heads
        # GPT-Neo declares an unscaled, learned-position GELU decoder. Lower
        # the integral power only for this contract, never the erf/GeGLU path.
        self.gelu_cubic_products = (
            weights.gelu_approximate and str(weights.ffn_type).lower() == "gelu"
            and weights.attention_scale == 1.0 and weights.position_embedding is not None
            and bool(weights.attention_layers)
            and all(layer.up_proj is None and not layer.experts for layer in weights.layers)
        )
        if num_heads % self.num_kv_heads != 0:
            msg = (
                f"num_heads ({num_heads}) must be divisible by "
                f"num_kv_heads ({self.num_kv_heads}) for grouped-query attention"
            )
            raise ValueError(msg)
        if weights.layers and hasattr(weights.layers[0], "q_proj") and getattr(weights.layers[0], "q_proj") is not None:
            self.head_dim = weights.layers[0].q_proj.shape[0] // num_heads
        else:
            self.head_dim = weights.hidden_size // num_heads
        if self.head_dim % 2 != 0 and str(weights.position_type or "RoPE").lower() in {
            "rope", "rotary", "rotary_embedding"
        }:
            msg = f"head_dim must be even for RoPE, got {self.head_dim}"
            raise ValueError(msg)
        self.kernels = kernels or get_native_kernels()
        self.lora_adapters = lora_adapters or {}
        self.active_lora_adapter = active_lora_adapter
        self.sparse_attention_plan = sparse_attention_plan
        self.semantic_kv_plan = self._validate_semantic_kv_plan(semantic_kv_plan)
        self.cross_layer_kv_plan = self._validate_cross_layer_kv_plan(cross_layer_kv_plan, len(weights.layers))
        self._alibi_slopes = alibi_slopes(self.num_heads)
        self._speculative_stats = {
            "draft_tokens": 0,
            "accepted_tokens": 0,
            "cycles": 0,
        }
        self._validate_lora_adapters()
        # Rotary geometry: the rotated width may be a prefix of the head.
        declared_rotary = self.weights.rope_partial_dim
        rotary = int(declared_rotary) if declared_rotary else self.head_dim
        rotary = max(2, min(rotary, self.head_dim))
        if rotary % 2:
            rotary -= 1
        self._rotary_dim = rotary
        self._no_rope_layers = frozenset(int(v) for v in (self.weights.no_rope_layers or ()))
        # Attention scale. ``None`` keeps the standard 1/sqrt(head_dim); an
        # explicit value comes from the source architecture (GPT-Neo's unscaled
        # attention, Gemma's query_pre_attn_scalar, Granite's multiplier).
        declared_scale = self.weights.attention_scale
        self._base_attention_scale = (
            float(declared_scale)
            if declared_scale is not None and float(declared_scale) > 0
            else 1.0 / float(np.sqrt(self.head_dim))
        )
        self._norm_placement = str(self.weights.norm_placement or "pre").lower()
        self._qk_norm_is_full = str(self.weights.qk_norm_scope or "head").lower() == "full"
        self._offset_norm_cache: dict[int, np.ndarray] = {}
        self._cos, self._sin = self._build_rope_tables()
        local_theta = self.weights.rope_local_theta
        if local_theta is not None and float(local_theta) > 0 and float(local_theta) != float(
            self.weights.rope_theta
        ):
            self._local_cos, self._local_sin = self._rope_tables_for_theta(
                float(local_theta), int(self._cos.shape[0])
            )
        else:
            self._local_cos = self._local_sin = None

    # ── Setup ────────────────────────────────────────────────────────────────

    def _build_rope_tables(
        self, max_positions: int = 4096, *, length: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Precompute RoPE cos/sin tables for positions ``[0, max_positions)``."""
        return self._rope_tables_for_theta(
            float(self.weights.rope_theta), max_positions, length=length, record=True
        )

    def _rope_scaling_spec(self) -> Any:
        """The parsed rotary scaling spec, resolved once per engine."""
        spec = getattr(self, "_rope_spec_cache", False)
        if spec is not False:
            return spec
        from aether.runtime.rope_scaling import parse_rope_scaling

        declared_context = int(getattr(self.weights, "context_length", 0) or 0) or None
        spec = parse_rope_scaling(
            getattr(self.weights, "rope_scaling", None),
            context_length=declared_context,
            original_context_length=getattr(
                self.weights, "original_context_length", None
            ),
        )
        self._rope_spec_cache = spec
        return spec

    def _rope_is_length_sensitive(self) -> bool:
        """Whether these frequencies move with the length being evaluated.

        ``dynamic`` rescales the base with the length and ``longrope`` switches
        between a short and a long factor table at the trained context; every other
        scheme is a function of the configuration alone.  Only the two that move pay
        the per-pass re-derivation in :meth:`_ensure_rope_capacity`.
        """
        cached = getattr(self, "_rope_sensitive_cache", None)
        if cached is None:
            spec = self._rope_scaling_spec()
            cached = bool(
                spec is not None
                and not spec.is_identity
                and str(spec.rope_type) in {"dynamic", "longrope"}
            )
            self._rope_sensitive_cache = cached
        return cached

    def _rope_tables_for_theta(
        self,
        theta: float,
        max_positions: int,
        *,
        length: int | None = None,
        record: bool = False,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Build cos/sin tables for one rotary base.

        The table covers ``rotary_dim / 2`` frequencies, which equals the full
        half-head width unless the architecture rotates only a prefix of each
        head (GPT-NeoX, GPT-J, StableLM, Phi).

        The frequencies come from :mod:`aether.runtime.rope_scaling`, so this
        reference executor applies the checkpoint's declared rotary transform
        (linear, dynamic NTK, YaRN, LongRoPE or the Llama-3.1 piecewise form) rather
        than the unscaled formula.  A model that declares no scaling gets exactly
        the standard frequencies, so nothing changes for it.  Any temperature
        correction the scheme carries is folded into the tables, matching the
        reference implementation, because it scales the *rotated* query and key and
        is therefore not interchangeable with the softmax scale.

        ``max_positions`` is the table's *height*; ``length`` is the sequence length
        the frequencies are derived for.  They are separate because the height is
        chosen for amortization — :meth:`_ensure_rope_capacity` doubles it — while two
        schemes pick their frequencies by length.  Deriving from the height asks about
        a length the request does not have: doubling a 16384-row table for a 20000
        position request derives at 32768, and a LongRoPE checkpoint trained to 32768
        would hand that request the long factor table it is not supposed to see yet.
        ``length`` defaults to the height, which is the right answer whenever the
        scheme does not depend on it.
        """
        from aether.runtime.rope_scaling import scaled_inverse_frequencies

        spec = self._rope_scaling_spec()
        evaluated = int(length if length is not None else max_positions)
        inv_freq, attention = scaled_inverse_frequencies(
            theta, self._rotary_dim, spec, sequence_length=evaluated
        )
        if record:
            # Only the global base's frequencies answer "were these tables derived
            # for this length"; a second base (Gemma-3's local layers) would
            # overwrite the answer with a different rotation's.
            self._rope_inv_freq = inv_freq
        angles = np.arange(max_positions, dtype=np.float64)[:, None] * inv_freq[None, :]
        cos, sin = np.cos(angles), np.sin(angles)
        if attention != 1.0:
            cos, sin = cos * attention, sin * attention
        return cos.astype(np.float32), sin.astype(np.float32)

    def _apply_rope(
        self, x: np.ndarray, position_offset: int, *, local: bool = False
    ) -> np.ndarray:
        """Rotate ``(seq, heads, head_dim)`` using the declared RoPE convention.

        Three source conventions are supported and are *not* interchangeable:

        * half-split (GPT-NeoX, Llama, Qwen, Mistral, ...) pairs channel ``i``
          with channel ``i + d/2``;
        * interleaved (GPT-J) pairs channel ``2i`` with ``2i + 1``;
        * partial rotation leaves the trailing ``head_dim - rotary_dim``
          channels untouched.

        Sliding-window layers may use a separate rotary base (Gemma-3).
        """
        cos, sin = (self._local_cos, self._local_sin) if local else (self._cos, self._sin)
        if cos is None or sin is None:
            cos, sin = self._cos, self._sin
        rotary = self._rotary_dim
        full = int(x.shape[-1])
        if (
            rotary == full
            and not self.weights.rope_interleaved
            and self.kernels.is_native
        ):
            return self.kernels.rope(x, cos, sin, position_offset=position_offset)
        arr = np.ascontiguousarray(x, dtype=np.float32)
        out = np.empty_like(arr)
        if rotary < full:
            out[..., rotary:] = arr[..., rotary:]
        half = rotary // 2
        c = cos[position_offset : position_offset + arr.shape[0], :half][:, None, :]
        s = sin[position_offset : position_offset + arr.shape[0], :half][:, None, :]
        if self.weights.rope_interleaved:
            even = arr[..., 0:rotary:2]
            odd = arr[..., 1:rotary:2]
            out[..., 0:rotary:2] = even * c - odd * s
            out[..., 1:rotary:2] = odd * c + even * s
        else:
            lo, hi = arr[..., :half], arr[..., half:rotary]
            out[..., :half] = lo * c - hi * s
            out[..., half:rotary] = hi * c + lo * s
        return out

    def _layer_uses_rope(self, index: int) -> bool:
        """Whether layer ``index`` applies any positional rotation."""
        return not (self._no_rope_layers and index in self._no_rope_layers)

    def _layer_attention_scale(self, index: int) -> float:
        """Softmax scale for layer ``index``."""
        scale = self._base_attention_scale
        if self.weights.attention_scale_by_layer_index:
            scale = scale / float(index + 1)
        return scale

    def with_task_deltas(self, deltas: dict[str, np.ndarray]) -> "CPUExecutionEngine":
        """Return a request-local engine with validated task-vector deltas applied.

        The base engine is never mutated, so concurrent requests retain
        isolated model state.  This is intentionally an explicit copy-on-write
        operation: validated task-vector payloads replace only their named
        tensors, and malformed names/shapes fail before decode. All remaining
        tensors and the complete execution-numerics contract are preserved.
        """
        if not deltas:
            return self

        remaining = set(deltas)

        def updated(name: str, value: np.ndarray | None) -> np.ndarray:
            if value is None:
                raise ValueError(f"task delta {name!r} targets a missing base tensor")
            if not isinstance(value, np.ndarray):
                raise ValueError(f"task delta {name!r} does not target a tensor")
            if not np.issubdtype(value.dtype, np.floating):
                raise ValueError(f"task delta {name!r} requires decoded floating weights")
            try:
                with np.errstate(over="raise", invalid="raise"):
                    candidate = np.asarray(deltas[name], dtype=np.float32)
            except (FloatingPointError, OverflowError, TypeError) as exc:
                raise ValueError(
                    f"task delta {name!r} must contain finite FP32 coordinates"
                ) from exc
            if candidate.shape != value.shape:
                raise ValueError(
                    f"task delta {name!r} shape {candidate.shape} does not match base {value.shape}"
                )
            if not np.isfinite(candidate).all():
                raise ValueError(f"task delta {name!r} must contain finite FP32 coordinates")
            try:
                with np.errstate(over="raise", invalid="raise"):
                    result = np.add(value, candidate, dtype=np.float32)
            except FloatingPointError as exc:
                raise ValueError(f"task delta {name!r} overflowed its FP32 output") from exc
            if not np.isfinite(result).all():
                raise ValueError(f"task delta {name!r} overflowed its FP32 output")
            remaining.remove(name)
            return np.ascontiguousarray(result)

        def replacements(
            record: Any, prefix: str = "", aliases: dict[str, str] | None = None
        ) -> dict[str, Any]:
            """Resolve declared tensor names without reconstructing scalar defaults."""
            changes = {}
            for item in fields(record):
                name = prefix + (aliases or {}).get(item.name, item.name)
                if name in deltas:
                    changes[item.name] = updated(name, getattr(record, item.name))
            return changes

        layers: list[LayerWeights] = []
        for index, layer in enumerate(self.weights.layers):
            for projection in layer.quant_meta or {}:
                name = f"layer_{index}_{projection}"
                if name in deltas:
                    raise ValueError(
                        f"task delta {name!r} targets encoded quantized weights; "
                        "decode the projection before applying task deltas"
                    )
            changes = replacements(layer, f"layer_{index}_", {"router": "moe_router"})
            if layer.experts:
                changes["experts"] = [
                    replace(expert, **replacements(expert, f"layer_{index}_expert_{expert_index}_"))
                    for expert_index, expert in enumerate(layer.experts)
                ]
            layers.append(replace(layer, **changes))
        changes = replacements(self.weights)
        changes["layers"] = layers
        if remaining:
            raise ValueError(f"task deltas reference unknown tensors: {sorted(remaining)!r}")
        weights = replace(self.weights, **changes)
        return CPUExecutionEngine(
            weights,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            kernels=self.kernels,
            lora_adapters=self.lora_adapters,
            active_lora_adapter=self.active_lora_adapter,
            sparse_attention_plan=self.sparse_attention_plan,
            semantic_kv_plan=self.semantic_kv_plan,
            cross_layer_kv_plan=self.cross_layer_kv_plan,
        )

    def with_lora_adapter(
        self,
        adapters: dict[str, dict[tuple[int, str], tuple[np.ndarray, np.ndarray, float]]],
        adapter_id: str | None,
    ) -> "CPUExecutionEngine":
        """Return an immutable request-local engine with one adapter selected."""
        if adapter_id is not None and adapter_id not in adapters:
            raise ValueError(f"unknown compiled LoRA adapter {adapter_id!r}")
        return CPUExecutionEngine(
            self.weights,
            num_heads=self.num_heads,
            num_kv_heads=self.num_kv_heads,
            kernels=self.kernels,
            lora_adapters=adapters,
            active_lora_adapter=adapter_id,
            sparse_attention_plan=self.sparse_attention_plan,
            semantic_kv_plan=self.semantic_kv_plan,
            cross_layer_kv_plan=self.cross_layer_kv_plan,
        )

    @staticmethod
    def _validate_semantic_kv_plan(plan: dict[str, Any] | None) -> dict[str, Any] | None:
        """Validate the persisted Pass 14 plan before enabling compression."""
        if plan is None:
            return None
        if not isinstance(plan, dict) or plan.get("format") != "aether_kv_compression_v1":
            raise ValueError("semantic KV plan has an unsupported format")
        layers = plan.get("layers")
        if not isinstance(layers, list) or not layers:
            raise ValueError("semantic KV plan must contain layer policies")
        strategy = str(plan.get("strategy", "chunk"))
        if strategy not in {"chunk", "hybrid"}:
            raise ValueError(
                f"semantic KV strategy {strategy!r} requires tokenizer boundary metadata; "
                "only chunk and hybrid plans are executable by the CPU cache"
            )
        for index, item in enumerate(layers):
            if not isinstance(item, dict):
                raise ValueError(f"semantic KV layer {index} must be an object")
            retention = float(item.get("retention_ratio", -1.0))
            chunk_size = int(item.get("chunk_size", 0))
            if not 0.0 < retention <= 1.0 or chunk_size <= 0:
                raise ValueError(f"invalid semantic KV policy for layer {index}")
        return plan

    def _semantic_kv_policy(self, layer: int) -> dict[str, Any] | None:
        if self.semantic_kv_plan is None:
            return None
        layers = self.semantic_kv_plan["layers"]
        if layer >= len(layers):
            raise ValueError("semantic KV plan has fewer policies than model layers")
        return layers[layer]

    @staticmethod
    def _validate_cross_layer_kv_plan(
        plan: dict[str, Any] | None,
        num_layers: int,
    ) -> dict[str, Any] | None:
        """Validate Pass 15 aliases before they can affect inference."""
        if plan is None:
            return None
        if not isinstance(plan, dict) or plan.get("format") != "aether_cross_layer_kv_v1":
            raise ValueError("cross-layer KV plan has an unsupported format")
        if int(plan.get("n_layers", -1)) != num_layers:
            raise ValueError("cross-layer KV plan layer count does not match the model")
        groups = plan.get("sharing_groups")
        if not isinstance(groups, list):
            raise ValueError("cross-layer KV plan must contain sharing_groups")
        targets: set[int] = set()
        for group in groups:
            if not isinstance(group, dict):
                raise ValueError("cross-layer KV sharing group must be an object")
            src = int(group.get("src_layer", -1))
            shared = group.get("shared_with")
            if src < 0 or src >= num_layers or not isinstance(shared, list):
                raise ValueError("invalid cross-layer KV source group")
            for target_value in shared:
                target = int(target_value)
                # The streaming CPU engine can only alias a source whose cache
                # has already been computed in this forward pass.
                if target <= src or target >= num_layers or target in targets:
                    raise ValueError("cross-layer KV targets must have one earlier source layer")
                targets.add(target)
        return plan

    def _cross_layer_kv_source(self, layer: int) -> int | None:
        if self.cross_layer_kv_plan is None:
            return None
        for group in self.cross_layer_kv_plan["sharing_groups"]:
            if layer in group["shared_with"]:
                return int(group["src_layer"])
        return None

    def _compress_semantic_kv(
        self,
        cache: KVCache,
        layer: int,
        key: np.ndarray,
        value: np.ndarray,
        positions: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Apply the real Pass 14 chunk compressor while preserving positions."""
        policy = self._semantic_kv_policy(layer)
        if policy is None or float(policy["retention_ratio"]) >= 1.0 or key.shape[0] < 2:
            return key, value, positions
        from aether.compiler.stage2_optimizer.pass14_semantic_kv_compression import chunk_kv_compress

        _compressed_keys, _compressed_values, retained = chunk_kv_compress(
            # The pass operates on one vector per token.  For grouped-query
            # attention, cluster the mean key across KV heads, then retain the
            # same rows for every head so the cache remains shape-aligned.
            key.mean(axis=1).tolist(),
            value.mean(axis=1).tolist(),
            retention_ratio=float(policy["retention_ratio"]),
            chunk_size=int(policy["chunk_size"]),
        )
        # The newest token is always required for the next decode step's
        # causal self-attention.  The representative policy may otherwise
        # choose the first row of a merged chunk and drop this position.
        if retained and retained[-1] != len(positions) - 1:
            retained = sorted(set(retained) | {len(positions) - 1})
        if not retained or len(retained) >= len(positions):
            return key, value, positions
        retained_positions = positions[np.asarray(retained, dtype=np.int64)]
        return (
            key[np.asarray(retained, dtype=np.int64)],
            value[np.asarray(retained, dtype=np.int64)],
            retained_positions,
        )

    def _validate_lora_adapters(self) -> None:
        """Validate adapter targets against the actual compiled model shapes."""
        for adapter_id, targets in self.lora_adapters.items():
            for (layer_index, projection), (a, b, scale) in targets.items():
                if layer_index < 0 or layer_index >= len(self.weights.layers):
                    raise ValueError(f"LoRA adapter {adapter_id!r} references invalid layer {layer_index}")
                if not hasattr(self.weights.layers[layer_index], projection):
                    raise ValueError(f"LoRA adapter {adapter_id!r} references unknown projection {projection!r}")
                base = np.asarray(getattr(self.weights.layers[layer_index], projection))
                A = np.asarray(a)
                B = np.asarray(b)
                if A.ndim != 2 or B.ndim != 2 or A.shape[1] != base.shape[1] or B.shape[0] != base.shape[0] or A.shape[0] != B.shape[1]:
                    raise ValueError(
                        f"LoRA adapter {adapter_id!r} target layer {layer_index} {projection} "
                        f"does not match base shape {base.shape}: A={A.shape}, B={B.shape}"
                    )
                if not np.isfinite(float(scale)) or float(scale) < 0:
                    raise ValueError(f"LoRA adapter {adapter_id!r} has invalid scale")

    def _ensure_rope_capacity(self, required: int) -> None:
        """Grow the RoPE tables when a sequence runs past the precomputed range.

        Height is not the only reason to rebuild.  ``dynamic`` and ``longrope`` derive
        their frequencies from the length being evaluated, so a table that is tall
        enough can still hold the wrong rotation — a LongRoPE checkpoint switches
        factor tables at its trained context, and a request that crosses that boundary
        needs the other table at every position, not just the new ones.  A cache keyed
        on height alone serves the stale one, silently, and the output degrades without
        anything failing.

        The re-derivation is a power over the rotary half-width on the host, so it is
        taken only for the two schemes that move with length; every other model keeps
        the pure height check it had.
        """
        height = int(self._cos.shape[0])
        if required <= height and not self._rope_is_length_sensitive():
            return
        if required <= height:
            from aether.runtime.rope_scaling import scaled_inverse_frequencies

            inverse, _ = scaled_inverse_frequencies(
                float(self.weights.rope_theta),
                self._rotary_dim,
                self._rope_scaling_spec(),
                sequence_length=int(required),
            )
            current = getattr(self, "_rope_inv_freq", None)
            if current is not None and np.array_equal(current, inverse):
                return
        # Double only when growing.  A rebuild forced by a *factor* change needs no
        # more rows than it already has, and doubling on one would let a short request
        # that follows a long one reserve positions the model can never reach.
        capacity = height if required <= height else max(required, 2 * height)
        self._cos, self._sin = self._build_rope_tables(
            max_positions=capacity, length=int(required)
        )
        if self._local_cos is not None:
            self._local_cos, self._local_sin = self._rope_tables_for_theta(
                float(self.weights.rope_local_theta or self.weights.rope_theta),
                capacity,
                length=int(required),
            )

    # ── Primitives ───────────────────────────────────────────────────────────

    def _linear(
        self,
        x: np.ndarray,
        weight: np.ndarray,
        target: tuple[int, str] | None = None,
        bias: np.ndarray | None = None,
        precision: str | None = None,
        weight_scale: "np.ndarray | None" = None,
        weight_zero: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """Apply a base linear projection with quantized dispatch and LoRA delta.

        When ``precision`` is provided and the weight is a quantized integer
        format, dispatches to :class:`~aether.kernels.quantized_linear.QuantizedLinear`
        which selects the best available backend:
        - CUDA sm89+: ``torch._scaled_mm`` for FP8
        - CUDA sm80+: ``torch._int_mm`` for INT8
        - bitsandbytes: W4A16 for NF4
        - NumPy dequant fallback for all others / CPU

        FP32/BF16/FP16 weights skip quantized dispatch and go directly to
        the native SGEMM kernel.
        """
        x32 = np.ascontiguousarray(x, dtype=np.float32)

        # ── Auto-resolve quantization from LayerWeights.quant_meta ───────────
        # When precision is not passed explicitly, check if the active layer has
        # per-projection metadata for actual encoded input arrays. Source AEG
        # storage provenance is separate and must not activate this path.
        # target is (layer_index, proj_name) — used to locate the right layer.
        if precision is None and target is not None and len(target) == 2:
            layer_idx, proj_name = target[0], target[1]
            # Walk stored layers to find matching quant_meta
            if (
                isinstance(layer_idx, int)
                and 0 <= layer_idx < len(self.weights.layers)
            ):
                qm = self.weights.layers[layer_idx].quant_meta
                if qm is not None and proj_name in qm:
                    precision, weight_scale, weight_zero = qm[proj_name]

        # ── Quantized dispatch ────────────────────────────────────────────────
        if precision is not None and str(precision).lower() in _QUANT_PRECISIONS:
            try:
                from aether.kernels.quantized_linear import QuantizedLinear
                ql = QuantizedLinear(
                    weight=weight,
                    fmt=str(precision).lower(),
                    scale=weight_scale,
                    zero_point=weight_zero,
                )
                output = ql(x32)
                # QL returns (batch, out_features); ensure float32 numpy
                output = np.ascontiguousarray(output, dtype=np.float32)
                if bias is not None:
                    bias_array = np.asarray(bias, dtype=np.float32).reshape(-1)
                    if bias_array.size != output.shape[-1]:
                        raise ValueError(
                            f"linear bias has {bias_array.size} elements but output has "
                            f"{output.shape[-1]} features"
                        )
                    output = output + bias_array
                if self.active_lora_adapter is None or target is None:
                    return output
                adapter = self.lora_adapters.get(self.active_lora_adapter)
                if adapter is None or target not in adapter:
                    return output
                A, B, scale = adapter[target]
                delta = self.kernels.sgemm(
                    self.kernels.sgemm(x32, np.asarray(A, dtype=np.float32).T),
                    np.asarray(B, dtype=np.float32).T,
                )
                return np.ascontiguousarray(output + delta * np.float32(scale), dtype=np.float32)
            except Exception as _exc:  # noqa: BLE001
                # QuantizedLinear already supplies a correctly dequantized
                # reference fallback. Casting integer codes directly to FP32
                # here would discard scales/zero points and change the model.
                raise RuntimeError(f"quantized projection {target!r} could not execute: {_exc}") from _exc

        # ── FP32 sgemm path (default) ─────────────────────────────────────────
        matrix = np.asarray(weight, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(
                f"linear weight must be a rank-2 matrix, got shape {matrix.shape}"
            )
        input_features = int(x32.shape[-1])
        # AEG stores the usual PyTorch layout (out_features, in_features),
        # while some source checkpoints use Conv1D layout
        # (in_features, out_features). Infer the orientation from the actual
        # contraction dimension instead of identifying a model family.
        if matrix.shape[1] == input_features:
            # ``matrix.T`` is a zero-copy view.  ``sgemm`` accepts strided
            # NumPy operands and the native forced-GEMM path materializes its
            # own contiguous operand only when it actually needs one.  Do not
            # copy every large projection during single-token decode.
            kernel = matrix.T
        elif matrix.shape[0] == input_features:
            kernel = matrix
        else:
            raise ValueError(
                "linear weight/input mismatch: input has "
                f"{input_features} features but weight shape is {matrix.shape}"
            )
        output = self.kernels.sgemm(x32, kernel)
        if bias is not None:
            bias_array = np.asarray(bias, dtype=np.float32).reshape(-1)
            if bias_array.size != output.shape[-1]:
                raise ValueError(
                    f"linear bias has {bias_array.size} elements but output has "
                    f"{output.shape[-1]} features"
                )
            # The built-in SGEMM returns an independent FP32 product.
            # Keep the same broadcast and rounding without allocating a
            # second sequence-by-width array. External kernels may lend us
            # a view of their input or a reusable workspace.
            if type(self.kernels) is NativeCPUKernels:
                output += bias_array
            else:
                output = output + bias_array
        if self.active_lora_adapter is None or target is None:
            return output
        adapter = self.lora_adapters.get(self.active_lora_adapter)
        if adapter is None or target not in adapter:
            return output
        A, B, scale = adapter[target]
        delta = self.kernels.sgemm(
            self.kernels.sgemm(x32, np.asarray(A, dtype=np.float32).T),
            np.asarray(B, dtype=np.float32).T,
        )
        return np.ascontiguousarray(output + delta * np.float32(scale), dtype=np.float32)

    def _norm(self, x: np.ndarray, weight: np.ndarray, bias: np.ndarray | None = None) -> np.ndarray:
        """Apply the source model's declared normalization."""
        if str(self.weights.norm_type).lower() == "layernorm":
            arr = np.asarray(x, dtype=np.float32)
            result = layer_norm(
                arr, self._norm_weight(weight), self.weights.norm_eps,
                None if bias is None else np.asarray(bias, dtype=np.float32),
            )
            return np.ascontiguousarray(result, dtype=np.float32)
        if self.weights.norm_offset_one:
            # Gemma stores normalization weights as offsets from unity.  The
            # native kernel multiplies by the raw weight, so materialize the
            # effective scale once rather than changing the kernel contract.
            return self.kernels.rmsnorm(x, self._norm_weight(weight), self.weights.norm_eps)
        return self.kernels.rmsnorm(x, weight, self.weights.norm_eps)

    def _norm_weight(self, weight: np.ndarray) -> np.ndarray:
        """Return the effective normalization scale for a stored weight vector."""
        arr = np.asarray(weight, dtype=np.float32)
        if not self.weights.norm_offset_one:
            return arr
        cached = self._offset_norm_cache.get(id(weight))
        if cached is None:
            cached = np.ascontiguousarray(arr + np.float32(1.0), dtype=np.float32)
            self._offset_norm_cache[id(weight)] = cached
        return cached

    def _head_norm(self, x: np.ndarray, weight: np.ndarray) -> np.ndarray:
        """Normalize per attention head using the declared normalization family.

        Q/K normalization is RMSNorm in every family that publishes it, but
        Gemma-3's weights are unity offsets, so the effective scale differs.
        """
        return self.kernels.rmsnorm(x, self._norm_weight(weight), self.weights.norm_eps)

    def _scale_residual(self, value: np.ndarray) -> np.ndarray:
        """Apply the architecture's residual multiplier, when it declares one."""
        scale = self.weights.residual_scale
        if scale is None:
            return value
        return np.ascontiguousarray(value * np.float32(scale), dtype=np.float32)

    def _vocabulary(self, hidden: np.ndarray) -> np.ndarray:
        head = self.weights.lm_head
        plan = getattr(self, "_column_head", None)
        if plan is not None and head is plan.matrix:
            if hidden.shape == (1, head.shape[1]):
                return plan.project(np.require(hidden, dtype=np.float32, requirements=["C", "A"]))
            # All-position requests preserve the original C-order FP32 GEMM.
            head = np.ascontiguousarray(head, dtype=np.float32)
        return self._linear(hidden, head)

    def _finalize_logits(self, logits: np.ndarray) -> np.ndarray:
        """Apply the output soft cap and logit scale declared by the source.

        Cohere multiplies logits by ``logit_scale``; Granite divides them by
        ``logits_scaling`` (folded into one multiplier at ingestion); Gemma-2
        bounds them with ``cap * tanh(logits / cap)``.
        """
        result = logits
        scale = self.weights.logit_scale
        if scale is not None:
            result = result * np.float32(scale)
        cap = self.weights.final_logit_softcap
        if cap is not None and float(cap) > 0:
            capf = np.float32(cap)
            result = (np.tanh(result / capf) * capf).astype(np.float32)
        return np.ascontiguousarray(result, dtype=np.float32)

    def _ffn_activation(self, gate: np.ndarray, up: np.ndarray | None) -> np.ndarray:
        """Evaluate the declared FFN variant without substituting weights."""
        ffn_type = str(self.weights.ffn_type or "SwiGLU").lower()
        if up is None:
            # Classic GPT-style blocks have one intermediate projection.
            if ffn_type in {"gelu", "relu", "relu2"}:
                if ffn_type == "relu":
                    return np.maximum(gate, 0.0).astype(np.float32)
                if ffn_type == "relu2":
                    return np.square(np.maximum(gate, 0.0)).astype(np.float32)
                return self._gelu(gate)
            raise ValueError(f"FFN type {self.weights.ffn_type!r} requires an up projection")
        if ffn_type in {"geglu", "gelu"}:
            return np.asarray(self._gelu(gate) * up, dtype=np.float32)
        return self.kernels.swiglu(gate, up)

    def _gelu(self, x: np.ndarray) -> np.ndarray:
        """Evaluate GELU in the form the source architecture declares.

        ``gelu_new``/``gelu_pytorch_tanh`` use Hendrycks & Gimpel's tanh
        approximation; a plain ``gelu`` uses the exact Gaussian CDF.  The forms
        differ by up to ~1e-3, which accumulates over depth.
        """
        arr = np.asarray(x, dtype=np.float32)
        if self.weights.gelu_approximate:
            if getattr(self, "gelu_cubic_products", False) and arr.size >= 256:
                # Transformers NewGELUActivation: x^3 is an integral power.
                # Same tanh polynomial, different last-bit rounding from powf.
                # Two private arrays; x may alias a packed projection.
                work = np.multiply(arr, arr)
                np.multiply(work, arr, out=work)
                np.multiply(work, np.float32(0.044715), out=work)
                np.add(arr, work, out=work)
                np.multiply(work, np.float32(0.7978845608028654), out=work)
                np.tanh(work, out=work)
                np.add(work, np.float32(1.0), out=work)
                return np.multiply(np.float32(0.5) * arr, work, out=work)
            return (0.5 * arr * (1.0 + np.tanh(
                np.sqrt(2.0 / np.pi) * (arr + 0.044715 * arr**3)
            ))).astype(np.float32)
        return _erf_gelu(arr)

    def _moe_ffn(self, hidden: np.ndarray, layer: LayerWeights) -> np.ndarray:
        """Execute top-k routed SwiGLU experts for a token batch.

        The router computes logits ``x W_router^T``, converts them to
        probabilities with a softmax over **all** experts, and selects the
        declared top-k.  Whether those k weights are then renormalized to sum to
        one is a published property of the architecture:

        * Mixtral and DeepSeek renormalize (``norm_topk_prob: true``), which is
          algebraically identical to a softmax over the selected subset;
        * Qwen3-MoE and OLMoE do not, so their expert outputs are scaled by the
          full-vocabulary probabilities and the block contributes less than one
          expert's worth of signal.

        Treating the two as interchangeable rescales every MoE layer's output.
        """
        if layer.router is None or not layer.experts:
            raise ValueError("MoE layer is missing its router or expert bank")
        source = np.asarray(hidden, dtype=np.float32)
        router_logits = self._linear(source, layer.router)
        top_k = min(int(layer.num_activated_experts), len(layer.experts))
        if top_k <= 0:
            raise ValueError("MoE top-k must be positive")
        # Softmax over the complete expert set, in float32 for stability.
        shifted = router_logits - np.max(router_logits, axis=-1, keepdims=True)
        probabilities = np.exp(shifted)
        probabilities /= np.maximum(probabilities.sum(axis=-1, keepdims=True), 1e-12)
        # argpartition avoids a full expert sort while retaining exact top-k
        # membership. Sorting the selected columns gives deterministic ties.
        selected = np.argpartition(router_logits, -top_k, axis=-1)[:, -top_k:]
        routing = np.take_along_axis(probabilities, selected, axis=-1)
        order = np.argsort(-routing, axis=-1, kind="stable")
        selected = np.take_along_axis(selected, order, axis=-1)
        routing = np.take_along_axis(routing, order, axis=-1)
        if self.weights.moe_renormalize_topk:
            routing = routing / np.maximum(routing.sum(axis=-1, keepdims=True), 1e-12)

        output = np.zeros_like(source, dtype=np.float32)
        for expert, expert_input, weight, rows in routed_inputs(
            layer.experts, selected, routing, source,
        ):
            gate = self._linear(expert_input, expert.gate_proj, bias=expert.gate_proj_bias)
            up = self._linear(expert_input, expert.up_proj, bias=expert.up_proj_bias)
            activated = self._ffn_activation(gate, up)
            expert_output = self._linear(
                activated, expert.down_proj, bias=expert.down_proj_bias
            )
            if rows is None:
                output += expert_output * weight
            else:
                output[rows] += expert_output * weight
        return np.ascontiguousarray(output, dtype=np.float32)

    def _apply_ttt_slot(self, hidden: np.ndarray, slot: dict[str, Any] | None) -> np.ndarray:
        """Apply one request-local R5 fast-weight slot to normalized states."""
        if slot is None:
            return hidden
        width = self.weights.hidden_size
        try:
            mu = np.asarray(slot["mu"], dtype=np.float32).reshape(width)
            sigma = np.asarray(slot["sigma"], dtype=np.float32).reshape(width)
            adapted = (hidden - mu) * sigma
            a = np.asarray(slot["A"], dtype=np.float32).reshape(width, -1)
            b = np.asarray(slot["B"], dtype=np.float32).reshape(a.shape[1], width)
        except (KeyError, ValueError) as exc:
            raise ValueError("invalid R5 TTT slot dimensions") from exc
        if np.any(a) or np.any(b):
            adapted = adapted + (adapted @ a) @ b
        return np.ascontiguousarray(adapted, dtype=np.float32)

    # Target at most 4 MiB of FP32 scores per query tile. Each softmax still
    # sees every key and the original positions, including compressed prefixes.
    _SCORE_TILE_ELEMENTS = 1 << 20
    # Only intermediate matrices owned by the current forward are candidates.
    # Decode scores are private contractions. The thresholds below apply
    # to longer prefill tiles and dense FFN outputs.
    reuse_prefill_buffers = True
    # Avoid the slower small prefill regime measured at 256 x 576 on CPU.
    # One full score tile (4 MiB) or a 2 MiB gate justifies destructive reuse.
    _MIN_SCRATCH_ELEMENTS = 1 << 20
    _MIN_GATE_ELEMENTS = 1 << 19
    # Decode packs K by independent heads. Keep the original contraction
    # layout for each head without transposing the entire history at once.
    _KEY_PACK_BYTES = 512 * 1024

    def _mha_decode_scores(self, query: np.ndarray, keys: np.ndarray) -> np.ndarray:
        """Pack a bounded group of complete heads without splitting dot products."""
        total, heads, width = keys.shape
        step = max(1, self._KEY_PACK_BYTES // (total * width * keys.itemsize))
        packed = np.empty((step, width, total), dtype=np.float32)
        scores = np.empty((heads, 1, 1, total), dtype=np.float32)
        q = np.ascontiguousarray(query.transpose(1, 0, 2), dtype=np.float32)[:, None]
        source = keys.transpose(1, 2, 0)
        # On wide, regularly spaced rows a column-wise transpose revisits
        # the same cache sets for each channel. Copy short spans of positions
        # before moving to the next span. Do not split the actual GEMV.
        block_copy = total >= 128 and width >= 32 and keys.strides[0] % 2048 == 0
        for first in range(0, heads, step):
            current = packed[:heads - first]
            group = source[first:first + step]
            if block_copy:
                for start in range(0, total, 64):
                    current[..., start:start + 64] = group[..., start:start + 64]
            else:
                np.copyto(current, group)
            np.matmul(q[first:first + step], current[:, None], out=scores[first:first + step])
        return scores[:, 0]

    def _attention(
        self,
        query: np.ndarray,
        keys: np.ndarray,
        values: np.ndarray,
        causal_offset: int,
        key_positions: np.ndarray | None = None,
        query_positions: np.ndarray | None = None,
        window_size: int | None = None,
        scale: float | None = None,
    ) -> np.ndarray:
        """Scaled dot-product attention with causal masking and GQA broadcast.

        Args:
            query: ``(seq, num_heads, head_dim)``.
            keys: ``(total, num_kv_heads, head_dim)``.
            values: ``(total, num_kv_heads, head_dim)``.
            causal_offset: Number of cached positions preceding ``query``.

        Returns:
            Attention output of shape ``(seq, num_heads, head_dim)``.
        """
        seq_len = query.shape[0]
        total = keys.shape[0]
        if key_positions is None:
            key_positions = np.arange(total, dtype=np.int64)
        if query_positions is None:
            query_positions = np.arange(seq_len, dtype=np.int64) + causal_offset
        key_positions = np.asarray(key_positions, dtype=np.int64).reshape(-1)
        query_positions = np.asarray(query_positions, dtype=np.int64).reshape(-1)
        if key_positions.size != total or query_positions.size != seq_len:
            raise ValueError("attention position metadata does not match KV/query shapes")
        tile = max(2, self._SCORE_TILE_ELEMENTS // max(1, total * self.num_heads))
        if seq_len > tile:
            result = np.empty_like(query, dtype=np.float32)
            layout = None
            if self.reuse_prefill_buffers:
                # Every query tile attends to the same keys and values. Keep
                # one pair of compact head-major matrices for this call only.
                layout = (np.ascontiguousarray(keys.transpose(1, 2, 0), dtype=np.float32),
                          np.ascontiguousarray(values.transpose(1, 0, 2), dtype=np.float32))
            for start in range(0, seq_len, tile):
                stop = min(start + tile, seq_len)
                result[start:stop] = self._attention_block(
                    query[start:stop], keys, values, causal_offset + start,
                    key_positions, query_positions[start:stop], window_size, scale, layout=layout,
                )
            return result
        return self._attention_block(
            query, keys, values, causal_offset, key_positions, query_positions, window_size, scale,
            decode=seq_len == 1,
        )

    def _attention_block(
        self, query: np.ndarray, keys: np.ndarray, values: np.ndarray, causal_offset: int,
        key_positions: np.ndarray, query_positions: np.ndarray,
        window_size: int | None, scale: float | None, *, decode: bool = False,
        layout: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> np.ndarray:
        """Use one K/V matrix per existing checkpoint group, including a short tail tile."""
        seq_len, total = query.shape[0], keys.shape[0]
        scale = 1.0 / np.sqrt(self.head_dim) if scale is None else float(scale)
        repeats = self.num_heads // self.num_kv_heads

        # Decode is memory-bandwidth bound.  For GQA, repeating K/V from
        # ``num_kv_heads`` to ``num_heads`` allocates two full temporary
        # tensors on every token.  Compute each query group against its shared
        # KV head directly instead.  This is algebraically identical to the
        # broadcast form but avoids O(T * H * D) copies in the hot loop.
        if decode and repeats > 1:
            q_grouped = np.ascontiguousarray(
                query.transpose(1, 0, 2).reshape(self.num_kv_heads, repeats, self.head_dim),
                dtype=np.float32,
            )
            keys_grouped = np.ascontiguousarray(keys, dtype=np.float32)
            scores_grouped = _grouped_decode(q_grouped, keys_grouped, context=False)
            scores = scores_grouped.reshape(self.num_heads, 1, total)
            del scores_grouped, q_grouped, keys_grouped
        elif (decode and self.reuse_prefill_buffers and self.num_heads > 1
              and keys.dtype == np.float32 and keys.flags.c_contiguous
              and keys.nbytes >= 4 * self._KEY_PACK_BYTES):
            scores = self._mha_decode_scores(query, keys)
        else:
            # (heads, seq, dim) @ (heads, dim, total) -> (heads, seq, total)
            q = np.ascontiguousarray(query.transpose(1, 0, 2), dtype=np.float32)
            k = layout[0] if layout is not None else np.ascontiguousarray(keys.transpose(1, 2, 0), dtype=np.float32)
            grouped = q.reshape(self.num_kv_heads, repeats, seq_len, self.head_dim)
            scores = np.matmul(grouped, k[:, None]).reshape(self.num_heads, seq_len, total)
            del grouped, q, k
        # Both contractions return private scores. Recycle them through
        # scaling and softmax when the original multiplication stays FP32.
        reuse = self.reuse_prefill_buffers and (
            decode or layout is not None or scores.size >= self._MIN_SCRATCH_ELEMENTS
        )
        if reuse and np.result_type(scores, scale) == scores.dtype:
            scores *= scale
        else:
            scores = scores * scale

        if str(self.weights.position_type or "RoPE").lower() in {"alibi", "alibi_bias"}:
            # ALiBi's causal bias is slope * (key_position - query_position),
            # which is non-positive for permitted causal keys.
            distance = key_positions[None, :] - query_positions[:, None]
            scores = scores + self._alibi_slopes[:, None, None] * distance[None, :, :]

        softcap = self.weights.attn_logit_softcap
        if softcap is not None and float(softcap) > 0:
            # Gemma-2 bounds attention logits before masking:
            #   scores <- cap * tanh(scores / cap)
            # Applying it after the mask would turn -inf into -cap.
            cap = np.float32(softcap)
            scores = (np.tanh(scores / cap) * cap).astype(np.float32)

        # A one-row dense decode needs no mask when every cached key is
        # visible. Check absolute positions, including unordered or compacted
        # caches. Local and sparse policies still require explicit masking.
        local = window_size is not None and window_size > 0
        if not (decode and not local and self.sparse_attention_plan is None and total
                and key_positions.max() <= query_positions[0]):
            blocked = key_positions[None, :] > query_positions[:, None]
            if window_size is not None and window_size > 0:
                blocked |= key_positions[None, :] < (query_positions[:, None] - int(window_size) + 1)
            if self.sparse_attention_plan is not None:
                sparse_allowed = self._sparse_allowed_mask(
                    seq_len=seq_len, total=total, causal_offset=causal_offset, heads=scores.shape[0],
                    key_positions=key_positions, query_positions=query_positions,
                )
                if sparse_allowed is not None:
                    blocked = blocked[None, :, :] | ~sparse_allowed
                del sparse_allowed
            np.copyto(scores, np.float32(-np.inf), where=blocked)
            del blocked

        if reuse and hasattr(self.kernels, "softmax_owned"):
            weights = self.kernels.softmax_owned(scores)
        else:
            weights = self.kernels.softmax(scores.reshape(-1, total)).reshape(scores.shape)
        del scores
        if decode and repeats > 1:
            weights_grouped = weights.reshape(self.num_kv_heads, repeats, 1, total)[:, :, 0, :]
            context_grouped = _grouped_decode(
                weights_grouped, np.ascontiguousarray(values, dtype=np.float32), context=True,
            )
            return context_grouped.reshape(1, self.num_heads, self.head_dim)
        if layout is not None:
            v = layout[1]
        elif decode and self.head_dim >= 4 and values.dtype == np.float32 and values.flags.c_contiguous:
            # Each time-major V row is unit-stride along the head width.
            # GEMV can read that padded leading dimension directly. Narrow
            # outputs (1 to 3 channels) can change reduction order with stride.
            # K contracts a different axis and must keep its original layout.
            v = values.transpose(1, 0, 2)
        else:
            v = np.ascontiguousarray(values.transpose(1, 0, 2), dtype=np.float32)
        grouped_weights = weights.reshape(self.num_kv_heads, repeats, seq_len, total)
        context = np.matmul(grouped_weights, v[:, None]).reshape(self.num_heads, seq_len, -1)
        return context.transpose(1, 0, 2)

    def _sparse_allowed_mask(
        self,
        *,
        seq_len: int,
        total: int,
        causal_offset: int,
        heads: int,
        key_positions: np.ndarray | None = None,
        query_positions: np.ndarray | None = None,
    ) -> np.ndarray | None:
        """Build the actual per-head mask described by the persisted Pass 8 plan."""
        plan = self.sparse_attention_plan
        if not isinstance(plan, dict) or not bool(plan.get("enabled")):
            return None
        # Pass 8 is a long-context optimization.  Its persisted patterns must
        # not alter ordinary short prompts, otherwise a compiled model silently
        # diverges from the dense reference model.  The compiler records the
        # activation threshold alongside the plan for this runtime decision.
        activation_threshold = int(plan.get("activation_context_length", 0) or 0)
        if activation_threshold > 0 and total < activation_threshold:
            return None
        patterns = plan.get("patterns")
        if not isinstance(patterns, list) or len(patterns) != heads:
            raise ValueError("sparse attention plan must contain one pattern per attention head")
        mask = np.zeros((heads, seq_len, total), dtype=bool)
        if key_positions is None:
            key_positions = np.arange(total, dtype=np.int64)
        if query_positions is None:
            query_positions = np.arange(seq_len, dtype=np.int64) + causal_offset
        for head, descriptor in enumerate(patterns):
            if not isinstance(descriptor, dict):
                raise ValueError("sparse attention pattern must be an object")
            pattern = descriptor.get("pattern", descriptor.get("pattern_type"))
            if pattern == "dense":
                mask[head, :, :] = True
            elif pattern == "a_shape":
                window = int(descriptor.get("local_window", descriptor.get("local_window_size", 128)))
                sinks = int(descriptor.get("sink_tokens", descriptor.get("num_sink_tokens", 16)))
                if window < 0 or sinks < 0:
                    raise ValueError("sparse attention window and sink count must be non-negative")
                for row, position in enumerate(query_positions):
                    low = max(0, int(position) - window)
                    mask[head, row, :] = (key_positions >= low) & (key_positions <= int(position))
                    mask[head, row, key_positions < min(sinks, total)] = True
            elif pattern == "vertical_slash":
                width = int(descriptor.get("slash_width", descriptor.get("local_window", 64)))
                stride = int(descriptor.get("stride", 0))
                if width <= 0 or stride < 0:
                    raise ValueError("invalid vertical-slash sparse attention parameters")
                half = max(0, width // 2)
                for row, position in enumerate(query_positions):
                    center = int(position) - stride
                    low = max(0, center - half)
                    high = min(int(position) + 1, center + half + 1)
                    mask[head, row, :] = (key_positions >= low) & (key_positions < high)
                    exact = np.where(key_positions == int(position))[0]
                    if exact.size:
                        mask[head, row, int(exact[-1])] = True
            elif pattern == "block_sparse":
                block = int(descriptor.get("block_size", descriptor.get("local_window", 64)))
                stride = int(descriptor.get("block_stride") or descriptor.get("stride") or 128)
                if block <= 0 or stride <= 0:
                    raise ValueError("invalid block-sparse attention parameters")
                for row, position in enumerate(query_positions):
                    block_start = (int(position) // stride) * stride
                    for start in range(0, block_start + 1, stride):
                        low = max(0, start)
                        high = min(int(position) + 1, start + block)
                        mask[head, row, :] |= (key_positions >= low) & (key_positions < high)
                    exact = np.where(key_positions == int(position))[0]
                    if exact.size:
                        mask[head, row, int(exact[-1])] = True
            else:
                raise ValueError(f"unknown sparse attention pattern {pattern!r}")
        return mask

    # ── Forward ──────────────────────────────────────────────────────────────

    def forward(
        self,
        token_ids: np.ndarray,
        cache: KVCache | None = None,
        ttt_slots: list[dict[str, Any]] | None = None,
        adapter_id: str | None = None,
        *,
        last_only: bool = False,
    ) -> tuple[np.ndarray, KVCache]:
        """Run the transformer over ``token_ids``.

        Args:
            token_ids: 1-D array of token ids for this step. During prefill this
                is the whole prompt; during decode it is a single token.
            cache: Existing KV cache to extend, or None to start fresh.
            last_only: Project only the final row when generation needs one distribution.

        Returns:
            Tuple of ``(logits, cache)`` where logits has shape
            ``(seq, vocab_size)`` or ``(1, vocab_size)`` with last_only.

        Q/K/V share the normalized attention input. RMSNorm follows Zhang and
        Sennrich (2019), eq. (4), with the checkpoint's epsilon inside the square
        root as in HF LlamaRMSNorm; projection dispatch retains encoded scales:
        https://arxiv.org/abs/1910.07467
        https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py
        """
        if adapter_id is not None and adapter_id != self.active_lora_adapter:
            raise ValueError("adapter_id must match the request-local engine selection")
        ids = np.ascontiguousarray(token_ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            msg = "forward() requires at least one token"
            raise ValueError(msg)
        if int(ids.max()) >= self.weights.vocab_size or int(ids.min()) < 0:
            msg = (
                f"token id out of range: got [{ids.min()}, {ids.max()}], "
                f"vocab_size is {self.weights.vocab_size}"
            )
            raise ValueError(msg)

        cache = cache or KVCache(num_layers=self.weights.num_layers)
        past = cache.length
        seq_len = int(ids.size)
        uses_rope = str(self.weights.position_type or "RoPE").lower() in {
            "rope", "rotary", "rotary_embedding"
        }
        if uses_rope:
            self._ensure_rope_capacity(past + seq_len)

        # Advanced indexing already owns a private result. Position metadata
        # is identical for all layers, even when prior cache rows are sparse.
        hidden = self.weights.embedding[ids].astype(np.float32, copy=False)
        step_positions = np.arange(past, past + seq_len, dtype=np.int64)
        if self.weights.embedding_scale is not None:
            # Gemma multiplies embeddings by sqrt(hidden_size); Granite uses an
            # explicit embedding_multiplier.  Both are part of the model.
            hidden = hidden * np.float32(self.weights.embedding_scale)
        if self.weights.embedding_norm is not None:
            hidden = self._norm(
                hidden,
                self.weights.embedding_norm,
                self.weights.embedding_norm_bias,
            )
        if self.weights.position_embedding is not None:
            end = past + seq_len
            if end > self.weights.position_embedding.shape[0]:
                raise ValueError(
                    f"sequence end {end} exceeds learned position embedding capacity "
                    f"{self.weights.position_embedding.shape[0]}"
                )
            hidden = hidden + self.weights.position_embedding[past:end]

        for index, layer in enumerate(self.weights.layers):
            attention_layers = getattr(self.weights, "attention_layers", None)
            attention_kind = (
                str(attention_layers[index]).lower()
                if isinstance(attention_layers, list) and index < len(attention_layers)
                else "global"
            )
            local_attention = attention_kind in {"local", "sliding_window", "window"}
            attention_window = (
                int(getattr(self.weights, "attention_window", 0) or 0)
                if local_attention else None
            )
            layer_uses_rope = uses_rope and self._layer_uses_rope(index)
            attention_scale = self._layer_attention_scale(index)
            # ``post``-normalized blocks (OLMo-2) feed the *raw* residual into
            # each sublayer and normalize the sublayer output instead.  Keeping
            # one ``block_input`` reference makes all three placements explicit.
            block_input = hidden
            post_norm = self._norm_placement == "post"
            # ── Attention block ──
            # K/V already require this normalized input. Reuse it for Q and
            # keep every projection on _linear's encoded-weight/adapter path.
            if post_norm:
                normed = hidden
            else:
                normed = self._norm(hidden, layer.attention_norm, layer.attention_norm_bias)
                if ttt_slots is not None:
                    normed = self._apply_ttt_slot(
                        normed, ttt_slots[index] if index < len(ttt_slots) else None
                    )
            q = self._linear(normed, layer.q_proj, (index, "q_proj"), layer.q_proj_bias)
            clip = self.weights.clip_qkv
            if clip is not None:
                np.clip(q, -clip, clip, out=q)
            if layer.q_norm is not None and self._qk_norm_is_full:
                q = self._norm(q, layer.q_norm)
            q = q.reshape(seq_len, self.num_heads, self.head_dim)
            if layer.q_norm is not None and not self._qk_norm_is_full:
                q = self._head_norm(q, layer.q_norm)
            if layer_uses_rope:
                q = self._apply_rope(q, past, local=local_attention)

            shared_source = self._cross_layer_kv_source(index)
            if shared_source is not None:
                source_keys, source_values, source_positions = cache.layer_view(shared_source)
                if source_keys is None or source_values is None or source_positions is None:
                    raise ValueError(
                        f"cross-layer KV source {shared_source} has no computed cache"
                    )
                # Keep the exact ndarray objects: this is physical pointer
                # sharing, not a copied approximation of the source cache.
                keys, values, key_positions = source_keys, source_values, source_positions
            else:
                k = self._linear(normed, layer.k_proj, (index, "k_proj"), layer.k_proj_bias)
                if clip is not None:
                    np.clip(k, -clip, clip, out=k)
                if layer.k_norm is not None and self._qk_norm_is_full:
                    k = self._norm(k, layer.k_norm)
                k = k.reshape(seq_len, self.num_kv_heads, self.head_dim)
                if layer.k_norm is not None and not self._qk_norm_is_full:
                    k = self._head_norm(k, layer.k_norm)
                v = self._linear(normed, layer.v_proj, (index, "v_proj"), layer.v_proj_bias).reshape(
                    seq_len, self.num_kv_heads, self.head_dim
                )
                if clip is not None:
                    np.clip(v, -clip, clip, out=v)
                if layer_uses_rope:
                    k = self._apply_rope(k, past, local=local_attention)
                keys, values, key_positions = cache.append(
                    index,
                    k,
                    v,
                    positions=step_positions,
                    update_length=False,
                )
                del k, v
            del normed
            # ── Attention computation ──
            # Eligible one-row decode uses the native streaming CPU kernel.
            if (
                seq_len == 1
                and self.sparse_attention_plan is None
                and self.kernels.is_native
                and not local_attention
                and str(self.weights.position_type or "RoPE").lower() not in {"alibi", "alibi_bias"}
                # The fused kernel hard-codes the 1/sqrt(head_dim) scale and has
                # no soft-cap stage, so architectures that declare either must
                # take the exact path.
                and abs(attention_scale - 1.0 / float(np.sqrt(self.head_dim))) < 1e-12
                and not self.weights.attn_logit_softcap
            ):
                context = self.kernels.flash_attn(
                    q.reshape(self.num_heads, self.head_dim),
                    keys,
                    values,
                    num_kv_heads=self.num_kv_heads,
                ).reshape(1, self.num_heads, self.head_dim)
            else:
                context = self._attention(
                    q,
                    keys,
                    values,
                    causal_offset=past,
                    key_positions=key_positions,
                    query_positions=step_positions,
                    window_size=attention_window,
                    scale=attention_scale,
                )
            del q
            compressed_keys, compressed_values, compressed_positions = self._compress_semantic_kv(
                cache, index, keys, values, key_positions
            )
            if self._semantic_kv_policy(index) is not None and shared_source is None:
                cache.replace_layer(
                    index,
                    compressed_keys,
                    compressed_values,
                    compressed_positions,
                )
            elif shared_source is not None:
                cache.keys[index] = cache.keys[shared_source]
                cache.values[index] = cache.values[shared_source]
                cache.positions[index] = cache.positions[shared_source]
                cache.stored_lengths[index] = cache.stored_lengths[shared_source]
            attention_out = self._linear(
                context.reshape(seq_len, self.num_heads * self.head_dim), layer.o_proj, (index, "o_proj"), layer.o_proj_bias
            )
            del context
            # ``sandwich`` blocks normalize the sublayer output too (Gemma-2/3,
            # EXAONE-4); ``post`` blocks normalize it *instead of* the input
            # (OLMo-2), where the two stored norms are the sublayer *output*
            # norms.  Both happen before the residual add.
            if layer.post_attention_norm is not None:
                attention_out = self._norm(
                    attention_out, layer.post_attention_norm, layer.post_attention_norm_bias
                )
            elif post_norm:
                attention_out = self._norm(
                    attention_out, layer.attention_norm, layer.attention_norm_bias
                )
            attention_out = self._scale_residual(attention_out)

            if self.weights.parallel_residual:
                # GPT-J, GPT-NeoX, Falcon and Cohere evaluate the feed-forward
                # branch from the *block input*, not from the post-attention
                # state.  Checkpoints with a single block norm bind ffn_norm to
                # the same tensor, so this one rule covers both spellings.
                ffn_normed = self._norm(block_input, layer.ffn_norm, layer.ffn_norm_bias)
            elif post_norm:
                hidden = block_input + attention_out
                ffn_normed = hidden
            else:
                hidden = hidden + attention_out
                ffn_normed = self._norm(hidden, layer.ffn_norm, layer.ffn_norm_bias)

            # ── FFN block ──
            if layer.experts:
                ffn_out = self._moe_ffn(ffn_normed, layer)
            else:
                if layer.gate_proj is None or layer.down_proj is None:
                    raise ValueError(f"layer {index} has incomplete dense FFN weights")
                gate = self._linear(ffn_normed, layer.gate_proj, (index, "gate_proj"), layer.gate_proj_bias)
                up = (
                    self._linear(ffn_normed, layer.up_proj, (index, "up_proj"), layer.up_proj_bias)
                    if layer.up_proj is not None
                    else None
                )
                if (self.reuse_prefill_buffers and up is not None and gate.size >= self._MIN_GATE_ELEMENTS
                        and str(self.weights.ffn_type).lower() == "swiglu"
                        and hasattr(self.kernels, "swiglu_owned")):
                    activated = self.kernels.swiglu_owned(gate, up)
                else:
                    activated = self._ffn_activation(gate, up)
                del gate, up
                ffn_out = self._linear(activated, layer.down_proj, (index, "down_proj"), layer.down_proj_bias)
                del activated
            if layer.post_ffn_norm is not None:
                ffn_out = self._norm(ffn_out, layer.post_ffn_norm, layer.post_ffn_norm_bias)
            elif post_norm:
                ffn_out = self._norm(ffn_out, layer.ffn_norm, layer.ffn_norm_bias)
            ffn_out = self._scale_residual(ffn_out)
            if self.weights.parallel_residual:
                hidden = block_input + attention_out + ffn_out
            else:
                hidden = hidden + ffn_out
            del ffn_normed, block_input, attention_out, ffn_out

        if last_only:
            hidden = hidden[-1:]
        hidden = self._norm(hidden, self.weights.final_norm, self.weights.final_norm_bias)
        if cache._retain_outputs:
            cache.last_hidden = np.asarray(hidden[-1], dtype=np.float32).copy()
        logits = self._finalize_logits(self._vocabulary(hidden))
        cache.advance(seq_len)
        if cache._retain_outputs:
            cache.last_logits = np.asarray(logits[-1], dtype=np.float32).copy()
        return logits, cache

    def forward_step(
        self,
        token_ids: "list[int] | np.ndarray",
        kv_cache: "KVCache | None" = None,
        return_all_logits: bool = False,
    ) -> "tuple[np.ndarray, KVCache]":
        """
        Single forward step satisfying the ``ForwardStepEngine`` protocol.

        Used by :class:`~aether.runtime.speculative_engine.DraftTargetSpecDecoder`
        and :class:`~aether.runtime.continuous_batcher.ContinuousBatcher` so
        that they can drive any engine without knowing its internal API.

        Args:
            token_ids: 1-D integer array or list of token IDs.
            kv_cache: Existing :class:`KVCache`, or ``None`` for fresh prefill.
            return_all_logits: If ``True`` return ``(seq_len, vocab)`` logits;
                otherwise return only the last position ``(vocab,)``.

        Returns:
            ``(logits, updated_kv_cache)`` where logits shape is
            ``(seq_len, vocab)`` or ``(vocab,)`` depending on
            ``return_all_logits``.
        """
        ids = np.ascontiguousarray(token_ids, dtype=np.int64).reshape(-1)
        logits, new_cache = self.forward(ids, cache=kv_cache, last_only=not return_all_logits)
        if not return_all_logits:
            logits = logits[-1]  # last-position logits for decode step
        return logits, new_cache

    # ------------------------------------------------------------------
    # Paged KV forward pass — uses PagedKVPool for storage + attention
    # ------------------------------------------------------------------

    def forward_paged(
        self,
        token_ids: "np.ndarray",
        pool: "Any",
        seq_id: str,
        causal_offset: int = 0,
        ttt_slots: "list[dict[str, Any]] | None" = None,
        adapter_id: "str | None" = None,
        *,
        last_only: bool = False,
    ) -> "np.ndarray":
        """
        Transformer forward pass using paged KV storage.

        Unlike :meth:`forward`, this method writes new K/V vectors into a
        :class:`~aether.runtime.paged_kv_cache.PagedKVPool` and reads all
        previous K/V from pool blocks via the paged attention kernel.  No
        contiguous ``(seq, total_kv)`` intermediate tensor is ever created.

        Args:
            token_ids: 1-D token id array for this step.
            pool: A live :class:`~aether.runtime.paged_kv_cache.PagedKVPool`.
            seq_id: Sequence identifier registered in *pool*.
            causal_offset: Absolute position of the first ``token_ids`` token.
            ttt_slots: Optional TTT fast-weight slots (per-layer).
            adapter_id: Verified LoRA adapter id (or ``None``).

        Returns:
            Logits array of shape ``(seq_len, vocab_size)``.
        """
        from aether.runtime.paged_attention import paged_attention_cpu

        if adapter_id is not None and adapter_id != self.active_lora_adapter:
            raise ValueError("adapter_id must match the request-local engine selection")

        ids = np.ascontiguousarray(token_ids, dtype=np.int64).reshape(-1)
        seq_len = int(ids.size)

        uses_rope = str(self.weights.position_type or "RoPE").lower() in {
            "rope", "rotary", "rotary_embedding"
        }
        if uses_rope:
            self._ensure_rope_capacity(causal_offset + seq_len)

        hidden = self.weights.embedding[ids].astype(np.float32)
        if self.weights.embedding_scale is not None:
            hidden = hidden * np.float32(self.weights.embedding_scale)
        if self.weights.embedding_norm is not None:
            hidden = self._norm(hidden, self.weights.embedding_norm, self.weights.embedding_norm_bias)

        alibi_slopes = getattr(self, "_alibi_slopes", None)
        pos_type = str(self.weights.position_type or "rope").lower()
        use_alibi = pos_type in {"alibi", "alibi_bias"}

        for index, layer in enumerate(self.weights.layers):
            attention_layers = getattr(self.weights, "attention_layers", None)
            attention_kind = (
                str(attention_layers[index]).lower()
                if isinstance(attention_layers, list) and index < len(attention_layers)
                else "global"
            )
            local_attention = attention_kind in {"local", "sliding_window", "window"}
            attention_window = (
                int(getattr(self.weights, "attention_window", 0) or 0)
                if local_attention else None
            )
            layer_uses_rope = uses_rope and self._layer_uses_rope(index)
            attention_scale = float(
                getattr(layer, "attention_scale", None)
                or getattr(self.weights, "attention_scale", None)
                or (1.0 / np.sqrt(self.head_dim))
            )

            past = causal_offset

            # ── Pre-norm / QKV projection ──────────────────────────────
            post_norm = getattr(self.weights, "post_norm", False)
            if post_norm:
                normed = hidden
            else:
                normed = self._norm(hidden, layer.attention_norm, layer.attention_norm_bias)

            if ttt_slots is not None:
                normed = self._apply_ttt_slot(
                    normed, ttt_slots[index] if index < len(ttt_slots) else None
                )

            q = self._linear(normed, layer.q_proj, (index, "q_proj"), layer.q_proj_bias)
            clip = self.weights.clip_qkv
            if clip is not None:
                np.clip(q, -clip, clip, out=q)
            q = q.reshape(seq_len, self.num_heads, self.head_dim)
            if layer_uses_rope:
                q = self._apply_rope(q, past, local=local_attention)

            k = self._linear(normed, layer.k_proj, (index, "k_proj"), layer.k_proj_bias)
            k = k.reshape(seq_len, self.num_kv_heads, self.head_dim)
            v = self._linear(normed, layer.v_proj, (index, "v_proj"), layer.v_proj_bias).reshape(
                seq_len, self.num_kv_heads, self.head_dim
            )
            if clip is not None:
                np.clip(k, -clip, clip, out=k)
                np.clip(v, -clip, clip, out=v)
            if layer_uses_rope:
                k = self._apply_rope(k, past, local=local_attention)

            # ── Write new K/V into pool ────────────────────────────────
            for t in range(seq_len):
                pool.append_kv(seq_id, layer_idx=index, k=k[t], v=v[t])

            # ── Paged attention (reads directly from pool blocks) ──────
            context = paged_attention_cpu(
                query=q,
                pool=pool,
                seq_id=seq_id,
                layer_idx=index,
                num_heads=self.num_heads,
                num_kv_heads=self.num_kv_heads,
                head_dim=self.head_dim,
                causal_offset=past,
                scale=attention_scale,
                position_type=pos_type,
                alibi_slopes=alibi_slopes if use_alibi else None,
                window_size=attention_window,
            )
            # context: (seq, num_heads, head_dim)

            # ── Output projection ─────────────────────────────────────
            attention_out = self._linear(
                context.reshape(seq_len, self.num_heads * self.head_dim),
                layer.o_proj, (index, "o_proj"), layer.o_proj_bias,
            )
            if layer.post_attention_norm is not None:
                attention_out = self._norm(
                    attention_out, layer.post_attention_norm, layer.post_attention_norm_bias
                )
            elif post_norm:
                attention_out = self._norm(
                    attention_out, layer.attention_norm, layer.attention_norm_bias
                )
            attention_out = self._scale_residual(attention_out)

            # ── Residual + FFN ────────────────────────────────────────
            hidden = hidden + attention_out

            if not post_norm:
                ffn_normed = self._norm(hidden, layer.ffn_norm, layer.ffn_norm_bias)
            else:
                ffn_normed = hidden

            # FFN block (mirrors forward() exactly)
            if layer.experts:
                ffn_out = self._moe_ffn(ffn_normed, layer)
            else:
                if layer.gate_proj is None or layer.down_proj is None:
                    raise ValueError(f"layer {index} has incomplete dense FFN weights")
                gate = self._linear(ffn_normed, layer.gate_proj, (index, "gate_proj"), layer.gate_proj_bias)
                up = (
                    self._linear(ffn_normed, layer.up_proj, (index, "up_proj"), layer.up_proj_bias)
                    if layer.up_proj is not None
                    else None
                )
                ffn_out = self._linear(
                    self._ffn_activation(gate, up), layer.down_proj, (index, "down_proj"), layer.down_proj_bias
                )

            if layer.post_ffn_norm is not None:
                ffn_out = self._norm(ffn_out, layer.post_ffn_norm, layer.post_ffn_norm_bias)
            elif post_norm:
                ffn_out = self._norm(ffn_out, layer.ffn_norm, layer.ffn_norm_bias)

            hidden = hidden + self._scale_residual(ffn_out)

        # ── Final norm + LM head ──────────────────────────────────────
        if last_only:
            hidden = hidden[-1:]
        hidden = self._norm(hidden, self.weights.final_norm, self.weights.final_norm_bias)
        return self._finalize_logits(self._vocabulary(hidden))

    def generate_paged(
        self,
        prompt_ids: "np.ndarray",
        pool: "Any",
        seq_id: str,
        max_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: "int | None" = None,
        seed: "int | None" = None,
    ) -> "list[int]":
        """
        Autoregressively generate tokens using paged KV attention.

        Writes all KV into *pool* under *seq_id* and calls
        :meth:`forward_paged` for every decode step.  The pool is
        **not** freed after generation — call ``pool.free_sequence(seq_id)``
        when done.

        Args:
            prompt_ids: Prompt token ids.
            pool: Live :class:`~aether.runtime.paged_kv_cache.PagedKVPool`.
            seq_id: Unique sequence identifier (must already be allocated in pool).
            max_tokens: Maximum new tokens.
            temperature: 0 = greedy; higher = more random.
            top_k: Sampling top-k (0 = off).
            top_p: Nucleus sampling probability (1.0 = off).
            eos_token_id: Early stop on this token id.
            seed: RNG seed for reproducible sampling.

        Returns:
            Generated token id list (excluding prompt).
        """
        rng = np.random.default_rng(seed)
        ids = np.ascontiguousarray(prompt_ids, dtype=np.int64).reshape(-1)
        causal_offset = 0

        # Prefill
        logits = self.forward_paged(ids, pool=pool, seq_id=seq_id, causal_offset=0, last_only=True)
        causal_offset = int(ids.size)

        generated: list[int] = []
        next_logits = logits[-1]  # last position

        for _ in range(max_tokens):
            next_id = int(self._sample(next_logits, temperature=temperature, top_k=top_k, top_p=top_p, rng=rng))
            generated.append(next_id)
            if eos_token_id is not None and next_id == eos_token_id:
                break
            next_arr = np.array([next_id], dtype=np.int64)
            next_logits_all = self.forward_paged(
                next_arr, pool=pool, seq_id=seq_id, causal_offset=causal_offset
            )
            next_logits = next_logits_all[-1]
            causal_offset += 1

        return generated

    def generate(
        self,
        prompt_ids: np.ndarray,
        max_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
        grammar_session: Any | None = None,
        ttt_slots: list[dict[str, Any]] | None = None,
        adapter_id: str | None = None,
        peagle_engine: Any | None = None,
    ) -> list[int]:
        """Autoregressively generate token ids.

        Args:
            prompt_ids: Prompt token ids.
            max_tokens: Maximum new tokens to emit.
            temperature: 0 selects greedily; higher values sample more randomly.
            top_k: Restrict sampling to the k highest-probability tokens (0 = off).
            eos_token_id: Stop early when this token is produced.
            seed: Seed for reproducible sampling.

        Returns:
            The generated token ids, excluding the prompt.
        """
        return list(self.generate_iter(
            prompt_ids,
            max_tokens=max_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            eos_token_id=eos_token_id,
            seed=seed,
            grammar_session=grammar_session,
            ttt_slots=ttt_slots,
            adapter_id=adapter_id,
            peagle_engine=peagle_engine,
        ))

    def generate_with_cache(
        self,
        prompt_ids: np.ndarray,
        max_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
        grammar_session: Any | None = None,
        cache: KVCache | None = None,
        ttt_slots: list[dict[str, Any]] | None = None,
        adapter_id: str | None = None,
        peagle_engine: Any | None = None,
    ) -> tuple[list[int], KVCache]:
        """Generate tokens while accepting and returning an incremental KV cache.

        ``prompt_ids`` is interpreted as the next uncached suffix when
        ``cache`` is supplied.  The caller is responsible for proving that the
        suffix follows the sequence represented by that cache.  This explicit
        contract prevents accidental reuse across unrelated requests.
        """
        generated: list[int] = []
        final_cache: list[KVCache | None] = [cache]

        def remember(updated: KVCache) -> None:
            final_cache[0] = updated

        generated.extend(
            self.generate_iter(
                prompt_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                eos_token_id=eos_token_id,
                seed=seed,
                grammar_session=grammar_session,
                cache=cache,
                cache_callback=remember,
                ttt_slots=ttt_slots,
                adapter_id=adapter_id,
                peagle_engine=peagle_engine,
            )
        )
        if final_cache[0] is None:
            raise RuntimeError("generation completed without producing a KV cache")
        return generated, final_cache[0]

    def generate_iter(
        self,
        prompt_ids: np.ndarray,
        max_tokens: int = 16,
        temperature: float = 0.0,
        top_k: int = 0,
        top_p: float = 1.0,
        eos_token_id: int | None = None,
        seed: int | None = None,
        grammar_session: Any | None = None,
        cache: KVCache | None = None,
        cache_callback: Any | None = None,
        ttt_slots: list[dict[str, Any]] | None = None,
        adapter_id: str | None = None,
        peagle_engine: Any | None = None,
    ) -> Any:
        """Yield generated token IDs as they are produced.

        This is the streaming counterpart to :meth:`generate_with_cache`.  It
        executes one decoder step before yielding each token, so callers can
        transport actual incremental output instead of slicing a completed
        response.  ``cache_callback`` receives the final cache after normal
        completion and is intentionally not called when generation raises.
        """
        # Normalized once per request: a checkpoint may declare several stop
        # ids (an instruct model's turn delimiter is often not its eos_token),
        # and every engine must agree on what stopping means.
        stops = stop_token_set(eos_token_id)
        ids = np.ascontiguousarray(prompt_ids, dtype=np.int64).reshape(-1)
        # Preserve validation of explicit seeds even for greedy requests.
        rng = None if temperature <= 0.0 and seed is None else np.random.default_rng(seed)
        # A returned or supplied cache must still consume the last token.
        # Side-effectful adapters retain their original call sequence.
        finish_cache = (cache is not None or cache_callback is not None
                        or ttt_slots is not None or peagle_engine is not None)
        if cache is None:
            if ids.size == 0:
                raise ValueError("generate_iter() requires prompt tokens for a new cache")
            cache = KVCache(num_layers=self.weights.num_layers)
            cache._retain_outputs = finish_cache
            # Bound speculative reservation when callers request very long outputs.
            cache.reserve(int(ids.size) + min(128, max(0, int(max_tokens) - int(not finish_cache))))
        if ids.size:
            logits, cache = self.forward(
                ids, cache, ttt_slots=ttt_slots, adapter_id=adapter_id, last_only=True
            )
        elif cache.last_logits is not None:
            logits = cache.last_logits.reshape(1, -1)
        else:
            raise ValueError("provided KV cache has no logits for an empty prompt suffix")

        context_tokens = ids.tolist() if peagle_engine is not None else []
        generated_count = 0
        while generated_count < max(0, max_tokens):
            # Compiled MTP heads are connected to the real target engine only
            # for exact greedy decoding.  Each proposed token is verified by
            # the target argmax before it is emitted and the KV cache is
            # advanced with the verified token.  Sampling and grammar modes
            # retain the ordinary one-token path because their acceptance
            # semantics are different.
            if (
                peagle_engine is not None
                and temperature <= 0.0
                and grammar_session is None
                and cache.last_hidden is not None
                and not getattr(peagle_engine, "should_disable_speculation", lambda: False)()
            ):
                remaining = max(0, max_tokens - generated_count)
                try:
                    proposals = peagle_engine.draft_tokens(
                        cache.last_hidden,
                        context_tokens,
                        limit=min(remaining, getattr(peagle_engine, "draft_K", remaining)),
                    )
                except Exception:
                    # An unusable or stale draft artifact must never fabricate
                    # output or fail an otherwise valid target model.  Fall
                    # back to ordinary target decoding for this cycle.
                    proposals = []
                if proposals:
                    accepted = 0
                    for proposal in proposals:
                        target_logits = np.asarray(logits[-1], dtype=np.float32)
                        target_token = self.kernels.argmax(target_logits)
                        next_token = int(proposal) if int(proposal) == target_token else target_token
                        if int(proposal) == target_token:
                            accepted += 1
                        yield next_token
                        generated_count += 1
                        context_tokens.append(next_token)
                        self._speculative_stats["draft_tokens"] += 1
                        self._speculative_stats["accepted_tokens"] += int(int(proposal) == target_token)
                        if next_token in stops:
                            generated_count = max_tokens
                            break
                        logits, cache = self.forward(
                            np.array([next_token], dtype=np.int64),
                            cache,
                            ttt_slots=ttt_slots,
                            adapter_id=adapter_id,
                        )
                        if generated_count >= max_tokens:
                            break
                    self._speculative_stats["cycles"] += 1
                    continue

            next_logits = np.asarray(logits[-1], dtype=np.float32)
            if grammar_session is not None:
                next_logits = next_logits.copy()
                allowed = _grammar_mask(grammar_session, next_logits.size)
                if not np.any(allowed):
                    raise ValueError("Grammar FSM has no valid next token")
                next_logits[~allowed] = -np.inf
            next_token = self._sample(next_logits, temperature, top_k, top_p, rng)
            if grammar_session is not None and grammar_session.advance(next_token) < 0:
                raise ValueError("The CPU engine produced a token rejected by the grammar FSM")
            yield next_token
            generated_count += 1
            if peagle_engine is not None:
                context_tokens.append(next_token)
            if grammar_session is not None and getattr(grammar_session, "is_accepting", lambda: False)():
                break
            if next_token in stops or (generated_count >= max_tokens and not finish_cache):
                break
            # The next call only needs the token ID and KV rows.
            del next_logits, logits
            logits, cache = self.forward(
                np.array([next_token], dtype=np.int64), cache, ttt_slots=ttt_slots, adapter_id=adapter_id
            )

        if cache_callback is not None:
            cache_callback(cache)

    def speculative_stats(self) -> dict[str, int | float]:
        """Return measured exact-greedy MTP verification counters."""
        draft = int(self._speculative_stats["draft_tokens"])
        accepted = int(self._speculative_stats["accepted_tokens"])
        return {
            "draft_tokens": draft,
            "accepted_tokens": accepted,
            "cycles": int(self._speculative_stats["cycles"]),
            "acceptance_rate": accepted / max(1, draft),
        }

    def _sample(
        self,
        logits: np.ndarray,
        temperature: float,
        top_k: int,
        top_p: float,
        rng: np.random.Generator | None,
    ) -> int:
        """Choose the next token from a logit vector."""
        if not 0.0 < top_p <= 1.0:
            raise ValueError(f"top_p must be in (0, 1], got {top_p}")
        if temperature <= 0.0:
            return self.kernels.argmax(logits)
        if rng is None:
            raise ValueError("sampling requires a random number generator")
        scaled = logits.astype(np.float32) / np.float32(temperature)
        if top_k > 0:
            k = min(top_k, scaled.size)
            cutoff = np.partition(scaled, -k)[-k]
            scaled = np.where(scaled < cutoff, np.float32(-np.inf), scaled)
        if top_p < 1.0:
            order = np.argsort(scaled)[::-1]
            ordered = scaled[order]
            probabilities = self.kernels.softmax(ordered.reshape(1, -1)).reshape(-1)
            cumulative = np.cumsum(probabilities)
            keep = cumulative <= np.float32(top_p)
            # Always retain the first token crossing the threshold.
            crossing = int(np.searchsorted(cumulative, top_p, side="right"))
            if crossing < keep.size:
                keep[crossing] = True
            scaled = np.where(np.isin(np.arange(scaled.size), order[keep]), scaled, np.float32(-np.inf))
        probabilities = self.kernels.softmax(scaled.reshape(1, -1)).reshape(-1)
        # Renormalise: softmax over a masked vector can drift by a few ulps.
        probabilities = probabilities / probabilities.sum()
        return int(rng.choice(probabilities.size, p=probabilities))

    def __repr__(self) -> str:
        backend = "native" if self.kernels.is_native else "numpy"
        return (
            f"CPUExecutionEngine(layers={self.weights.num_layers}, "
            f"hidden={self.weights.hidden_size}, heads={self.num_heads}, "
            f"kv_heads={self.num_kv_heads}, kernels={backend})"
        )
