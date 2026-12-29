"""
Load a compiled AEG package into an executable CPU engine.

Bridges :class:`~aether.core.aeg_format.AEGPackage` (on-disk artifact) and
:class:`~aether.runtime.cpu_engine.CPUExecutionEngine` (executable model): reads
the weight blob, dequantizes each tensor, groups them into per-layer structures,
and returns an engine that can generate tokens.

Weight naming
-------------
Tensors are matched by the ``(layer_index, component)`` key produced by
:meth:`~aether.compiler.stage1_ingestion.ingestion.IngestionPipeline._normalise_weight_name`,
so a package built from any supported checkpoint layout loads without per-family
special cases.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
from typing import TYPE_CHECKING, Any

import numpy as np

from aether.core.exceptions import AEGFormatError
from aether.kernels.native_cpu import NativeCPUKernels, get_native_kernels
from aether.runtime.cpu_engine import (
    CPUExecutionEngine,
    ExpertWeights,
    LayerWeights,
    ModelWeights,
)
from aether.runtime.mla_engine import (
    MLAExecutionEngine, MLAExpertWeights, MLALayerWeights, MLAModelWeights,
)
from aether.runtime.mamba_engine import MambaExecutionEngine, MambaLayerWeights, MambaModelWeights
from aether.runtime.mamba2_engine import Mamba2ExecutionEngine, Mamba2LayerWeights, Mamba2ModelWeights
from aether.runtime.rwkv_engine import RWKVExecutionEngine, RWKVLayerWeights, RWKVModelWeights
from aether.runtime.hybrid_engine import HybridExecutionEngine, HybridLayerWeights, HybridModelWeights, ScanFeedForward

from aether.runtime.encoder_engine import EncoderExecutionEngine, EncoderLayerWeights, EncoderModelWeights
from aether.runtime.seq2seq_engine import Seq2SeqDecoderLayer, Seq2SeqExecutionEngine, Seq2SeqLayer
from aether.utils.logging import get_logger

if TYPE_CHECKING:
    from numpy.typing import NDArray

logger = get_logger(__name__)

__all__ = [
    "AEGLoadError",
    "build_paged_kv_pool_for_engine",
    "load_engine_from_package",
    "load_engine_from_path",
    "package_is_runnable",
]


class AEGLoadError(AEGFormatError):
    """Raised when a package cannot be turned into an executable engine."""


def build_paged_kv_pool_for_engine(
    package: "Any",
    engine: "CPUExecutionEngine",
    *,
    max_seqs: int = 64,
    max_pages: int = 1024,
    device: str = "cpu",
) -> "Any":
    """
    Build a :class:`~aether.runtime.paged_kv_cache.PagedKVPool` from the
    compiled KV cache plan stored in *package*.

    :class:`~aether.compiler.stage2_optimizer.optimizer.KVCacheStructuringPass`
    writes ``block_size``, ``num_heads``, and ``head_dim`` into KV-cache graph
    nodes.  This function reads those values, falls back to the engine's own
    attributes when the graph is absent, and constructs a live pool ready to
    be passed to :meth:`~aether.runtime.cpu_engine.CPUExecutionEngine.forward_paged`.

    Args:
        package: A loaded :class:`~aether.core.aeg_format.AEGPackage`.
        engine: The :class:`~aether.runtime.cpu_engine.CPUExecutionEngine`
            that will use this pool.
        max_seqs: Maximum number of simultaneously active sequences.
        max_pages: Total page budget for the pool.
        device: ``"cpu"`` (GPU pools are not yet supported).

    Returns:
        A configured :class:`~aether.runtime.paged_kv_cache.PagedKVPool`
        with the block size and head geometry matching the compiled plan.
    """
    from aether.runtime.paged_kv_cache import PagedKVPool

    # Defaults from the engine in case the graph has no KV metadata
    num_layers = len(engine.weights.layers)
    num_kv_heads = engine.num_kv_heads
    head_dim = engine.head_dim
    block_size = 16  # KVCacheStructuringPass default

    # Try to read from the compiled graph metadata
    try:
        metadata = getattr(package, "metadata", None) or {}
        if callable(metadata):
            metadata = {}
        # KVCacheStructuringPass writes kv_cache nodes into the graph; the
        # pass report is persisted in graph/metadata.json under "pass_reports"
        pass_reports = metadata.get("pass_reports", {})
        kv_report = pass_reports.get("kv_cache_structuring", {})
        kv_details = kv_report.get("details", {})
        if kv_details.get("kv_cache_nodes_added", 0) > 0:
            # Block size was fixed at 16 in KVCacheStructuringPass
            block_size = int(kv_details.get("block_size", block_size))
        # Also check the compiled graph nodes directly
        graph_path = getattr(package, "root", None)
        if graph_path is not None:
            import json
            meta_path = graph_path / "graph" / "metadata.json"
            if meta_path.is_file():
                graph_meta = json.loads(meta_path.read_text(encoding="utf-8"))
                kv_nodes = [
                    v for v in graph_meta.get("nodes", {}).values()
                    if isinstance(v, dict) and v.get("node_type") == "kv_cache"
                ]
                if kv_nodes:
                    first = kv_nodes[0]
                    attrs = first.get("attributes", {})
                    block_size = int(attrs.get("block_size", block_size))
                    num_kv_heads = int(attrs.get("num_heads", num_kv_heads))
                    head_dim = int(attrs.get("head_dim", head_dim))
    except Exception as _meta_err:  # noqa: BLE001
        logger.debug(
            "Could not read KV cache plan from graph metadata (%s); using engine defaults",
            _meta_err,
        )

    pool = PagedKVPool(
        num_layers=num_layers,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        page_size=block_size,
        max_pages=max_pages,
        device=device,
    )
    logger.info(
        "Built PagedKVPool: %d layers × %d kv_heads × %d head_dim, "
        "block_size=%d, max_pages=%d",
        num_layers, num_kv_heads, head_dim, block_size, max_pages,
    )
    return pool


#: Graph-node component names required for each transformer layer, mapped to the
#: :class:`LayerWeights` field they populate.
_LAYER_COMPONENTS: dict[str, str] = {
    "rmsnorm": "attention_norm",
    "qkv": "q_proj",
    "out_proj": "o_proj",
    "ffn_norm": "ffn_norm",
    "gate_proj": "gate_proj",
    "ffn": "down_proj",
}


def package_is_runnable(package: Any) -> bool:
    """Return True when a package carries enough weights to execute.

    Cheap to call: it reads the weight index but never the tensor payloads.
    Fails closed on artifacts that were never properly finalized: a pending
    graph hash, a placeholder architecture, or a missing per-layer tensor
    set can never be runnable.
    """
    try:
        # This helper is part of the public loader surface, so accept the same
        # path forms as ``load_engine_from_path``.  Previously callers had to
        # know the internal AEGPackage type even though the function's name
        # and documentation describe an artifact check.
        if isinstance(package, (str, Path)):
            from aether.core.aeg_format import AEGPackage

            package_path = Path(package)
            if package_path.is_file():
                package = AEGPackage.load_from_archive(package_path)
            else:
                package = AEGPackage(package_path).load()
        manifest = getattr(package, "manifest", None)
        if manifest is not None:
            if getattr(manifest, "graph_hash", "") == "sha256:pending":
                return False
            architecture = getattr(manifest, "architecture", None)
            layers = int(getattr(architecture, "layers", 0) or 0) if architecture else 0
            if layers <= 0:
                return False
        if not package.has_weights:
            return False
        store = package.weight_store()
        # has_weights only checks that the blob file exists; we also need at
        # least one indexed tensor entry to confirm weights were actually written.
        names = set(store.entries)
        if not names:
            return False
    except (AEGFormatError, OSError):
        return False
    return any(name.endswith("embedding") or "embed" in name for name in names)


def load_engine_from_path(
    aeg_path: Path | str, *, prepare_native_kernels: bool = True,
    allow_uncertified: bool = False,
) -> CPUExecutionEngine:
    """Open an authenticated AEG; optional accelerator bootstrap skips CPU builds."""
    from aether.core.aeg_format import AEGPackage

    package = AEGPackage(Path(aeg_path))
    package.load()
    return load_engine_from_package(
        package, prepare_native_kernels=prepare_native_kernels,
        allow_uncertified=allow_uncertified,
    )


def load_engine_from_package(
    package: Any, *, prepare_native_kernels: bool = True, allow_uncertified: bool = False,
) -> CPUExecutionEngine:
    """Build a :class:`CPUExecutionEngine` from a loaded AEG package.

    Args:
        package: A loaded :class:`~aether.core.aeg_format.AEGPackage`.
        prepare_native_kernels: Prepare native CPU execution when true. False
            deserializes the identical authenticated model with an independent
            NumPy provider, for wrapping in an accelerator executor.
        allow_uncertified: Explicit diagnostic execution of an artifact lacking
            numerical evidence. Recorded failures and invalid reports still refuse.

    Returns:
        An engine ready to run :meth:`~CPUExecutionEngine.generate`.

    Raises:
        AEGLoadError: If the package has no weights or is missing tensors the
            forward pass requires.
    """
    # Loading a manifest is not sufficient: verify every declared payload
    # before any weight or packaged-kernel data reaches execution. This also
    # protects callers that use the loader directly instead of Runtime.
    package.verify_integrity()
    from aether.backends.artifact_validation import validate_aeg_evaluation

    validate_aeg_evaluation(package, allow_uncertified=allow_uncertified)
    if not package.has_weights:
        msg = (
            f"AEG package at {package.root} contains no weights; it was compiled "
            f"graph-only and cannot run inference"
        )
        raise AEGLoadError(msg)

    architecture = _architecture_dict(package)
    if bool(architecture.get("is_encoder_decoder", False)):
        return _load_seq2seq_engine_from_package(package, architecture)
    if bool(architecture.get("is_encoder", False)):
        return _load_encoder_engine_from_package(package, architecture)
    # Every decoder family uses the same vocabulary contract even when its
    # execution engine is specialized (MLA, Mamba, RWKV, or hybrid). Validate
    # it before dispatch so a stale manifest cannot be hidden by a specialized
    # loader.
    _validate_decoder_vocabulary_contract(package, architecture)
    if str(architecture.get("attention_type", "") or "").upper() == "MLA":
        return _load_mla_engine_from_package(package, architecture)
    if architecture.get("ssm_variant") == "selective_scan":
        return _load_mamba_engine_from_package(package, architecture)
    if architecture.get("ssm_variant") == "hybrid_selective_scan":
        return _load_hybrid_engine_from_package(
            package, architecture, prepare_native_kernels=prepare_native_kernels
        )
    if architecture.get("ssm_variant") == "ssd":
        return _load_mamba2_engine_from_package(package, architecture)
    if architecture.get("ssm_variant") == "rwkv_time_mix":
        return _load_rwkv_engine_from_package(package, architecture)
    num_layers = int(architecture.get("layers", 0) or 0)
    num_heads = int(architecture.get("num_attention_heads", 0) or 0)
    if num_layers <= 0 or num_heads <= 0:
        msg = (
            f"AEG manifest declares layers={num_layers}, heads={num_heads}; "
            f"both must be positive to build an engine"
        )
        raise AEGLoadError(msg)
    num_kv_heads = int(architecture.get("num_kv_heads") or num_heads)

    storage_by_layer: dict[int, dict[str, tuple[str, Any, Any]]] = {}
    tensors = _dequantized_by_key(
        package,
        portable_hidden=0 if prepare_native_kernels else int(architecture.get("hidden_size") or 0),
        storage_by_layer=storage_by_layer,
    )
    embedding = _require(tensors, (None, "embedding"), "token embedding")
    hidden_size = int(embedding.shape[1])

    # Hard architecture invariants: the rebuilt engine must describe exactly
    # the model the manifest declares. A mismatch means the artifact is not
    # the compiled source model and must never reach execution.
    manifest_hidden = int(architecture.get("hidden_size", 0) or 0)
    if manifest_hidden > 0 and manifest_hidden != hidden_size:
        raise AEGLoadError(
            f"Hidden size invariant violated: manifest declares {manifest_hidden} "
            f"but the embedding tensor has hidden dimension {hidden_size}"
        )
    manifest_vocab = int(architecture.get("vocab_size", 0) or 0)
    if manifest_vocab > 0 and manifest_vocab != int(embedding.shape[0]):
        raise AEGLoadError(
            f"Vocabulary invariant violated: manifest declares vocab_size="
            f"{manifest_vocab} but the embedding tensor has {int(embedding.shape[0])} rows"
        )
    for name, tensor in ((k, v) for k, v in tensors.items() if k[0] is not None):
        if tensor.ndim == 2 and name[1] in ("q_proj", "k_proj", "v_proj") and tensor.shape[1] != hidden_size:
            raise AEGLoadError(
                f"Layer {name[0]} {name[1]} input feature dimension {tensor.shape[1]} "
                f"does not match hidden size {hidden_size}"
            )
        if tensor.ndim == 2 and name[1] == "o_proj" and tensor.shape[0] != hidden_size:
            raise AEGLoadError(
                f"Layer {name[0]} o_proj output feature dimension {tensor.shape[0]} "
                f"does not match hidden size {hidden_size}"
            )

    layers: list[LayerWeights] = []
    for index in range(num_layers):
        layer = _build_layer(
            tensors,
            index,
            hidden_size,
            num_heads,
            num_kv_heads,
            ffn_type=str(architecture.get("ffn_type", "SwiGLU") or "SwiGLU"),
            num_experts=int(architecture.get("num_experts", 0) or 0),
            num_activated_experts=int(
                architecture.get("num_activated_experts", 0) or 0
            ),
            parallel_residual=bool(architecture.get("parallel_residual", False)),
            norm_placement=(
                "sandwich"
                if str(architecture.get("norm_placement", "pre")).lower() == "sandwich_glm"
                else str(architecture.get("norm_placement", "pre") or "pre")
            ),
            qk_norm_scope=str(architecture.get("qk_norm_scope", "head") or "head"),
            num_kv_heads_for_norm=num_kv_heads,
            is_moe_layer=(
                bool(architecture.get("is_moe", False))
                and (
                    architecture.get("moe_layer_indices") is None
                    or index in architecture.get("moe_layer_indices", [])
                )
            ),
        )
        # Record source storage metadata without activating encoded dispatch.
        # These projections have already been decoded through their full codec,
        # including block sizes, codebooks, biased codes and padded tails.
        layer_quant = storage_by_layer.get(index)
        if layer_quant:
            layer.storage_quant_meta = layer_quant
            logger.debug(
                "Layer %d: decoded source quantization for %s",
                index, ", ".join(sorted(layer_quant.keys()))
            )
        layers.append(layer)
    if len(layers) != num_layers:  # defensive: loop above always satisfies this
        raise AEGLoadError(
            f"Layer count invariant violated: built {len(layers)} layers, "
            f"manifest declares {num_layers}"
        )
    # The weight store must describe exactly the manifest's layer count: a
    # blob containing layer tensors beyond num_layers-1 means the manifest
    # understates the model (the silent 4-layer -> 1-layer failure mode).
    max_stored_layer = max(
        (key[0] for key in tensors if key[0] is not None and key[0] >= 0), default=-1
    )
    if max_stored_layer != num_layers - 1:
        raise AEGLoadError(
            f"Layer count invariant violated: manifest declares {num_layers} layers "
            f"but the weight store contains tensors for layers 0..{max_stored_layer}"
        )

    # Models with tied embeddings ship no separate lm_head; reuse the embedding.
    lm_head = tensors.get((None, "lm_head"))
    if lm_head is None:
        if not bool(architecture.get("tie_word_embeddings", True)):
            raise AEGLoadError(
                "untied decoder AEG is missing the required lm_head tensor"
            )
        lm_head = embedding
        logger.debug("No lm_head tensor found; using tied embedding weights")

    final_norm = _require(tensors, (None, "final_norm"), "final norm")
    final_norm_bias = tensors.get((None, "final_norm_bias"))
    embedding_norm = tensors.get((None, "embedding_norm"))
    embedding_norm_bias = tensors.get((None, "embedding_norm_bias"))
    position_embedding = tensors.get((None, "position_embedding"))
    position_type = str(architecture.get("position_type", "RoPE") or "RoPE").lower()
    if position_type in {"absolute", "learned", "learned_absolute"} and position_embedding is None:
        raise AEGLoadError("AEG package is missing the declared absolute position embedding")
    if bool(architecture.get("embedding_norm", False)) and embedding_norm is None:
        raise AEGLoadError("AEG package is missing the declared embedding normalization")

    weights = ModelWeights(
        embedding=embedding,
        layers=layers,
        final_norm=_norm_vector(final_norm, hidden_size),
        lm_head=lm_head,
        position_embedding=(
            np.ascontiguousarray(position_embedding, dtype=np.float32)
            if position_embedding is not None else None
        ),
        embedding_norm=(
            np.asarray(embedding_norm, dtype=np.float32).reshape(-1)
            if embedding_norm is not None else None
        ),
        embedding_norm_bias=(
            np.asarray(embedding_norm_bias, dtype=np.float32).reshape(-1)
            if embedding_norm_bias is not None else None
        ),
        final_norm_bias=(
            np.asarray(final_norm_bias, dtype=np.float32).reshape(-1)
            if final_norm_bias is not None else None
        ),
        rope_theta=float(architecture.get("rope_theta", 10000.0) or 10000.0),
        norm_eps=_normalization_epsilon(architecture),
        norm_type=str(architecture.get("norm_type", "RMSNorm") or "RMSNorm"),
        ffn_type=str(architecture.get("ffn_type", "SwiGLU") or "SwiGLU"),
        position_type=str(architecture.get("position_type", "RoPE") or "RoPE"),
        parallel_residual=bool(architecture.get("parallel_residual", False)),
        attention_layers=(
            [str(value) for value in architecture["attention_layers"]]
            if isinstance(architecture.get("attention_layers"), list) else None
        ),
        attention_window=(
            int(architecture["attention_window"])
            if architecture.get("attention_window") is not None else None
        ),
        **_execution_numerics(architecture),
    )
    kernels = _prepare_native_kernels(package) if prepare_native_kernels else NativeCPUKernels.reference()
    engine = CPUExecutionEngine(
        weights,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        kernels=kernels,
        sparse_attention_plan=_runtime_sparse_attention_plan(package.metadata, num_heads),
        semantic_kv_plan=_runtime_semantic_kv_plan(package.metadata, num_layers),
        cross_layer_kv_plan=_runtime_cross_layer_kv_plan(package.metadata, num_layers),
    )
    logger.info(
        "Loaded executable engine from %s (%d layers, hidden=%d, heads=%d/%d)",
        package.root.name,
        num_layers,
        hidden_size,
        num_heads,
        num_kv_heads,
    )
    return engine


def _load_mla_engine_from_package(
    package: Any, architecture: dict[str, Any]
) -> MLAExecutionEngine:
    """Load the model-generic MLA CPU executor from authenticated tensors."""
    from aether.attention.mla import MLAConfig

    tensors = _dequantized_by_key(package)
    embedding = _require(tensors, (None, "embedding"), "token embedding")
    final_norm = _require(tensors, (None, "final_norm"), "final norm")
    lm_head = tensors.get((None, "lm_head"), embedding)
    layers: list[MLALayerWeights] = []
    for index in range(int(architecture.get("layers", 0) or 0)):
        prefix = (index, "")
        required = {
            "attention_norm": _require(tensors, (index, "attention_norm"), f"MLA layer {index} attention norm"),
            "ffn_norm": _require(tensors, (index, "ffn_norm"), f"MLA layer {index} FFN norm"),
            "o_proj": _require(tensors, (index, "o_proj"), f"MLA layer {index} output projection"),
            "q_a_proj": _require(tensors, (index, "q_a_proj"), f"MLA layer {index} q_a projection"),
            "q_b_proj": _require(tensors, (index, "q_b_proj"), f"MLA layer {index} q_b projection"),
            "kv_a_proj": _require(tensors, (index, "kv_a_proj"), f"MLA layer {index} kv_a projection"),
            "kv_b_proj": _require(tensors, (index, "kv_b_proj"), f"MLA layer {index} kv_b projection"),
            "k_rope_proj": _require(tensors, (index, "k_rope_proj"), f"MLA layer {index} RoPE projection"),
            "q_a_norm": _require(tensors, (index, "q_a_norm"), f"MLA layer {index} q_a norm"),
            "kv_a_norm": _require(tensors, (index, "kv_a_norm"), f"MLA layer {index} kv_a norm"),
        }
        up = tensors.get((index, "up_proj"))
        moe_indices = architecture.get("moe_layer_indices")
        is_moe_layer = bool(architecture.get("is_moe", False)) and (
            moe_indices is None or index in {int(value) for value in moe_indices}
        )
        router = tensors.get((index, "moe_router")) if is_moe_layer else None
        experts: list[MLAExpertWeights] = []
        if is_moe_layer:
            if router is None:
                raise AEGLoadError(f"MLA MoE layer {index} is missing its router tensor")
            expert_count = int(architecture.get("num_experts", 0) or 0)
            if expert_count <= 0:
                raise AEGLoadError(f"MLA MoE layer {index} has no declared expert count")
            for expert_index in range(expert_count):
                gate = _require(tensors, (index, f"expert_{expert_index}_gate_proj"), f"MLA layer {index} expert {expert_index} gate projection")
                expert_up = _require(tensors, (index, f"expert_{expert_index}_up_proj"), f"MLA layer {index} expert {expert_index} up projection")
                down = _require(tensors, (index, f"expert_{expert_index}_down_proj"), f"MLA layer {index} expert {expert_index} down projection")
                experts.append(MLAExpertWeights(
                    gate_proj=np.asarray(gate, dtype=np.float32),
                    up_proj=np.asarray(expert_up, dtype=np.float32),
                    down_proj=np.asarray(down, dtype=np.float32),
                ))
            ffn_in = ffn_out = None
        else:
            ffn_in = _require(tensors, (index, "gate_proj"), f"MLA layer {index} FFN input")
            ffn_out = _require(tensors, (index, "down_proj"), f"MLA layer {index} FFN output")
        mla = {
            "q_a_proj.weight": np.asarray(required["q_a_proj"], dtype=np.float32),
            "q_b_proj.weight": np.asarray(required["q_b_proj"], dtype=np.float32),
            "kv_a_proj.weight": np.asarray(required["kv_a_proj"], dtype=np.float32),
            "kv_b_proj.weight": np.asarray(required["kv_b_proj"], dtype=np.float32),
            "k_rope_proj.weight": np.asarray(required["k_rope_proj"], dtype=np.float32),
            "q_a_norm.weight": _norm_vector(required["q_a_norm"], int(required["q_a_norm"].size)),
            "kv_a_norm.weight": _norm_vector(required["kv_a_norm"], int(required["kv_a_norm"].size)),
        }
        layers.append(MLALayerWeights(
            attention_norm=_norm_vector(required["attention_norm"], int(embedding.shape[1])),
            ffn_norm=_norm_vector(required["ffn_norm"], int(embedding.shape[1])),
            o_proj=np.asarray(required["o_proj"], dtype=np.float32),
            ffn_in=None if ffn_in is None else np.asarray(ffn_in, dtype=np.float32),
            ffn_out=None if ffn_out is None else np.asarray(ffn_out, dtype=np.float32),
            ffn_up=None if up is None else np.asarray(up, dtype=np.float32),
            mla=mla,
            router=None if router is None else np.asarray(router, dtype=np.float32),
            experts=experts,
            num_activated_experts=int(architecture.get("num_activated_experts", 1) or 1),
        ))
    config = MLAConfig(
        kv_lora_rank=int(architecture.get("mla_kv_lora_rank") or 0),
        q_lora_rank=int(architecture.get("mla_q_lora_rank") or 0),
        qk_nope_head_dim=int(architecture.get("mla_qk_nope_head_dim") or 0),
        qk_rope_head_dim=int(architecture.get("mla_qk_rope_head_dim") or 0),
        v_head_dim=int(architecture.get("mla_v_head_dim") or 0),
        num_heads=int(architecture.get("num_attention_heads") or 0),
        num_kv_heads=int(architecture.get("num_kv_heads") or architecture.get("num_attention_heads") or 0),
        rope_theta=float(architecture.get("rope_theta", 10000.0) or 10000.0),
    )
    if min(config.kv_lora_rank, config.q_lora_rank, config.qk_nope_head_dim, config.qk_rope_head_dim, config.v_head_dim, config.num_heads) <= 0:
        raise AEGLoadError("MLA manifest contains incomplete latent-attention geometry")
    return MLAExecutionEngine(
        MLAModelWeights(
            embedding=np.asarray(embedding, dtype=np.float32),
            layers=layers,
            final_norm=_norm_vector(final_norm, int(embedding.shape[1])),
            lm_head=np.asarray(lm_head, dtype=np.float32),
            norm_eps=_normalization_epsilon(architecture),
            norm_type=str(architecture.get("norm_type", "RMSNorm") or "RMSNorm"),
            ffn_type=str(architecture.get("ffn_type", "SwiGLU") or "SwiGLU"),
        ),
        config,
    )


def _load_mamba_engine_from_package(
    package: Any, architecture: dict[str, Any]
) -> MambaExecutionEngine:
    """Load a Mamba selective-scan engine from the canonical AEG tensors."""
    tensors = _dequantized_by_key(package)
    embedding = _require(tensors, (None, "embedding"), "token embedding")
    final_norm = _require(tensors, (None, "final_norm"), "final norm")
    lm_head = tensors.get((None, "lm_head"), embedding)
    hidden = int(embedding.shape[1])

    def norm_vector(value: Any, description: str) -> NDArray[np.float32]:
        vector = np.asarray(value, dtype=np.float32)
        if vector.shape != (hidden,):
            raise AEGLoadError(
                f"Mamba-1 {description} has shape {vector.shape}; expected ({hidden},). "
                "Recompile the original checkpoint to preserve its learned norms."
            )
        return vector

    layers: list[MambaLayerWeights] = []
    for index in range(int(architecture.get("layers", 0) or 0)):
        def required(component: str) -> np.ndarray:
            return _require(tensors, (index, component), f"Mamba layer {index} {component}")
        layers.append(MambaLayerWeights(
            norm=norm_vector(required("ssm_norm"), f"layer {index} input norm"),
            in_proj=required("ssm_in_proj"),
            conv1d=required("ssm_conv1d"),
            x_proj=required("ssm_x_proj"),
            dt_proj=required("ssm_dt_proj"),
            a_log=required("ssm_a_log"),
            d=required("ssm_d"),
            out_proj=required("ssm_out_proj"),
            conv_bias=tensors.get((index, "ssm_conv1d_bias")),
            dt_bias=tensors.get((index, "ssm_dt_proj_bias")),
            in_proj_bias=tensors.get((index, "ssm_in_proj_bias")),
            out_proj_bias=tensors.get((index, "ssm_out_proj_bias")),
        ))
    return MambaExecutionEngine(
        MambaModelWeights(
            embedding=np.asarray(embedding, dtype=np.float32),
            layers=layers,
            final_norm=norm_vector(final_norm, "final norm"),
            lm_head=np.asarray(lm_head, dtype=np.float32),
            norm_eps=_normalization_epsilon(architecture),
            norm_type=str(architecture.get("norm_type", "RMSNorm") or "RMSNorm"),
        ),
        state_size=int(architecture.get("ssm_state_size") or 16),
        inner_size=int(architecture.get("ssm_inner_size") or hidden * 2),
        dt_rank=int(architecture.get("ssm_dt_rank") or max(1, (hidden + 15) // 16)),
        conv_kernel=int(architecture.get("ssm_conv_kernel") or 4),
    )


def _expert_bank(
    tensors: dict[tuple[int | None, str | None], np.ndarray], index: int, count: int
) -> list[ExpertWeights]:
    experts = []
    for expert_index in range(count):
        prefix = f"expert_{expert_index}_"
        gate = tensors.get((index, prefix + "gate_proj"))
        up = tensors.get((index, prefix + "up_proj"))
        down = tensors.get((index, prefix + "down_proj"))
        if gate is None or up is None or down is None:
            raise AEGLoadError(f"AEG package is missing MoE layer {index} expert {expert_index} projections")
        experts.append(ExpertWeights(
            gate_proj=np.ascontiguousarray(gate, dtype=np.float32),
            up_proj=np.ascontiguousarray(up, dtype=np.float32),
            down_proj=np.ascontiguousarray(down, dtype=np.float32),
            gate_proj_bias=tensors.get((index, prefix + "gate_proj_bias")),
            up_proj_bias=tensors.get((index, prefix + "up_proj_bias")),
            down_proj_bias=tensors.get((index, prefix + "down_proj_bias")),
        ))
    return experts


def _load_hybrid_engine_from_package(
    package: Any, architecture: dict[str, Any], *, prepare_native_kernels: bool = True
) -> HybridExecutionEngine:
    """Load a Jamba-style mixed attention/selective-scan artifact.

    The schedule is authenticated as architecture metadata and every layer is
    required to provide the tensor contract for its declared block kind. Only scheduled blocks
    are materialized. Missing active weights always fail loading.
    """
    tensors = _dequantized_by_key(package)
    embedding = _require(tensors, (None, "embedding"), "token embedding")
    final_norm = _require(tensors, (None, "final_norm"), "final norm")
    lm_head = tensors.get((None, "lm_head"), embedding)
    hidden = int(embedding.shape[1])
    num_layers = int(architecture.get("layers", 0) or 0)
    num_heads = int(architecture.get("num_attention_heads", 0) or 0)
    num_kv_heads = int(architecture.get("num_kv_heads") or num_heads)
    schedule = architecture.get("hybrid_layer_types")
    if num_layers <= 0 or num_heads <= 0 or not isinstance(schedule, list) or len(schedule) != num_layers:
        raise AEGLoadError("hybrid manifest has incomplete layer schedule or attention geometry")
    schedule = [str(value).lower() for value in schedule]
    if any(value not in {"attention", "ssm"} for value in schedule):
        raise AEGLoadError("hybrid manifest contains an unknown layer schedule entry")

    inner = int(architecture.get("ssm_inner_size") or hidden * 2)
    state = int(architecture.get("ssm_state_size") or 16)
    dt_rank = int(architecture.get("ssm_dt_rank") or max(1, (hidden + 15) // 16))
    conv_kernel = int(architecture.get("ssm_conv_kernel") or 4)
    ffn_type = str(architecture.get("ffn_type", "SwiGLU") or "SwiGLU")

    layers: list[HybridLayerWeights] = []
    normalized_scan = bool(architecture.get("hybrid_scan_ffn", False))
    expert_count = int(architecture.get("num_experts") or 0)
    top_k = int(architecture.get("num_activated_experts") or 0)
    expert_layers = architecture.get("moe_layer_indices")
    if architecture.get("is_moe") and (not normalized_scan or not 1 <= top_k <= expert_count):
        raise AEGLoadError("unsupported hybrid expert layout")
    for index, kind in enumerate(schedule):
        routed = bool(architecture.get("is_moe") and (expert_layers is None or index in expert_layers))
        if kind == "attention":
            actual = _build_layer(
                tensors, index, hidden, num_heads, num_kv_heads,
                ffn_type=ffn_type, is_moe_layer=routed,
                num_experts=expert_count, num_activated_experts=top_k,
            )
            layers.append(HybridLayerWeights(kind=kind, transformer=actual))
        else:
            def required(component: str) -> np.ndarray:
                return _require(tensors, (index, component), f"hybrid SSM layer {index} {component}")
            scan_ffn = None
            norms = None
            if normalized_scan:
                norms = (required("ssm_dt_norm"), required("ssm_b_norm"), required("ssm_c_norm"))
                if tuple(v.shape for v in norms) != ((dt_rank,), (state,), (state,)):
                    raise AEGLoadError(f"hybrid layer {index} selection norm dimension mismatch")
                scan_ffn = ScanFeedForward(norm=_norm_vector(required("ffn_norm"), hidden))
                if routed:
                    scan_ffn.router = required("moe_router")
                    scan_ffn.experts = _expert_bank(tensors, index, expert_count)
                    scan_ffn.num_activated_experts = top_k
                else:
                    scan_ffn.dense = ExpertWeights(
                        gate_proj=required("gate_proj"), up_proj=required("up_proj"),
                        down_proj=required("down_proj"),
                    )
            actual = MambaLayerWeights(
                selection_norms=norms,
                norm=_norm_vector(required("ssm_norm"), hidden),
                in_proj=required("ssm_in_proj"),
                conv1d=required("ssm_conv1d"),
                x_proj=required("ssm_x_proj"),
                dt_proj=required("ssm_dt_proj"),
                a_log=required("ssm_a_log"),
                d=required("ssm_d"),
                out_proj=required("ssm_out_proj"),
                conv_bias=tensors.get((index, "ssm_conv1d_bias")),
                dt_bias=tensors.get((index, "ssm_dt_proj_bias")),
                in_proj_bias=tensors.get((index, "ssm_in_proj_bias")),
                out_proj_bias=tensors.get((index, "ssm_out_proj_bias")),
            )
            layers.append(HybridLayerWeights(kind=kind, mamba=actual, scan_ffn=scan_ffn))

    position_embedding = tensors.get((None, "position_embedding"))
    embedding_norm = tensors.get((None, "embedding_norm"))
    embedding_norm_bias = tensors.get((None, "embedding_norm_bias"))
    final_norm_bias = tensors.get((None, "final_norm_bias"))
    position_type = str(architecture.get("position_type", "RoPE") or "RoPE")
    if position_type.lower() in {"absolute", "learned", "learned_absolute"} and position_embedding is None:
        raise AEGLoadError("hybrid artifact declares learned positions but has no position embedding")
    if bool(architecture.get("embedding_norm", False)) and embedding_norm is None:
        raise AEGLoadError("hybrid artifact declares embedding normalization but has no tensor")
    return HybridExecutionEngine(
        HybridModelWeights(
            embedding=np.asarray(embedding, dtype=np.float32),
            layers=layers,
            final_norm=_norm_vector(final_norm, hidden),
            lm_head=np.asarray(lm_head, dtype=np.float32),
            position_embedding=None if position_embedding is None else np.asarray(position_embedding, dtype=np.float32),
            embedding_norm=None if embedding_norm is None else _norm_vector(embedding_norm, hidden),
            embedding_norm_bias=None if embedding_norm_bias is None else _norm_vector(embedding_norm_bias, hidden),
            final_norm_bias=None if final_norm_bias is None else _norm_vector(final_norm_bias, hidden),
            position_type=position_type,
            rope_theta=float(architecture.get("rope_theta", 10000.0) or 10000.0),
            rope_scaling=_rope_scaling_mapping(architecture),
            original_context_length=(
                int(architecture["original_context_length"])
                if architecture.get("original_context_length") else None
            ),
            context_length=(
                int(architecture["context_length"])
                if architecture.get("context_length") else None
            ),
            norm_eps=_normalization_epsilon(architecture),
            norm_type=str(architecture.get("norm_type", "RMSNorm") or "RMSNorm"),
            ffn_type=ffn_type,
            moe_renormalize_topk=bool(architecture.get("moe_renormalize_topk", True)),
        ),
        layer_types=schedule,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        state_size=state,
        inner_size=inner,
        dt_rank=dt_rank,
        conv_kernel=conv_kernel,
        kernels=None if prepare_native_kernels else NativeCPUKernels.reference(),
    )


def _load_mamba2_engine_from_package(
    package: Any, architecture: dict[str, Any]
) -> Mamba2ExecutionEngine:
    """Load a Mamba-2/SSD engine from the canonical AEG tensors."""
    from aether.core.mamba2_parameters import Mamba2Parameters

    parameters = Mamba2Parameters.from_dict(architecture.get("ssm_runtime_parameters", {}))
    tensors = _dequantized_by_key(package)
    embedding = _require(tensors, (None, "embedding"), "token embedding")
    final_norm = _require(tensors, (None, "final_norm"), "final norm")
    lm_head = tensors.get((None, "lm_head"), embedding)
    hidden = int(embedding.shape[1])
    inner = int(architecture.get("ssm_inner_size") or hidden * 2)

    def norm_vector(value: Any, size: int, description: str) -> NDArray[np.float32]:
        # Resizing a learned scale hides a lost/colliding checkpoint tensor.
        vector = np.asarray(value, dtype=np.float32)
        if vector.shape != (size,):
            raise AEGLoadError(
                f"Mamba-2 {description} has shape {vector.shape}; expected ({size},). "
                "Recompile the original checkpoint to preserve both learned norms."
            )
        return vector

    layers: list[Mamba2LayerWeights] = []
    for index in range(int(architecture.get("layers", 0) or 0)):
        def required(component: str) -> np.ndarray:
            return _require(tensors, (index, component), f"Mamba-2 layer {index} {component}")
        layers.append(Mamba2LayerWeights(
            norm=norm_vector(required("ssm_norm"), hidden, f"layer {index} input norm"),
            in_proj=required("ssm_in_proj"),
            conv1d=required("ssm_conv1d"),
            a_log=required("ssm_a_log"),
            d=required("ssm_d"),
            dt=required("ssm_dt"),
            out_proj=required("ssm_out_proj"),
            in_proj_bias=tensors.get((index, "ssm_in_proj_bias")),
            conv_bias=tensors.get((index, "ssm_conv1d_bias")),
            output_norm=(
                norm_vector(
                    tensors[(index, "ssm_output_norm")], inner, f"layer {index} output norm"
                )
                if (index, "ssm_output_norm") in tensors else None
            ),
            out_proj_bias=tensors.get((index, "ssm_out_proj_bias")),
        ))
    heads = int(architecture.get("ssm_num_heads") or 0)
    groups = int(architecture.get("ssm_num_groups") or 1)
    head_dim = int(architecture.get("ssm_head_dim") or (inner // max(heads, 1)))
    if heads <= 0:
        raise AEGLoadError("Mamba-2 manifest is missing positive ssm_num_heads")
    return Mamba2ExecutionEngine(
        Mamba2ModelWeights(
            embedding=np.asarray(embedding, dtype=np.float32),
            layers=layers,
            final_norm=norm_vector(final_norm, hidden, "final norm"),
            lm_head=np.asarray(lm_head, dtype=np.float32),
            norm_eps=_normalization_epsilon(architecture),
            norm_type=str(architecture.get("norm_type", "RMSNorm") or "RMSNorm"),
            parameters=parameters,
        ),
        state_size=int(architecture.get("ssm_state_size") or 16),
        inner_size=inner,
        num_heads=heads,
        num_groups=groups,
        conv_kernel=int(architecture.get("ssm_conv_kernel") or 4),
        head_dim=head_dim,
    )


def _load_rwkv_engine_from_package(
    package: Any, architecture: dict[str, Any]
) -> RWKVExecutionEngine:
    """Load an RWKV time-mix engine from canonical recurrent tensors."""
    tensors = _dequantized_by_key(package)
    embedding = _require(tensors, (None, "embedding"), "token embedding")
    final_norm = _require(tensors, (None, "final_norm"), "final norm")
    lm_head = tensors.get((None, "lm_head"), embedding)
    layers: list[RWKVLayerWeights] = []
    hidden = int(embedding.shape[1])
    has_input_norm = bool(architecture.get("embedding_norm", False))
    input_norm = (_require(tensors, (None, "embedding_norm"), "RWKV input norm")
                  if has_input_norm else None)
    for index in range(int(architecture.get("layers", 0) or 0)):
        def required(component: str) -> np.ndarray:
            return _require(tensors, (index, component), f"RWKV layer {index} {component}")

        def channel(component: str) -> np.ndarray:
            value = required(component)
            if value.size != hidden:
                raise ValueError(f"RWKV layer {index} requires one {component} per channel")
            return value.reshape(-1)

        layers.append(RWKVLayerWeights(
            norm=_norm_vector(required("ssm_norm"), hidden),
            ffn_norm=_norm_vector(required("ssm_ffn_norm"), hidden),
            norm_bias=tensors.get((index, "ssm_norm_bias")),
            ffn_norm_bias=tensors.get((index, "ssm_ffn_norm_bias")),
            time_decay=channel("ssm_time_decay"), time_first=channel("ssm_time_first"),
            time_mix_k=channel("ssm_time_mix_k"), time_mix_v=channel("ssm_time_mix_v"),
            time_mix_r=channel("ssm_time_mix_r"),
            ffn_time_mix_k=channel("ssm_ffn_time_mix_k"),
            ffn_time_mix_r=channel("ssm_ffn_time_mix_r"),
            key=required("ssm_key"),
            value=required("ssm_value"), receptance=required("ssm_receptance"),
            output=required("ssm_output"), ffn_key=required("ssm_ffn_key"),
            ffn_value=required("ssm_ffn_value"), ffn_receptance=required("ssm_ffn_receptance"),
        ))
    return RWKVExecutionEngine(RWKVModelWeights(
        embedding=np.asarray(embedding, dtype=np.float32), layers=layers,
        final_norm=_norm_vector(final_norm, hidden), lm_head=np.asarray(lm_head, dtype=np.float32),
        final_norm_bias=tensors.get((None, "final_norm_bias")),
        embedding_norm=input_norm, embedding_norm_bias=tensors.get((None, "embedding_norm_bias")),
        rescale_every=int(architecture.get("rwkv_rescale_every", 0)),
        norm_eps=_normalization_epsilon(architecture),
    ))


def _load_seq2seq_engine_from_package(package: Any, architecture: dict[str, Any]) -> Seq2SeqExecutionEngine:
    """Load a T5-compatible encoder-decoder AEG from authenticated tensors."""
    from aether.quantization.formats import dequantize_tensor

    store = package.weight_store()
    tensors: dict[str, np.ndarray] = {
        name: dequantize_tensor(store.load_tensor(name)).astype(np.float32, copy=False)
        for name in store.entries
    }

    def require(name: str) -> np.ndarray:
        value = tensors.get(name)
        if value is None:
            raise AEGLoadError(f"AEG package is missing required seq2seq tensor {name!r}")
        return np.asarray(value, dtype=np.float32)

    def optional(name: str) -> np.ndarray | None:
        value = tensors.get(name)
        return None if value is None else np.asarray(value, dtype=np.float32)

    enc_count = int(architecture.get("encoder_layers") or architecture.get("layers", 0))
    dec_count = int(architecture.get("decoder_layers") or architecture.get("layers", 0))
    heads = int(architecture.get("num_attention_heads", 0))
    head_dim = int(architecture.get("head_dim") or (int(architecture.get("hidden_size", 0)) // max(heads, 1)))
    ffn_type = str(architecture.get("ffn_type", "ReLU"))

    embedding = require("embedding")
    _validate_embedding_shape(embedding.shape, architecture, context="encoder-decoder")
    lm_head = optional("lm_head")
    if lm_head is None:
        if not bool(architecture.get("tie_word_embeddings", True)):
            raise AEGLoadError("untied encoder-decoder AEG is missing lm_head")
        lm_head = embedding
    elif lm_head.ndim != 2 or lm_head.shape != embedding.shape:
        raise AEGLoadError(
            "encoder-decoder LM head invariant violated: expected shape "
            f"{tuple(embedding.shape)}, tensor has {tuple(lm_head.shape)}"
        )

    encoder_layers: list[Seq2SeqLayer] = []
    for i in range(enc_count):
        prefix = f"encoder_layer_{i}_"
        encoder_layers.append(Seq2SeqLayer(
            norm1=require(prefix + "norm1"),
            q=require(prefix + "q_proj"), k=require(prefix + "k_proj"),
            v=require(prefix + "v_proj"), o=require(prefix + "o_proj"),
            norm2=require(prefix + "norm2"),
            ffn_in=require(prefix + "ffn_in") if prefix + "ffn_in" in tensors else require(prefix + "ffn_in_0"),
            ffn_out=require(prefix + "ffn_out"),
            relative_bias=optional(prefix + "relative_attention_bias"),
            ffn_in_0=optional(prefix + "ffn_in_0"),
            ffn_in_1=optional(prefix + "ffn_in_1"),
        ))

    decoder_layers: list[Seq2SeqDecoderLayer] = []
    for i in range(dec_count):
        prefix = f"decoder_layer_{i}_"
        decoder_layers.append(Seq2SeqDecoderLayer(
            self_norm=require(prefix + "self_norm"),
            self_q=require(prefix + "self_q_proj"), self_k=require(prefix + "self_k_proj"),
            self_v=require(prefix + "self_v_proj"), self_o=require(prefix + "self_o_proj"),
            cross_norm=require(prefix + "cross_norm"),
            cross_q=require(prefix + "cross_q_proj"), cross_k=require(prefix + "cross_k_proj"),
            cross_v=require(prefix + "cross_v_proj"), cross_o=require(prefix + "cross_o_proj"),
            ffn_norm=require(prefix + "ffn_norm"),
            ffn_in=require(prefix + "ffn_in") if prefix + "ffn_in" in tensors else require(prefix + "ffn_in_0"),
            ffn_out=require(prefix + "ffn_out"),
            relative_bias=optional(prefix + "self_relative_attention_bias"),
            ffn_in_0=optional(prefix + "ffn_in_0"),
            ffn_in_1=optional(prefix + "ffn_in_1"),
        ))

    return Seq2SeqExecutionEngine(
        embedding,
        encoder_layers,
        decoder_layers,
        require("encoder_final_norm"),
        require("final_norm"),
        lm_head,
        num_heads=heads,
        head_dim=head_dim,
        norm_eps=float(architecture.get("norm_eps", 1e-6)),
        ffn_type=ffn_type,
        tie_word_embeddings=bool(architecture.get("tie_word_embeddings", True)),
        relative_attention_num_buckets=int(architecture.get("relative_attention_num_buckets", 32)),
        relative_attention_max_distance=int(architecture.get("relative_attention_max_distance", 128)),
    )


def _load_encoder_engine_from_package(
    package: Any, architecture: dict[str, Any]
) -> EncoderExecutionEngine:
    """Build the bidirectional CPU encoder from named AEG tensors."""
    from aether.core.encoder_layout import encoder_layer_sources
    from aether.quantization.formats import dequantize_tensor

    store = package.weight_store()

    def required(name: str) -> np.ndarray:
        if name not in store.entries:
            raise AEGLoadError(f"encoder AEG is missing required tensor {name!r}")
        return np.asarray(dequantize_tensor(store.load_tensor(name)), dtype=np.float32)

    def optional(name: str) -> np.ndarray | None:
        return required(name) if name in store.entries else None

    embedding = required("embedding")
    if embedding.ndim != 2:
        raise AEGLoadError("encoder embedding must be a matrix")
    declared_hidden = int(architecture.get("hidden_size", 0) or 0)
    width = architecture.get("encoder_embedding_size")
    projection = projection_bias = None
    if width is not None:
        projection = required("embedding_projection")
        projection_bias = required("embedding_projection_bias")
        if (projection.shape != (declared_hidden, width) or projection_bias.shape != (declared_hidden,)):
            raise AEGLoadError("encoder embedding projection shape mismatch")
    elif "embedding_projection" in store.entries or "embedding_projection_bias" in store.entries:
        raise AEGLoadError("undeclared encoder embedding projection")
    expected_width = width if width is not None else declared_hidden
    if expected_width and expected_width != embedding.shape[1]:
        raise AEGLoadError(
            f"encoder hidden size invariant violated: manifest={expected_width}, tensor={embedding.shape[1]}"
        )
    declared_vocab = int(architecture.get("vocab_size", 0) or 0)
    if declared_vocab and declared_vocab != int(embedding.shape[0]):
        raise AEGLoadError(
            f"encoder vocabulary invariant violated: manifest={declared_vocab}, tensor={embedding.shape[0]}"
        )

    layers: list[EncoderLayerWeights] = []
    layer_count = int(architecture.get("layers", 0) or 0)
    sources = encoder_layer_sources(layer_count, architecture.get("encoder_group_count"),
                                    architecture.get("encoder_inner_group_num", 1))
    for index in sources:
        if index < len(layers):
            layers.append(layers[index])
            continue
        prefix = f"layer_{index}_"
        layers.append(
            EncoderLayerWeights(
                q_proj=required(prefix + "q_proj"),
                k_proj=required(prefix + "k_proj"),
                v_proj=required(prefix + "v_proj"),
                o_proj=required(prefix + "o_proj"),
                attention_norm=required(prefix + "attention_norm"),
                intermediate_proj=required(prefix + "intermediate_proj"),
                output_proj=required(prefix + "output_proj"),
                output_norm=required(prefix + "output_norm"),
                q_bias=optional(prefix + "q_proj_bias"),
                k_bias=optional(prefix + "k_proj_bias"),
                v_bias=optional(prefix + "v_proj_bias"),
                o_bias=optional(prefix + "o_proj_bias"),
                intermediate_bias=optional(prefix + "intermediate_proj_bias"),
                output_bias=optional(prefix + "output_proj_bias"),
                attention_norm_bias=optional(prefix + "attention_norm_bias"),
                output_norm_bias=optional(prefix + "output_norm_bias"),
            )
        )
    if len(layers) != layer_count or layer_count <= 0:
        raise AEGLoadError("encoder manifest must declare at least one layer")
    num_heads = int(architecture.get("num_attention_heads", 0) or 0)
    weights = EncoderModelWeights(
        embedding=embedding,
        position_embedding=required("position_embedding"),
        token_type_embedding=(None if architecture.get("encoder_type_vocab_size") == 0
                              else required("token_type_embedding")),
        embedding_projection=projection,
        embedding_projection_bias=projection_bias,
        # DeBERTa v1 (interleaved QKV) scales Q. V2 scales K before BMM.
        scale_operand=(
            "query" if architecture.get("fused_qkv_layout") == "head_interleaved" else "key"
        ) if architecture.get("family") == "deberta_family" else "scores",
        embedding_norm=required("embedding_norm"),
        pooler=(optional("pooler") if architecture.get("encoder_without_pooler") is True
                or architecture.get("family") in {"electra_family", "deberta_family"}
                else required("pooler")),
        position_padding_idx=architecture.get("encoder_position_padding_idx"),
        gelu_approximate=bool(architecture.get("gelu_approximate", False)),
        layers=layers,
        embedding_norm_bias=optional("embedding_norm_bias"),
        pooler_bias=optional("pooler_bias"),
        norm_eps=_normalization_epsilon(architecture, default=1e-12),
    )
    return EncoderExecutionEngine(weights, num_heads=num_heads)


def _runtime_sparse_attention_plan(
    metadata: Any,
    num_heads: int,
) -> dict[str, Any] | None:
    """Validate and return a Pass 8 plan for the executable CPU engine."""
    if not isinstance(metadata, dict):
        return None
    plan = metadata.get("attention_head_patterns")
    if not isinstance(plan, dict) or not bool(plan.get("enabled")):
        return None
    patterns = plan.get("patterns")
    if not isinstance(patterns, list) or len(patterns) != num_heads:
        raise AEGLoadError(
            "enabled sparse attention plan must contain one pattern per attention head"
        )
    valid = {"dense", "a_shape", "vertical_slash", "block_sparse"}
    for descriptor in patterns:
        if not isinstance(descriptor, dict):
            raise AEGLoadError("sparse attention pattern must be an object")
        pattern = descriptor.get("pattern", descriptor.get("pattern_type"))
        if pattern not in valid:
            raise AEGLoadError(f"unsupported sparse attention pattern {pattern!r}")
    return plan


def _runtime_semantic_kv_plan(metadata: Any, num_layers: int) -> dict[str, Any] | None:
    """Validate and return an executable Pass 14 plan."""
    if not isinstance(metadata, dict):
        return None
    plan = metadata.get("kv_compression_plan")
    if plan is None:
        return None
    if not isinstance(plan, dict) or plan.get("format") != "aether_kv_compression_v1":
        raise AEGLoadError("semantic KV plan has an unsupported format")
    layers = plan.get("layers")
    if not isinstance(layers, list) or len(layers) != num_layers:
        raise AEGLoadError(
            f"semantic KV plan must contain exactly {num_layers} layer policies"
        )
    strategy = str(plan.get("strategy", "chunk"))
    if strategy not in {"chunk", "hybrid"}:
        raise AEGLoadError(
            f"semantic KV strategy {strategy!r} requires tokenizer boundary metadata; "
            "only chunk and hybrid plans are executable by the CPU cache"
        )
    for index, policy in enumerate(layers):
        if not isinstance(policy, dict):
            raise AEGLoadError(f"semantic KV policy {index} must be an object")
        try:
            retention = float(policy["retention_ratio"])
            chunk_size = int(policy["chunk_size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise AEGLoadError(f"invalid semantic KV policy {index}") from exc
        if not 0.0 < retention <= 1.0 or chunk_size <= 0:
            raise AEGLoadError(f"invalid semantic KV policy {index}")
    return plan


def _runtime_cross_layer_kv_plan(metadata: Any, num_layers: int) -> dict[str, Any] | None:
    """Validate and return an executable Pass 15 plan."""
    if not isinstance(metadata, dict):
        return None
    plan = metadata.get("cross_layer_kv_plan")
    if plan is None:
        return None
    if not isinstance(plan, dict) or plan.get("format") != "aether_cross_layer_kv_v1":
        raise AEGLoadError("cross-layer KV plan has an unsupported format")
    if int(plan.get("n_layers", -1)) != num_layers:
        raise AEGLoadError("cross-layer KV plan layer count does not match the model")
    groups = plan.get("sharing_groups")
    if not isinstance(groups, list):
        raise AEGLoadError("cross-layer KV plan must contain sharing_groups")
    targets: set[int] = set()
    for group in groups:
        if not isinstance(group, dict):
            raise AEGLoadError("cross-layer KV sharing group must be an object")
        source = int(group.get("src_layer", -1))
        shared = group.get("shared_with")
        if source < 0 or source >= num_layers or not isinstance(shared, list):
            raise AEGLoadError("invalid cross-layer KV source group")
        for target_value in shared:
            target = int(target_value)
            if target <= source or target >= num_layers or target in targets:
                raise AEGLoadError(
                    "cross-layer KV targets must have one earlier source layer"
                )
            targets.add(target)
    return plan


def _prepare_native_kernels(package: Any) -> NativeCPUKernels:
    # Delay discovery until a compatible package has actually failed to load.
    # Never attach an artifact's handle to the compiler/emitter singleton.
    return _load_packaged_native_kernels(package, None)


def _load_packaged_native_kernels(package: Any, kernels: Any) -> NativeCPUKernels:
    """Load the authenticated native CPU library embedded in an AEG, if any.

    Three-tier fallback chain (Compile-Once, Run-Anywhere):

    1. **Packaged DLL** – The compiled shared library that was authenticated and
       bundled by the AEG compiler at compile time.  Its SHA-256 digest is stored
       in ``metadata.kernel_artifacts`` and verified before loading.  When this
       succeeds the host requires *no* C++ compiler or build toolchain.

    2. **Host recompile** – If the packaged library is absent (older AEG/1.x),
       mismatches the expected digest, or cannot be loaded (wrong OS/ISA), we
       fall back to ``kernels.ensure_compiled()``.  The result is written to the
       host kernel cache so subsequent loads skip compilation.

    3. **NumPy reference path** – If the host has no compiler either, the engine
       continues with pure-NumPy implementations.  Performance is lower but
       inference is fully functional on any Python installation.

    This design is inspired by ONNX Runtime's EP fallback hierarchy (Microsoft
    2019) and matches the Aether PRD §compile-once-run-everywhere requirement.
    """
    metadata = getattr(package, "metadata", {})
    descriptors = metadata.get("kernel_artifacts", []) if isinstance(metadata, dict) else []

    # ── Tier 1: bundled library ────────────────────────────────────────────
    if descriptors:
        if not isinstance(descriptors, list):
            raise AEGLoadError("AEG kernel_artifacts metadata must be a list")
        for descriptor in descriptors:
            if not isinstance(descriptor, dict) or descriptor.get("backend") != "native_cpu":
                continue
            relative_path = descriptor.get("path")
            if (
                not isinstance(relative_path, str)
                or Path(relative_path).is_absolute()
                or ".." in Path(relative_path).parts
            ):
                raise AEGLoadError("AEG packaged kernel path is unsafe")
            path = (Path(package.root) / relative_path).resolve()
            if not path.is_relative_to(Path(package.root).resolve()):
                raise AEGLoadError("AEG packaged kernel escapes package root")
            expected = descriptor.get("sha256")
            if not isinstance(expected, str) or not expected:
                raise AEGLoadError(
                    f"AEG packaged kernel {relative_path!r} has no SHA-256 digest"
                )
            if not path.exists():
                logger.warning(
                    "Packaged native kernel %r not found on disk; falling back to host recompile",
                    relative_path,
                )
                break  # fall through to Tier 2
            from aether.kernels.native_cpu import library_compatibility_error

            identity = descriptor.get("build_identity")
            incompatibility = library_compatibility_error(identity)
            if incompatibility:
                logger.warning(
                    "Bundled native kernel %r is incompatible (%s); trying host compilation/reference execution",
                    relative_path, incompatibility,
                )
                continue
            # The reference provider starts without a compiler. load_library
            # checks the bytes, resolves dependencies and binds the full ABI.
            candidate = kernels if kernels is not None else NativeCPUKernels.reference()
            if candidate.load_library(path, expected_sha256=expected, build_identity=identity):
                logger.info(
                    "Loaded bundled native CPU kernel from AEG package (%s) — "
                    "no host compiler required",
                    path.name,
                )
                return candidate
            if kernels is None and os.name == "nt":
                # A different host toolchain may supply the missing OpenMP DLL.
                # POSIX uses the same search path with or without a compiler.
                kernels = get_native_kernels().independent()
                if kernels.toolchain is not None and kernels.load_library(
                    path, expected_sha256=expected, build_identity=identity
                ):
                    logger.info("Loaded bundled native CPU kernel with host DLL search path")
                    return kernels
            logger.warning(
                "Bundled native kernel %r failed to load (%s); falling back to host recompile",
                relative_path,
                candidate.build_error,
            )
            break  # fall through to Tier 2

    # ── Tier 2: host recompile ─────────────────────────────────────────────
    if kernels is None:
        kernels = get_native_kernels().independent()
    if kernels.ensure_compiled():
        if descriptors:
            logger.info(
                "Native CPU kernel recompiled on host (bundled library was unavailable). "
                "Result cached at: %s",
                kernels.library_path,
            )
        else:
            logger.debug(
                "No bundled kernel in AEG (pre-v1.1); compiled from host toolchain: %s",
                kernels.library_path,
            )
        return kernels

    # ── Tier 3: NumPy reference path (always available) ───────────────────
    logger.warning(
        "Native CPU kernels unavailable (%s). Running on the NumPy reference path; "
        "performance depends on the NumPy/BLAS implementation. A C++ compiler "
        "(GCC/Clang/MSVC) is optional and enables locally compiled kernels.",
        getattr(kernels, "build_error", None) or "no compatible packaged or locally compiled library",
    )
    # kernels.is_native == False → engine uses kernels.rmsnorm_ref etc. automatically
    return kernels




def _execution_numerics(architecture: dict[str, Any]) -> dict[str, Any]:
    """Extract the manifest's execution-numerics contract for ``ModelWeights``.

    These constants are part of the source model's definition (attention scale,
    embedding/residual/logit multipliers, logit soft caps, rotary geometry, and
    block normalization placement).  A manifest written before they existed
    simply omits them, and the defaults reproduce the standard Llama-style
    block, so older artifacts keep their previous behaviour.
    """

    def number(key: str) -> float | None:
        value = architecture.get(key)
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def index_list(key: str) -> list[int] | None:
        value = architecture.get(key)
        if not isinstance(value, list):
            return None
        try:
            return [int(item) for item in value]
        except (TypeError, ValueError):
            return None

    placement = str(architecture.get("norm_placement", "pre") or "pre").lower()
    if placement == "sandwich_glm":
        # A spelling variant of the sandwich block; ingestion has already bound
        # each norm to its slot, so execution is identical.
        placement = "sandwich"
    if placement not in {"pre", "post", "sandwich"}:
        raise AEGLoadError(f"unsupported norm placement {placement!r} in AEG manifest")
    scope = str(architecture.get("qk_norm_scope", "head") or "head").lower()
    if scope not in {"head", "full"}:
        raise AEGLoadError(f"unsupported qk_norm scope {scope!r} in AEG manifest")
    partial = architecture.get("rope_partial_dim")
    clip = number("clip_qkv")
    if architecture.get("clip_qkv") is not None and (
        clip is None or not np.isfinite(clip) or clip <= 0
    ):
        raise AEGLoadError("invalid clip_qkv in AEG manifest")
    return {
        "clip_qkv": clip,
        "attention_scale": number("attention_scale"),
        "attention_scale_by_layer_index": bool(
            architecture.get("attention_scale_by_layer_index", False)
        ),
        "embedding_scale": number("embedding_scale"),
        "residual_scale": number("residual_scale"),
        "logit_scale": number("logit_scale"),
        "attn_logit_softcap": number("attn_logit_softcap"),
        "final_logit_softcap": number("final_logit_softcap"),
        "norm_offset_one": bool(architecture.get("norm_offset_one", False)),
        "rope_partial_dim": int(partial) if partial else None,
        "rope_interleaved": bool(architecture.get("rope_interleaved", False)),
        "rope_local_theta": number("rope_local_theta"),
        "rope_scaling": _rope_scaling_mapping(architecture),
        "original_context_length": (
            int(architecture["original_context_length"])
            if architecture.get("original_context_length") else None
        ),
        "norm_placement": placement,
        "qk_norm_scope": scope,
        "no_rope_layers": index_list("no_rope_layers"),
        "gelu_approximate": bool(architecture.get("gelu_approximate", True)),
        "moe_renormalize_topk": bool(architecture.get("moe_renormalize_topk", True)),
        "context_length": (
            int(architecture["context_length"])
            if architecture.get("context_length") else None
        ),
    }


def _rope_scaling_mapping(architecture: dict[str, Any]) -> dict[str, Any] | None:
    """Return the manifest's ``rope_scaling`` mapping, or ``None`` if unscaled.

    Validated here rather than at first use: a manifest naming a scheme this
    runtime cannot reproduce must fail the load with a clear message, because the
    alternative is executing the model with the wrong rotary geometry and returning
    fluent-looking but degraded text.  An artifact compiled before this field
    existed simply omits it and keeps the standard frequencies.
    """
    from aether.runtime.rope_scaling import SUPPORTED_ROPE_SCALING

    value = architecture.get("rope_scaling")
    if not isinstance(value, dict) or not value:
        return None
    declared = str(value.get("rope_type", value.get("type", "default")) or "default").lower()
    if declared not in SUPPORTED_ROPE_SCALING:
        raise AEGLoadError(
            f"AEG declares rope_scaling type {declared!r}, which this runtime "
            "cannot reproduce. Refusing to execute with unscaled rotary "
            "frequencies, which would silently degrade output quality. Supported: "
            f"{sorted(SUPPORTED_ROPE_SCALING)}"
        )
    return dict(value)


def _normalization_epsilon(architecture: dict[str, Any], *, default: float = 1e-5) -> float:
    """Preserve explicit epsilon, including zero; only absent/null uses a fallback.

    This is a source-model constant in sqrt(variance + epsilon), not a flag.
    See LlamaRMSNorm.forward in Transformers v4.57.3:
    https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py
    """
    value = architecture.get("norm_eps")
    return default if value is None else float(value)


def _architecture_dict(package: Any) -> dict[str, Any]:
    """Extract the architecture metadata from a package manifest."""
    manifest = package.manifest
    if manifest is None:
        msg = f"AEG package at {package.root} has no manifest"
        raise AEGLoadError(msg)
    architecture = getattr(manifest, "architecture", None)
    if architecture is None:
        return {}
    return architecture.to_dict() if hasattr(architecture, "to_dict") else dict(architecture)


def _validate_embedding_shape(
    shape: tuple[int, ...],
    architecture: dict[str, Any],
    *,
    context: str = "",
) -> None:
    """Validate the physical token table against manifest dimensions."""
    label = f"{context} " if context else ""
    if len(shape) != 2:
        raise AEGLoadError(
            f"{label}embedding invariant violated: expected a 2-D table, "
            f"tensor has shape {shape}"
        )
    hidden_size = int(shape[1])
    manifest_hidden = int(architecture.get("hidden_size", 0) or 0)
    if manifest_hidden > 0 and manifest_hidden != hidden_size:
        raise AEGLoadError(
            f"{label}hidden size invariant violated: manifest declares "
            f"{manifest_hidden} but the embedding tensor has hidden dimension "
            f"{hidden_size}"
        )
    manifest_vocab = int(architecture.get("vocab_size", 0) or 0)
    if manifest_vocab > 0 and manifest_vocab != int(shape[0]):
        raise AEGLoadError(
            f"{label}vocabulary invariant violated: manifest declares "
            f"vocab_size={manifest_vocab} but the embedding tensor has "
            f"{int(shape[0])} rows"
        )


def _vocabulary_shape(store: Any, name: str) -> tuple[int, ...]:
    """Validate one table without retaining it while checking its peer."""
    from aether.core.weight_store import WeightStore
    from aether.quantization.formats import dequantize_tensor

    # Alternative stores can override loading independently of the index.
    if type(store) is WeightStore:
        shape = store._dense_matrix_shape(name)
        if shape is not None:
            return shape
    tensor = dequantize_tensor(store.load_tensor(name), copy=False)
    return tuple(np.asarray(tensor, dtype=np.float32).shape)


def _validate_decoder_vocabulary_contract(
    package: Any, architecture: dict[str, Any]
) -> None:
    """Validate vocabulary dimensions before any decoder-family dispatch."""
    store = package.weight_store()
    if "embedding" not in store.entries:
        raise AEGLoadError("AEG package is missing required token embedding")
    embedding_shape = _vocabulary_shape(store, "embedding")
    _validate_embedding_shape(embedding_shape, architecture)
    if "lm_head" not in store.entries:
        return
    head_shape = _vocabulary_shape(store, "lm_head")
    if head_shape != embedding_shape:
        raise AEGLoadError(
            "LM head invariant violated: expected shape "
            f"{embedding_shape} but tensor has {head_shape}"
        )


def _tied_head_is_duplicate(package: Any) -> bool:
    """Whether the stored ``lm_head`` is a redundant copy of ``embedding``.

    Weight tying means one parameter serves as both the input embedding and the
    output projection, so a tied checkpoint has *one* matrix. Compilers that write
    the model out tensor-by-tensor persist it twice anyway, and every consumer then
    pays for the duplicate: twice on disk, twice as a host FP32 array, and twice as
    an accelerator tensor. On Qwen3-0.6B the redundant copy is 151936x1024 — 26% of
    the model's entire parameter count.

    Two conditions must both hold before the two are aliased. The manifest has to
    declare tying, which is the artifact's own statement about the source model; and
    the stored payloads have to be byte-identical, which is proof rather than trust.
    The store compares the payloads in bounded chunks. This proof costs a
    sequential scan and avoids retaining a second decoded matrix.
    """
    architecture = _architecture_of(package)
    if not bool(architecture.get("tie_word_embeddings", False)):
        return False
    store = package.weight_store()
    if "embedding" not in store.entries or "lm_head" not in store.entries:
        return False
    checker = getattr(store, "payloads_identical", None)
    if not callable(checker):
        return False
    try:
        identical = bool(checker("embedding", "lm_head"))
    except Exception as exc:  # noqa: BLE001 - a failed check must not fail the load
        logger.debug("could not compare tied embedding payloads: %s", exc)
        return False
    if identical:
        logger.info(
            "Tied embedding: lm_head is byte-identical to the embedding matrix, so "
            "one copy is materialized instead of two"
        )
    else:
        logger.warning(
            "manifest declares tied embeddings but the stored lm_head differs from "
            "the embedding matrix; keeping both, as the artifact says they differ"
        )
    return identical


def _architecture_of(package: Any) -> dict[str, Any]:
    """The manifest's architecture block as a plain dict, or an empty one."""
    manifest = getattr(package, "manifest", None)
    architecture = getattr(manifest, "architecture", None)
    if architecture is None:
        return {}
    if isinstance(architecture, dict):
        return architecture
    return dict(getattr(architecture, "__dict__", {}) or {})


_QKV = ("q_proj", "k_proj", "v_proj")
_GATE_UP = ("gate_proj", "up_proj")
_ROW_GROUPS = {name: group for group in (_QKV, _GATE_UP) for name in group}


def _arrange_projection_rows(
    tensors: dict[tuple[int | None, str | None], np.ndarray],
    index: int,
    role: str,
    hidden: int,
) -> None:
    """Settle portable projection layout during decoding, one group at a time.

    Conv1D matrices keep their original logical shape, but their transpose
    becomes contiguous. Encoded matrices go through the ordinary codec before
    grouping. Replace only fresh loader-owned arrays, never caller weights.
    """
    value = tensors[index, role]
    if value.ndim != 2:
        return
    if role == "down_proj":
        if value.shape[1] == hidden and value.shape[0] != hidden:
            tensors[index, role] = np.asfortranarray(value)
        return
    group = _ROW_GROUPS.get(role)
    if not group:
        return
    if group == _GATE_UP and value.shape[0] == hidden and value.shape[1] != hidden:
        tensors[index, role] = np.asfortranarray(value)
    if not all((index, key) in tensors for key in group):
        return
    parts = [tensors[index, key] for key in group]
    if any(p.ndim != 2 or p.shape[1] != hidden for p in parts):
        return
    if parts[0].base is not None and all(p.base is parts[0].base for p in parts):
        return
    packed = np.concatenate(parts, axis=0)
    offset = 0
    for key, part in zip(group, parts):
        tensors[index, key] = packed[offset:offset + len(part)]
        offset += len(part)


def _dequantized_by_key(
    package: Any,
    *,
    portable_hidden: int | None = None,
    storage_by_layer: dict[int, dict[str, tuple[str, Any, Any]]] | None = None,
) -> dict[tuple[int | None, str | None], np.ndarray]:
    """Index decoded weights. Dense decoders may share adjacent row groups.

    A positive hidden width also requests the portable executor's orientation
    for rectangular feed-forward matrices. Native loads preserve their layout.
    Collect optional source metadata while the encoded payload is still live.
    No second pass over projection weights or retained copies of codes are needed.
    """
    from aether.compiler.stage1_ingestion.ingestion import IngestionPipeline
    from aether.quantization.formats import dequantize_tensor

    store = package.weight_store()
    result: dict[tuple[int | None, str | None], np.ndarray] = {}
    adjacent = getattr(store, "_adjacent_fp32_rows", None)
    prefetched: dict[str, np.ndarray] = {}
    alias_lm_head = _tied_head_is_duplicate(package)
    for name in store.entries:
        if name == "lm_head" and alias_lm_head:
            # Deferred: aliased to the embedding once the loop has materialized it,
            # so neither the FP32 array nor the read that fills it happens twice.
            continue
        # The ingestion normalizer intentionally groups checkpoint q/k/v names
        # under ``qkv``.  The persisted AEG store has already split those
        # projections, so preserve their exact component names here.
        match = re.match(
            r"^layer_(\d+)_((?:q_proj|k_proj|v_proj|q_norm|k_norm|o_proj|"
            r"attention_norm|ffn_norm|post_attention_norm|post_ffn_norm|"
            r"gate_proj|up_proj|down_proj|moe_router|"
            r"expert_\d+_(?:gate_proj|up_proj|down_proj)|q_a_proj|q_b_proj|"
            r"kv_a_proj|kv_b_proj|k_rope_proj|q_a_norm|kv_a_norm|ssm_norm|ssm_output_norm|ssm_(?:dt|b|c)_norm|"
            r"ssm_in_proj|ssm_conv1d|ssm_x_proj|ssm_dt_proj|ssm_dt|ssm_a_log|ssm_d|"
            r"ssm_out_proj|ssm_time_decay|ssm_time_first|ssm_time_mix_k|"
            r"ssm_time_mix_v|ssm_time_mix_r|ssm_ffn_norm|ssm_ffn_time_mix_k|"
            r"ssm_ffn_time_mix_r|ssm_key|ssm_value|ssm_receptance|"
            r"ssm_output|ssm_ffn_key|ssm_ffn_value|ssm_ffn_receptance))(?:_bias)?$",
            name,
        )
        if match:
            suffix = match.group(2)
            key = (int(match.group(1)), f"{suffix}_bias" if name.endswith("_bias") else suffix)
        elif name == "embedding":
            key = (None, "embedding")
        elif name == "lm_head":
            key = (None, "lm_head")
        elif name == "position_embedding":
            key = (None, "position_embedding")
        elif name in {"embedding_norm", "embedding_norm_bias"}:
            key = (None, name)
        elif name in {"final_norm", "final_norm_bias"}:
            key = (None, "final_norm")
            if name.endswith("_bias"):
                key = (None, "final_norm_bias")
        else:
            key = IngestionPipeline._normalise_weight_name(name)
        if key[1] is None:
            continue
        # First writer wins, matching the ingestion side's fused-tensor handling.
        # load_tensor owns a fresh writable payload. Retain it for FP32 rather
        # than allocating a second full tensor; codec conversions still decode.
        if portable_hidden is not None and match and callable(adjacent):
            group = _ROW_GROUPS.get(key[1])
            if group and key[1] == group[0] and not any((key[0], role) in result for role in group):
                names = tuple(f"layer_{key[0]}_{role}" for role in group)
                if name == names[0]:
                    views = adjacent(names)
                    if views is not None:
                        prefetched.update(zip(names, views))
                        del views
        if name in prefetched:
            result.setdefault(key, prefetched.pop(name))
        else:
            qt = store.load_tensor(name)
            if (
                storage_by_layer is not None
                and match
                and key[0] is not None
                and key[1] is not None
                and key[1] in _QUANTIZABLE_PROJECTIONS
                and qt.precision
                and qt.precision.lower() not in _FLOAT_PRECISIONS
            ):
                scales = np.asarray(qt.scales, dtype=np.float32) if qt.scales is not None else None
                zeros = np.asarray(qt.zero_points, dtype=np.float32) if qt.zero_points is not None else None
                storage_by_layer.setdefault(key[0], {}).setdefault(key[1], (qt.precision, scales, zeros))
            result.setdefault(key, dequantize_tensor(qt, copy=False))
            del qt  # Release packed codes before loading the next projection.
        if portable_hidden and key[0] is not None and key[1] is not None:
            _arrange_projection_rows(result, key[0], key[1], portable_hidden)
    if alias_lm_head and (None, "embedding") in result:
        result[(None, "lm_head")] = result[(None, "embedding")]
    return result


# Projection names that participate in quantized dispatch (norm/bias tensors stay FP32)
_QUANTIZABLE_PROJECTIONS: frozenset[str] = frozenset({
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
    "q_a_proj", "q_b_proj", "kv_a_proj", "kv_b_proj",
})
_FLOAT_PRECISIONS: frozenset[str] = frozenset({
    "fp32", "float32", "fp16", "float16", "bf16", "bfloat16",
})


def _require(
    tensors: dict[tuple[int | None, str | None], np.ndarray],
    key: tuple[int | None, str | None],
    description: str,
) -> np.ndarray:
    """Fetch a required tensor or fail with a message naming what is missing."""
    tensor = tensors.get(key)
    if tensor is None:
        msg = f"AEG package is missing its {description} (looked for key {key})"
        raise AEGLoadError(msg)
    return tensor


def _build_layer(
    tensors: dict[tuple[int | None, str | None], np.ndarray],
    index: int,
    hidden_size: int,
    num_heads: int,
    num_kv_heads: int,
    ffn_type: str = "SwiGLU",
    num_experts: int = 0,
    num_activated_experts: int = 0,
    is_moe_layer: bool = False,
    parallel_residual: bool = False,
    norm_placement: str = "pre",
    qk_norm_scope: str = "head",
    num_kv_heads_for_norm: int | None = None,
) -> LayerWeights:
    """Assemble one :class:`LayerWeights` from the tensor index.

    A package is executable only when every projection required by the declared
    architecture is present.  Identity/zero substitutions would produce logits
    that look valid while no longer representing the source model, so malformed
    or partial artifacts fail closed.
    """
    q_proj = tensors.get((index, "q_proj"))
    head_dim = (q_proj.shape[0] // num_heads) if q_proj is not None and q_proj.ndim == 2 else (hidden_size // num_heads)
    kv_dim = num_kv_heads * head_dim
    intermediate = _infer_intermediate(tensors, index, hidden_size)
    # OLMo-2 normalizes the whole Q/K projection rather than each head, so the
    # stored vector spans ``heads * head_dim`` instead of ``head_dim``.
    full_scope = str(qk_norm_scope).lower() == "full"
    q_norm_size = num_heads * head_dim if full_scope else head_dim
    k_norm_size = (
        (num_kv_heads_for_norm or num_kv_heads) * head_dim if full_scope else head_dim
    )
    sandwich = str(norm_placement).lower().startswith("sandwich")

    k_proj = tensors.get((index, "k_proj"))
    v_proj = tensors.get((index, "v_proj"))
    fused = tensors.get((index, "qkv"))
    if q_proj is None and fused is not None and fused.ndim == 2:
        q_rows = num_heads * (hidden_size // num_heads)
        expected_rows = q_rows + 2 * kv_dim
        if fused.shape[0] == expected_rows:
            q_proj = fused[:q_rows]
            k_proj = fused[q_rows : q_rows + kv_dim]
            v_proj = fused[q_rows + kv_dim :]
    if is_moe_layer:
        common = {
            "q_proj": q_proj,
            "k_proj": k_proj,
            "v_proj": v_proj,
            "o_proj": tensors.get((index, "o_proj")),
            "attention_norm": tensors.get((index, "attention_norm")),
            "ffn_norm": tensors.get((index, "ffn_norm")),
            "router": tensors.get((index, "moe_router")),
        }
        missing = [name for name, value in common.items() if value is None]
        if missing:
            raise AEGLoadError(
                f"AEG package is missing required MoE layer {index} tensors: "
                f"{', '.join(missing)}"
            )
        experts = _expert_bank(tensors, index, int(num_experts))
        return LayerWeights(
            attention_norm=_norm_vector(common["attention_norm"], hidden_size),
            q_proj=np.ascontiguousarray(common["q_proj"], dtype=np.float32),
            k_proj=np.ascontiguousarray(common["k_proj"], dtype=np.float32),
            v_proj=np.ascontiguousarray(common["v_proj"], dtype=np.float32),
            o_proj=np.ascontiguousarray(common["o_proj"], dtype=np.float32),
            ffn_norm=_norm_vector(common["ffn_norm"], hidden_size),
            gate_proj=None,
            up_proj=None,
            down_proj=None,
            q_proj_bias=tensors.get((index, "q_proj_bias")),
            k_proj_bias=tensors.get((index, "k_proj_bias")),
            v_proj_bias=tensors.get((index, "v_proj_bias")),
            o_proj_bias=tensors.get((index, "o_proj_bias")),
            attention_norm_bias=tensors.get((index, "attention_norm_bias")),
            ffn_norm_bias=tensors.get((index, "ffn_norm_bias")),
            router=np.ascontiguousarray(common["router"], dtype=np.float32),
            experts=experts,
            num_activated_experts=int(num_activated_experts or 1),
            q_norm=(
                _norm_vector(tensors.get((index, "q_norm")), q_norm_size)
                if tensors.get((index, "q_norm")) is not None else None
            ),
            k_norm=(
                _norm_vector(tensors.get((index, "k_norm")), k_norm_size)
                if tensors.get((index, "k_norm")) is not None else None
            ),
        )
    attention_norm_tensor = tensors.get((index, "attention_norm"))
    ffn_norm_tensor = tensors.get((index, "ffn_norm"))
    if ffn_norm_tensor is None and parallel_residual:
        ffn_norm_tensor = attention_norm_tensor
    attention_norm_bias = tensors.get((index, "attention_norm_bias"))
    ffn_norm_bias = tensors.get((index, "ffn_norm_bias"))
    if ffn_norm_bias is None and parallel_residual:
        ffn_norm_bias = attention_norm_bias
    required = {
        "q_proj": q_proj,
        "k_proj": k_proj,
        "v_proj": v_proj,
        "o_proj": tensors.get((index, "o_proj")),
        "attention_norm": attention_norm_tensor,
        "ffn_norm": ffn_norm_tensor,
        "gate_proj": tensors.get((index, "gate_proj")),
        "up_proj": tensors.get((index, "up_proj")),
        "down_proj": tensors.get((index, "down_proj"))
        if tensors.get((index, "down_proj")) is not None
        else tensors.get((index, "ffn")),
    }
    classic_gelu = str(ffn_type or "SwiGLU").lower() in {"gelu", "relu", "relu2"}
    missing = [
        name for name, value in required.items()
        if value is None and not (name == "up_proj" and classic_gelu)
    ]
    if missing:
        raise AEGLoadError(f"AEG package is missing required layer {index} tensors: {', '.join(missing)}")

    return LayerWeights(
        attention_norm=_norm_vector(required["attention_norm"], hidden_size),
        q_proj=np.ascontiguousarray(required["q_proj"], dtype=np.float32),
        k_proj=np.ascontiguousarray(required["k_proj"], dtype=np.float32),
        v_proj=np.ascontiguousarray(required["v_proj"], dtype=np.float32),
        o_proj=np.ascontiguousarray(required["o_proj"], dtype=np.float32),
        ffn_norm=_norm_vector(required["ffn_norm"], hidden_size),
        attention_norm_bias=_norm_vector(attention_norm_bias, hidden_size)
        if attention_norm_bias is not None else None,
        ffn_norm_bias=_norm_vector(ffn_norm_bias, hidden_size)
        if ffn_norm_bias is not None else None,
        q_proj_bias=tensors.get((index, "q_proj_bias")),
        k_proj_bias=tensors.get((index, "k_proj_bias")),
        v_proj_bias=tensors.get((index, "v_proj_bias")),
        o_proj_bias=tensors.get((index, "o_proj_bias")),
        gate_proj_bias=tensors.get((index, "gate_proj_bias")),
        up_proj_bias=tensors.get((index, "up_proj_bias")),
        down_proj_bias=tensors.get((index, "down_proj_bias")),
        gate_proj=np.asarray(required["gate_proj"], dtype=np.float32),
        up_proj=(
            np.asarray(required["up_proj"], dtype=np.float32)
            if required["up_proj"] is not None else None
        ),
        down_proj=np.asarray(required["down_proj"], dtype=np.float32),
        post_attention_norm=(
            _norm_vector(tensors.get((index, "post_attention_norm")), hidden_size)
            if sandwich and tensors.get((index, "post_attention_norm")) is not None
            else None
        ),
        post_attention_norm_bias=tensors.get((index, "post_attention_norm_bias")),
        post_ffn_norm=(
            _norm_vector(tensors.get((index, "post_ffn_norm")), hidden_size)
            if sandwich and tensors.get((index, "post_ffn_norm")) is not None
            else None
        ),
        post_ffn_norm_bias=tensors.get((index, "post_ffn_norm_bias")),
        q_norm=(
            _norm_vector(tensors.get((index, "q_norm")), q_norm_size)
            if tensors.get((index, "q_norm")) is not None
            else None
        ),
        k_norm=(
            _norm_vector(tensors.get((index, "k_norm")), k_norm_size)
            if tensors.get((index, "k_norm")) is not None
            else None
        ),
    )


def _infer_intermediate(
    tensors: dict[tuple[int | None, str | None], np.ndarray], index: int, hidden_size: int
) -> int:
    """Infer the FFN width from whichever projection is present."""
    for component in ("gate_proj", "up_proj"):
        tensor = tensors.get((index, component))
        if tensor is not None and tensor.ndim == 2:
            return int(tensor.shape[0])
    down = tensors.get((index, "ffn"))
    if down is not None and down.ndim == 2:
        return int(down.shape[1])
    return hidden_size * 4


def _norm_vector(tensor: np.ndarray | None, size: int) -> np.ndarray:
    """Reject missing, padded and truncated normalizations before execution."""
    if tensor is None:
        raise AEGLoadError("missing required normalization tensor")
    flat = np.asarray(tensor, dtype=np.float32).reshape(-1)
    if flat.size != size:
        raise AEGLoadError(f"normalization tensor has {flat.size} values, expected {size}")
    return flat
