"""
Compiler configuration for Aether.

Defines the `CompilerConfig` class and all configuration options that control the
four compiler stages: ingestion, optimization (22 registered passes), hardware
targeting, and packaging. Pass flags select transformations independently.
"""

from __future__ import annotations

from copy import deepcopy
import math
import os
from dataclasses import dataclass, field, fields
from numbers import Real
from typing import Any

from aether.core.constants import (
    DEFAULT_CACHE_DIR,
    DEFAULT_CALIBRATION_DATASET,
    DEFAULT_CALIBRATION_TOKENS,
    DEFAULT_FUSION_PASS,
    DEFAULT_KV_CACHE_PASS,
    DEFAULT_MOE_ROUTING_PASS,
    DEFAULT_OPTIMIZATION_LEVEL,
    DEFAULT_PARALLELISM_PASS,
    DEFAULT_PRECISION_PASS,
    DEFAULT_PRUNING_PASS,
    DEFAULT_QUALITY_BUDGET,
    DEFAULT_REASONING_GRAPH_PASS,
    DEFAULT_SENSITIVITY_PASS,
    DEFAULT_SPARSE_ATTENTION_PASS,
    # PRD v4.0 pass defaults
    DEFAULT_MTP_HEAD_PASS,
    DEFAULT_GRAMMAR_CONSTRAINT_PASS,
    DEFAULT_MODEL_MERGING_PASS,
    DEFAULT_TTT_PASS,
    DEFAULT_SEMANTIC_KV_PASS,
    DEFAULT_CROSS_LAYER_KV_PASS,
    DEFAULT_GREEN_ENERGY_PASS,
    DEFAULT_TEE_PASS,
    # PRD v5.0 pass defaults
    DEFAULT_MDLM_DRAFTER_PASS,
    DEFAULT_SUB2BIT_PASS,
    DEFAULT_VIDEO_COMPRESSION_PASS,
    DEFAULT_ADVANCED_PEFT_PASS,
    DEFAULT_RLVR_VERIFIER_PASS,
)
from aether.core.exceptions import CompilerConfigError
from aether.core.types import HardwareTarget, Precision
from aether.quantization.codecs import supported_precisions


SUPPORTED_COMPILATION_PRECISIONS = tuple(
    precision.value for precision in Precision
    if precision.value in supported_precisions()
    and precision not in {Precision.TERNARY, Precision.BINARY, Precision.NANOQ}
)


@dataclass
class CompilerConfig:
    """Configuration for the Aether compiler.

    All fields have sensible defaults and can be overridden programmatically or
    via the CLI / environment variables.
    """

    quality_budget: float = DEFAULT_QUALITY_BUDGET
    """Requested quality budget; without evaluation evidence this certifies no PPL bound."""

    quality_mode: str = "require_hf"
    """Require measured original-HF numerical admission; 'diagnostic' is uncertified."""

    quality_dataset: str | None = None
    """Optional fixed-probe JSONL (text prefix/continuation or explicit token IDs)."""

    quality_greedy_tokens: int = 32
    """Fixed greedy continuation count per probe; EOS does not shorten the check."""

    quality_memory_headroom_mib: int = 256
    """Required free host memory throughout each isolated quality worker."""

    quality_worker_timeout_s: float = 600.0
    """Per-worker deadline; a timed out or RAM-blocked reference cannot certify an AEG."""

    model_revision: str = "main"
    """Hub revision resolved once to an immutable commit before normal compilation."""

    calibration_dataset: str = DEFAULT_CALIBRATION_DATASET
    """Dataset name used for sensitivity analysis and calibration."""

    calibration_tokens: int = DEFAULT_CALIBRATION_TOKENS
    """Number of tokens to draw from the calibration dataset."""

    targets: list[str] = field(default_factory=lambda: ["auto"])
    """Target hardware identifiers. 'auto' means detect current hardware."""

    reproducible_builds: bool = False
    """Emit byte-identical artifacts when ``SOURCE_DATE_EPOCH`` is set.

    Normal builds retain their real compilation timestamp. Reproducible
    builds use the standard ``SOURCE_DATE_EPOCH`` value for persisted
    provenance timestamps, allowing content-addressed AEGs to be rebuilt
    deterministically without inventing timestamps in ordinary deployments.
    """

    optimization_level: int = DEFAULT_OPTIMIZATION_LEVEL
    """Planning label (0–3); pass flags independently select the executed passes."""

    enable_fusion: bool = DEFAULT_FUSION_PASS
    """Experimental IR fusion (P1); engines do not execute these fused graph groups."""

    enable_sensitivity: bool = DEFAULT_SENSITIVITY_PASS
    """Experimental weight-reconstruction sensitivity (P2), not measured model PPL."""

    enable_precision_assignment: bool = DEFAULT_PRECISION_PASS
    """Select stored tensor precision (P3); default sensitivity mode assigns BF16."""

    enable_kv_cache_structuring: bool = DEFAULT_KV_CACHE_PASS
    """Experimental KV graph annotations (P4); runtime caches are independent."""

    enable_moe_routing: bool = DEFAULT_MOE_ROUTING_PASS
    """Experimental expert-tier hints (P5); source per-layer routing is independent."""

    enable_parallelism_discovery: bool = DEFAULT_PARALLELISM_PASS
    """Experimental sharding-plan inspection (P6), without distributed execution."""

    enable_reasoning_graph: bool = DEFAULT_REASONING_GRAPH_PASS
    """Experimental reasoning annotations (P7), without demonstrated serving benefit."""

    enable_sparse_attention: bool = DEFAULT_SPARSE_ATTENTION_PASS
    """Experimental dense-score masking (P8); can bypass native decode attention."""

    enable_pruning: bool = DEFAULT_PRUNING_PASS
    """Experimental lossy weight masking (P9); no sparse-kernel speedup is certified."""

    # ── PRD v4.0 compiler passes (10–17) ──────────────────────────────────────

    enable_mtp_head: bool = DEFAULT_MTP_HEAD_PASS
    """Pass 10: Compile native Multi-Token Prediction heads from the model graph.

    Experimental: packages supplied head weights under speculation/. Missing
    heads skip; loading heads does not prove verified speculation or speedup.
    """

    enable_grammar_constraint: bool = DEFAULT_GRAMMAR_CONSTRAINT_PASS
    """Pass 11: Pre-compile grammar/JSON Schema/regex constraints into FSM token masks.

    Requires `grammar_schema` and a supported tokenizer. Produces grammar/fsm.bin
    for constrained generation. No decode-overhead guarantee is established.
    """

    grammar_schema: str | None = None
    """EBNF / JSON Schema / regex string for Pass 11 grammar constraint compilation."""

    grammar_backend: str = "xgrammar"
    """Grammar compiler backend: xgrammar | llguidance | outlines."""

    enable_model_merging: bool = DEFAULT_MODEL_MERGING_PASS
    """Pass 12: Merge task vectors from multiple fine-tunes into a single AEG.

    Experimental weight transformation using supplied sources and coefficients.
    A successful merge does not establish task quality or multi-task capability.
    """

    model_merging_sources: list[str] = field(default_factory=list)
    """List of fine-tuned model paths or AEG paths to merge with the base model."""

    model_merging_method: str = "task_arithmetic"
    """Merging method: task_arithmetic | dare | ties | free | evolutionary."""

    model_merging_coefficients: list[float] = field(default_factory=list)
    """Per-source scaling coefficient for task vectors (default: uniform 1/N)."""

    enable_ttt: bool = DEFAULT_TTT_PASS
    """Pass 13: Inject TTT fast-weight slots for test-time training.

    Experimental configuration and slot emission for Runtime's TTT interface.
    Useful transformer adaptation and model-quality gains remain unverified.
    """

    ttt_rank: int = 16
    """LoRA rank for TTT fast-weight matrices.  Higher = more adaptive capacity."""

    ttt_learning_rate: float = 1e-4
    """Online gradient step size for TTT fast-weight updates at inference time."""

    enable_semantic_kv: bool = DEFAULT_SEMANTIC_KV_PASS
    """Pass 14: Compress KV cache by semantic similarity clustering.

    Experimental lossy retention policy consumed by the CPU KV cache. The
    requested retention ratio is not a quality or peak-memory guarantee.
    """

    semantic_kv_compression_ratio: float = 0.5
    """Target KV retention ratio for Pass 14 (0.3 = retain 30% of KV pairs)."""

    semantic_kv_strategy: str = "chunk"
    """KV compression strategy: chunk | sentence | hybrid."""

    enable_cross_layer_kv: bool = DEFAULT_CROSS_LAYER_KV_PASS
    """Pass 15: Share KV pointers across layers to reduce per-layer KV memory.

    Experimental CPU cache aliasing. Synthetic generation regressions were
    observed; pointer sharing does not establish quality-preserved savings.
    """

    cross_layer_kv_share_threshold: float = 0.85
    """Cosine similarity threshold above which two layers share KV pointers."""

    enable_green_energy: bool = DEFAULT_GREEN_ENERGY_PASS
    """Pass 16: Embed green energy profile and DVFS hints into AEG metadata.

    Experimental request accounting using modeled energy estimates. Emitted
    hints do not establish device power control or measured energy reduction.
    """

    green_carbon_region: str = "us-west"
    """Target grid region for Pass 16 carbon intensity data."""

    green_target_tdp_watts: float | None = None
    """Target TDP cap in watts for DVFS breakpoint computation (None = hardware max)."""

    enable_tee: bool = DEFAULT_TEE_PASS
    """Pass 17: Wrap emitted kernels with TEE (Trusted Execution Environment) guards.

    Requires a concrete backend-emitted TEE kernel bundle. No executable TEE
    backend is supplied; ordinary inputs skip and explicit CLI requests refuse.
    """

    tee_backend: str = "nvidia_cc"
    """TEE enclave backend: nvidia_cc | intel_tdx | amd_sev_snp."""

    tee_attest_endpoint: str | None = None
    """Remote attestation service endpoint URL (None = self-signed)."""

    # ── PRD v5.0 compiler passes (18–22) ──────────────────────────────────────

    enable_mdlm_drafter: bool = DEFAULT_MDLM_DRAFTER_PASS
    """Pass 18: Compile a lightweight MDLM diffusion drafter alongside the model.

    Experimental integration requiring a validated trained head bundle. Missing
    weights skip; head execution does not establish acceptance or throughput.
    """

    mdlm_drafter_steps: int = 6
    """Number of MDLM denoising steps per draft block (T parameter)."""

    mdlm_draft_block_size: int = 8
    """Number of draft tokens proposed per diffusion forward pass (K parameter)."""

    mdlm_drafter_weights_path: str | None = None
    """Path to a trained MDLM head bundle (``.npz`` or SafeTensors).

    The compiler never invents drafter weights.  When Pass 18 is enabled this
    path must contain the validated tensors required by Aether's portable CPU
    MDLM head format; otherwise the pass is skipped and the requested feature
    is rejected by the public compile command.
    """

    enable_sub2bit: bool = DEFAULT_SUB2BIT_PASS
    """Pass 19: Quantize model weights to sub-2-bit ternary or binary format.

    Experimental lossy storage; CPU execution dequantizes for dense arithmetic.
    Post-hoc ternary conversion is not trained BitNet b1.58. The reconstruction
    proxy is not measured PPL and does not certify the requested quality gate.
    """

    sub2bit_method: str = "bitnet"
    """Sub-2-bit method: bitnet | btc_llm | nanoquant."""

    sub2bit_quality_gate_ppl: float = 0.1
    """Requested P19 proxy threshold; not an enforced model-perplexity guarantee."""

    enable_video_compression: bool = DEFAULT_VIDEO_COMPRESSION_PASS
    """Pass 20: Compress video tokens for Vision-Language Models (VLMs).

    Experimental vision-architecture plan. Text inputs skip; current CPU AEG
    execution refuses public video generation. No end-to-end benefit is proven.
    """

    video_compression_ratio: float = 0.75
    """Target video token retention ratio for Pass 20 (0.25 = keep 25% of frames)."""

    video_compression_backend: str = "stc"
    """Video compression method: stc | storm | streamingtom | infotok | mage_vl."""

    enable_advanced_peft: bool = DEFAULT_ADVANCED_PEFT_PASS
    """Pass 21: Compile advanced PEFT adapter weights into AEG.

    Experimental supplied-adapter integration. Supported A/B tensors can be
    selected by the CPU engine; source scaling, every advertised PEFT variant
    and fused dispatch require separate validation. MoLF is explicitly refused.
    """

    peft_adapter_paths: list[str] = field(default_factory=list)
    """Paths to LoRA / PEFT adapter checkpoints to compile into the AEG."""

    peft_lora_plus_lambda: float = 16.0
    """LoRA+ asymmetric LR ratio λ (B matrix LR = λ × A matrix LR)."""

    enable_rlvr_verifier: bool = DEFAULT_RLVR_VERIFIER_PASS
    """Pass 22: Inject RLVR verifier head for reinforcement learning from verification.

    Experimental verifier/GRPO configuration for the separate training API.
    Real updates require caller-supplied policy and optimizer callbacks; ordinary
    generation does not establish training or reward/quality improvements.
    """

    rlvr_verifier_type: str = "sympy"
    """RLVR verifier type: sympy | pytest | llm_judge | human."""

    rlvr_group_size: int = 8
    """GRPO group size K — number of candidate solutions sampled per prompt."""

    reasoning_budget_tokens: int = 512
    """Default token budget for compiled reasoning graph nodes."""

    sparse_attention_context_threshold: int = 32768
    """Context length where MInference-style sparse attention plans activate."""

    pruning_target_sparsity: float = 0.5
    """Target sparsity for Wanda/SparseGPT-style mask planning."""

    pruning_metric: str = "wanda"
    """Importance metric for Pass 9 masks: ``magnitude``, ``wanda``, or ``sparsegpt``.

    ``wanda`` and ``sparsegpt`` weight each weight by its input channel's
    calibration activation norm; they fall back to ``magnitude`` when a node has
    no recorded activations.
    """

    upload_kernels: bool = False
    """Opt-in to upload compiled kernels to Aether Hub after compilation."""

    cache_dir: str = field(default_factory=lambda: os.environ.get("AETHER_CACHE_DIR") or DEFAULT_CACHE_DIR)
    """Directory for Aether's local cache."""

    hub_url: str | None = None
    """Aether Hub URL. None means use the default."""

    max_calibration_samples: int = 2048
    """Maximum number of sequences to use for calibration."""

    min_layer_samples: int = 128
    """Minimum number of tokens per layer for sensitivity estimation."""

    precision_assignment_mode: str = "sensitivity"
    """How to assign precision: 'sensitivity', 'uniform', 'manual'."""

    precision: str | None = None
    """Explicit uniform layer precision. None preserves automatic assignment.

    FP16 and FP32 include global parameters and biases in the requested format.
    Compact formats retain BF16 embedding/head defaults. A requested format
    must still pass the independent numerical gate for ordinary publication.
    """

    manual_precision_map: dict[str, str] = field(default_factory=dict)
    """If mode='manual', per-layer precision overrides."""

    sensitivity_bits_candidates: list[int] = field(default_factory=lambda: [4, 6, 8, 16])
    """Bit widths to evaluate during sensitivity analysis."""

    kv_cache_dtype: str = "fp8"
    """KV cache numeric format: 'fp8', 'fp16', 'bf16'."""

    kv_cache_cpu_gb: int = 32
    """CPU DRAM budget for KV cache (GB)."""

    kv_cache_nvme_gb: int = 200
    """NVMe SSD budget for KV cache (GB)."""

    max_prefill_chunk_size: int = 2048
    """Maximum prefill chunk size for KV cache pass."""

    moe_hot_threshold: float = 0.05
    """Activation threshold for hot experts."""

    moe_warm_threshold: float = 0.001
    """Activation threshold for warm experts."""

    parallelism_degrees: list[int] = field(default_factory=lambda: [1, 2, 4, 8])
    """GPU counts to evaluate for automatic parallelism discovery."""

    skip_download: bool = False
    """If True, do not download model weights (use local path only)."""

    output_format: str = "aeg"
    """Output format: 'aeg' or 'aeg-ir'."""

    overwrite: bool = False
    """If True, overwrite an existing AEG package."""

    dry_run: bool = False
    """If True, only plan compilation without producing an AEG."""

    verbose: bool = False
    """Enable verbose compiler output."""

    # Public PRD aliases.  The internal pass names predate the v4/v5 API
    # spelling; accepting both forms keeps the documented SDK executable while
    # mapping every alias to the same real compiler controls.
    enable_mtp_compilation: bool | None = None
    grammar_schemas: list[str] = field(default_factory=list)
    merge_task_models: list[str] = field(default_factory=list)
    merge_strategy: str | None = None
    merge_coefficients: list[float] = field(default_factory=list)
    ttt_mode: str | None = None
    ttt_layers: list[int] = field(default_factory=list)
    ttt_update_lr: float | None = None
    ttt_vds_enabled: bool | None = None
    semantic_kv_compression: str | None = None
    kv_compression_ratio: float | None = None
    cross_layer_kv_sharing: bool | None = None
    kv_sharing_target_reduction: float | None = None
    enable_green_profile: bool | None = None
    green_carbon_api_key: str | None = None
    tee_mode: str | None = None
    seal_weights: bool = False
    additional_targets: list[str] = field(default_factory=list)

    # v5 public SDK spellings.  These are translated to the internal pass
    # fields below so the documented API does not silently discard options.
    mdlm_denoising_steps: int | None = None
    sub2bit_mode: str | None = None
    sub2bit_targets: list[str] = field(default_factory=list)
    video_compression_strategy: str | None = None
    max_video_frames: int = 256
    enable_loramoe: bool | None = None
    loramoe_num_experts: int = 8
    enable_lora_plus: bool | None = None
    enable_molf: bool | None = None
    compile_rlvr_verifier: bool | None = None
    rlvr_domain: str | None = None

    def __post_init__(self) -> None:
        """Validate the configuration."""
        if self.enable_mtp_compilation is not None:
            self.enable_mtp_head = self.enable_mtp_compilation
        if self.grammar_schemas and self.grammar_schema is None:
            self.grammar_schema = self.grammar_schemas[0]
        if self.merge_task_models:
            self.model_merging_sources = list(self.merge_task_models)
        if self.merge_strategy is not None:
            self.model_merging_method = self.merge_strategy
        if self.merge_coefficients:
            self.model_merging_coefficients = list(self.merge_coefficients)
        if self.ttt_update_lr is not None:
            self.ttt_learning_rate = self.ttt_update_lr
        if self.semantic_kv_compression is not None:
            self.enable_semantic_kv = True
            self.semantic_kv_strategy = self.semantic_kv_compression.replace("_kv", "")
        if self.kv_compression_ratio is not None:
            self.semantic_kv_compression_ratio = self.kv_compression_ratio
        if self.cross_layer_kv_sharing is not None:
            self.enable_cross_layer_kv = self.cross_layer_kv_sharing
        if self.enable_green_profile is not None:
            self.enable_green_energy = self.enable_green_profile
        if self.tee_mode is not None:
            self.enable_tee = True
            self.tee_backend = self.tee_mode
        if self.additional_targets:
            self.targets = list(dict.fromkeys([*self.targets, *self.additional_targets]))
        if self.mdlm_denoising_steps is not None:
            self.mdlm_drafter_steps = self.mdlm_denoising_steps
        if self.sub2bit_mode is not None:
            self.sub2bit_method = {
                "ternary": "bitnet",
                "nanoq": "nanoquant",
            }.get(self.sub2bit_mode, self.sub2bit_mode)
        if self.sub2bit_targets:
            self.targets = list(dict.fromkeys([*self.targets, *self.sub2bit_targets]))
        if self.video_compression_strategy is not None:
            self.video_compression_backend = {
                "streaming_tom": "streamingtom",
            }.get(self.video_compression_strategy, self.video_compression_strategy)
        if self.enable_loramoe:
            self.enable_advanced_peft = True
        if self.enable_lora_plus is not None:
            self.enable_advanced_peft = self.enable_advanced_peft or self.enable_lora_plus
            if self.enable_lora_plus is False:
                self.peft_lora_plus_lambda = 1.0
        if self.enable_molf:
            raise CompilerConfigError(
                "enable_molf is not supported by the current PEFT compiler; refusing a no-op option"
            )
        if self.compile_rlvr_verifier is not None:
            self.enable_rlvr_verifier = self.compile_rlvr_verifier
        if self.rlvr_domain is not None:
            domain_to_verifier = {"math": "sympy", "code": "pytest"}
            self.rlvr_verifier_type = domain_to_verifier.get(self.rlvr_domain, self.rlvr_domain)
        self.validate()

    def validate(self) -> None:
        """Validate configuration values and raise CompilerConfigError on failure."""
        if self.quality_mode not in ("require_hf", "diagnostic"):
            raise CompilerConfigError("quality_mode must be 'require_hf' or 'diagnostic'")
        if self.quality_dataset is not None and (
            not isinstance(self.quality_dataset, str) or not self.quality_dataset
        ):
            raise CompilerConfigError("quality_dataset must be a nonempty JSONL path")
        if (
            type(self.quality_greedy_tokens) is not int
            or not 1 <= self.quality_greedy_tokens <= 128
        ):
            raise CompilerConfigError("quality_greedy_tokens must be an integer in [1, 128]")
        if (
            type(self.quality_memory_headroom_mib) is not int
            or self.quality_memory_headroom_mib < 128
        ):
            raise CompilerConfigError("quality_memory_headroom_mib must be an integer >= 128")
        if (
            type(self.quality_worker_timeout_s) not in (int, float)
            or not math.isfinite(self.quality_worker_timeout_s)
            or self.quality_worker_timeout_s <= 0
        ):
            raise CompilerConfigError("quality_worker_timeout_s must be finite and positive")
        if not isinstance(self.model_revision, str) or not self.model_revision.strip():
            raise CompilerConfigError("model_revision must be a nonempty Hub revision")
        if (
            isinstance(self.quality_budget, bool)
            or not isinstance(self.quality_budget, Real)
            or not 0.0 <= self.quality_budget <= 1.0
            or not math.isfinite(self.quality_budget)
        ):
            msg = f"quality_budget must be in [0, 1], got {self.quality_budget}"
            raise CompilerConfigError(msg)
        self.quality_budget = float(self.quality_budget)
        if self.optimization_level < 0 or self.optimization_level > 3:
            msg = f"optimization_level must be 0-3, got {self.optimization_level}"
            raise CompilerConfigError(msg)
        if self.calibration_tokens < 0:
            msg = f"calibration_tokens must be >= 0, got {self.calibration_tokens}"
            raise CompilerConfigError(msg)
        if self.max_calibration_samples < 1:
            msg = f"max_calibration_samples must be >= 1, got {self.max_calibration_samples}"
            raise CompilerConfigError(msg)
        if self.precision_assignment_mode not in ("sensitivity", "uniform", "manual"):
            msg = f"Unknown precision_assignment_mode: {self.precision_assignment_mode}"
            raise CompilerConfigError(msg)
        if self.precision is not None:
            try:
                self.precision = Precision.from_string(self.precision).value
            except ValueError as exc:
                raise CompilerConfigError(str(exc)) from exc
            if self.precision not in SUPPORTED_COMPILATION_PRECISIONS:
                raise CompilerConfigError(
                    f"Unsupported compilation precision {self.precision!r}; "
                    f"choose from {SUPPORTED_COMPILATION_PRECISIONS}"
                )
            if not self.enable_precision_assignment:
                raise CompilerConfigError("explicit precision requires precision assignment to be enabled")
            if self.precision_assignment_mode == "manual":
                raise CompilerConfigError("explicit uniform precision cannot be combined with manual assignment")
            self.precision_assignment_mode = "uniform"
        if self.kv_cache_dtype not in ("fp8", "fp16", "bf16"):
            msg = f"Unknown kv_cache_dtype: {self.kv_cache_dtype}"
            raise CompilerConfigError(msg)
        if self.reasoning_budget_tokens < 1:
            msg = f"reasoning_budget_tokens must be >= 1, got {self.reasoning_budget_tokens}"
            raise CompilerConfigError(msg)
        if self.mdlm_drafter_steps < 1 or self.mdlm_drafter_steps > 64:
            raise CompilerConfigError("mdlm denoising steps must be between 1 and 64")
        if self.mdlm_draft_block_size < 2 or self.mdlm_draft_block_size > 64:
            raise CompilerConfigError("mdlm draft block size must be between 2 and 64")
        if self.sub2bit_method not in ("bitnet", "btc_llm", "nanoquant"):
            raise CompilerConfigError(
                f"Unknown sub2bit_method: {self.sub2bit_method}. "
                "Supported: bitnet, btc_llm, nanoquant"
            )
        if not 0.0 < self.video_compression_ratio <= 1.0:
            raise CompilerConfigError("video_compression_ratio must be in (0, 1]")
        if self.max_video_frames < 1:
            raise CompilerConfigError("max_video_frames must be at least 1")
        if self.loramoe_num_experts < 1:
            raise CompilerConfigError("loramoe_num_experts must be at least 1")
        if self.rlvr_verifier_type not in ("sympy", "pytest", "llm_judge", "human"):
            raise CompilerConfigError(
                f"Unknown rlvr_verifier_type: {self.rlvr_verifier_type}. "
                "Supported: sympy, pytest, llm_judge, human"
            )
        if not 0.0 <= self.pruning_target_sparsity < 1.0:
            msg = f"pruning_target_sparsity must be in [0, 1), got {self.pruning_target_sparsity}"
            raise CompilerConfigError(msg)
        if self.pruning_metric not in ("magnitude", "wanda", "sparsegpt"):
            msg = (
                f"Unknown pruning_metric: {self.pruning_metric}. "
                f"Supported: magnitude, wanda, sparsegpt"
            )
            raise CompilerConfigError(msg)
        for target in self.targets:
            if target == "auto":
                continue
            try:
                HardwareTarget.from_string(target)
            except ValueError:
                from aether.core.constants import SUPPORTED_TARGET_IDS

                msg = f"Unknown target: {target}. Supported: {sorted(SUPPORTED_TARGET_IDS)}"
                raise CompilerConfigError(msg) from None

    @property
    def global_weight_precision(self) -> str:
        """Avoid an intermediate BF16 rounding for explicit dense formats."""
        if self.precision_assignment_mode == "uniform" and self.precision in ("FP16", "FP32"):
            return self.precision
        return "BF16"

    def get_targets(self) -> list[str]:
        """Resolve 'auto' targets to the current hardware target."""
        from aether.core.types import HardwareTarget

        resolved: list[str] = []
        for target in self.targets:
            if target == "auto":
                # Use the canonical capability detector so compiler target
                # selection sees CUDA, ROCm, Metal, and NPU evidence from the
                # same pipeline exposed by ``aether hardware detect``.
                try:
                    import sys
                    from aether.backends.hardware_detector import (
                        detect_all_capabilities, inspect_torch_accelerators,
                    )

                    available = [
                        item for item in detect_all_capabilities() if item.available and item.implemented
                    ]
                    # Do not import an optional framework just to build a CPU
                    # artifact. An already loaded runtime can fill gaps in the
                    # native driver inventory (e.g. a container or HIP wheel).
                    torch_module = sys.modules.get("torch")
                    if torch_module is not None and not any(
                        item.target_id.startswith(("cuda_", "rocm_", "amd_mi", "metal"))
                        for item in available
                    ):
                        available.extend(
                            item for item in inspect_torch_accelerators(torch_module)
                            if item.implemented and item.available
                        )
                    known_targets = {member.value for member in HardwareTarget}
                    selected = next(
                        (
                            item for item in available
                            if item.target_id in known_targets
                            and (item.vendor in {"NVIDIA", "AMD", "Apple", "Intel"}
                                 or item.target_id == "metal")
                        ),
                        next(
                            (
                                item for item in available
                                if item.target_id in known_targets
                                and item.vendor == "CPU"
                            ),
                            None,
                        ),
                    )
                    resolved.append(selected.target_id if selected is not None else HardwareTarget.auto().value)
                except Exception:
                    # Hardware detection must never make configuration
                    # construction fail; the enum detector remains a safe
                    # CPU-capable fallback.
                    resolved.append(HardwareTarget.auto().value)
            else:
                resolved.append(target)
        # Deduplicate preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for t in resolved:
            if t not in seen:
                seen.add(t)
                unique.append(t)
        return unique

    def to_dict(self) -> dict[str, Any]:
        """Serialize configuration to a dictionary."""
        # Keep serialization aligned with the dataclass declaration. The old
        # hand-written list silently dropped every v4/v5 option (MTP, grammar,
        # TTT, TEE, MDLM, sub-2-bit, PEFT, and RLVR) during ``clone()``.
        return {
            item.name: deepcopy(getattr(self, item.name))
            for item in fields(self)
        }

    @staticmethod
    def from_dict(data: dict[str, Any]) -> CompilerConfig:
        """Deserialize configuration from a dictionary."""
        valid_fields = {item.name for item in fields(CompilerConfig)}
        values = {
            key: deepcopy(value)
            for key, value in data.items()
            if key in valid_fields
        }
        return CompilerConfig(**values)

    @staticmethod
    def from_env() -> CompilerConfig:
        """Load compiler configuration from environment variables.

        Supported environment variables:
            AETHER_QUALITY_BUDGET
            AETHER_CALIBRATION_DATASET
            AETHER_CALIBRATION_TOKENS
            AETHER_TARGETS
            AETHER_OPTIMIZATION_LEVEL
            AETHER_UPLOAD_KERNELS
            AETHER_CACHE_DIR
            AETHER_DRY_RUN
            AETHER_VERBOSE
        """
        import os

        config = CompilerConfig()
        if "AETHER_QUALITY_BUDGET" in os.environ:
            config.quality_budget = float(os.environ["AETHER_QUALITY_BUDGET"])
        if "AETHER_CALIBRATION_DATASET" in os.environ:
            config.calibration_dataset = os.environ["AETHER_CALIBRATION_DATASET"]
        if "AETHER_CALIBRATION_TOKENS" in os.environ:
            config.calibration_tokens = int(os.environ["AETHER_CALIBRATION_TOKENS"])
        if "AETHER_TARGETS" in os.environ:
            config.targets = [t.strip() for t in os.environ["AETHER_TARGETS"].split(",")]
        if "AETHER_OPTIMIZATION_LEVEL" in os.environ:
            config.optimization_level = int(os.environ["AETHER_OPTIMIZATION_LEVEL"])
        if "AETHER_UPLOAD_KERNELS" in os.environ:
            config.upload_kernels = os.environ["AETHER_UPLOAD_KERNELS"].lower() in ("1", "true", "yes")
        if "AETHER_CACHE_DIR" in os.environ:
            config.cache_dir = os.environ["AETHER_CACHE_DIR"]
        if "AETHER_DRY_RUN" in os.environ:
            config.dry_run = os.environ["AETHER_DRY_RUN"].lower() in ("1", "true", "yes")
        if "AETHER_VERBOSE" in os.environ:
            config.verbose = os.environ["AETHER_VERBOSE"].lower() in ("1", "true", "yes")
        config.validate()
        return config

    def clone(self) -> CompilerConfig:
        """Return a deep copy of this configuration."""
        return CompilerConfig.from_dict(self.to_dict())

    def __repr__(self) -> str:
        return (
            f"CompilerConfig(level={self.optimization_level}, "
            f"budget={self.quality_budget}, targets={self.targets})"
        )
