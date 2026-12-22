# Research bibliography and applicability

Original papers and official implementations were consulted for the December 2026 investigation. Years refer to the named paper or initial preprint. Versioned links identify the historical implementation when available. Living manuals and moving branches were consulted on 20 December 2026. Their current performance claims are not measurements of Aether.

## Compiler and execution systems

|Primary source|Mechanism, limitation and decision for Aether|
|---|---|
|Ansel et al., [PyTorch 2](https://docs.pytorch.org/assets/pytorch2-2.pdf), ASPLOS 2024|Dynamo guards, AOTAutograd and Inductor scheduling/fusion. Compare emitted launches and runtime warmup for the exact dynamic forward. Training transforms do not automatically benefit inference.|
|PyTorch [2.8 scheduler](https://github.com/pytorch/pytorch/blob/v2.8.0/torch/_inductor/scheduler.py) and [TensorCompare](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/TensorCompare.cpp#L389)|Dependency-aware fusion and the actual lifetimes of isclose intermediates. The calibration fix removes an unrelated comparison at its source.|
|Lattner et al., [MLIR](https://arxiv.org/pdf/2002.11054), 2020|Preserve typed domain operations through progressive lowering. Retain rotary, learned-position and masked-attention contracts until target selection.|
|Chen et al., [TVM](https://arxiv.org/pdf/1802.04799), OSDI 2018|Separate the computation from a hardware schedule. Reuse measurements only under matching geometry and target constraints.|
|OpenXLA, [GPU architecture](https://openxla.org/xla/gpu_architecture), living implementation guide|Fusion, library calls and buffer assignment. Require an alias/lifetime proof before reusing an intermediate.|
|IREE, [Stream dialect](https://iree.dev/reference/mlir-dialects/Stream/), living compiler reference|Dependencies and timepoints govern storage reuse across asynchronous operations. Last host use does not prove device completion.|
|Microsoft, [ONNX Runtime graph optimizations](https://onnxruntime.ai/docs/performance/model-optimizations/graph-optimizations.html), living manual|Provider-dependent rewrites follow graph partitioning. Distinguish planned transforms from the backend actually executing a node.|
|NVIDIA, [TensorRT performance best practices](https://docs.nvidia.com/deeplearning/tensorrt/latest/performance/best-practices.html) and [TensorRT-LLM attention](https://nvidia.github.io/TensorRT-LLM/features/attention.html), living manuals|Shape profiles, timing caches, tactic constraints and separate context/decode implementations. Retain fallback and verify resource budgets. No TensorRT trial is in the archive.|
|NVIDIA, [FasterTransformer](https://github.com/NVIDIA/FasterTransformer), historical source|Specialized transformer execution and fused kernels. Its assumptions about head sizes, masks and supported devices require explicit checks.|
|Aminabadi et al., [DeepSpeed Inference](https://arxiv.org/pdf/2207.00032), 2022, and Microsoft [kernel engineering notes](https://www.deepspeed.ai/2021/03/15/inference-kernel-optimization.html), 2021|Fuse common dataflow and separate latency-sensitive paths. Multi-device partitioning is outside a one-card comparison.|
|ggml contributors, [llama.cpp graph allocator](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-alloc.c), moving implementation|Reserve buffers for compatible layouts and track views. Transfer the ownership checks before considering a shared arena.|

## Attention, memory and serving

|Primary source|Application and semantic boundary|
|---|---|
|Shazeer, [Fast Transformer Decoding](https://arxiv.org/pdf/1911.02150), 2019, and Ainslie et al., [GQA](https://arxiv.org/pdf/2305.13245), EMNLP 2023|Share K/V reads according to already trained head groups. Changing the head count of an existing checkpoint changes the model.|
|Dao et al., [FlashAttention](https://arxiv.org/pdf/2205.14135), NeurIPS 2022|Online normalization and SRAM-aware tiling reduce attention IO without deleting legal keys. Reduction order can still change FP16 outputs.|
|Dao, [FlashAttention-2](https://arxiv.org/pdf/2307.08691), 2023 preprint, ICLR 2024|Parallelize query blocks and improve warp partitioning. A single-query decoder has different parallelism constraints.|
|Shah et al., [FlashAttention-3](https://arxiv.org/pdf/2407.08608), 2024|Hopper-specific overlap and optional lower precision. A T4 cannot validate Hopper-specific paths. No FP8 change was made.|
|Dao-AILab, [query-group shape exchange](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/flash_api.cpp#L573), moving implementation|A related grouping technique provides a useful eligibility cross-check. The Aether experiment uses public SDPA without custom CUDA code.|
|PyTorch [SDPA documentation](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html) and [ATen attention implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/transformers/attention.cpp#L751), 2.8|Math GQA can repeat K/V. Check actual backend dispatch and per-head grouping on each device.|
|Hugging Face, [GPT-Neo attention](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt_neo/modeling_gpt_neo.py#L183) and [activations](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/activations.py), 4.57.3|Unscaled FP32 QK, causal/local masks, probability casting and tanh GELU provide the source operator reference.|
|Kwon et al., [PagedAttention](https://arxiv.org/pdf/2309.06180), SOSP 2023|Logical-to-physical KV blocks and copy-on-write under variable concurrency. Fixed batch generation cannot test queueing gains.|
|Zheng et al., [SGLang](https://arxiv.org/pdf/2312.07104), 2023 preprint, 2024 revision|Radix-tree prefix sharing and scheduling. Prefix reuse needs identity, ownership and paired cold/warm workloads.|
|Liu et al., [KIVI](https://arxiv.org/pdf/2402.02750), 2024|Asymmetric KV quantization changes numerical inputs. Excluded from parity mode.|
|Li et al., [SnapKV](https://arxiv.org/pdf/2404.14469), 2024|Attention-based token selection saves storage by discarding context. Excluded from exact-history comparisons.|
|Leviathan, Kalman and Matias, [Speculative Decoding](https://arxiv.org/pdf/2211.17192), ICML 2023|Distribution-preserving sampling requires a proper verifier and proposal correction. A second model changes the workload, memory and random draws. Separate study only.|

## Hardware, profiling and numerical behavior

* NVIDIA's [CUDA compute capability table](https://developer.nvidia.com/cuda/gpus), [legacy table](https://developer.nvidia.com/cuda-legacy-gpus) and [Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html) inform target naming and shared memory ceilings. Compute capability cannot identify board TDP, clocks or capacity.
* [CUDA best practices](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/index.html), [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/cuda-graphs.html) and [CUTLASS GEMM](https://docs.nvidia.com/cutlass/latest/media/docs/cpp/efficient_gemm.html) cover coalescing, register and shared-memory trade-offs, launch scheduling and hierarchical tiling. Measure hardware counters when available.
* Triton's [fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html), [matrix multiplication](https://triton-lang.org/main/getting-started/tutorials/03-matrix-multiplication.html) and [fused attention](https://triton-lang.org/main/getting-started/tutorials/06-fused-attention.html) give runnable examples of resource-limited fusion and tuning. No Triton dependency was added to runtime.
* PyTorch 2.8 [numerical accuracy](https://docs.pytorch.org/docs/2.8/notes/numerical_accuracy.html) and [reproducibility](https://docs.pytorch.org/docs/2.8/notes/randomness.html) explain ordering, reduced-precision reductions and deterministic options. Equality on one history is insufficient.
* [ROCm compatibility](https://rocm.docs.amd.com/en/latest/compatibility/compatibility-matrix.html), [PyTorch HIP semantics](https://docs.pytorch.org/docs/2.8/notes/hip.html), [Intel GPU execution in Torch](https://docs.pytorch.org/docs/stable/notes/get_start_xpu.html) and [Apple Metal with PyTorch](https://developer.apple.com/metal/pytorch/) provide capability checks. Device-specific synchronization and memory accounting require real runs.
* Intel's [optimization manuals](https://www.intel.com/content/www/us/en/developer/articles/technical/intel64-and-ia32-architectures-optimization.html) and Arm's [Neon to SVE guidance](https://learn.arm.com/learning-paths/servers-and-cloud-computing/sve/sve_basics/) inform feature detection and layout tests. No CPU instruction-set advantage is extrapolated to a different platform.
