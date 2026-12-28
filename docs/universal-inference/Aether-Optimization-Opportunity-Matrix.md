# Optimization decisions

Ordered by strength of evidence and fit to existing implementations. Effects refer to the workload and phase tested. An inexpensive load probe can still choose a slower end-to-end route.

| Priority and decision | Source and mechanism | Benefit under test | Cost, safety boundary and test |
|---|---|---|---|
| 1. Implemented | runtime/onnx_export.py streams external initializers in logical order | Lower peak export residency for large vocabularies | One MiB FP32 slabs, one weight traversal, little endian. Compare four output hashes and process peak. |
| 2. Implemented | Same file reuses masks by effective window within a call | Fewer large causal arrays | Keep a separate mask for each span. Validate mixed layers, cache boundaries and a real exported graph. |
| 3. Opt-in | kernels/native_cpu.py and runtime/native_projection.py use a column-major vocabulary matrix | Fewer bytes per generated token when FP32 values have an exact binary16 encoding | Temporary conversion peak and BLAS reduction differences. Require layout checks, seven signed trials, a positive median, per-checkpoint token and logit replay. AVX2/FMA/F16C only here. |
| 4. Opt-in | runtime/packed_decode.py checks two exact encodings and packs untied embeddings | Reduce table storage and single-row read traffic | Torch CPU, local MKL constraints. Some multi-row paths have to expand weights. Compare load, one-token and request latency. |
| 5. Implemented | cpu_engine.py writes the entire rotated region once and adds bias to private projection output | One fewer redundant write or allocation | Preserve aliases and original rounding. Local tests and trained comparisons, no independent speed attribution. |
| 6. Implemented | spec_decode.py slices verification output before conversion. torch_engine.py forks only populated cache positions with room for the proposed rows | Less verifier scratch and copying | Require valid full-logit shape and correct cache aliases. Test accepted, rejected and stopped continuations. |
| 7. Experimental | prompt_lookup.py probes recent suffixes, verifies conditional target rows and backs off | More useful work per target launch on repetitive inputs | Fork memory, rejection replay, near ties across GEMM shapes. Compare against block size one, ordinary generate and non-repetitive prompts. |
| 8. Deferred | Batch-specific fusion and vectorized norms | Reduce Python and small-op cost on models with little weight traffic | Require traces on each layout and equality across cached positions, residual paths and output selection. |
| 9. Deferred | Device-aware KV paging, GPU graph replay and tiled attention | Limit growth and dispatch overhead on concurrent sequences | Require actual GPU traces, allocator accounting and batch isolation tests. Do not infer device performance from CPU fixtures. |
| 10. Deferred | DFlash 2 or DSpine integration, quantized KV and heterogeneous splitting | Potential throughput and capacity benefits with compatible models | Need matched draft artifacts, sampling proofs, memory budget, transfer measurements and explicit precision consent. |

## Admission rule

A change to an existing default must preserve the declared numerical contract and be supported by deployment measurements. Opt-in packed storage and speculative verification retain their controls. Reject malformed, stale, unsupported or numerically unqualified rows before comparing latency. A fast first block cannot compensate for an invalid cache or a missing reference. See the [competitive study](Aether-Competitive-Architecture-Study.md) for mechanism references and the [benchmark report](Aether-Competitive-Benchmark-Report.md) for the observations.
