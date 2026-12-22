# GPU memory, ownership and calibration

## Three distinct measurements

The archive contains compiler process measurements, loading snapshots in each timing process and allocator events inside Kineto profiles. The intended after-warmup comparison failed during the first manual worker. **There is no matched steady-state T4 peak for Aether.** None of the numbers below substitute for it. Units are MiB, with one MiB equal to 1,048,576 bytes.

|Checkpoint|Host compile peak RSS|Unique FP16 GPU weights|After load allocated / reserved|Inactive split after load|Allocation retries|
|---|---:|---:|---:|---:|---:|
|SmolLM2|1,516.9|256.6|259.6 / 274|14.4|0|
|Qwen3|5,684.6|1,136.9|1,136.9 / 1,196|59.1|0|
|GPT-Neo|3,187.7|678.6|678.6 / 762|83.4|0|

Compiler RSS comes from `records/*-compile-aether-0.json`. The load snapshots come from `*-time-aether-0.json` before any timed generation. The adapter measures storage identities, so tied heads do not count twice. A packaged artifact includes metadata, tokenizer, indexes and stored tensors. Tensor residency can be smaller. Inactive split bytes are allocator statistics, insufficient by themselves to identify harmful fragmentation.

The following are maxima among recorded CUDA allocation events during the separate batch-1, 256 input, 8 output capture. The historical worker warmed 32/2, so the larger prefill encountered calibration and compiled engines encountered new shapes. The end measurement is a snapshot following a short request. The [complete profile table](tables/historical-profile-peaks.csv) also includes the other engines.

|Checkpoint|Aether allocated / reserved peak|Transformers allocated / reserved peak|Aether before / end live|Aether observed decode peak|Additional live bytes in peak allclose range, MiB|
|---|---:|---:|---:|---:|---:|
|SmolLM2|604.4 / 658|279.5 / 298|267.8 / 267.8|275.9|192.0|
|Qwen3|2,188.5 / 2,468|1,194.9 / 1,222|1,145.3 / 1,145.3|1,184.4|597.1|
|GPT-Neo|1,035.9 / 1,174|831.8 / 864|686.8 / 686.8|712.6|199.1|

Neither reserve minus allocated nor total NVML usage measures live request storage. Peak reserve and peak allocation may occur at different instants. As an example, vLLM's Qwen3 allocation started near 5,763 MiB in its capture. This includes its pool policy. Subtracting another engine's weights or ranking steady-state efficiency from that snapshot would be misleading.

## Causal chain and numerical bounds

1. At the measured revision, `TorchAEGEngine._forward_device` resolved a projection table at a new phase and row count. `_projection_probe_shapes` put the vocabulary head among the candidates. Calibration runs inside an inference request on first use. Independent workers have independent caches.
2. `_resolve_projection` built a probe at the full number of rows. The mathematical output of that head has shape `[batch × sequence, vocabulary]` even though ordinary last-position generation slices the hidden state before projection.
3. `StrategyCalibrator._time_candidate` held reference and candidate tensors, converted both to FP32 and invoked `torch.allclose`. [ATen TensorCompare.cpp](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/TensorCompare.cpp#L389) computes tolerances, differences and finite masks. These temporary tensors overlap. Repeated candidate trials also create more temporary outputs.
4. For all three Aether profiles the allocation event with the highest live bytes is nested on the launching thread inside **prefill → allclose → isclose → isfinite → mul**. The final column above subtracts the last live count just before the enclosing allclose. It excludes earlier conversions and is neither a guaranteed reduction nor a sum of individual allocations. Matching shapes, code and nesting give stronger attribution than a name alone.
5. Crucially, `_project_logits` calls `_linear` directly. It never reads the calibrated `_matmul` table. The router and expert projections also use `_linear`. The old head calibration could not improve the actual vocabulary operation. It could influence other shapes through an inappropriate fallback. It also warmed allocator and GEMM paths incidentally.

|Vocabulary|One hypothetical FP16 output at 256 rows|Two FP32 comparison arguments alone|One last-row FP16 output|
|---|---:|---:|---:|
|49,152|24.00 MiB|96.00 MiB|96 KiB|
|151,936|74.19 MiB|296.75 MiB|296.75 KiB|
|50,257|24.54 MiB|98.16 MiB|98.16 KiB|

The computed quantities are lower-level tensor sizes. They cannot be subtracted from a process peak to predict a replacement peak. Another operator may become the new maximum. At 16 × 256 the Qwen3 FP16 head probe alone would occupy 1,187 MiB if materialized. It has no role in tactic selection for ordinary generation.

## Implemented allocation policy

* Identify actual dense consumers in the representative first block. Omit the head, expert and router probes. Bias, non-contiguous weights, missing or unrepresented shapes go to the reference. This deliberately gives up tuning for exceptional shapes.
* For exact `M,K,N`, element size `s` and padded row count `P`, admit only if `(M + P) K s + P N (4s + 4)` fits. The limit is 32 MiB and, for CUDA-like devices exposing memory information, at most one eighth of free memory. These are conservative scratch limits, not performance optima. GEMM libraries and the caching allocator can require additional memory.
* Perform admission before allocating a probe. Build signed, reproducible rows with no model RNG use. Test the full candidate output against a finite reference with identical shape, dtype, device and element values. Drop it before the timing loop. A timed alternative must be faster and pass screening. Reference failure or unsupported synchronization leaves reference execution in place.
* Use the versioned exact-geometry key. Limit each calibrator to 256 choices. Recheck persistent alternatives against the current representative weight when the executor provides a probe. A finite signed pattern screens formulations. Strict source equivalence requires real histories and separate admission.

Chunking or sampling a full vocabulary comparison would preserve work with no consumer. Moving comparison to CPU would add readback and could change the tested algorithm. Both were rejected for this path. The [local process experiments](Aether-Performance-Comparison.md) verify removal of the first-call high-water increase on a small CPU fixture. There is no post-change GPU measurement.

## KV, activations and future scheduling

For dense K/V the nominal live bytes are `2 × B × Σ(layer capacity × KV heads × head width × bytes per value)`. At 384 slots, B1 and FP16 this gives 8.44 MiB for SmolLM2, 42 MiB for Qwen3 and 36 MiB for GPT-Neo assuming all layers retain the prefix. Logical positions, capacity and actual backing storage differ. GPT-Neo local attention may read only the last 256 positions while keeping more storage. Cache eviction is outside this experiment.

`_append_kv` can reserve a known horizon and grow incrementally otherwise. A sliced view can keep the full allocation alive. Account via storage identity, include padding, retain ownership per request and copy only valid prefixes on growth. Reuse a region only after the last reader has completed on all streams. Avoid caching graph inputs with mutable cache pointers across requests. MQA/GQA should retain compact KV head counts. Encoder cross-attention, routed experts, state-space convolution buffers and recurrent state require separate lifetimes.

The proposed planner first reserves immutable weights and valid cache capacity. Next it fits transient projections, attention and staging buffers by dtype, alignment, alias class and stream completion. It can compare a recomputation cost against bytes retained. Scheduling must reject a plan that changes masks, reduction precision, logits or cache visibility. Paging, graph capture and rematerialization remain prospective. No pooling or quantized cache is enabled by this study.

**Acceptance run.** Use new worker directories. Compare the original checkout, the patch and calibration disabled on identical shapes. Capture cold, warmed and phase-specific allocated and reserved maxima, allocator retries, inactive splits, sampled RSS and NVML. Record the actual strategy, kernel trace, full greedy histories and reference probes. Report warm p95 and throughput together with the memory delta. A memory decrease alone cannot authorize rollout.
