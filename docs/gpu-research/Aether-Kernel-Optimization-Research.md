# Kernel execution and attribution

## Method

The December benchmark captured a load and a generation trace for each of 20 supported engine/model pairs on one T4. The generation workload was 256 input IDs and 8 greedy outputs, batch one. No profiling range was used as a substitute for the separate warmed 128-token throughput tests.

The new [attribution tool](../../benchmark/research_t4/trace_attribution.py) streams Kineto events and joins every device kernel to a unique runtime or driver correlation ID. It uses the launching process, thread and API start time to find the enclosing prefill or decode annotation. The innermost marked region supplies an operator label. This handles asynchronous kernels that finish outside the host range. Missing, ambiguous and out-of-forward launches stay unassigned. Counts reconcile to every original generation record. A CPU annotation's inclusive duration is never reported as GPU kernel time.

From the repository root, use a new output file outside the evidence tree.

```powershell
python -B -m benchmark.research_t4.trace_attribution --evidence build/t4-forensics/evidence --out build/t4-forensics/phase-kernels-recheck.csv
```

The private kernel inventory retains the symbol names, register counts, shared-memory fields and occupancy estimates when Kineto supplied them. [Phase totals](tables/historical-kernel-phases.csv) preserve every observed phase including the second decode spike. [Profile totals](tables/historical-profile-peaks.csv) give the union of kernel intervals and gaps between them. Summed durations can overlap. Gaps may include copies, synchronization, host work and compiler setup.

## What the traces show

|Model|Aether / manual / Inductor kernels, whole request|Aether / Inductor API launches, whole request|Aether / Inductor device-to-host copies|
|---|---:|---:|---:|
|SmolLM2|11,824 / 13,611 / 7,890|11,824 / 4,434|24 / 63|
|Qwen3|14,709 / 16,301 / 10,316|14,709 / 6,010|20 / 59|
|GPT-Neo|3,147 / 5,530 / 5,875|3,091 / 3,674|24 / 219|

A CUDA runtime launch count and a device kernel count are different counters. Inductor's second decode launched 4,319, 6,805 and 3,316 kernels respectively. The entire profile contains approximately 72.6, 69.6 and 47.4 seconds of gaps between kernels for Inductor. The historical smaller warmup did not cover the profiled sequence length. These traces mix setup with execution. The first-use spikes prevent comparing full-range durations as steady-state latency.

The next table describes the **median per forward over decode calls 3–7**. This is a retrospective view of the stable tail of seven calls. Calls 1 and 2 remain in the tables and all complete-request counts. The figures are kernel counts and summed device milliseconds. They exclude sampling outside the annotated forward.

|Model|Aether|Manual|Transformers|Inductor|
|---|---:|---:|---:|---:|
|SmolLM2|1,367 / 6.973|1,672 / 10.198|1,671 / 10.207|514 / 5.895|
|Qwen3|1,753 / 11.267|2,010 / 17.667|2,009 / 18.199|508 / 9.833|
|GPT-Neo|250 / 4.005|685 / 8.279|684 / 8.279|362 / 6.167|

**SmolLM2.** Aether used math SDPA 240 times. Its seventh decode performed 480 device kernels in attention across 30 layers. Inductor dispatched 30 `fmha_cutlassF_f16_aligned_64x64_rf_sm75` kernels plus 272 Triton-named kernels across the forward. Aether's attention region summed to 2.08 ms. The CUTLASS kernels alone summed to about 2.05 ms. The launch count advantage is large, but those device durations are close and the CUTLASS count excludes surrounding transforms. Other unfused work and host scheduling are important hypotheses for the remaining gap.

**Qwen3.** Aether used math SDPA 224 times. The seventh decode had 448 attention kernels and 1,128 launches inside decode outside the more specific annotations. The latter include operations such as normalization, position arithmetic and residuals. There is insufficient attribution to label them all normalization. Attention summed to 2.59 ms. The 28 Inductor CUTLASS FMHA kernels summed to 1.34 ms, with 282 Triton-named kernels throughout that forward. Aether's packed gate/up and head GEMVs accounted for approximately 1.74 and 1.38 ms respectively. Optimizing a head probe alone will not remove these necessary products.

**GPT-Neo.** Aether had 24 math SDPA and 168 efficient SDPA invocations. Its seventh decode used 24 CUTLASS attention kernels, 0.588 ms total, and 24 activation kernels, **0.043 ms total**. Gate and down projections cost roughly 0.891 and 0.850 ms. The efficient attention path and packed projections are credible contributors. The traced Inductor route used the GPT-Neo eager attention definition, with separate float work and no matching CUTLASS FMHA symbols. Earlier CPU activation ranges cannot explain these T4 timings. Numerical differences disallow treating the two executions as interchangeable in all workloads.

These observations support a mechanism, without assigning the entire end-to-end gap to a single operator. The archived data lack Inductor's emitted source and schedule, matched warmed profiles, Nsight counters, DRAM bytes, L2 hit rate, Tensor Core activity and achieved occupancy. Kineto's static occupancy estimates cannot recover those counters.

## A distinct decode experiment

The [PyTorch 2.8 SDPA contract](https://docs.pytorch.org/docs/2.8/generated/torch.nn.functional.scaled_dot_product_attention.html) limits CUDA GQA backends. Its [math path](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/transformers/attention.cpp#L751) can expand K and V by head. For a single query with identical visible history, each KV head serves a group of independent query heads. Put the group along the SDPA query-row axis. For `Hq = G × Hkv`, view `[B,1,Hq,D]` as `[B,Hkv,G,D]` and pair it with transposed views of the original `[B,S,Hkv,D]` cache. Softmax still reduces over the same S keys. Restore the original head order after the product. No explicit K/V expansion is required. An analogous shape transformation appears in [FlashAttention's implementation](https://github.com/Dao-AILab/flash-attention/blob/main/csrc/flash_attn/flash_api.cpp#L573).

This experiment uses ordinary SDPA and does not claim FlashAttention. It is confined to `grouped_decode` in the benchmark. GQA and MQA are eligible only for one unmasked query without ALiBi, local windows or score softcaps. MHA, padding and all other cases retain the existing path. No causal triangle is allowed along the group axis. The experiment counts actual calls, measures request memory separately and captures an additional 256/16 numerical check. Changed tiling can still change reduction order. The implementation makes no promise about fused backend selection. Only a prospective run can decide whether the changed layout helps on a specific device.

### CPU layout test and decision

[Raw measurements](tables/cpu-grouped-decode-trials.csv) contain 144 operator trials on Torch 2.9.1+cpu with two threads. For each head geometry and dtype, cross batches 1 and 4 with histories 32, 256, 1,024 and 2,048. Use the same seeded, strided tensors and eight spare KV positions. Run native SDPA, grouped layout, then native again. Each trial includes three warmups and 21 timed calls. A separate profiler call measures positive self-allocation bytes. Reproduce with `python -B -m benchmark.grouped_decode_study --out NEW.csv`.

|Query / KV heads × width|Dtype|Faster than both controls|Median time ratio|Exact outputs|Largest absolute error|
|---|---|---:|---:|---:|---:|
|9 / 3 × 64|FP32|3/8|0.822|0/8|2.98e−7|
|16 / 8 × 128|FP32|3/8|1.037|0/8|6.56e−7|
|8 / 1 × 64|FP32|7/8|0.795|0/8|3.87e−7|
|9 / 3 × 64|FP16|6/8|0.586|8/8|0|
|16 / 8 × 128|FP16|7/8|0.594|8/8|0|
|8 / 1 × 64|FP16|8/8|0.424|0/8|1.22e−4|

The ratio divides each candidate median by the mean of its two control medians, then takes the median across shapes. The candidate increased positive self-allocation bytes relative to both controls in **48/48** cases. For 16/8 × 128 FP16, batch 1 and history 256, times were 507.2 → 303.3 → 540.7 µs while allocation volumes were 8,272 → 12,384 → 8,272 bytes. This measures allocation traffic. Peak process memory and device memory require separate measurements. The fixed order and variable control timings limit causal interpretation. Only 16/48 cases were bitwise equal. Keep the variant experimental pending checkpoint, GPU and end-to-end qualification.

## Kernel ownership and next experiments

|Execution boundary|Dense Torch operation|Profiling or acceptance requirement|
|---|---|---|
|Embedding and position|Gather, learned positions or rotation tables, optional Q/K norm|Check source positions, ragged rows, local and global frequencies.|
|Attention input and output|Packed QKV or independent GEMMs, output projection|Separate packing and layout effects. Check output and intermediate strides.|
|Cache|`_append_kv` and valid-prefix views|Count copied bytes and capacity by backing storage, including growth boundaries.|
|Attention|SDPA, explicit scores for special semantics, softmax and V product|Record actual math, efficient or other symbols. Avoid assigning a kernel by configuration alone.|
|Residual and feed-forward|LayerNorm or RMSNorm, packed or split gate/up, GELU or SiLU, down projection|Test fused reductions at matched dtype. Track spills, temporary arrays and reference margins.|
|Vocabulary and sampling|`_project_logits`, `_linear`, device argmax and host reads|Measure last-row versus all rows. Deferred readback is limited to a separate no-stop greedy ablation.|
|Experts, encoders and recurrent layers|Routing, selected expert products, bidirectional/cross masks, convolution and state update|Different pathways with no T4 profile in this archive. See the [family inventory](tables/model-family-evidence.csv).|

Future measurement should warm the exact profiled shape in the profiling worker, repeat with the change disabled, and measure synchronized uninstrumented requests separately. Use Nsight Systems for API queues and stream gaps. Use Nsight Compute on a selected repeated kernel for occupancy, memory throughput, cache sectors, tensor-pipe use, register pressure, stalls and warp efficiency. Record replay overhead and permission failures. Larger tiles may gain reuse while losing occupancy. The acceptance decision is gated on actual request time, memory and output behavior.
