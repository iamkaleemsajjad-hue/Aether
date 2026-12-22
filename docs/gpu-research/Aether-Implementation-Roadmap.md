# Implementation sequence and acceptance gates

This plan precedes the working-tree implementation. See the engineering and regression reports for delivered scope.

|Priority|Evidence and decision|Cost and risk|Acceptance experiment|
|---|---|---|---|
|1. Projection calibration|All three T4 peaks occur in an unused head probe. Change `runtime/torch_engine.py` and `runtime/kernel_strategy.py` to probe only dispatchable shapes and bound scratch.|Small code surface, numerical risk from selection order. Preserve the reference path.|Replay archived allocation events. Compare isolated CPU processes, real shapes, signed probes, cold and warm timings, IDs and logits. Remeasure T4 separately.|
|2. Evidence recovery|An interrupted memory worker blocks the stage. Change `benchmark/research_t4/run.py`, worker state and reporting.|Medium. Mixing sources, duplicate writers and stale aggregates compromise an entire run.|Simulate termination, identity mismatch, unsupported models and truncated output. Confirm no lost attempts and no false passes.|
|3. Numerical isolation|GPT-Neo produces different continuations across processes. Build a forced-prefix diagnostic under `benchmark/research_t4`. Capture projections, attention and residual boundaries.|Medium. Tracing can perturb timing. Keep tracing separate.|Compare identical token histories, local-window boundaries, per-layer outputs and cache state. Hold attention, packing and calibration constant one at a time.|
|4. Decode dispatch|Per-step host reads can stall greedy batched generation. Evaluate an explicit candidate on the exact no-stop path.|Medium. No acceleration claim until timed against the existing CUDA path.|Check every row of each sequence, stops, callbacks, allocation growth, TTFT and warmed latency.|
|5. GQA and scheduling|SmolLM2 and Qwen use math SDPA in the captured Aether requests. Inspect equivalent layouts and eligible kernels.|High. Changed reductions, masks, memory traffic and unsupported hardware.|Warm identical shapes before capture. Compare timings, full histories, MHA/MQA/GQA, ALiBi, local masks and softcaps. Keep the existing fallback until validated.|
|6. Serving and graph memory|Long-context KV and workspace costs need independent measurement.|High. Paging and stream reuse require explicit ownership.|Validate mixed lengths, reuse, cancellation, allocation failures, multi-request peak memory, tail latency and fragmentation. No default cache eviction.|

A failed parity or memory gate blocks promotion. A throughput change on one machine does not set a universal regression threshold. Keep reproducible, independent before/after/repeat processes. Do not backfill the original interrupted trial.
