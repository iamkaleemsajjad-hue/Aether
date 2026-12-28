# Execution architecture and selection policy

## Current boundaries

The frontend records task, model semantics, tokenizer and weights. The stage-two optimizer can propose transformations. The stage-three backend and loader are responsible for checking whether a target can actually execute them. A single model can have multiple valid execution plans. The [execution graph](Aether-Full-Architecture-Audit.md) separates lowering, publication and per-request state.

* Preserve layer-specific local masks, head counts, absolute and rotary positions, normalization, routing and cache ownership before considering a faster path. Encoder, seq2seq and recurrent state remain distinct contracts.
* Require the selected provider and ISA. The existing placement/planner.py evaluates fit, devices and communication. placement/ledger.py tracks calibration data by hardware and backend build. runtime/kernel_strategy.py calibrates eligible shapes. A candidate must still satisfy the numerical contract.
* Select packed tensors only for a private compatible CPU build. The portable FP32 AEG remains available. No packed or approximate path is forced on a user who selected ordinary Native or Torch.
* Separate prefill, single-row decode and verification. A single-row bandwidth win is relevant to cached output selection. It says little about a multiple-row prompt, where restoring an FP32 matrix can cost more than the saved read. Keep context and draft control local to the request.

## Evidence-based CPU planning

[The planning tool](../../tools/plan_trained_cpu.py) replays the exact checkpoint, build, precision, thread count and token history from a local trained CPU comparison. It requires a qualified manual reference and complete ID-matched trials. It excludes missing process peaks or a measured peak above the supplied budget. For packing, it also requires matching ordinary and packed logit files, a matching interleaved run, matching source IDs and strict latency wins in a majority of pairs in each start order. It cannot certify an unmeasured workload. It only produces a suggestion. It does not change the live production backend or import a competing engine.

The estimated total wall time for N requests is load time plus the first request plus N − 1 times the median warm request. It omits compilation of the already admitted artifact, concurrency, service queuing and frequency changes. The peak constraint uses the larger of the loading and end-of-timing process peaks. A measured peak is not a hard memory bound. Use headroom in production.

The [12 replay decisions](tables/plan-replays.json) illustrate the sensitivity to the workload. With a 600 MiB budget and 500 identical requests, the suggestions are packed Torch for Pythia-70M and Tiny-LLM and ordinary Torch for Pythia-14M. With 350 MiB, Pythia-70M selects ordinary Native because the other observed load peaks exceed that budget. At 128 MiB that checkpoint has no qualified plan. No 500-request service run was performed. These are extrapolations from the observed costs.

## Boundaries for extending the planner

Runtime recommendations across restarts need verified device identity, process ISA, library builds, power policy, cache layout, model binding, shape, precision, workload class and adapter identity. Hardware-specific pack artifacts need integrity, executable compatibility, bounded invalidation and requalification after toolchain changes. First try an explicit placement and verify the requested device with real outputs. Do not promote a CPU fallback to a GPU result. A different GPU, mobile accelerator or new task needs its own measurements before this cost model can select it.

There is no evidence here to enable global quantization, draft models, paged serving, new GPU kernels or offload automatically. The portable execution and integration paths remain independently available.
