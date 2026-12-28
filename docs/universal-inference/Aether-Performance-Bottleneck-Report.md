# Where the time goes

## Projection cost is directly visible

The unmodified local snapshot ran three Pythia-70M requests under cProfile. The [Native trace](tables/profiles/native-request.txt) recorded 0.461 s of 0.567 s in 888 SGEMM calls. The [Torch trace](tables/profiles/torch_cpu-request.txt) recorded 2.327 s of 3.226 s inside 600 linear calls. These are separate instrumented processes with very different elapsed times. They locate expensive calls, and cannot be used as the throughput ranking. The profiler cannot separate BLAS implementation, memory bandwidth, scheduler interference and page faults within one call.

The [packed Native trace](tables/profiles/native_packed-request.txt) recorded 864 ordinary SGEMM calls plus 24 column-head calls, as expected for three eight-token requests. A full projection still runs once for every output decision. The opt-in layout reduces the bytes read from the vocabulary matrix while preserving the FP32 reduction tested locally. At 50,304 × 512, a single complete FP32 read is 98.25 MiB. The exact packed version is 49.125 MiB. These are logical reads, not measured DRAM traffic.

| Bottleneck | Measured or confirmed | What would establish the cause more precisely |
|---|---|---|
| Vocabulary projection | Isolated median 10.64 to 5.41 ms on one 70M geometry. End-to-end gains were smaller. | Record CPU frequency and LLC misses, memory traffic and multi-thread scaling with a fixed power policy. |
| Smaller model overhead | llama.cpp leads the isolated Pythia-14M and Tiny-LLM CPU runs. | Compare C++ dispatch and Python boundaries on the same projection provider. A timing difference alone cannot identify the fraction attributable to Python. |
| Loading and conversion | Packed loading temporarily retains source and candidate. External ONNX data previously multiplied process peak. | Repeat cold and warm file-cache runs with private working set and mapped-page counters. |
| Attention and KV | Mixed-window mask generation produced redundant per-layer arrays. Graph controls exchange KV with the host. | Measure long prompts, per-request state and device-bound graph I/O separately. Do not attribute provider overhead to the attention kernel alone. |
| Repeated context | All 120 proposed IDs per executor were accepted in the repetitive lookup trial. Ordinary text produced no proposals. | Expand to a held-out corpus, matched batch sizes and fork pressure. |
| Warm graph execution | The measured Inductor control captured decode without warm graph breaks. Prefill stayed eager. | Compare compiled prefill, static versus dynamic cache and generated code on the same CPU. Do not claim general superiority over Inductor. |

## Release regressions

The archived-executor replays changed worker order, and the ordinary path timings moved substantially despite fixed logical CPU masks. On Tiny-LLM ordinary Torch lost to the prerelease in both orders. The immediate pre-change Torch baseline and current ordinary Torch differ in the speculative cache fork, unused by this benchmark. No single root cause for those speed changes has been established. The default routes therefore have no universal improvement claim. The pack-specific test used randomized balanced pairs to reduce order effects. Its [Native](Aether-Native-Performance-Report.md) and [Torch](Aether-Torch-Performance-Report.md) results include losing shapes.

No hardware performance counters, GPU SM occupancy, Nsight traces or physical DRAM bandwidth measurements were taken in this CPU study. The Intel Vulkan control is an external engine with a different arithmetic contract. The prior Tesla T4 experiment belongs to a different worktree.
