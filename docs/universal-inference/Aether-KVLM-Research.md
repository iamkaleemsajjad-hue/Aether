# KVLM research and comparability

Review target [ankit1063/KVLM at 3a8ccb0](https://github.com/ankit1063/KVLM/tree/3a8ccb0dd8f4501138e4248e72d7a7ddfeb01f56). The [license](https://github.com/ankit1063/KVLM/blob/3a8ccb0dd8f4501138e4248e72d7a7ddfeb01f56/LICENSE) is MIT, copyright 2026 Ankit Sharma. The Aether implementation uses independently written code. The optional Rust example calls KVLM's public core API. No KVLM implementation or model weights are redistributed.

The [review inventory](tables/kvlm-source.csv) identifies 155 tracked files by size and SHA-256, including the Rust modules, WGSL shaders and benchmark drivers. The workspace has separate core, CLI and desktop app crates. The inference experiment needs only the core. Duplicating the desktop application's dependency tree would add unrelated build and network costs.

## Reading the published race

The [project README](https://github.com/ankit1063/KVLM/blob/3a8ccb0dd8f4501138e4248e72d7a7ddfeb01f56/README.md) reports a laptop RTX 4070 setup with a mixture of GGUF model and draft configurations. The [race script](https://github.com/ankit1063/KVLM/blob/3a8ccb0dd8f4501138e4248e72d7a7ddfeb01f56/bench/race.py) warms the endpoint and picks a median wall-time trajectory. Engines do not always have the same drafter. The CPU example also benchmarks a specialized low-bit operation. Neither result measures the FP32 CPU experiment in this package.

An accepted draft saves target steps when its verification cost per committed token is low enough. Context copying can avoid draft inference altogether. Cooperative matrices primarily affect large multi-row operations. A speedup with all three mechanisms active does not establish which mechanism caused it.

## Scope of the independent control

The local runner uses the original ID list, reset state, a fixed output count, greedy target sampling, F16 cache, no prompt skimming, and explicit plain, copy or draft modes. It records first delivery, total time, engine timings, cache hits, issued rounds, accepted tokens, copies and memory counters. No wall-time ranking is made against a CPU process on a different device. A valid multi-mode comparison additionally requires matched adapter, verified model hash, no prompt reuse and a working matched drafter for the draft arm.

Pythia-14M and 70M use GPT-NeoX. The pinned configuration's architecture table excludes it. Tiny-LLM uses Llama GQA with head dimension 96, which the shape validator admits. The shape check alone did not allow loading. The [technical analysis](Aether-KVLM-Deep-Technical-Analysis.md) explains why even a floating-point GGUF does not establish FP32 execution.

## Local experiment

The stock inference code rejected the [Pythia-14M vocabulary](tables/kvlm-p14-plain.txt) before model execution. It rejected [Tiny-LLM at load](tables/kvlm-tiny-plain.txt) because gpu/model.rs requested 2,048 positions for a checkpoint limited to 1,024. The source copy used to audit the project remains unchanged. An independent experiment changed one initial reservation in the isolated build to min(2048, model context limit). The checkpoint, context bound, tokenizer, weights and all kernels were unchanged. This is a locally adapted binary, not an upstream release result.

On Intel UHD Graphics, Vulkan driver 101.7088, no split, ten warm requests per mode with the same 32 Tiny-LLM IDs and eight fixed outputs, every recorded ID equaled the eager CPU reference. There is no full-logit capture for this path. Weights were ingested from the verified F32 GGUF. In the pinned [GPU weight loader](https://github.com/ankit1063/KVLM/blob/3a8ccb0dd8f4501138e4248e72d7a7ddfeb01f56/crates/kvlm-core/src/gpu/weights.rs), floating rows enter scaled byte packing. KV storage is F16. The engine reported 13,885,184 weight bytes, 417,792 KV bytes and 12,542,960 scratch bytes. These are logical allocations, not physical device peaks.

| Run | Wall tok·s⁻¹ | First delivery ms | Verification rounds | Accepted | Copied |
|---|---|---|---|---|---|
| bounded-plain | 433.88 | 7.43 | 0 | 0 | 0 |
| solo-plain | 564.51 | 5.52 | 0 | 0 | 0 |
| solo-copy | 544.37 | 4.35 | 1 | 0 | 0 |

The [first bounded run](tables/kvlm-bounded-plain.jsonl) overlapped other tests. The [plain](tables/kvlm-solo-plain.jsonl) and [adaptive copy enabled](tables/kvlm-solo-copy.jsonl) repeats ran separately. There were no actual copy rounds or accepted proposals in the copy-enabled repeat. It cannot measure successful context copying. No compatible DFlash 2 or DSpine draft was available. No claim of equal FP32 performance, Vulkan support in Aether or speedup from speculation follows. [Build and replay](Reproduction.md).
