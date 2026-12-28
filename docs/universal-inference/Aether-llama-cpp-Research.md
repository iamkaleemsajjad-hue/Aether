# llama.cpp as a CPU control

The experiment uses the [pinned b13741 source](https://github.com/ggml-org/llama.cpp/tree/96585a55b40f7262bffabb0093e13ed3de24f4e7). The FP32 GGUF is derived from exactly the admitted checkpoint. GPT-NeoX QKV head interleaving requires a permutation. For the Llama checkpoint, the independent audit reversed the query and key RoPE permutations. Every learned element was compared as FP32 bits. Different container hashes are expected.

## Mechanisms worth isolating

* The model loader and src/llama-mmap.cpp support mapped weights. Resident pages, private commit and file size are distinct. The observed smaller private commit is compatible with file-backed storage and a smaller runtime. It does not establish a causal split between them.
* ggml/src/ggml-cpu/ggml-cpu.c selects type-specific vector products, with implementation work in vec.cpp and architecture-specific sources. AVX2, AVX-512 and ARM NEON support in source is distinct from observing a specific hot instruction on this machine. FP32 GGUF excludes a Q4 arithmetic advantage in this race.
* src/llama-kv-cache.cpp tracks per-sequence state. The local bridge uses separate slots for fresh-prefix and cached histories. Shared state between those tests would invalidate the comparison.
* The bridge keeps generation inside compiled code. Native Aether makes Python-level calls for multiple operations per layer and delegates dense products to BLAS. Its observed projection cost is directly addressable. The wall-time difference alone cannot apportion overhead to the scheduler, cache layout, library, SIMD or language.
* GPU offloading, flash attention, quantized weights and speculative generation are separate experimental axes. This CPU control does not demonstrate their contribution.

## What changed in the diagnosis

The local NumPy OpenBLAS identified its kernel as Prescott. Inspection of the local FP32 transposed vector kernel showed separately rounded scalar products grouped by four. An independent reproduction matched all sampled outputs on five geometries. A straightforward FMA reduction failed the same bit test. Aether's experimental column-major kernel preserves the four-product order and processes independent rows together. Its [microbenchmark](tables/column.json) and [end-to-end results](Aether-Native-Performance-Report.md) answer different questions. A local projection speedup is not sufficient evidence to change default executor policy.
