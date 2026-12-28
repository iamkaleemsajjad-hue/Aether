# Aether Torch CPU performance

The private Torch CPU path uses the existing MKL eligibility constraints. A matrix is tried in the original upper-word representation and, if necessary, exact binary16 storage. All source FP32 bits must round-trip. The single-row CPU symbol widens inputs to FP32 before accumulation. Signed random vectors independently check the local reduction result. Biased layer projections remain ordinary. Batched rows use ordinary FP32 math with request-local expansion space where available. Untied input embeddings need no GEMV. Only selected rows are widened. This path does not run Inductor inside Aether.

The smaller Pythia result is a counterexample to deploying this path unconditionally. The exact encoding check is a correctness condition and conveys no speed guarantee. The workload, memory bandwidth and cache regime affect the result. Ordinary Torch stays independently selectable.

## Matched within-process ablation

| Checkpoint | Input | Output | Ordinary tok·s⁻¹ | Packed tok·s⁻¹ | Median paired ratio | Pairs won of 10 |
|---|---|---|---|---|---|---|
| Pythia-14M | 32 | 8 | 149.42 | 122.19 | 0.982 | 4 |
| Pythia-14M | 128 | 16 | 190.84 | 220.78 | 1.132 | 9 |
| Tiny-LLM | 32 | 8 | 247.52 | 309.44 | 1.181 | 7 |
| Tiny-LLM | 128 | 16 | 299.39 | 376.94 | 1.269 | 10 |
| Pythia-70M | 32 | 8 | 49.79 | 52.94 | 1.061 | 7 |
| Pythia-70M | 128 | 16 | 37.66 | 41.80 | 1.118 | 7 |

The ratio is the median of ordinary latency divided by packed latency in each pair. Rates instead use separate arm medians. Ten pairs follow a warmup, with five ordinary-first and five packed-first pairs in shuffled order. A ratio above one favors packing. Both engines stay resident, so use the isolated process measurements for memory. The longer input repeats the original prompt four times and generates sixteen IDs. Every step’s FP32 logit hash matched the other arm on both shapes. The short run compared original eager IDs directly. A [separate replay against the original source](Aether-Extended-Numerical-Replay.md) subsequently checked the longer shape and reports start-order sensitivity.

[All paired trials and hashes](tables/paired-storage.json) and [the isolated-engine control](Aether-Competitive-Benchmark-Report.md) measure different conditions. The isolated control uses torch_cpu and torch_packed. There are too few independent machines and runs to infer a portable speedup.
