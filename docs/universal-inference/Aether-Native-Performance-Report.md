# Aether Native CPU performance

The private column head requires an ordinary CPUExecutionEngine and native kernel provider. The symbol widens eight adjacent output channels at once. Each product is rounded in FP32, four products form one subtotal, then the accumulator is updated. The loop matches the observed transposed OpenBLAS reduction on this machine. It does not assume another BLAS has that order. Layout, finite round-trip, alias, ISA, seven signed input comparisons and local speed checks precede activation. Multi-row logits reconstruct the original contiguous FP32 matrix. Arrays remain owned by the engine. The ordinary Native path is unchanged in its choice of math provider.

The [projection experiment](tables/column.json) compared five geometries, with 13 accuracy trials each. The 50,304 by 512 median moved from 10.64 to 5.41 ms. A vocabulary GEMV does not account for all feed-forward and attention work. See the [packed request profile](tables/profiles/native_packed-request.txt).

## Matched within-process ablation

| Checkpoint | Input | Output | Ordinary tok·s⁻¹ | Packed tok·s⁻¹ | Median paired ratio | Pairs won of 10 |
|---|---|---|---|---|---|---|
| Pythia-14M | 32 | 8 | 122.06 | 171.08 | 1.314 | 9 |
| Pythia-14M | 128 | 16 | 80.03 | 116.53 | 1.184 | 9 |
| Tiny-LLM | 32 | 8 | 229.15 | 349.94 | 1.494 | 10 |
| Tiny-LLM | 128 | 16 | 266.77 | 400.06 | 1.52 | 10 |
| Pythia-70M | 32 | 8 | 38.09 | 44.61 | 1.144 | 9 |
| Pythia-70M | 128 | 16 | 29.04 | 32.32 | 1.143 | 10 |

The ratio is the median of ordinary latency divided by packed latency in each pair. Rates instead use separate arm medians. Ten pairs follow a warmup, with five ordinary-first and five packed-first pairs in shuffled order. A ratio above one favors packing. Both engines stay resident, so use the isolated process measurements for memory. The longer input repeats the original prompt four times and generates sixteen IDs. Every step’s FP32 logit hash matched the other arm on both shapes. The short run compared original eager IDs directly. A [separate replay against the original source](Aether-Extended-Numerical-Replay.md) subsequently checked the longer shape and reports start-order sensitivity.

[All paired trials and hashes](tables/paired-storage.json) and [the isolated-engine control](Aether-Competitive-Benchmark-Report.md) measure different conditions. The isolated control uses native and native_packed. There are too few independent machines and runs to infer a portable speedup.
