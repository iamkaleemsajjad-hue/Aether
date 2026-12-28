# CPU memory and conversion costs

## Trained checkpoint observations

All columns after the executor are MiB. Ordinary and packed processes ran independently. The savings column is the exact difference in tensor payload after qualification. RSS is the sampled working set after the one-token tests. Load peak is the process high-water mark up to the end of loading. Commit is process private committed memory at the timing boundary, which may be paged. It does not measure the private resident working set.

| Checkpoint | Path | Weight savings | Ordinary RSS | Packed RSS | Ordinary load peak | Packed load peak | Ordinary commit | Packed commit |
|---|---|---|---|---|---|---|---|---|
| Pythia-14M | native | 24.6 | 111.9 | 87.4 | 110.6 | 125.9 | 160.9 | 135.9 |
| Pythia-14M | torch_cpu | 24.6 | 273.4 | 246.1 | 269.5 | 279.2 | 313.5 | 257.9 |
| Tiny-LLM | native | 23.4 | 108.8 | 85.5 | 112.1 | 122.9 | 157.4 | 134.3 |
| Tiny-LLM | torch_cpu | 24.2 | 272.2 | 247.7 | 266.1 | 277.8 | 318.7 | 265.8 |
| Pythia-70M | native | 98.2 | 326.6 | 228.5 | 326.5 | 377.9 | 375.5 | 277.6 |
| Pythia-70M | torch_cpu | 98.2 | 488.2 | 391.0 | 483.9 | 535.8 | 500.8 | 431.0 |

For Pythia-70M each vocabulary table has 50,304 × 512 elements. Storing two instead of four bytes saves 49.125 MiB per table and 98.25 MiB across these untied input and output matrices. A tied table is counted only once. Each block must round-trip to the source FP32 representation. This is a constraint on storage, independent of the reduction-order checks in the executor.

## Why peak and residency move in opposite directions

Retaining both original matrices during conversion increased the observed load peak to 427.7 MiB Native and 584.7 MiB Torch on Pythia-70M. Releasing the original untied head after its qualification and before packing the input table yielded 377.9 and 535.8 MiB. The new peak is still higher than ordinary loading because the candidate matrix coexists with its source until qualification. A memory-constrained deployment must budget for that overlap, the verifier probes and any multi-row expansion. Persistent sidecars were not used.

## ONNX export

The prior exporter materialized full initializers for external data. The new writer streams logically ordered FP32 values in bounded slabs. Pythia-70M export took 16.66 s and peaked at 2234.7 MiB before, versus 3.09 s and 340.2 MiB after. This is a 84.8% difference in observed peak working set across two individual processes. The model manifest and four generated file hashes matched. OS paging, file cache and free RAM were not controlled. Do not extrapolate this single observation to inference or VRAM. See [before](tables/prior-graph-export.json) and [after](tables/graph-export.json).

In a 12-layer, 1,024-position test with a mock session, one FP32 attention mask costs 4 MiB. Sharing by effective window within the call reduced distinct feed payloads from 48 to 4 MiB for global attention and from 48 to 8 MiB for alternating local and global layers. The ten-run medians moved from 35.20 to 3.02 ms and 39.57 to 6.36 ms. These times measure feed preparation and mock calls. Provider internal copies, graph attention workspace and the KV payload are outside that estimate. A real two-position ORT fixture previously attempted position three to generate a single output at capacity. It now returns ID 18 without a redundant private-cache step. Caller-owned cache advancement remains intact. See [baseline](tables/prior-onnx.json) and [updated probes](tables/onnx.json).

## Missing measurements

No allocator result here describes CUDA memory, device fragmentation, HBM traffic or energy. The CPU measurements include imported libraries and resident model pages. They cannot isolate exact physical residency of shared mappings. KVLM records GPU logical payloads separately. Speculative forks have independent [payload accounting](Aether-Speculative-Decoding-Report.md).
