# Aether universal inference research

**Decision for the W working tree** • Keep ordinary Native and Torch selectable. Offer the new exact-storage layouts as experiments. Carry forward the bounded external-data exporter and the cache-correctness checks. The measurements support a useful CPU optimization. They do not establish portable dominance over compiled or specialized engines.

The reference point is the local working tree based on e603f50c6379f77fa5e92605a9031f0ca104824b. The working changes are unpublished. The original T4 evidence is separate. [Engineering audit](Aether-Final-Engineering-Audit.md) · [Reproduction](Reproduction.md) · [Raw requests](tables/experiments/requests.csv) · [Phase timings](tables/experiments/steps.csv)

## Measured outcomes

The table reports generated tokens per second for batch one, 32 input tokens and eight fixed greedy outputs. A fresh process per path ran a first call, a warmup and ten measured requests on the same two physical cores of one Intel Core i5-1334U. The denominator is the median request duration including prefill. The named Inductor control uses eager prefill and compiled static-cache decode. The llama.cpp control uses F32 GGUF weights and F32 KV cache. Each row passed the same original-ID and numerical gates for the stated workload.

| Checkpoint | Native | Native packed | Torch | Torch packed | PyTorch manual | HF generate | Inductor | llama.cpp | ORT CPU | OpenVINO CPU |
|---|---|---|---|---|---|---|---|---|---|---|
| Pythia-14M | 99.20 | 139.53 | 208.00 | 179.05 | 105.62 | 95.27 | 153.43 | 278.13 | 62.46 | 126.98 |
| Tiny-LLM | 243.07 | 278.59 | 232.47 | 410.83 | 262.49 | 214.74 | 173.04 | 415.61 | 82.86 | 203.86 |
| Pythia-70M | 26.26 | 28.59 | 49.48 | 58.04 | 37.12 | 38.85 | 39.86 | 53.05 | 22.13 | 32.78 |

* **Against Inductor.** Ordinary and packed Aether Torch both had higher median request throughput in all three final blocks. Ordinary and packed Native each led on one. The result depends on the compiler configuration and workload. The data include no compiled-prefill ranking.
* **Against llama.cpp.** Packed Torch led on Pythia-70M by 9.4% in the final block. It trailed on Pythia-14M and was 1.2% behind on Tiny-LLM. The latter margin is smaller than the variation across runs. llama.cpp had lower process peaks and faster diagnostic decode on all three models. The ordering changed on an earlier unqualified pilot. The [full results](Aether-Competitive-Benchmark-Report.md) include each order, eligibility and the other metrics.
* **Against KVLM.** The separate adapted KVLM binary generated 564.51 tok/s on Tiny-LLM on Intel UHD Vulkan in plain mode. Its weight packing, F16 cache and device differ. The comparison is descriptive and unranked. Copy mode recorded no actual copies. There is no matched Aether Vulkan measurement.
* **Against Aether itself.** In balanced pairs, packing improved the median ratio on all six Native shapes and five of six Torch shapes. Within-worker resampling supported a clearer advantage on six Native and two Torch shapes. Release comparisons of the ordinary executors were mixed, including a repeatable Tiny-LLM Torch loss in both orderings. See the [release replay](Aether-Release-Replay.md).
* **Memory.** On Pythia-70M the exact representation saved 98.25 MiB of weight payload on each packed executor. Measured working sets fell by about 98 MiB and 97 MiB. Conversion raised loading peaks by about 51 MiB and 52 MiB. A separate CPU ONNX export used 340.2 MiB peak working set versus 2,234.7 MiB previously and emitted identical files. That is one before/after export, not device-memory evidence.
* **Batches and larger prefixes.** In an additional [trained stress check](Aether-Extended-Numerical-Replay.md#additional-trained-stress-tests), each Torch layout matched 864/864 source IDs, including 720 across batches 2, 4, 8 and 16. Each Native layout matched 144/144 single-stream IDs on 256 through 1,024-token prefixes. The Native interface in this comparison cannot run the batched controls. The stress runs were untimed.
* **Output fidelity.** Across seven fully identified ten-engine blocks, all 336 packed-versus-ordinary short-probe logit files matched byte for byte. The independent 128-input, 16-output replay also matched every greedy decision on all three models in Native and Torch. All 96 fresh free-running rows matched their saved ordinary and packed FP32 digests. Small differences to original PyTorch logits remain. No held-out quality or arbitrary-context claim follows.

## Why the optimizations helped

The largest observed Native expense in the trained 70M profile was matrix projection. Storing representable vocabulary rows in half the bytes and restoring values to FP32 in the kernel changes the amount of data that has to be read. A separate output-channel schedule preserves the local BLAS reduction on the tested probes. No arithmetic precision change is applied to the model by default. The Torch path uses a separately qualified kernel. A speed probe, a floating-point representation check and real request measurements answer different questions. The small Pythia shape shows why the checks must stay separate.

The CPU lookup experiment finds repeated suffixes and verifies predicted inputs with the target. In the deliberately repetitive Pythia-70M workload, Native moved from 38.85 to 50.07 tok/s and Torch from 47.67 to 80.18. It proposed nothing on the ordinary prompt and incurred extra Native overhead. These rates use a separate step API. No speculative rate enters the baseline table.

## Scope and open work

The registry contains 40 entries. Thirty-six generated CPU fixtures compiled, underwent reference checks on both candidate executors and reloaded. Four entries remain unsupported. Four other entries retain their known-incorrect label. Trained evidence here covers two decoder families and one encoder family. MiniLM hidden states and pooled outputs were independently checked through 512 input positions. These results do not certify every variant, arbitrary precision, full-context generation or GPU portability.

The new experiments do not establish an accelerator-wide executable cache, general production speculation, or an end-to-end deployment policy. The offline planner checks measured memory, expected request count, local execution evidence and order sensitivity. It leaves the live backend selection unchanged. Priority follow-up work is to reduce conversion peak without losing rollback, profile the remaining projection and dispatch costs, and repeat with multiple independent process blocks, larger trained models, multiple batch sizes and matched accelerator hardware. Failed attempts remain in the evidence.

## Report guide

| Question | Evidence and design |
|---|---|
| How does source become an executable? | [Source and dependencies](Aether-Full-Architecture-Audit.md) · [Execution routes](Aether-Execution-Path-Matrix.md) · [AEG boundaries](Aether-AEG-Architecture-Report.md) |
| What ran on each family and device? | [Family audit](Aether-Model-Family-Compatibility-Audit.md) · [Family matrix](Aether-Model-Family-Validation-Matrix.md) · [Hardware audit](Aether-Hardware-Support-Audit.md) · [Hardware matrix](Aether-Hardware-Compatibility-Matrix.md) |
| How do the engines differ? | [Competitive study and primary sources](Aether-Competitive-Architecture-Study.md) · [KVLM comparison](Aether-KVLM-Research.md) · [KVLM implementation](Aether-KVLM-Deep-Technical-Analysis.md) · [llama.cpp](Aether-llama-cpp-Research.md) · [TorchInductor](Aether-TorchInductor-Research.md) |
| What changed and how reliable are the rates? | [Native](Aether-Native-Performance-Report.md) · [Torch](Aether-Torch-Performance-Report.md) · [Extended numerical replay](Aether-Extended-Numerical-Replay.md) · [Memory](Aether-Memory-Optimization-Report.md) · [Speculation](Aether-Speculative-Decoding-Report.md) |
| What remains? | [Bottlenecks](Aether-Performance-Bottleneck-Report.md) · [Optimization priorities](Aether-Optimization-Opportunity-Matrix.md) · [Planning and execution](Aether-Universal-Execution-Architecture.md) · [Final audit](Aether-Final-Engineering-Audit.md) |
