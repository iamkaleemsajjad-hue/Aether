# Decoder kernels, allocation pressure and reproducibility

The [follow-up CPU decoding study](Aether-CPU-Packed-Decode.md) measures an
optional lossless weight layout, its numerical checks and its trade-offs in
separate runs. The results below describe the earlier executor.

## Result

Two changes to loading removed 513 MiB of redundant tensor reads on the FP32
SmolLM2 artifact. The median verified load fell from 5.93 to 3.78 seconds on
the test laptop. Native CPU kernels also reduced temporary allocations, fixed
tie handling and improved small multithreaded decoder fixtures. Trained-model
generation was mixed. On a short SmolLM2 CPU workload, Inductor sustained
6.45–6.48 tokens/s and Aether Torch sustained 5.59–5.70. Aether used less peak
process memory and returned a single token sooner in both orders. No post-change GPU
or vLLM measurement is available.

The [historical T4 traces](Aether-Kernel-Optimization-Research.md) motivate a
separate fused rotary experiment. The median stable decode forwards in those
traces had 1,367 Aether device kernels versus 514 for Inductor on SmolLM2, and
1,753 versus 508 on Qwen3. GPT-Neo used 250 versus 362 and has learned position
embeddings. Rotating its activations would change the model. Kernel counts alone
do not explain elapsed time.

## Controlled comparisons

All CPU observations are from one Windows x86-64 Core i5-1334U laptop with 8 GB installed,
Python 3.10.11, NumPy 1.26.4 and PyTorch 2.9.1+cpu. The native build used
MinGW g++, C++17, OpenMP, the host ISA and AVX-512 disabled. Controls and
candidates received the same FP32 weight objects, prompts and token counts.
They ran sequentially in alternating order. CPU load, frequency and page
residency varied. The measurements are exploratory and include all trials.
Other work on the laptop included tests and offline kernel compilation.
The raw package records sample order, compiler flags and source hashes.

The starting state was the [previous local decoder candidate](Aether-Decoder-Optimization.md)
on top of W at `26bf7b4`. The table uses SHA-256 over the Python source manifest
computed by [tree_id](../../benchmark/paired_runtime.py). These are local tree
identifiers, distinct from Git commit IDs.

| Measurement stage | Source identifier |
| --- | --- |
| Frozen control | `8af231efe467ee632053b2f7446dcc5bd9465455f77975012b6b7bf992c99d48` |
| Initial kernel screen | `1f93f8eded457946523f0d93541db2483899eedcdb3af1c5208b9af68e66da23` |
| Native repeat and trained probes | `c6b1b36b45821c9c2fcd2d37ce087b6eca326e461c556965fe0fc7e1e37a7d1a` |
| Integrated replay | `d933a721e75776a6d03bf32362c9b80a447f6886e0bbb6ed09785fe387bbdfb7` |
| Dense vocabulary check | `c29023680145b5b6aeb2a0ec1f2112130490d02e03feadb77a0e576bf33614bb` |
| Single-pass projection loading | `79ae44c83af61d946f9635cc2cfbfc2f2735b6b2b3723d5af4261edadf135888` |

The first screen and native repeat used the same embedded C++ source digest,
`78c425901f594f9a8121c78713958a3afb1dded80b2a6ac05f1f023f6605c088`.
The Windows probe changed between them. The repeat shared a single compiler
discovery across both providers and loaded separate old and new binaries.
Subsequent changes to the Python cache policy, wide rotary table handling,
Torch execution and benchmark are outside the scope of the earlier timings.
The integrated replay uses the fixtures' own kernel loading rules.

### Trained models

These are previously compiled **diagnostic** FP32 AEGs. The harness checked
prompt length, storage precision, tokenizer hash and recorded the original
revision and manifest digest. It did not rerun numerical admission or load a
Transformers oracle. No new checkpoint, quantization or precision was substituted.
The earlier builder refused full Hugging Face admission for lack of RAM on
all three models. Two initial post-build checks also rejected uncertified
packages. The subsequent artifact verification and the current diagnostics
use the explicit opt-in. None of those checks is a passed quality gate.

| Model and trial | OpenMP / BLAS | Eight generated tokens, before → after (ms) | First token, before → after (ms) | Faster generation pairs |
| --- | --- | ---: | ---: | ---: |
| SmolLM2-135M-Instruct B | 4 / 2 | 2,147.52 → 2,112.95 | 2,393.04 → 2,596.36 | 5/6 |
| SmolLM2-135M-Instruct C | 4 / 2 | 4,183.07 → 4,247.27 | 598.75 → 690.45 | 2/6 |
| SmolLM2-135M-Instruct single | 1 / 1 | 4,199.83 → 4,288.78 | 1,822.52 → 1,763.08 | 4/6 |
| SmolLM2-135M-Instruct integrated | 2 / 2 | 2,891.84 → 2,730.92 | 863.43 → 886.13 | 6/6 |
| GPTNeo350M-Instruct-SFT C | 4 / 2 | 9,977.71 → 10,358.27 | 2,957.03 → 2,899.21 | 2/6 |

Each entry is the median of six requests after two warmups per implementation
at 32 input tokens, batch 1. First-token measurements call the generator once
in a **different series**. The SmolLM2 B first-token median exceeds the whole
request median. This illustrates why subtracting these columns to infer
inter-token latency would be invalid. The B and C generation results disagree
on direction. GPT-Neo C regressed 3.8% by median request time. A live process
snapshot during this job showed 4,684,823 cumulative Windows page faults,
including loading and soft faults. The data cannot assign that regression to a
specific kernel. The first SmolLM2 attempt exited before producing a sample.
Qwen3-0.6B did not receive a new trained-model generation run because of memory pressure.
The [full trained table](tables/native-trained-probes.csv) retains each series.

The integrated SmolLM2 run used two OpenMP and two BLAS threads, with no
affinity pin. All six generation pairs improved. Median total latency dropped
5.56%, equivalent to 2.77 → 2.93 generated tokens/s at this fixed length.
Median first-token time increased 2.63%, although four of the six corresponding
pairs were faster. The median paired ratios were 1.051 for total time and
1.010 for the first token. This disagreement and the other thread settings
argue against hardcoding a host thread count. The two loader changes were
measured separately and do not contribute to these generation comparisons.

All completed pairs matched generated IDs and the byte hashes of the prefill
logits and seven cached steps. This is equivalence to the previous Aether
executor on these histories. It cannot establish general task quality, resolve
the historical GPT-Neo FP16 drift, or certify the model against source logits.
The median traced allocation peaks fell by only 984 bytes on SmolLM2 and
1,080 bytes on GPT-Neo. Neither measures the system working set or GPU memory.

In the one-thread SmolLM2 profile, 211 calls to the BLAS-backed `sgemm`
accounted for 1.777 of 2.138 seconds of prefill internal time. Across the full
eight-token request, 1,688 calls accounted for 3.734 of 5.353 seconds. These
are single instrumented requests. A rewrite of Python control code alone cannot
remove the matrix and weight traffic. The control retains the same BLAS path.
Replacing it with a different reduction tree needs independent evidence on
real weights, layer outputs, memory and latency.

The two-thread candidate profile also points to matrix multiplication. The
211 calls took 0.751 of 0.941 seconds in prefill, and 1,688 calls took 2.041
of 2.866 seconds over eight tokens. The two remaining bottlenecks to isolate
are memory traffic during single-row decode and how often the CPU dispatches
small operations. The profiles alone cannot separate bandwidth from scheduling.

### Source model and framework comparison

The last CPU screen runs the single-pass loader tree and the original
SmolLM2-135M-Instruct checkpoint, revision
`12fd25f77366fa6b3b4b768ec3050bf629380bac`. It verifies source file hashes
and the AEG manifest, then uses one worker per engine in seeded order
(seed 5127). All receive the same 32 input IDs, one sequence, FP32, two
CPU threads, greedy decoding and exactly eight generated tokens. Each worker
performs a first request, one warmup and five warm samples. Three separate
one-token requests supply the first-token proxy. The CPU native worker builds
the current C++ kernels. Torch AEG releases its host weights after conversion.
For the manual loop and Transformers generation, the same local source
model uses its default attention implementation. The compiled control uses
eager prefill and Inductor decode with a static 40-token cache.

The separate quality check uses Transformers as the oracle. For each of
eight teacher histories, the comparison includes the entire vocabulary. It
also compares the final cached row with a fresh full-prefix forward. This
is a short probe. The same text can tokenize differently, so greedy agreement
uses the original integer IDs from each request. The [comparison
code](../../benchmark/research_t4/equivalence.py) enforces maximum KL of
0.01, absolute relative perplexity drift of 1%, full top-1 agreement,
minimum cosine of 0.999 and mean absolute error of at most 0.1.
This is separate from AEG numerical admission.

The single block cannot control for time-dependent background activity.
CPU page faults include soft faults. Peak RSS includes imports, weight
loading, compilation if applicable and all timed generations through the
one-token probes. The numbers exclude the subsequent quality probes. These
are process-level observations. They do not isolate model storage.

| SmolLM2 CPU worker | Warm tokens/s | Median request (ms) | Warm range (ms) | First-token proxy (ms) | Peak RSS (MiB) | Private after timing (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aether native C++ and NumPy | 2.913 | 2,746.75 | 2,665–2,796 | 940.11 | 726.61 | 770.98 |
| Aether Torch AEG | 4.134 | 1,935.18 | 1,788–2,004 | 597.49 | 731.28 | 742.80 |
| Transformers generate | 3.184 | 2,512.89 | 2,327–2,824 | 636.23 | 969.21 | 948.55 |
| Inductor static decode | Timed out | — | — | — | — | — |
| Manual PyTorch loop | 3.696 | 2,164.28 | 2,010–2,235 | 600.42 | 907.21 | 948.46 |

The [first block and retry records](tables/cpu-frameworks.csv) retain the
failed worker. In this block Torch AEG delivered 11.8% more tokens/s than
manual PyTorch and 29.9% more than Transformers. Its first-token proxy
differed by only 2.93 ms from manual PyTorch. The native CPU path delivered
21.2% fewer tokens/s than manual PyTorch and 8.5% fewer than Transformers.
Peak RSS was lower for both Aether paths. The processes incurred 14, 3,331,
20,573 and 14,879 faults across the warm samples for native, Torch AEG,
Transformers and manual respectively. Differences in process pressure and
the single randomized order limit the strength of any ranking. This
comparison cannot isolate how much a particular change contributed.

All completed workers returned the same eight IDs in every full request.
Against the Transformers teacher logits, native and Torch AEG respectively
had maximum absolute errors of 6.01 × 10⁻⁵ and 2.29 × 10⁻⁵. Their maximum KL
values were 2.88 × 10⁻¹¹ and 7.55 × 10⁻¹². Manual PyTorch supplied identical
logits. All four completed workers passed the separate last-cache check.
Neither the generated IDs nor this short logit probe establishes long-context
parity. No vLLM installation was available for this CPU block.

The initial Inductor process failed to return its first request before the
390-second worker limit. It had spent about 93 seconds reaching the request,
including model import and loading. It produced **zero** timed samples.
This is a timeout, never a zero throughput result.

#### Inductor retry and adjacent Aether process

On December 25, the day after the randomized block, a second Inductor worker
started with a verified copy of the same machine's previous compiler cache
and a 480-second worker limit. The initial cache digest was
`2b211eac2aadf275c7028208d02c228774a2912606a930d3ad7f68fd56b56a93`.
Matching inputs and software were checked before copying. The digest cannot
establish a cache hit. The first request took 64.85 seconds. Treat it separately
from a fresh compilation. The worker reported one compiled decode graph, zero
breaks and no extra graphs during timing. A new Torch AEG process started
five seconds after the compiled worker exited. Its first request took 2.21 s.

| Same 32 → 8 workload | Warm tokens/s | Median request (ms) | Warm range (ms) | First-token proxy (ms) | Peak RSS (MiB) | Private after timing (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Inductor static decode, retry | 6.451 | 1,240.04 | 1,135–1,337 | 389.78 | 1,115.19 | 1,078.32 |
| Aether Torch AEG, adjacent process | 5.701 | 1,403.17 | 1,265–1,425 | 300.10 | 728.39 | 744.19 |

In this pair Torch AEG produced 11.6% fewer tokens/s. Its separate one-token
median was 23.0% lower and its peak working set was 34.7% lower. The latter
includes compiler activity. These one-token calls exercise eager prefill on
the compiled control. No isolated inter-token or steady-state allocator
advantage can be inferred. Both workers matched all eight IDs, passed the
teacher and cache checks, and had maximum absolute logit errors of
1.72 × 10⁻⁵ (Inductor) and 2.29 × 10⁻⁵ (Torch AEG) against the original
Transformers worker. Maximum KL was 4.13 × 10⁻¹² and 7.55 × 10⁻¹² respectively.

Free RAM before launch differed by over 600 MiB. The two processes recorded
4,676 and 2,495 page faults during warm timing. The unchanged Torch AEG code
ran 37.9% faster than in the earlier block. That spread exceeds the observed
gap between engines, so the comparison below reverses the order.

#### Reverse order

Two additional fresh workers repeated the same test on December 25. The
Inductor process used an independent copy of the same previous cache, checked
against the same initial digest. The run again captured one decode graph
with zero breaks and no new graph during timing. The first full requests
took 2.61 seconds for Torch AEG and 62.43 seconds for the compiled control.

| Same 32 → 8 workload | Warm tokens/s | Median request (ms) | Warm range (ms) | First-token proxy (ms) | Peak RSS (MiB) | Private after timing (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aether Torch AEG first | 5.585 | 1,432.41 | 1,104–1,597 | 319.76 | 710.05 | 744.31 |
| Inductor static decode second | 6.476 | 1,235.29 | 1,166–1,546 | 426.06 | 1,114.13 | 1,078.31 |

Torch AEG produced 13.8% fewer tokens/s, with a 24.9% shorter one-token
median and 36.3% lower peak working set. It recorded 2,964 page faults in
warm timing and Inductor recorded 5,276. Both repeated the original token
IDs, passed the cache checks and reproduced their respective maximum
teacher-logit errors and KL values from the first pair.

The direction of all three differences persisted across the two orders.
Warm request ranges overlapped. With two workers per implementation, five
timed requests per worker and varying background pressure, there is no
reliable population confidence interval. The one-token result and the
eight-token result motivate a separate cached-decode profile. Specifically,
measure projection time and host dispatch per step on identical histories
before changing the matrix kernels. Subtracting the one-token median from
the full request would confound independently measured runs. The remaining
gap cannot be attributed to a particular kernel on this evidence.

### Decoder fixtures

Small seeded weights cover 26 dense and routed decoder families. Each trial
uses 16 prompt tokens, eight generated tokens, one BLAS thread, two warmups
per arm and 12 alternating pairs. The controls use the previous Python decoder
and its own compiled kernels. Hardware affinity was 0, 2, 4 and 6. The repeat
sets OpenMP waiting to passive in the worker only. The runtime leaves the host
thread policy unchanged. Ratios are the median of per-pair before time divided
by after time, then the median across families. A ratio above one favors the
candidate. These ratios can differ from dividing the two column medians.

| Run | Families with ratio above one | Median ratio | Slower families |
| --- | ---: | ---: | --- |
| Four workers, initial | 26/26 | 1.404 | None observed |
| One worker, repeat | 22/26 | 1.077 | Llama, Cohere, Granite, SmolLM3 |
| Two workers, repeat | 24/26 | 1.152 | Bloom, GLM-4 |
| Four workers, repeat | 26/26 | 1.547 | None observed |

All 104 family/run combinations preserved IDs and prefill and cached logit
bytes. All had a lower median peak of traced allocations across three untimed
requests. Small, randomly initialized fixtures amplify dispatch overhead. The
[per-family table](tables/native-decoder-fixtures.csv) gives the quartiles,
pair counts and byte counts. Encoder, recurrent and encoder-decoder paths do
not use this decoder benchmark.

### Independent replay across executable families

The [coverage matrix](tables/kernel-family-coverage.csv) includes all 40
fixture entries, including unsuccessful builds. Two isolated workers
replayed the same stored artifacts with one thread, both pinned to logical
CPU 6, alternating the first worker across 12 pairs. These fixtures use
their packaged kernel policy. This comparison measures the integrated tree
against the frozen control. It is separate from the freshly built C++ screen.

| Backend | Matching outputs | Families faster by paired median | Median family ratio |
| --- | ---: | ---: | ---: |
| CPU | 32/32 | 21/32 | 1.045 |
| Torch on CPU | 32/32 | 14/32 | 0.992 |

All 64 measured paths matched the control's eight raw IDs or encoder output
digest. The broader set includes BERT, RoBERTa, ELECTRA, T5, Mamba and Mamba2.
The archived DeBERTa, ALBERT, RWKV and Jamba fixture builds lacked 8, 12,
56 and 18 required logical tensor bindings respectively. The fixture builder
did not support DeepSeek MLA, MiniMax, VLM or Whisper. These are bounds on
this experiment. They do not adjudicate other architectures or checkpoints.

## Changes and measurements

### Vocabulary and projection loading

The old [decoder loader](../../src/aether/runtime/aeg_loader.py) read the entire
embedding and any stored output table, converted them to FP32 for dimension
checks, then loaded them again for execution. The new [weight-store
check](../../src/aether/core/weight_store.py) accepts canonical FP32, FP16
or BF16 matrices only if logical dimensions, storage dimensions, dtype, bit
width, element count, byte count and the blob extent agree. Package integrity
and numerical admission still precede this check. Packed, alternate and
unrecognized layouts still go through their codecs, one table at a time.
Tied output aliasing still requires a declared tie and a payload comparison.

The second source of duplicate reads was the provenance pass. It loaded
every candidate projection before checking if its precision was floating
point. All three FP32 artifacts returned empty metadata after that work.
For encoded weights it also retained the packed codes alongside decoded
matrices. The decoder now collects precision, scales and zero points during
the existing decode and releases codes before reading the next projection.
No encoded linear dispatch is enabled for an already decoded weight.

| FP32 artifact | Vocabulary bytes addressed (MiB) | Median vocabulary check before → after (ms) | Old extra projection reads | Extra projection volume (MiB) | Old projection scan median (s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| SmolLM2 | 108 | 249.38 → 0.89 | 210 | 405 | 1.237 |
| GPT-Neo | 196.32 | 475.15 → 1.26 | 144 | 1,152 | 5.951 |
| Qwen3 | 1,187 | Unmeasured → 1.46 | 196 | 1,680 | 8.133 |

The [component table](tables/loader-components.csv) includes exact checkpoint
revisions, AEG manifest hashes and the memory exclusion. The vocabulary check
used eight warm calls per measured arm with alternating
order. A separate instrumented call recorded zero candidate tensor loads in
all three cases. Old Qwen3 vocabulary volume comes from its two index entries.
The old call was excluded for insufficient free memory. The original projection
pass used three timed scans plus a separate allocation trace. Those times
measure an eliminated operation. They cannot be added directly to predict
whole-model latency. All sizes count requested tensor payloads. Hashing, OS
cache hits, physical disk traffic and accelerator transfers are different metrics.

For SmolLM2, [six alternating pairs](tables/loader-pairs.csv) timed the entire path from opening a fresh
package through host executor construction with integrity checks enabled.
The process was reused. A separate instrumented load per implementation ran
first. Native compilation was disabled for both, using the portable host path
also used to prepare accelerator weights. The artifact was diagnostic and the
loader explicitly allowed an uncertified artifact. The candidate won 5/6
pairs. The slowest candidate took 6.72 seconds against a control of 6.52 seconds.

| SmolLM2 load metric | Before | After |
| --- | ---: | ---: |
| Median load time | 5,929.29 ms | 3,775.25 ms |
| Array read calls | 393 | 182 |
| Tensor payload requested | 1,026.13 MiB | 513.13 MiB |
| Peak traced allocations | 523.63 MiB | 518.22 MiB |
| RSS immediately after the instrumented load | 490.87 MiB | 556.22 MiB |

Median time decreased 36.33%. The median of paired ratios was 1.452.
The 513 MiB difference is exactly one embedding plus the seven projection
roles in 30 layers. It does not imply a 513 MiB reduction in resident memory.
The first RSS snapshot actually rose. The process started with different
resident pages and the two snapshots were taken in a fixed order. One
high-water measurement per implementation cannot prove a reduction in RSS.
The instrumented runs returned the same prefill logit bytes, seven cached
step hashes and IDs `20270 30 378 808 5530 592 2724 288`. GPT-Neo and Qwen3
have component measurements only in this loading study.

### Reproduce isolated process measurements

Use an extracted AEG directory and two matching source checkouts. Install
the same dependencies, including psutil, for both. Run from the checkout
containing the [measurement command](../../benchmark/profile_aeg_load.py).

```sh
python -m benchmark.profile_aeg_load model.aeg results/load-trial --before ../control/src --after src --rounds 4
```

Use a new output folder. Only add `--diagnostic` for explicitly uncertified
test artifacts. The controller preserves each log and measurement, checks
source and manifest hashes, and alternates launch order. Each worker imports
its assigned checkout, then times a fresh host load. This excludes interpreter
startup, native compilation, model execution and GPU upload. OS caching is
uncontrolled. Process high-water marks include imports. The summary reports
unavailable counters as null and withholds ratios from incomplete trials.
Model quality must be checked separately. For an exact replay of these local
trials, the evidence bundle carries the frozen source snapshots.

On this laptop, [eight fresh SmolLM2 workers](tables/fresh-load.csv) recorded
four alternating pairs. Each process opened the same diagnostic FP32 AEG on
one CPU thread. The new loader was faster in all four pairs. Ratios are
descriptive at this sample size.

| Median per fresh process | Old loader | Single-pass loader |
| --- | ---: | ---: |
| Verified host load | 6,684.41 ms | 4,549.84 ms |
| Resident at load completion | 571.10 MiB | 570.83 MiB |
| Peak working set | 577.94 MiB | 573.84 MiB |
| Peak commit charge | 565.04 MiB | 560.72 MiB |

Median load time fell by 31.93%, with a median paired ratio of 1.423.
The peak working set decreased by 4.11 MiB and peak commit by 4.32 MiB.
The post-load resident difference was only 0.28 MiB. These results support
less redundant work during loading. They provide little evidence of a
change to the amount of live model memory after loading.

### Native and NumPy paths

* [Native kernels](../../src/aether/kernels/native_cpu.py) choose whether to
  form an OpenMP team from independent jobs, work per worker and nesting.
  The work thresholds are implementation heuristics. They need retesting on
  ARM, other compilers and high core count sockets. No process-wide thread
  count is set. The four-thread single-row RMSNorm, rotary and SwiGLU probes
  had paired ratios of 1.56, 2.16 and 1.37. RMSNorm with 256 rows had a
  paired ratio of 0.92. [All kernel probes](tables/native-kernel-probes.csv)
  include slower shapes.
* A previous parallel maximum selected the earliest equal maximum only once
  in 800 trials on the 32,000-score four-thread probe. The Python wrapper now
  uses NumPy's host-dispatched first-index reduction, even for old libraries.
  The emitted C function also retains the first maximum. The new wrapper chose
  the first index 800/800 times in each of the one-, two- and four-thread
  switchback probes. This deliberately corrects token selection on exact ties.
* The native single-query attention accumulator used to stop at channel 512.
  A width-514 two-head input left four results incorrect. The new code streams
  value tiles of up to 512 channels and recomputes each full-width dot product
  for each tile. This bounds accumulator storage at 4 KiB per active worker.
  It can increase compute above width 512. The wrapper uses the portable
  path for wide heads when the library source identity cannot be verified.
  Empty geometries and short position tables are rejected. Wider tables retain
  their actual row stride through NumPy.
* The NumPy single-query fallback contracts query groups directly with shared
  K/V heads. Scores retain the original sequence-major storage and reduction
  order. A first implementation changed rounding in two tests. After correction,
  1,551 geometries on each of NumPy 1.26.4, 2.4.6 and 2.5.4 matched at both the
  probability and output byte level. For eight queries, one KV head, width 64
  and history 1,024, the four-thread host screen measured 4,294,436 → 67,156
  traced bytes and 2.113 → 0.362 ms. This is one fallback operation.
* [CPU generation](../../src/aether/runtime/cpu_engine.py) skips retained
  logits, last hidden state and redundant token history only for a private
  request with no continuation consumer. Supplied caches, callbacks, adapters
  requiring completion and speculative state retain the required outputs.
  The cache wire format stays unchanged. A first implementation put the
  transient policy in the dataclass fields and broke worker handoff.
* An unload-time Windows access violation reproduced in one of three isolated
  probe processes. A one-thread OpenMP probe kept the runtime dependency and
  completed 18/18 compiler discoveries across three processes. A worker
  remaining active during library unload is a plausible explanation. No
  debugger established the exact faulting native instruction.

### Torch paths

[Sampling and score softcaps](../../src/aether/runtime/torch_engine.py) keep
greedy FP16/BF16 scores on CPU and CUDA in their existing representation for
argmax. Positive-temperature sampling still widens to FP32. The implementation
avoids creating a CPU tensor for a negative infinity scalar. A softcap reuses
the new division result for tanh and scaling. [State and hybrid
executors](../../src/aether/runtime/torch_state_engine.py) share a two-pass
LayerNorm that centers once and divides a private intermediate. The input
and learned weights remain untouched. Gradient-tracked inputs use out-of-place
operations. The [placement estimate](../../src/aether/placement/model_profile.py)
counts the missing cast as one fewer host dispatch on the reference path.

The [Torch CPU operator screen](tables/torch-inference-probes.csv) alternates
control, candidate, control in 19 triplets with the same operands. Ratios use
the mean of each triplet's two controls divided by its candidate. Allocation
figures sum positive self CPU memory events in a separate profiler call.
They neither represent peak live memory nor include the pre-existing input.

| Operation | Input | Positive allocated bytes, before → after | Median paired ratio |
| --- | --- | ---: | ---: |
| Greedy selection | FP16, 8 × 151,936 | 4,862,016 → 64 | 1.136 |
| Greedy selection | BF16, 8 × 151,936 | 4,862,016 → 64 | 1.184 |
| Score softcap | FP32, 8 × 151,936 | 14,585,872 → 4,861,972 | 1.242 |
| LayerNorm | FP32, 113 × 1,024 | 2,316,064 → 1,390,368 | 1.171 |

## GPU experiment and acceptance

[The Triton kernel](../../src/aether/kernels/rotary_triton.py) receives the
executor's existing position factors. One program owns each head. It reads
packed Q/K without rewriting V, supports independent batch positions and
shared factors, both pairing conventions, and a partially rotated prefix.
It preserves separate rounding of products before addition and disables
floating-point fusion in the compiler. It writes a new contiguous output.
The production executor keeps its portable rotary implementation.

The CPU interpreter tests check FP16 and FP32, non-contiguous inputs, partial
and interleaved rotation, unchanged storage, prefill, cached steps, ragged
batches and token IDs. Offline Triton 3.4.0 compilation produced 36 CUDA
binaries across SM75, SM80, SM89, SM90, SM100 and SM120. PTX inspection found
no floating-point multiply-add in those specializations. This verifies code
generation only. No accelerator executed them locally.

The [version 3 protocol](../../benchmark/research_t4/protocol.py) adds a
separate `fused_rotary` worker for SmolLM2 and Qwen3. Its first use of each
layout compares the output bits with the original executor. A new layout
during warm timing, a mismatch or zero launches invalidates the trial.
The worker records successful calls within timed requests and how many
layouts were checked. Cold measurements include compilation and the initial
layout checks. Compare warm end-to-end latency, not the cold check, and retain
the unmodified Aether worker, memory probes and numerical gates. Repeated
full-device trials with exact IDs and accepted logits are required before
changing any default. The historical notebook and its recorded revision do
not contain this local change.

## Regression evidence

The integrated CPU tree passed 1,574 tests, with 52 skipped and two warnings.
After both loading changes the expanded 61-file selection passed 1,694 tests
with 54 skipped and two warnings. It includes compiler round trips, architecture
contracts, CPU execution, weight binding, cache semantics, Torch CPU and
benchmark recovery. Ten additional load-report tests passed. A separate
focused run after formatting passed all 27 vocabulary and report tests. These
selections overlap and their counts should not be summed. Repository-wide
Ruff checks for E9, F63, F7 and F82 and the Git whitespace check also passed.
The final selection skipped 22 optional Triton cases in the base environment,
28 device-specific cases split across CUDA, ROCm, MPS and XPU, two other
CUDA or T4 checks and two synthetic compiler cases without real weights.

* All 60 focused storage and codec tests passed. Before the changes six
  dense cases detected vocabulary reads, and four end-to-end FP32 and INT4
  tests observed two reads over the same projection. The new check counts
  contiguous grouped reads correctly and verifies stored scales, zero points,
  decoded matrices and the absence of a second quantized projection step.
* Smaller portability selections passed 189 tests with two skips each under
  Python 3.11.15 with NumPy 2.4.6 and Python 3.12.15 with NumPy 2.5.4.
  The first attempts stopped on temporary-directory access during collection.
  Both were rerun. This is a software compatibility check on one CPU.
* The optional Triton interpreter selection passed 23 checks. A first test
  incorrectly called `tobytes` on a Torch tensor and was corrected to inspect
  a NumPy view. Counters in the regular suite additionally reject missing,
  zero or inconsistent launch evidence.
* The first combined run had 13 failures. The transient cache policy had
  escaped into the wire schema and source inspection overlapped a file edit.
  Two other checks detected stale dispatch cost estimates. After correcting
  those paths, the integrated and expanded selections passed. Early logs
  remain in the evidence bundle.

The regression suites are selected local tests. They do not constitute a
full hosted CI run, target qualification, a quality certificate for the
diagnostic artifacts or a speed test of unmeasured hardware.

## Primary sources and design choices

* The [Safetensors format](https://github.com/safetensors/safetensors#format)
  records shape, storage type and extents independently of the data. AEG uses
  its own index and codecs. The fast path checks that the index describes an
  unambiguous dense matrix before skipping a payload read.
* Microsoft [process memory counters](https://learn.microsoft.com/en-us/windows/win32/api/psapi/ns-psapi-process_memory_counters)
  distinguish peak working set from peak process commit. Both are reported
  in bytes where available, separately from traced allocator totals.
* The [Transformers cache strategies](https://huggingface.co/docs/transformers/v4.57.3/en/kv_cache)
  and [PyTorch 2.9 compiler API](https://docs.pytorch.org/docs/2.9/generated/torch.compile.html)
  inform the fixed-capacity Inductor control. Generation uses a resettable
  40-position cache. Only cached decode forwards request a compiled full
  graph. The worker checks for graph breaks and new compilations in timing.

* The [OpenMP parallel construct](https://www.openmp.org/spec-html/5.2/openmpse57.html)
  and [GNU thread wait policy](https://gcc.gnu.org/onlinedocs/libgomp/OMP_005fWAIT_005fPOLICY.html)
  motivate limiting teams for small calls. [Windows FreeLibrary](https://learn.microsoft.com/en-us/windows/win32/api/libloaderapi/nf-libloaderapi-freelibrary)
  explains why temporary probe lifetime matters.
* [NumPy argmax](https://numpy.org/doc/stable/reference/generated/numpy.argmax.html)
  and [PyTorch argmax](https://docs.pytorch.org/docs/2.9/generated/torch.argmax.html)
  define the first-index invariant. PyTorch's [reduction implementation](https://github.com/pytorch/pytorch/blob/v2.8.0/aten/src/ATen/native/SharedReduceOps.h)
  also motivated nonfinite and tie tests.
* Milakov and Gimelshein, [Online normalizer calculation for softmax](https://arxiv.org/abs/1805.02867),
  2018, describe the running maximum and normalizer used in streaming attention.
  Aether's CPU value tiling is not a claim of FlashAttention implementation.
* The [FlashAttention rotary implementation](https://github.com/Dao-AILab/flash-attention/blob/main/flash_attn/ops/triton/rotary.py),
  [Triton casts](https://triton-lang.org/main/python-api/generated/triton.language.cast.html),
  [NVIDIA lowering](https://github.com/triton-lang/triton/blob/v3.4.0/third_party/nvidia/backend/compiler.py)
  and [interpreter documentation](https://triton-lang.org/main/programming-guide/chapter-3/debugging.html)
  inform the distinction between layout, rounding, offline compilation and
  device execution. No other runtime is required by the default execution path.
