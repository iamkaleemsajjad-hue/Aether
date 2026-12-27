# Lossless storage for cached CPU decoding

## Scope

**The clearest win was 32 input and 64 generated tokens.** On SmolLM2,
packed Aether delivered 19.18 and 23.00 warm tok/s versus static Inductor's
11.69 and 14.39 in two opposite orders. The two process peaks were about
30% lower for Aether. The comparison used FP32 on one laptop and a
diagnostic AEG. See the [four worker records](tables/cached-decode-long-inductor.csv).

**Keep dense execution as the default.** Packing saved 256.5 MiB of live
SmolLM2 weights. Compared with dense Aether it increased load time and
did not consistently lower peak working set or request latency. In the
eight-token comparison between dense Aether and Inductor, the winner
changed with process order. The machine was under memory pressure and
throughput drifted within individual runs.

This experiment targets matrix-vector products in single-stream FP32
decoding. The optional CPU path stores a weight matrix at half width only
when its original FP32 bits can be recovered exactly. It keeps multiplication
and accumulation in FP32. A failed storage check or projection probe leaves
that matrix in the dense representation. It never changes the AEG, tokenizer,
attention, position encoding, KV cache, sampling, or admission thresholds.

The measured target was a Windows laptop with an Intel Core i5-1334U, 8 GB
of installed RAM, PyTorch 2.9.1+cpu reporting AVX2 and MKL, NumPy 1.26.4,
Transformers 4.57.3 and Python 3.10.11. Worker processes used two Torch
intra-op threads, one inter-op thread and a serial C++17 AVX2/FMA kernel.
The experiment covers a real SmolLM2-135M-Instruct checkpoint and additional
synthetic decoder tests. It establishes no GPU, vLLM or universal speed claim.

## Reproducing a local comparison

Set `AETHER_CPU_PACKED_DECODE=1` **before loading a compiled AEG through the
Torch backend on CPU** to opt in. Use FP32 and one or two Torch intra-op
threads. Unset the variable and reload to return to normal dispatch.
The default CPU backend choice and public model API are unchanged. The
comparison below directly exercises both Torch execution paths. It holds
projection calibration off on both sides to isolate packing.

From a source checkout with the PyTorch and test dependencies and a usable
native toolchain, place an array of actual prompt token IDs in `prompt.json`.
Use IDs from the artifact's tokenizer. Use an empty output location.

```shell
python -m benchmark.profile_packed_decode --aeg model.aeg --prompt-json prompt.json --out results/packed --threads 2 --pairs 2 --tokens 32 --repeats 5
```

Each worker starts fresh. Execution order reverses within successive pairs.
Each worker runs one warmup followed by timed requests. A separate cached
replay records the entire vocabulary's FP32 digest and argmax at each step.
These step times include the forward-step interface. They are separate from
timed generation. Inspect `config.json`, the worker JSON and logs, and
`summary.json`. A missing worker, inactive kernel, changed source, mismatched
IDs or changed logit digest precludes a speed ratio. The comparison checks
equivalence to dense Aether. Source-model admission is a separate requirement.

The recorded study used the existing local FP32 diagnostic artifact. Its
original source-model admission worker required 1,626,856,508 bytes plus
268,435,456 bytes of headroom with only 809,746,432 bytes available. That
artifact has **no certified gate**. The study explicitly enabled diagnostic
loading and ran independent checks against the checkpoint. Replaying that
specific artifact requires `--diagnostic`. This does not qualify it for
production. Compilation time is outside these inference measurements.

## Why this operation

A separate instrumented run of seven cached steps contained 847 linear
projections. They consumed 371 of 489 ms in the CPU profile, versus 26 ms
in RMS normalization and 11 ms in scaled dot-product attention. The 121
projections per token are four projections in each of 30 layers and one
vocabulary projection. A batch-one decode reads many coefficients for a
single output row. The weights alone exceed the laptop's processor caches.
This motivates testing smaller reads. The profile measures time and call
counts. It does not measure DRAM bandwidth or cache miss rates.

[PyTorch's linear implementation](https://github.com/pytorch/pytorch/blob/v2.9.1/aten/src/ATen/native/Linear.cpp)
uses different matrix formulations depending on shape and bias. A
flattened, prebound projection prototype yielded a median paired 1.020×
cached-step ratio and 1.007× request ratio across ten pairs. That was weak
evidence for a dispatch-only rewrite. The integrated path resolves its
projection function once per forward. Its native implementation processes
eight independent output rows per loop, widens high words in registers
and reuses each input vector across those rows. It retains layout and mode
checks at the raw-pointer boundary.

## Numerical contract and lifetime

1. The optional loader requires an unsharded dense Torch CPU decoder, MKL,
   an AVX2 runtime, FMA capability, a matching native build, FP32 compute
   and ordinary inference. It declines retained host weights, task-vector
   packages, LoRA adapters and fast-weight configurations. Other model
   executors continue through normal dispatch.
2. Unbiased, contiguous matrices with both dimensions divisible by 64
   and at least 262,144 elements are candidates. These dimensions limit
   the experiment to tested layouts. Other CPUs may need different cutoffs.
   Every element must have sixteen zero low bits and a finite exponent.
   This is the exact subset of FP32 that can be stored in a high word.
   The sign of zero is retained. No model-family names enter dispatch.
3. A local signed-input generator probes each candidate twice against the
   installed FP32 linear operator. The native lane reduction pairs adjacent
   lanes, combines halves, then adds the two partials. A mismatch in any
   result bit rejects the candidate. Finite probes cannot prove equality
   for every possible activation, CPU or BLAS release.
4. A single contiguous FP32 activation row uses the approved native kernel.
   Bias, noncontiguity, altered thread count, deterministic algorithms,
   autocast and non-inference calls route to ordinary linear execution
   after exact expansion. Multi-row dense projections reuse a private
   FP32 scratch array sized to the largest admitted layer matrix, 6.75 MiB
   here. Each forward releases that buffer before the output head. A
   full-vocabulary multi-row call can separately expand the head.
5. A tied embedding and output projection keep one storage allocation.
   Lookup widens the selected rows. Only a privately owned loader releases
   the original host references. Worker clones share immutable weights and
   start with independent counters. Changing compute precision requires
   a reload. Inspect `engine.projection_report()["packed_decode"]` for the
   actual accepted count, savings, rejected probes and execution counters.

The [BF16 format description](https://docs.cloud.google.com/tpu/docs/bfloat16)
explains the shared exponent range. The native encoder uses integer bit
tests on the host. The [AVX2 intrinsic definitions](https://clang.llvm.org/doxygen/avx2intrin_8h.html)
explain why the signed high halves fit a narrowing pack and the lane order
needs a permutation. The encoder checks the first 1,024 elements before
allocating a destination, then checks the complete matrix. The independent
test covers all 65,280 finite words, every nonfinite exponent pattern and
late low-bit errors in all sixteen lanes.

## Measured results

### Initial integrated comparison

The [two original blocks](tables/cached-decode-cpu.csv) used the same
32-token prompt, eight greedy outputs, batch one, FP32, one first request,
one warmup, five timed requests and three separate one-token requests per
worker. The latter are a latency proxy. They do not measure streaming TTFT.
All engines were isolated in fresh processes and the second block reversed
the first. Inductor used eager prefill and full-graph compiled decode, a
40-position static cache reset each request and a fresh copy of the same
compiler cache. Both workers recorded one graph and zero graph breaks.
Aether reserved 39 positions per request and used its last-position
output path. The final sampled token is never fed back into the model.
The dense control used its usual strategy calibration. The packed executor
skipped strategy timing. These are engine-level results with different
execution policies. The separate ablation below isolates projection changes.

| Executor | Warm tokens/s, first order | Reverse order | One-token ms, first / reverse | Peak process MiB, first / reverse |
| --- | ---: | ---: | ---: | ---: |
| Packed Aether | 20.13 | 23.61 | 135.5 / 161.4 | 739.3 / 740.0 |
| Dense Aether Torch | 16.60 | 17.49 | 124.2 / 84.8 | 734.9 / 735.8 |
| Inductor, static decode | 13.17 | 16.50 | 110.6 / 105.9 | 1110.8 / 1110.4 |
| Manual PyTorch | 14.97 | 16.20 | 115.7 / 92.2 | 1114.5 / 1114.5 |
| Transformers generate | 16.00 | 17.42 | 87.4 / 88.8 | 1115.7 / 1115.1 |

The median request time for packed Aether was 397.50 and 338.84 ms.
The corresponding speed ratios were 1.21× and 1.35× versus dense Aether,
and 1.53× and 1.43× versus static Inductor. The small number of independent
processes and the variation within each process limit the claim to these
runs. A one-token request was slower in both orders. Early loader time
increased from 2.28 / 2.41 seconds to 4.39 / 3.87 seconds.

Both packed workers recorded 121 matrices, no probe mismatches, 5,939
native calls and 1,200 expanded calls through the timing and one-token
probes. Live weight storage fell from 538,060,068 to 269,100,324 bytes,
a saving of 256.5 MiB. RSS sampled after timing fell from 734.4 / 734.9
to 516.0 / 516.8 MiB. Process high water **increased** by 4.4 / 4.2 MiB.
The loader still materializes the original model. Resident weight bytes,
OS working set, process-private bytes and process peak answer different
questions.

### Recheck after integrating the native encoder

The [full recheck table](tables/cached-decode-recheck.csv) retains both
sessions. Rows marked `final1` and `final2` used the native encoder and
the additional ownership guards. This session had a much slower dense
control. These blocks use the original frozen dense executor as the control
in this session. All 121 projections were again accepted, the cache and logit
checks passed, and the Aether logits matched the control byte for byte.

| Executor | Warm tokens/s, first / reverse | Median request ms | One-token ms | RSS after timing, MiB | Peak process MiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense Aether control | 4.40 / 4.61 | 1819 / 1736 | 542 / 530 | 732 / 733 | 735 / 735 |
| Inductor static decode | 4.00 / 4.36 | 1998 / 1833 | 704 / 690 | 626 / 642 | 958 / 987 |
| Packed Aether | 3.26 / 4.06 | 2457 / 1971 | 861 / 761 | 360 / 368 | 734 / 728 |

Dense Aether's throughput exceeded static Inductor's by 9.8% and 5.6%.
The packed path lost 26.0% and 11.9% of dense throughput. Its post-timing
private memory was 535 / 534 MiB versus 744 / 745 MiB. The packed
processes recorded 35,337 / 35,093 warm page faults versus 3,781 / 3,828
for dense and 9,468 / 7,732 for Inductor. The counts include soft faults
and give no direct measure of disk I/O. Each first one-token proxy still
has to expand the layer matrices. The serial GEMV also has less compute
parallelism than a two-thread BLAS. Those facts provide testable leads.
They do not establish which factor changed the ranking between sessions.

Load times in this session were 11.4 / 9.3 seconds for dense and
14.7 / 15.5 seconds for packed. The native encoder's isolated speedup is
insufficient evidence for a whole-model startup improvement. Use the
dense executor for a latency-sensitive deployment unless matched local
trials establish a benefit for the intended workload. Evaluate packing
explicitly when persistent weight memory constrains the deployment.

### Isolated replay with both projection calibrators disabled

The paired command above was also run on the same source tree with one
pair, three warm requests, eight output tokens and explicit diagnostic
loading. Dense went first. Its median request time was 1,929.7 ms versus
1,745.6 ms for packed, a 1.105× ratio. In the separate eight-forward
replay, prefill increased from 489 to 717 ms and the median of seven
cached steps fell from 185.1 to 154.3 ms. All eight full-vocabulary
hashes matched. These samples illustrate why the workload matters.
This one order is insufficient to attribute the different ranking to
calibration alone.

The later two-order check used five timed requests per worker. The
cached replay median fell from 70.24 to 58.27 ms with dense first and
from 108.12 to 77.53 ms with packed first. The same workers' warm
generation rates went from 6.26 to 14.57 tok/s and from 7.06 to 6.28
tok/s. Different rankings in separate replay and generation windows
are possible under load. Do not add replay times together to reconstruct
the elapsed generation time. Only the directly timed request includes the
complete generation loop and its cache reservation policy.

On a separate instrumented pass through the integrated executor,
the seven cached steps took 1,289 ms. The 847 calls to the native
projection wrapper consumed 698 ms inclusive, of which 26 ms was output
allocation. Python projection checks and dispatch took another 66 ms
exclusive. RMS normalization took 116 ms and scaled dot-product
attention 57 ms. The native wrapper includes the call boundary. These
CPU timings do not isolate the memory subsystem. The initial dense
profile and this one were collected in different sessions, so the
fractions are useful for prioritizing follow-up work only.

### Current dense executor and framework controls

The [separate dense comparisons](tables/cached-decode-controls.csv) used
the final source tree for the Torch executor with packing off. Batch size,
prompt, outputs, repeated trials, equipment and precision were unchanged.
The manual loop used a KV cache. The Transformers worker called generate.
The same eight raw generated IDs and independent teacher and cache gates
passed across all six workers.

| Executor | Warm tokens/s, first / reverse | Warm median ms | One-token ms | Peak process MiB |
| --- | ---: | ---: | ---: | ---: |
| Dense Aether Torch | 4.31 / 4.47 | 1855 / 1790 | 552 / 603 | 732 / 733 |
| Manual PyTorch | 3.34 / 3.53 | 2393 / 2269 | 680 / 641 | 1006 / 1103 |
| Transformers generate | 3.49 / 3.74 | 2290 / 2141 | 601 / 611 | 1026 / 1072 |

The dense executor won on warm throughput in both orders. The first
generation request after loading took 2,754 / 2,639 ms for dense Aether,
2,470 / 2,318 ms for manual PyTorch and 2,238 / 2,123 ms for Transformers.
This first request includes calibration where applicable and excludes the
separate model load. The precompiled AEG and source-model startup paths
have different costs. The dense wins here do not result from the new
packing option, which was off. The direct Torch executor benchmark also
does not represent the default native NumPy executor for CPU-only loads.

### Current dense executor and static Inductor

The [direct comparisons](tables/cached-decode-dense.csv) in `final5` and
`final6` used the current dense implementation. They used the same 32 / 8
workload and isolation rules as the earlier static runs. Both Inductor
workers executed a compiled decoder with a 40-position static cache and
zero graph breaks. All four workers matched the reference IDs and passed
the teacher and last-step cache checks.

| Execution order | Dense tok/s | Inductor tok/s | Dense / Inductor one-token ms | Dense / Inductor peak process MiB |
| --- | ---: | ---: | ---: | ---: |
| Dense then Inductor | 2.79 | 4.28 | 863 / 864 | 653 / 1,023 |
| Inductor then dense | 11.11 | 6.68 | 165 / 254 | 734 / 982 |

The second process won in both blocks. Each used the median of five
warm requests. Dense request times in the last block ranged from 595 to
1,030 ms, versus 2,688 to 3,863 ms in the first block. The processes
disagreed too much for averaging those ratios to describe performance
reliably. Peak working set was lower for Aether both times. Private bytes
after timing were about 745 MiB for dense and 1,077 MiB for Inductor.
Windows can trim resident pages, so the smaller working set alone does
not establish lower allocation demand.

Alternating individual requests with both models already warm would
reduce the gap between observations. Six checks one second apart found
904–995 MiB available. The two independent FP32 weight sets alone would
need about 1,026 MiB. The study kept the two engines isolated and records
the concurrent-residency experiment as unmeasured in `paired-capacity.json`.

### Longer replay and source equivalence

The [longer runs](tables/cached-decode-long.csv) used the first integrated
executor, one worker per engine and three warm measurements following one
warmup. The 128-token prompt
repeated the original prompt four times. The packed worker loaded through
the real CPU Torch backend. All recorded IDs matched manual PyTorch and
dense Aether. All 96 steps had identical full-vocabulary bytes between
the two Aether paths. The original checkpoint comparison yielded these
measurements on identical histories.

| Input / output | Dense tok/s | Packed tok/s | Manual tok/s | Max absolute logit error vs manual | Max KL vs manual |
| --- | ---: | ---: | ---: | ---: | ---: |
| 32 / 64 | 4.22 | 4.94 | 3.16 | 2.77e-5 | 7.55e-12 |
| 128 / 32 | 7.82 | 4.48 | 2.60 | 4.48e-5 | 2.68e-12 |

Every last cached step passed the fresh-prefix check. The eight-position
short replay also matched dense Aether exactly, with a maximum absolute
difference of 2.29e-5 versus Transformers. These are limited numerical
checks. They do not measure semantic task quality.

The final native encoder also completed a fresh long replay through the
Torch backend. All 96 positions, 49,152 logits each, matched the original
dense arrays and the first integrated executor byte for byte. All four
generation calls at each length returned the manual loop's IDs. Both
final cached rows passed the fresh-prefix test. The standalone packed
medians were 14.84 and 16.71 tok/s respectively. These captures establish
the observed replay equality only. They have no simultaneous timing
control and cannot be divided by the earlier dense results.

The longer runs took place in a separate session with memory pressure.
The warm process fault counts for dense / packed were 123,126 / 23,374 at
32 / 64 and 7,957 / 47,310 at 128 / 32. These counters include soft faults.
The 128 / 32 result is an observed regression. A single order cannot
separate system load from implementation cost. Do not pool these timings
with the first session or infer a context-length crossover.

### Final dense and packed trials with matched projection settings

The [twelve final workers](tables/cached-decode-pairs.csv) used the same
source, FP32 AEG and two-thread policy. Projection calibration was off
in both arms. Each row shows two fresh processes. D means dense, P means
packed. The first request was excluded. The next five requests for
32 / 8 and three for each longer workload contributed to each median.
Replay prefill and cached-step timings were taken separately after
generation. The RSS column is the last warm working set, not process peak.

| Input / output | First | Warm tok/s D / P | Median request ms D / P | Cached step ms D / P | Load seconds D / P | RSS MiB D / P |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 32 / 8 | D | 6.26 / 14.57 | 1,279 / 549 | 70.24 / 58.27 | 2.45 / 8.81 | 562 / 478 |
| 32 / 8 | P | 7.06 / 6.28 | 1,133 / 1,274 | 108.12 / 77.53 | 1.94 / 4.89 | 596 / 352 |
| 32 / 64 | D | 9.76 / 14.70 | 6,556 / 4,353 | 67.74 / 55.79 | 2.97 / 7.23 | 563 / 290 |
| 32 / 64 | P | 7.97 / 14.77 | 8,028 / 4,332 | 92.12 / 132.12 | 2.83 / 5.50 | 531 / 336 |
| 128 / 32 | D | 4.23 / 5.86 | 7,566 / 5,464 | 130.81 / 134.63 | 3.61 / 7.53 | 535 / 315 |
| 128 / 32 | P | 8.35 / 7.78 | 3,832 / 4,115 | 72.33 / 58.37 | 2.69 / 7.91 | 537 / 288 |

Packing improved warm request throughput in both orders only at 32 / 64,
by 50.6% and 85.3%. The second 32 / 64 replay actually took longer per
cached step even though its generation timing improved. Isolation removes
competition from another benchmark worker, but cannot control laptop load
between requests. The two orders are too few for a reliable confidence
interval. The CSV retains the range and sample standard deviation of each
worker's warm observations. No samples were removed as outliers.

All twelve workers returned the saved manual token IDs. During the separate
step replay every score digest matched the corresponding row in the dense
FP32 array. Each packed worker used the native kernel with 121 qualified
matrices. All six packed workers took longer to load and had a lower last
warm RSS. The earlier process peaks show why this is insufficient to promise
lower peak memory. The results support a workload-specific opt-in trial
for repeated, decode-heavy requests. They do not support automatic dispatch.

### Direct 64-token comparison against Inductor

After observing the clearest dense-to-packed improvement on 32 / 64,
we selected that workload for a direct [four-worker follow-up](tables/cached-decode-long-inductor.csv).
This selection makes the result exploratory. The comparison used batch one,
the same 32 prompt IDs, 64 greedy outputs without EOS termination, CPU
FP32, two intra-op threads, and one inter-op thread. Each fresh process
ran a first request, another warmup, three timed requests, three separate
one-token calls, then a 64-position fixed-history logit capture and a
fresh-prefix check. Each row reports the warm median and working-set
high water through timing, including loading and first use. There were
no outlier exclusions.

| Order | Executor | Warm tok/s | Median request ms | One-token proxy ms | Peak process MiB | Load s | First 64-token request s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Packed Aether | 19.18 | 3,336 | 439 | 729 | 7.03 | 6.08 |
| 2 | Inductor | 11.69 | 5,473 | 235 | 1,052 | 17.64 | 94.68 |
| 3 | Inductor | 14.39 | 4,447 | 336 | 1,053 | 14.73 | 88.16 |
| 4 | Packed Aether | 23.00 | 2,783 | 317 | 735 | 4.50 | 3.76 |

In execution order, the matched throughput ratios were 1.64× and 1.60×.
Median request time fell 39.0% and 37.4%, and peak working set fell
323 and 319 MiB. One-token latency favored Inductor in the first pair.
The peak includes different framework and initialization costs. The
ratio cannot be attributed entirely to packing or memory bandwidth.

Inductor used the Transformers SDPA model, eager prefill and full-graph
compiled decode with a reset 96-position static cache. Both workers
recorded one graph, 1,953 captured calls and zero graph breaks. Graph
counts stayed fixed through the warm loop. They started from separate
copies of the same existing compiler cache. First use includes any
additional compilation. Aether reserved 95 KV positions per request
for the prompt plus 63 feedback tokens. It used the Torch CPU executor
with native packed projections and no calibration. Loading an existing
AEG excludes creating the artifact. Neither first-use nor model-load
figures represent a fresh end-to-end deployment from a checkpoint.

Every generated ID matched the saved manual PyTorch sequence, and both
cache checks and the teacher gate passed in all four workers. The largest
absolute error against the manual logits was 2.77e-5 for Aether and
3.15e-5 for Inductor. The corresponding maximum KL values were 7.55e-12
and 7.31e-12. Aether matched the frozen dense logit array exactly.
System load and RAM availability changed across processes. Two orders
do not establish a population estimate or a win for other contexts,
families, precisions, GPUs or serving engines.

### Alternatives and ablations

- In eight alternating in-process pairs the serial kernel with packing
  delivered 1.36× for the cached forward steps, 1.25× end to end and
  0.90× for prefill. The reference and candidate shared the exact original
  checkpoint. Keeping both representations made this unsuitable for RSS
  comparisons. An additional two-worker OpenMP pool gave 0.77× cached
  speed and was rejected. No global thread or wait policy is changed.
- Reusing one expansion slab per forward reduced median prefill from
  157.20 to 146.38 ms on an earlier prototype. All 18 pairs produced one
  logit digest. Splitting GEMMs by output rows later produced different
  logit bytes at both prompt lengths and regressed every tested block
  size. See [PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html)
  for why a mathematically equivalent slice can round differently.
- Packing just the vocabulary projection delivered 1.04× end to end at
  32 / 8 and 0.96× on 128 / 1 in six alternating pairs each. A separate
  selection policy for that small effect was rejected.
- Splitting independent output rows across two workers improved isolated
  49,152 × 576 and 3,072 × 576 projections by 1.66× and 1.09×. Each
  won ten of ten microbenchmark pairs. The other three layer shapes won
  zero of ten each. Applying the split only to the two winning shapes
  produced six paired end-to-end ratios of 0.985, 1.028, 0.988, 1.042,
  0.963 and 1.066 in alternating order. Every logit digest matched. The
  median 1.008× request speedup depended on order, so no extra worker
  was added to the runtime.
- The initial integrated study used a chunked Torch round trip. A later
  AVX2 encoder checks bits directly. In 14 alternating pairs per shape,
  the encoding step fell from 9.36 to 0.82 ms at 960 × 576, 31.93 to
  3.16 ms at 3072 × 576, and 149.08 to 16.28 ms at 8192 × 1024.
  These are isolated conversion measurements. Whole-model loading also
  verifies the artifact and probes the projections.
- A custom AVX2 expansion kernel was also compared with Torch's FP32
  scratch-buffer copy in eight alternating prefill pairs per length.
  Output digests matched in every pair. Its median paired speed ratio
  was 0.890× at 32 tokens (two wins) and 1.007× at 128 tokens (five
  wins). The runtime keeps the Torch copy.

### Storage eligibility across the three checkpoints

`storage_scan.py` verified each FP32 AEG weight index and complete weight
blob against the corresponding manifest SHA-256. It then counted every
low-word and nonfinite violation by matrix. The per-tensor record is in
`storage-scan.json`. The denominator counts two-dimensional index entries
before merging projection weights, checking layout or testing dot products.

| Model | Matrices passing the bit check | Original matrix bytes | Bytes in eligible matrices | Trained execution of the new kernel |
| --- | ---: | ---: | ---: | --- |
| SmolLM2-135M-Instruct | 211 / 211 | 537,919,488 | 537,919,488 | 121 projections accepted after runtime merging |
| Qwen3-0.6B | 198 / 198 | 3,006,267,392 | 3,006,267,392 | Unmeasured |
| GPT-Neo 350M Instruct | 0 / 146 | 1,422,200,832 | 0 | No lossless storage candidate |

These figures apply to the compiled FP32 files. The eligibility test
does not predict runtime allocation, kernel selection or speed on another
model. GPT-Neo retains the dense representation. Qwen3 still requires
layout, projection, generation and memory checks on a suitable machine.

## Traceability

The Windows working tree is based on W at
`26bf7b4e6f037a8c325c9376776a12921f8ffff9`. The following SHA-256 values
identify Python source manifests computed by `benchmark.paired_runtime.tree_id`
and include the C++ strings embedded in the native kernel provider.

| Input | Identifier |
| --- | --- |
| Dense control | `79ae44c83af61d946f9635cc2cfbfc2f2735b6b2b3723d5af4261edadf135888` |
| First integrated executor | `06d261a95732a9800fdf692e0be66c17c28d1d11fcac9c67f4bc2ce7ccf9b326` |
| Native encoder and ownership guards | `8bbb4f219c01c473197666aa0da55e33b5dc8a18bed93077c82677b04ff946ca` |
| SmolLM2 revision | `12fd25f77366fa6b3b4b768ec3050bf629380bac` |
| Checkpoint | `5af571cbf074e6d21a03528d2330792e532ca608f24ac70a143f6b369968ab8c` |
| Tokenizer | `9ca9acddb6525a194ec8ac7a87f24fbba7232a9a15ffa1af0c1224fcd888e47c` |
| AEG manifest | `ac3b096e56723031d69e9e7427a7c69096c3a7a2f376dc162ea62813eba499ce` |

See the [previous kernel and load study](Aether-Decode-Kernels.md) for
earlier work. The packed decode experiment introduces no GPU performance
change and does not reclassify any historical T4 comparison.

The local evidence archive is
`build/cached-decode/Aether-Cached-Decode-Evidence.zip`. It includes
the three runtime snapshots, the current source, per-worker measurements,
raw logit arrays, audit scripts, test results and a SHA-256 manifest.
Use `build/cached-decode/EVIDENCE.md` inside the archive for replay
instructions. The archive is ignored by Git. It omits weights, native
binaries, compiler caches and the user's original Tesla T4 archive.

## Regression evidence

The selected 64 test files collected 1,788 tests. Of those, 1,734 passed,
54 skipped and none failed. The original selection included 21 packed
runtime and nine benchmark checks. A subsequent focused run after adding
six more benchmark guards passed all 36 checks. The totals overlap.
Skips included 22 Triton dependencies, 28
device checks spanning CUDA, ROCm, MPS and XPU, two CUDA/T4 requirements
and two synthetic compilation cases. The latter were skipped by their
existing fixtures and remain unverified. The suite reported two SWIG
deprecation warnings. Static checks passed on the new files, repository
syntax and undefined-name checks, and tracked diff whitespace.

The runtime tests exercise single-row projections, mixed eligible and
ineligible storage, MHA, GQA and MQA, tied embeddings, same-device worker
clones, cold and cached steps, unequal prompt lengths, mode changes and
shared-host refusal. These are synthetic structural checks. No trained
GPT-Neo or Qwen3 speed result is inferred from the SmolLM2 experiment.
