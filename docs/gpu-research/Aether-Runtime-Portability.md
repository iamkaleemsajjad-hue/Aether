# Runtime portability and work reduction

## Scope

This study compares the local working tree with a frozen copy taken before
the changes described here. Both descend from W at
`11545d105653d04fe2cbf93ed8be3dd0532b1a06`. Earlier uncommitted changes are
part of the baseline. The Git revision by itself cannot reproduce these trees.
The SHA-256 fingerprints over sorted package-relative Python paths and file
digests are listed below.

| Source | Python tree fingerprint |
| --- | --- |
| Before | `c9de88a8f01584afc74aff83665572ebfb6f0d39248f793e4079ddd93dca45af` |
| Scheduling | `a7826a502a1ede7ea9abca414e2ef811e815e5fe259d03fd17fe4dcc733d5de9` |
| Native buffer adapter and ALiBi views | `c32d6e78d53870feaceb6dc780f4112d66d2c5db4f0b8d596800b550ef6aa43f` |
| Packed views and updated placement costs | `31dbe2c659cbc09f6b731797e94db684dc025971bbeac7d1c15cb4e2a9beebc4` |

All new timings are CPU measurements from one Windows host, Intel family 6
model 186, one thread, AVX2 target, Python 3.10.11, NumPy 1.26.4, Torch
2.9.1+cpu and Transformers 4.57.3. No trained checkpoints, accelerator
measurements or external engine speed comparisons enter these results.
Inputs are deliberately small so a contributor can repeat them offline.
The original Tesla T4 experiment remains separate.

## Scheduling decisions and invariants

| Execution path | Change | Boundaries |
| --- | --- | --- |
| Recurrent state | Advance every prompt token through all state layers. Normalize and project only visible outputs. | Full-logit inspection still receives every row. A borrowed or returned cache still receives the final non-stop transition. |
| Single-row expert routing | Read the selected expert indices once, visit active experts in original bank order, and accumulate into the only row. | Keep the model's top-k policy, bias, gating and renormalization. Multirow routing still gathers and scatters. |
| NumPy grouped attention | Use the same two binary contractions directly in one-token GQA and MQA. | No change to MHA, query tiling, cache positions, local masking or soft-caps. |
| Torch attention | Defer position grids until an explicit mask or ALiBi needs them. Share position work across regular and sharded execution. | Padded batches retain per-row positions. Learned spans take only overlapping shard slices. |
| Relative position bias | Index 2L−1 distinct offsets per sequence stack and device. | Each layer still applies its full attention matrix and causal rules. |
| Encoder pooling | Keep hidden states on the selected device until the pooler finishes. Omit default masks and broadcast the default segment. | Explicit masks, padding offsets and segment IDs still apply. Public NumPy results stay independent. |
| Grammar constraints | Expand the packed token mask on the host and validate real vocabulary bits before transfer. | Tail bits cannot authorize an invalid token. Re-read the FSM on every step. |
| Device selection | Cache the existing half-precision probe separately by device index and resolve unindexed XPU placement. | Sibling accelerators may return different probe results. The experiments explicitly request FP32. |
| Native kernels | Borrow eligible FP32 buffers for the duration of a synchronous call. | Other inputs retain the original NumPy conversion and layout checks. |
| Packed decoder | Split QKV, rotated heads and gate/up into the views used by this layer. | A layer with Q/K normalization still normalizes both operands before rotating them. The head dimension is second from last for both single requests and batches. |
| Queued decode | Restore both length and last logits before yielding a stop token after lookahead. | A CPU scheduling test covers the rollback. Actual accelerator overlap and timing remain unmeasured. |

For 32 prompt tokens and four output tokens with no stops or returned cache,
the recurrent executor used to project 36 rows. The new schedule needs four.
The other 31 prompt states still participate in the recurrence. The last
generated token is consumed only if the caller can observe the resulting
state. A private continuation does not share writable host logits returned
to the caller. The dense decoder already had its own output-selection logic.

At top-4 over 64 experts the single-row route avoids 64 search operations.
It still computes all router probabilities and executes all four selected
experts. [Torch index lookup](https://docs.pytorch.org/docs/2.9/generated/torch.where.html)
and [conversion to a Python list](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.tolist.html)
have different device costs. Accelerator routing still reads the selected
indices back once. This study does not measure that synchronization cost.

For four layers at length 128 the T5 encoder computes 255 bucket indices
instead of 65,536. NumPy uses a read-only
[sliding view](https://numpy.org/doc/1.26/reference/generated/numpy.lib.stride_tricks.sliding_window_view.html).
Torch uses [unfold](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.unfold.html)
and a flip, which can still allocate a dense temporary. Attention scores and
full-prefix T5 decoding remain important costs. The grammar path uses
[unpackbits](https://numpy.org/doc/1.26/reference/generated/numpy.unpackbits.html)
with a little-endian bit order and an explicit count.

## From profile to execution changes

The first scheduling pass gave inconsistent CPU results. In a separate
profile of eight Mistral fixture requests, NumPy's ctypes argument conversion
ran 5,056 times and accumulated 34 ms of 268 ms. This profile includes the
cost of instrumentation. A 12-round prototype rotating between four
adapters measured median request times of 32.55 ms with the original
conversion and 26.75 ms with a borrowed buffer. The prototype checks
generation against the original on each iteration. It isolates the
mechanism on one tiny model. The family experiment below tests the actual
guarded implementation.

The adapter in `kernels/native_cpu.py` borrows only exact, nonempty NumPy
arrays with native FP32 elements, C layout, alignment and a writable buffer.
The [ctypes buffer export](https://docs.python.org/3.10/library/ctypes.html#ctypes._CData.from_buffer)
retains the owner and respects a contiguous slice's offset during the call.
No address survives the call. Read-only maps, array subclasses and unusual
layouts still use [NumPy's argument checks](https://numpy.org/doc/1.26/reference/routines.ctypeslib.html#numpy.ctypeslib.ndpointer).
The kernel ABI and arithmetic are unchanged.

In the Torch executor, combining rotary Q/K used to construct separate Q
and K views and then discard them. Across five tested shapes, one three-way
split took 17–19 µs compared with 42–49 µs for three slices on this host.
These are medians of 16 blocks of 250 operations in inference mode.
The [tensor views](https://docs.pytorch.org/docs/2.9/tensor_view.html)
still refer to their original storage. The test substitutes narrow views
of the same packed tensors and requires exact outputs for both prefill and
decode. This change does not reduce the size of the projection itself.

Eight tests exposed stale host cost estimates after the execution changes.
The placement model now matches counts from the live executor, including a
full 32-layer step. The reference block uses packed projections, rotary
positions and a gated FFN. The count excludes calibration. These are ATen
dispatches, and some only construct views. GPU launches require a separate
trace.

| Single-token block | Previous estimate | Current trace and estimate |
| --- | ---: | ---: |
| Reference | 45 | 38 |
| Plain MLP | 42 | 36 |
| Q/K head normalization | 48 | 42 |
| Sandwich normalization | 47 | 40 |
| Top-1 MoE | 65 | 52 |
| Top-2 MoE | 75 | 60 |
| Top-4 MoE | 95 | 76 |
| 32 reference layers plus sampling and handoff | 1,458 | 1,234 |

The calibration uses single-row dispatch. Prefill, multirow MoE routing,
unpacked weights and other attention implementations can issue different
counts. Hardware-specific placement decisions still need device traces.

## Independent source probes

Separate invocations of `benchmark.architecture_matrix` independently generated
seed-0 Hugging Face fixtures. The source hashes matched. Each run compiled
fresh diagnostic FP32 artifacts and checked integrity. For decoders the
source uses full prefixes for eight greedy steps after the same 16-token
prompt. The Aether measurements also compare prefill logits with one-token
cached execution. Compilation under the diagnostic policy allows the study
of uncertified paths. It cannot promote a family to released support.

| Registry scope | Observation on this host |
| --- | --- |
| 26 parity-listed decoder families | All 52 NumPy and Torch CPU series passed the source probes. Before and after had identical greedy IDs, prefill hashes and cached-logit hashes. |
| BERT, RoBERTa and ELECTRA | Both executors matched their own earlier hidden-state hashes. Maximum absolute error against the source was 7.16 × 10⁻⁷ or less. |
| T5 | First-step logit hashes matched across versions. Maximum absolute error against the source was 8.35 × 10⁻⁷ or less. |
| Mamba and Mamba2 | The NumPy short probes passed, including greedy IDs. This covers only the fixtures. Both retain their registry warnings. |
| DeBERTa, ALBERT, RWKV and Jamba | Both builds stopped at weight binding. A separate executor fixture bypasses ingestion and cannot qualify these checkpoints. |
| DeepSeek MLA, MiniMax, vision-language and Whisper | Refused by registry. No timings. |

The largest absolute prefill error across the parity-listed decoders was
2.2253 × 10⁻⁵ or less on MPT. Cached versus full prefill differed by at most
5.365 × 10⁻⁷ on these inputs. Identical hashes across the two runtimes do not
imply bitwise identity with Transformers. The probes do not establish
long-generation or task-level equivalence.

The compiler refused to package missing logical weights. DeBERTa lacked
eight bindings including attention projections, segment embeddings and the
pooler. ALBERT lacked twelve including the shared layer's normalization and
FFN mappings. RWKV lacked 56 including the channel-mix parameters. Jamba
lacked 18 including expert projections. These failures predate the changes.
They need architecture-specific import and reference checks before timing.

## Warm request results

The [model-by-model table](tables/runtime-family-summary.md) reports 40
families and both executors. The timed workload is one 16-token prompt and
eight greedy output IDs, or an encoder pass on 16 IDs. Each of two runs
used separate baseline and candidate processes pinned to the same logical
CPU (6). Each process loaded the same hash-checked AEG, verified its Python
import location and warmed up twice. The workers executed serially and
alternated which went first for 12 pairs per run. Acquisition includes
the engine call. Loading, compilation, interprocess communication and
hashing are outside timing. All 1,536 final request pairs matched in output.

For each combination, divide baseline latency by candidate latency **within
each pair** and take the median. A ratio above one favors the candidate.
The table below takes the median of these 24-pair medians across families,
weighting each family equally. A direction repeats if both runs separately
point that way. A mixed result changed direction. No outliers were removed.
The parity subset is included in the 32 and must not be counted twice.

| Scope | Timed families | Median ratio | Faster both runs | Mixed | Slower both runs | At least 18 faster pairs out of 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Native and NumPy CPU | 32 | 1.177× | 26 | 5 | 1 | 12 |
| Torch CPU | 32 | 1.124× | 24 | 7 | 1 | 13 |
| Native and NumPy, parity subset | 26 | 1.204× | 21 | 4 | 1 | 8 |
| Torch, parity subset | 26 | 1.129× | 18 | 7 | 1 | 9 |

Of the 50 combinations faster in both runs by paired ratios, 47 also had
lower independent median latency. Examples include native Granite (47.44 to
27.65 ms, 22 of 24 faster), native Qwen 3 MoE (40.29 to 28.84 ms, 23 of 24)
and Torch Mixtral (36.21 to 29.74 ms, 21 of 24). These figures describe small
seeded workloads. They do not compare with optimized PyTorch or vLLM.

**Timing uncertainty matters.** Nine of the 64 combinations disagree in
direction between the pooled paired ratio and the ratio of separate medians.
On native Mistral, for example, 19 pairs favored the candidate yet the two
independent medians were 32.18 and 38.03 ms. The full disagreement list is
Mistral, GPT-2, GPT-Neo, GPT-NeoX and Falcon on native CPU, and Gemma 2,
StarCoder2, OLMo 2 and GLM-4 on Torch CPU. In an earlier unpinned experiment
even the unchanged MHA control measured 1.811×, then 1.026× pinned. Treat
small differences as uncertain. These repeated observations share a host,
thermal environment and processes. The quartiles in the CSV describe
variation in the pairs and are not independent-machine confidence intervals.

### Two repeat losses

The GPT-Neo native CPU ratios were 0.986× and 0.916×. The median across all
24 pairs was 0.974× with an interquartile range of 0.862–1.158. Qwen 2 on
Torch CPU measured 0.875× and 0.961×, with a combined median of 0.929× and
an interquartile range of 0.751–1.504. Both were faster in only nine pairs.
Those series remain in every aggregate.

To isolate the two losses, a second experiment switched implementations in
one loaded engine per family. It kept the weights, calibration decisions
and process fixed, randomized the order of balanced pairs with seed 77,
and ran three requests per arm. It interleaved 32 old/new pairs with 16
old/old controls per family. Every generated ID sequence matched. The
control ratios measure timing variability with unchanged code.

| Isolated change | Calls per request checked in each version | Old/new median ratio | Faster pairs | Old/old median ratio |
| --- | --- | ---: | ---: | ---: |
| GPT-Neo CPU FP32 argument adapter | 72 argument conversions | 0.984× | 14/32 | 0.893× |
| Qwen 2 Torch CPU forward and attention | 8 forward calls, 32 attention calls | 1.081× | 19/32 | 1.070× |

The GPT-Neo fixture has four query and four KV heads, so the grouped
contraction change cannot explain its result. Its adapter comparison
spanned 0.810–1.250 across the middle half of the pairs. Qwen 2 changed
direction with the same process, and its control also appeared faster.
These measurements do not isolate a persistent cause for either loss.
The original negative results still bound what we can claim. A family-name
exception would be premature. A next experiment should record sustained
thread time, core frequency and calibration decisions across more independent
process launches using the same trained checkpoints.

## Isolated work and memory

Twenty additional probes exercised selected operations and synthetic
requests on CPU. Each used three warmup calls, then 12 alternating pairs
per run. The repetition count within each timed block is fixed per case
from an earlier baseline. Timed blocks exclude tracing. The harness checks
the last output digest of each block. Eighteen probes had positive ratios
in both runs. NumPy encoder pooling and Torch single-step attention changed
direction. The unchanged MHA control was faster in 12 of 24 pairs.

| Path | Median paired ratio | Lower latency pairs | Traced bytes before | Traced bytes after |
| --- | ---: | ---: | ---: | ---: |
| NumPy Mamba2, 32 input and 4 output, 16,384 vocabulary | 2.300× | 24/24 | 4,270,224 | 265,036 |
| NumPy top-4 routing over 64 experts | 2.215× | 21/24 | 8,128 | 8,128 |
| Torch top-4 routing over 64 experts | 4.104× | 23/24 | 1,443 | 1,296 |
| NumPy encoder pooling, 128 positions | 0.917× | 10/24 | 972,804 | 708,956 |
| NumPy sequence-to-sequence, 128 input and 8 output | 1.281× | 17/24 | 1,302,409 | 487,028 |
| Grammar probability mask, 152,001 logits | 12.084× | 24/24 | 2,584,865 | 2,584,921 |
| Torch decode attention, one query | 0.963× | 10/24 | 1,272 | 1,232 |

Each memory observation comes from a separate warm call using
`tracemalloc`. The numbers shown were identical in both final probes for
the selected rows. They cover Python and visible NumPy allocations. They
cannot establish process RSS, native Torch tensor residency, GPU allocation
or GPU reservation. In particular the small Torch counts miss most tensor
storage. Mamba2 reduced the traced peak by 93.8% in this deliberately
vocabulary-heavy case. The grammar probe traded 56 more traced bytes for
less interpreter work. The smaller traced encoder peak came with an
unfavorable pooled latency ratio. The end-to-end family results take
priority over any isolated operation when assessing performance.

## Reproduction

The final offline regression run covered 46 test files. It reported
**1,298 passed, 29 skipped and two warnings** in 290.40 s. Twenty-eight
skips were the seven unavailable real-device checks each for CUDA, ROCm,
MPS and XPU. One existing CUDA placement check also skipped. The host
executed CPU only. Full CI remains outside this targeted run.
The repository's Ruff error selection and Git whitespace check passed.

The tests cover native argument ownership and rejection, cache continuation
and stops, greedy IDs, prefill and incremental logits, batched views and
positions, expert order, packed grammar bits, relative bias, pooling, and
placement estimates. They verify counts and invariants without imposing a
latency threshold on other machines. Of the 32 declared target identifiers
only `cpu_avx2` was selected in the registry study. The results do not
certify other CPU instruction sets, trained checkpoints, quantized accuracy,
multi-device performance, or accelerator memory or speed.

See the [paired benchmark commands](../../benchmark/README.md#compare-the-runtime-across-the-family-registry).
Use the same Python environment and the exact input and source fingerprints.
The [family table](tables/runtime-family-regression.csv) includes the registry
grade, failed cases, both executors, raw ID agreement where captured, timing
medians and the scope of each source probe. Blank cells denote unavailable
measurements. The [path table](tables/runtime-path-regression.csv) covers
separate, seeded mechanism tests. Record a new result directory for each run.

The unprefixed timing columns describe the first scheduling experiment
without affinity control. The `pinned_` columns repeat that version with
affinity control, and `direction` refers only to this initial pair of runs.
The `native_` columns use the second version. The `final_` and `repeat_`
measurements compare the last version against the original baseline with
fresh processes. Use `combined_` and `final_direction` for the last two runs.
Each iteration compares directly against the original. These ratios cannot
be multiplied to estimate cumulative speedup.
