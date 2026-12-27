# Portable execution and numerical replay

## Findings

A fresh CPU process reopened the same 36 diagnostic artifacts exported by the
compiler. Every executable family in the [registry](../../src/aether/core/model_families.py)
passed its selected FP32 fixture. The four explicit refusals were DeepSeek MLA,
MiniMax, VLM and Whisper. The registry grades stay unchanged. Each pass applies
to a specific configuration, set of weights, workload, observable and device.

The [family matrix](tables/portable-replay.csv) gives the configuration, source
weight and artifact digests, loading details, test scope and numerical results
per family. The [decoder timing matrix](tables/portable-decoder-workloads.md)
shows previous and current Aether, manual PyTorch and available Inductor times
for every decoder and shape. The [trained comparison](tables/portable-trained.csv) is a separate
experiment on three checkpoints. Aether had the fastest median on Qwen3.
Inductor had the fastest median on SmolLM2 and GPT-Neo. Tests for hardware
selection and CPU replay leave the performance of physical accelerators open.

## What ran

The host was a Windows laptop with an Intel Core i5-1334U and 8 GB RAM. The
stack was Python 3.10.11, Torch 2.9.1+cpu, NumPy 1.26.4 and Transformers
4.57.3. CPU detection selected AVX2. The checkout was W at
`26bf7b4e6f037a8c325c9376776a12921f8ffff9` plus local work.
The Python package fingerprints below use the sorted file map in
[paired_runtime.py](../../benchmark/paired_runtime.py). A revision alone
cannot identify these working trees.

| Evidence | SHA-256 |
| --- | --- |
| Pre-change Python snapshot | `8bbb4f219c01c473197666aa0da55e33b5dc8a18bed93077c82677b04ff946ca` |
| Package used to export and reload the final fixtures | `8c3c6a3f909d5d13fbca6eb095372a473c68fb8aff2659136d8654cbd732f631` |
| Index of that exact bundle | `fff4c453b176236fbb0527485c2aa2f83640d6b4e0c34fb2266db0f71dfa0bb1` |

The fixture builder created local, randomly initialized Transformers models
with seed 0. It compiled each once in FP32 diagnostic mode for `cuda_sm70`.
The manifest marked the target **portable**. The compiler checked integrity,
ran the NumPy and Torch CPU engines, compared to the source and rehashed the
artifact. A separate process read only the indexed AEGs and saved reference
arrays and repeated the Torch checks. It checked each tree before and after
execution. No remote checkpoint access was required.

This is evidence for reusing a portable graph and its weights. Running the
same index on a CUDA, ROCm or MPS host is a separate experiment. A portable
target label provides no evidence about GPU kernel execution. The direct
adapter probes also bypass automatic placement. Diagnostic fixtures never
grant production admission.

### Coverage and acceptance

| Registry group | Fixtures | Observable |
| --- | ---: | --- |
| Decoder families | 26 | All 16 prompt logit rows, one-token cache replay, eight greedy tokens and six batch cases |
| BERT, RoBERTa, DeBERTa, ELECTRA, ALBERT | 5 | Entire last hidden state for the 16 input IDs |
| T5 | 1 | First decoder logit row with start ID zero |
| Mamba, Mamba-2, RWKV, Jamba | 4 | Prompt and cached logits and eight generated tokens |
| Explicit refusals | 4 | Registry result only, no numerical or performance score |

The [matrix runner](../../benchmark/architecture_matrix.py) compares each
batch row to an individual unpadded source request. The six shapes use
one 8-token prompt, one 96-token prompt, a pair of lengths 96 and 7, four
32-token prompts, eight lengths from 8 to 64 and sixteen from 2 to 32.
They generate 8, 32, 8, 16, 4 and 4 tokens per row respectively. All
832 rows and 5,616 generated IDs matched. Full batch prefill is compared
during export. Offline replay repeats the batch IDs and the single-request
prefill and cached logits. It does not store every batched vocabulary tensor.

The largest absolute source error across the regular and incremental
decoder probes was 3.58 × 10⁻⁶ on Mamba-2. The largest batch prefill error
was 7.01 × 10⁻⁷ or less. The [numerical checks](../../benchmark/research_t4/equivalence.py)
require finite values, correct shapes, exact greedy IDs, perfect top-one
agreement, maximum per-position KL at most 0.01, absolute relative
perplexity change at most 1%, minimum cosine 0.999 and mean absolute error
at most 0.1. The single-request cache must also agree on argmax and stay
below 0.002 maximum absolute difference from the full prefix. The encoder
and T5 probes require matching argmax and maximum absolute error at most
10⁻⁵. These short prompts cannot measure downstream answer quality. See
[PyTorch's numerical accuracy notes](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html)
for why a batched calculation must be checked independently.

[Alternate geometry tests](../../tests/integration/test_portable_decoder_variants.py)
compile a Metal-targeted fixture and reopen it on CPU. Cases include width
48, Llama MQA at 2,048 input tokens, Qwen3 with tied embeddings and head
dimension 16 at 513, GPT-Neo with alternating local and global attention
at 1,025, Gemma 2 at 257, and three different expert configurations.
These extend the fixture coverage. They cannot certify all parameter counts,
context lengths, supported precisions or model revisions.

## Corrections that affected model behavior

The earlier [portability study](Aether-Runtime-Portability.md) found four
binding failures. The baseline inventory here independently recorded the
same four failures. All four now complete the selected source comparisons.

| Path | Failure mechanism and correction | Limits and regression tests |
| --- | --- | --- |
| ALBERT | Repeated groups were treated as independent weights. [The group schedule](../../src/aether/core/encoder_layout.py) maps each logical visit to its physical owner, including inner layers. Both loaders share owner weights. The projection survives even when embedding and hidden widths coincide. | [Encoder cases](../../tests/integration/test_portable_encoder_variants.py) include multiple groups, masks and pooling. See [Lan et al., ALBERT](https://arxiv.org/abs/1909.11942). |
| DeBERTa and ELECTRA | Ingestion now resolves the DeBERTa v1 interleaved projection, query and value biases, v2 separate projections, variant-specific scaling and optional token types. ELECTRA preserves the embedding projection. | Only the tested absolute-position subset of DeBERTa qualifies. Unsupported relative attention and convolution paths are refused. See [He et al.](https://arxiv.org/abs/2006.03654) and [Clark et al.](https://arxiv.org/abs/2003.10555). |
| RWKV | The old recurrence omitted the current-key bonus and shared the wrong previous activation. Time and channel mixing need independent history. The cache now carries both histories, handles cloning and rejects incompatible old state. The loader preserves biases, initial normalization and periodic rescaling. | [Scalar recurrence tests](../../tests/integration/test_rwkv_checkpoint.py) follow [Peng et al.](https://arxiv.org/abs/2305.13048) and the [Transformers RWKV implementation](https://huggingface.co/docs/transformers/v4.57.3/en/model_doc/rwkv). This does not cover RWKV-7. |
| Jamba | The detector handles independent attention and expert schedules. Scan blocks keep their own feed-forward sublayer. The loader restores scan dimensions and internal normalization. Routing uses selected probabilities from the full softmax without an extra renormalization. | [Jamba cases](../../tests/integration/test_jamba_checkpoint.py) use the source CPU implementation with optional Mamba kernels disabled. See [Jamba](https://arxiv.org/abs/2403.19887) and [the pinned reference code](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/jamba/modeling_jamba.py). |
| MPT | The source uses exact GELU and optionally clamps the joint QKV result. Aether previously used the tanh approximation and lost the clamp. The detector now records the source context limit and clip, and the CPU, Torch, sharded and ONNX paths apply it before attention. | [MPT tests](../../tests/integration/test_mpt_checkpoint.py) cover both projections and cached generation. See [Transformers MPT](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mpt/modeling_mpt.py). Accelerator execution remains unmeasured. |

The seeded RWKV block experiment isolated the two errors. Maximum absolute
error was about 0.495 with just the bonus fault, 1.217 with just the history
fault and 1.442 with both. After correction, the maximum across the combined
12-step probe was 1.55 × 10⁻⁶. A separate MPT isolation held the 96-token
artifact constant and changed only GELU. Maximum Torch error fell from
2.66 × 10⁻⁵ to 4.62 × 10⁻⁷. With a nondefault clip, the pre-fix test
reached 0.242 absolute error. This is why the default fixture alone is
insufficient.

The MPT metadata also exposed a compiler bug. Searching the entire
architecture string for `clip` caused text decoders with `clip_qkv` to
activate the opt-in video pass. The [optimizer](../../src/aether/compiler/stage2_optimizer/pass20_video_compression.py)
now checks declared vision components, architecture names and graph nodes.
[Regression tests](../../tests/unit/test_optimizer_passes_functional.py)
check both text and vision inputs. Recompile any older artifact that omitted
a required field or weight. A runtime cannot reconstruct absent checkpoint
data from the earlier manifest.

## Performance and memory

### Trained checkpoints

These local CPU workers reused existing FP32 diagnostic AEGs for the three
historical revisions. Each used two Torch threads, batch one, the same 32
input IDs, eight generated IDs, greedy decoding and fixed length. The
manual control is a cached PyTorch loop over the source model. Inductor
used compiled decode with static capacity 40 for SmolLM2 and Qwen3 and
dynamic forward for GPT-Neo. Cold calls and a second warmup are excluded.
Each warm median uses only three requests in a dedicated process. Model
and engine order can affect a memory-constrained laptop.

| Checkpoint | Aether tok/s | Manual tok/s | Inductor tok/s | Aether working set MiB | Manual MiB | Inductor MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SmolLM2-135M-Instruct | 14.45 | 11.42 | 15.88 | 735 | 789 | 974 |
| Qwen3-0.6B | 4.16 | 2.80 | 3.05 | 2,300 | 2,307 | 2,314 |
| GPTNeo350M-Instruct-SFT | 5.66 | 5.39 | 6.97 | 1,372 | 1,383 | 1,870 |

All 24 greedy IDs matched the manual loop for both Aether and Inductor.
The maximum Aether absolute logit differences on the teacher histories were
2.29 × 10⁻⁵, 1.96 × 10⁻⁵ and 8.59 × 10⁻⁵ respectively. The [trained table](tables/portable-trained.csv)
includes raw IDs, repetitions, teacher array hashes, cache errors, working
sets and process peaks. The displayed memory is the sampled working set
after timing. GPT-Neo's lifetime peak was **higher** than manual PyTorch,
1,477 versus 1,452 MiB. Small working set differences warrant replication.

A separate one-output-token request took 99.9, 457.6 and 473.5 ms for
Aether versus 123.9, 401.4 and 374.0 ms for Inductor. This does not measure
stream delivery. An earlier Aether run on the same host measured 10.97,
2.48 and 6.68 tok/s. This variation limits any claim of a stable ranking.
The CPU evidence leaves the prior T4 long-generation GPT-Neo divergence
and vLLM comparison unresolved.

### Encoder attention

[NumPy attention](../../src/aether/runtime/encoder_engine.py) tiles query
rows when the score array grows large. Each row still uses all keys and the
original reduction order. The temporary score buffer is reused for softmax
and released before the next tile. The Torch encoder reuses private scores
on CPU. No KV precision or sequence length changes.

| Random encoder, batch 1, 1,024 input | Old NumPy ms | New NumPy ms | Old traced peak MiB | New traced peak MiB |
| --- | ---: | ---: | ---: | ---: |
| BERT | 624.69 | 444.71 | 34.29 | 6.60 |
| RoBERTa | 621.17 | 438.22 | 34.54 | 6.86 |
| ELECTRA | 661.82 | 470.48 | 34.29 | 6.60 |

The [encoder table](tables/portable-encoders.csv) covers both CPU executors
and five shapes with 12 paired rounds per cell. Outputs were bit-identical
to the old engine in 30/30 cases. The largest difference from Transformers
was 1.20 × 10⁻⁶ or less. Median latency fell in 24/30. RoBERTa on Torch
at batch one and 16 tokens rose from 1.17 to 1.72 ms. Traced allocation
peaks describe memory visible to the Python allocator tracer, including
registered NumPy buffers. They exclude untracked native workspace and
cannot substitute for process or device peaks.

### Expert routing and cached decoding

The [router](../../src/aether/runtime/routing.py) now enumerates sorted
active experts in sparse CPU batches when the number of assignments is at
most half the expert count. Slot selection, accumulation order and output
weighting remain unchanged. Accelerator paths avoid introducing a new
host list conversion. This is a CPU dispatch change. [MegaBlocks](https://arxiv.org/abs/2211.15841)
addresses a different execution scale with block-sparse operations.
[PyTorch documents the synchronization cost of CUDA nonzero](https://docs.pytorch.org/docs/2.9/generated/torch.nonzero.html).

All nine final paired Torch CPU medians improved across synthetic Mixtral,
Qwen3-MoE and OLMoE. Throughput rose by 5–42% with identical prefill outputs
and generated IDs. In the two-row Qwen3-MoE case, prompt lengths 8 and 3,
eight outputs per row, median request time fell from 37.17 to 26.18 ms
and profiled `aten::where` calls fell from 1,056 to 268. Python traced
peak fell from 17,543 to 12,042 bytes in that case and rose 43 bytes on
OLMoE batch four. [Raw summaries](tables/portable-experts.csv) distinguish
the pilot, unchanged NumPy controls and final paired comparisons.

The [Torch decoder](../../src/aether/runtime/torch_engine.py) reuses the
live-key mask for right-aligned single-token decode, retains window and
ALiBi semantics, checks actual projection shapes across layers and
combines eligible CPU FP32 Q/K RMS reductions while retaining each head's
scale. In an isolated ragged probe, seven of eight families went from 32
to four `aten::le` calls. BLOOM needs distance values for ALiBi. These
operator counts do not determine end-to-end performance.

### Controls on small decoder fixtures

The [comparison worker](../../benchmark/portable_cpu_comparison.py)
runs separate processes per family. Within each worker, Aether, the prior
Torch decoder module, manual cached PyTorch and Inductor share source
weights, precision, prompts and stopping behavior. The older module is
loaded against current dependencies to isolate the executor change.
Existing diagnostic artifacts were reused for timing. MPT required a
fresh artifact to retain its corrected activation contract. The timing
inventory and the fresh cross-target replay have different artifact hashes.

Each workload has two untimed calls per engine followed by 16 measured
rounds. Order is shuffled and then reversed within each two-round block.
The three workloads are batch one with 8 inputs and 8 outputs, batch one
with 96 inputs and 32 outputs, and batch four with 32 inputs and 16 outputs
per row. Each invocation starts at zero logical cache length. The control
can reuse an emptied static allocation. Aether creates fresh KV state.
Models stay resident throughout the paired comparison, so those samples
cannot establish independent process memory peaks.

The primary Inductor control uses an eager prefill and a full-graph
compiled decode with static capacity 128 when eligible. GPT-Neo with local
attention uses full-graph dynamic forward. In a separate eager isolation
test, simply switching GPT-Neo to a static cache changed the first greedy
decision at zero-based positions 4, 2 and 0 in the three workloads. The
other four fixtures in that isolation matched across all 12 workloads.
The [pinned GPT-Neo attention code](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt_neo/modeling_gpt_neo.py#L201-L219)
selects local mask rows using key length. Full allocated capacity can
differ from the logical sequence length. This control defect occurs without
compilation. It does not explain the earlier T4 FP16 Aether discrepancy.
[Transformers cache documentation](https://huggingface.co/docs/transformers/v4.57.3/en/kv_cache)
describes static capacity and compilation trade-offs.

The [summary validator](../../benchmark/portable_cpu_summary.py) checks the
source inventory, workload, raw samples, IDs, order, medians and compiled
graph counters. A successful timing row requires exact stable IDs, a
complete set of measurements and, for Inductor, captured calls with no
graph breaks or new graphs during sampling. A completed shape can coexist
with a failed worker if a subsequent workload failed. The worker status
remains visible. Missing samples receive no speedup. Positive block
differences mean Aether had lower mean latency for that pair of reversed
rounds. All samples are retained. Eight blocks within one process are
descriptive and do not constitute independent hardware replications.

### Primary CPU timing results

The [complete paired table](tables/portable-comparison.csv) contains 78
scheduled workloads from 26 decoder fixtures. In 18 families the four
engines completed every workload with matching IDs. Four additional
families completed the first workload. The other 20 cells had incomplete
controls. No engine wins those cells by default.

| Batch × prompt → output per row | Qualified / scheduled | Aether faster than manual | Faster than prior Aether | Faster than Inductor | Inductor time / Aether time |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 × 8 → 8 | 22 / 26 | 22 | 12 | 16 | 1.184 |
| 1 × 96 → 32 | 18 / 26 | 18 | 13 | 8 | 0.899 |
| 4 × 32 → 16 | 18 / 26 | 18 | 14 | 11 | 1.056 |
| Total | 58 / 78 | 58 | 39 | 35 | 1.039 |

The last column is the median of workload latency ratios. Each qualifying
shape has equal weight. Results were collected in two waves, with different
local source fingerprints recorded for the first five and the remaining
21 families. They describe the tested snapshots. Neither a deployment mix
nor a confidence bound can be inferred from these counts.

Only 29 of 58 workloads favored Aether in a majority of the reversed-order
blocks. The smaller long-generation ratio points to sustained decode as
an unresolved problem. GPT-J, Falcon, OLMo 2, GLM-4 and Nemotron lost to
Inductor at all three measured shapes. GPT-2, GPT-Neo, Granite, SmolLM3,
StarCoder2 and Cohere won all three by median. The small GPT-Neo result
does not transfer to the trained GPT-Neo checkpoint above.

Three expert controls failed on dynamic output shapes, MPT had a static
mask width mismatch, and Mistral hit the recompilation limit. Gemma 2,
Gemma 3 and EXAONE 4 exceeded the 240-second per-worker limit. A timeout
is a limit on the whole process including compilation. It gives no
measurement of the missing request latency.

In a separate full-forward dynamic-cache trial MPT completed all three
workloads with matching IDs. Aether took 9.37, 44.59 and 29.01 ms against
Inductor's 7.24, 41.38 and 24.37 ms respectively. The [pinned MPT mask
construction](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mpt/modeling_mpt.py#L370-L390)
uses logical past plus input length. A capacity-wide mask of length 128
failed against the initial eight positions in the static trial. Future
automatic comparisons use a dynamic cache for MPT. The primary table retains
the original failure and the retry has a separate record.

The [dynamic control table](tables/portable-dynamic-control.csv) includes
all eight attempted families. Four attempts failed when MSVC rejected
Inductor-generated C++ with error C2059. This affected Mistral, Gemma 2,
Gemma 3 and EXAONE 4. Allowing dynamic output shapes for Qwen3-MoE and
Mixtral exposed a data-dependent Python loop over active experts. The
compiler could not specialize its length. OLMoE finished two shapes before
the 270-second retry limit, with one lower median for each engine. MPT
finished all three. Thus five additional workloads have usable Inductor
measurements. The five comprise one win and four losses for Aether.

The [manual control table](tables/portable-manual-control.csv) contains a
separate run for each of the seven families that still had missing
comparisons. All 21 manual-control workloads completed, with lower medians
for Aether against manual PyTorch in all 21 and against the earlier decoder
in 18. Repeated short workloads remain visible. Across protocols, all 78
distinct workloads now have at least one manual comparison, and 63 have
an Inductor comparison. No retry replaces an earlier measurement. A missing
Inductor score is neither a loss nor a win. No attempt used eager fallback
to populate an Inductor result.

Counting each shape once in the fixed order primary, dynamic, manual, the
candidate had lower median latency than the prior module in 55 of 78
measurements and than manual PyTorch in 78 of 78. Against Inductor the
count was 36 of 63. The 23 slower medians against the prior module and
27 against Inductor remain visible in the matrix. These are rankings of
observed medians, without a claim of statistical significance. All
engines in each cell come from the same trial.

### Reproduce the checks

Use a source checkout with its test dependencies and compatible Torch and
Transformers packages. The versions above identify the tested environment.
The examples assume the repository root, Aether installed from this checkout,
a C++ build toolchain, and unused output locations. On Windows use a compiler
developer shell for Inductor. Set `AETHER_TORCH_DTYPE=float32` and
`AETHER_DECODE_CALIBRATION=1` before starting the experiment.

```sh
python -m benchmark.architecture_matrix build/exported.json --target cuda_sm70 --check-batches --require-passing --bundle build/replay-bundle
```

Keep the printed index hash separately. Transfer the entire bundle and the
matching source checkout to a second machine. The replay can run without
the original model directory and without a network connection. Replace
`INDEX_SHA256` with the exact hash printed by the export that produced
your copy. A new compilation may have a different digest.

```sh
python -m benchmark.portable_replay build/replay-bundle build/result-cpu.json --device cpu --index-sha256 INDEX_SHA256
```

For an accelerator, choose `--device cuda`, `--device rocm` or
`--device mps` with a new output path. Expose exactly one GPU for the
CUDA or HIP test. MPS CPU fallback must be disabled. The script checks the
Torch build, runs a device matrix multiply, verifies the portable contract,
then checks embedding placement, prefill and cached outputs or encoder
outputs. Its [CPU replay table](tables/portable-offline-replay.csv)
identifies each artifact. A different machine needs its own report.
The index hash checks the identity of a trusted diagnostic bundle. It does
not establish its author's identity. Use only trusted inputs.

The [portable CI workflow](../../.github/workflows/portable-execution.yml)
builds the bundle on Linux and passes the pinned index digest separately to
three fresh CPU jobs on Ubuntu, Windows and macOS. The workflow definition
has been checked locally. Hosted runners and Apple hardware still need to
execute it.

For a timed subset, prepare an independent fixture inventory. The optional
`--before` directory must contain a trusted `aether/runtime/torch_engine.py`.
Omit it to run just the installed candidate and the two controls.

```sh
python -m benchmark.paired_runtime prepare build/timing --only llama qwen3 gpt_neo
python -m benchmark.portable_cpu_comparison build/timing llama build/run-llama.json
python -m benchmark.portable_cpu_comparison build/timing qwen3 build/run-qwen3.json
python -m benchmark.portable_cpu_comparison build/timing gpt_neo build/run-gpt_neo.json
python -m benchmark.portable_cpu_summary build/timing/fixtures.json build build/timing.csv --prefix run
```

Remove the family filter to prepare the entire inventory. Run each ready
decoder in a fresh process. An incomplete summary writes its CSV before
returning a failure status. Use a separate prefix and file for any retry.
A `--control dynamic` trial compiles the full forward with a dynamic cache.
`--capture-dynamic-ops` additionally permits tracing operators with
data-dependent output shapes. A `--control manual` trial has no Inductor
result. Pass the matching control option to the summary command. Do not
merge retry times into the primary medians.

## Verification record

| Local offline group | Passed | Skipped | Failed |
| --- | ---: | ---: | ---: |
| Tools, including replay and timing evidence checks | 192 | 23 | 0 |
| Unit | 5,484 | 46 | 0 |
| Integration, hardware, security, benchmarks and top-level suites | 535 | 12 | 0 |
| Total | 6,211 | 81 | 0 |

The three groups ran serially in separate Python processes. Each used
`python -B -m pytest -q -ra --disable-warnings -o addopts=` with its own
temporary directory. The final group comprised `tests/integration`,
`tests/hardware`, `tests/security`, `tests/benchmarks`, `tests/test_passes_v2.py`
and `tests/test_runtime_v2.py`. Both offline flags were enabled. Network,
optional calibration datasets, accelerator and Triton checks account for
skipped coverage. The test environment used OpenTelemetry API 1.39.1 in
an isolated directory to match the installed SDK. Initial failures and
the final runs are retained separately. No numerical threshold, memory
guard or hardware prerequisite was relaxed to obtain these results.

The replay archive was extracted to another directory. With imports of
Transformers blocked, the CPU run reproduced all 36 per-family reports
exactly. Explicit CUDA, ROCm and MPS requests failed their device checks
on this CPU-only host, leaving 36 incomplete and four unsupported results
per request. This verifies rejection behavior. It supplies no accelerator
performance evidence. The individual adapter checks inspect placement of
weights and outputs, without establishing that every intermediate operation
ran on an accelerator.

The exercise leaves the full model-size spectrum, longer free generation
on trained checkpoints, FP16/BF16 and quantized cross-device replay, GPU
memory and speed, and comparisons with vLLM to future measurements. In
particular the trained short-request CPU probes cannot validate the earlier
FP16 long-context T4 behavior. Production grades should change only after
replaying trained checkpoints on each claimed backend and precision.
