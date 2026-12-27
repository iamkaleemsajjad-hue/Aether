# Decoder memory, numerical parity and CPU execution

This study separates what shipped on W from the additional work in the local checkout.
The fixtures are small, seeded, randomly initialized models. They exercise the real
compiler, artifact loader and execution engines. They cannot establish trained-model
quality, deployment throughput or a win over another framework.

## Revisions and controls

| State | Identifier | Python package SHA-256 |
| --- | --- | --- |
| First W push | `c375ec8e4a8e12baf823d35c78c55750c9ecde0d` | `31dbe2c659cbc09f6b731797e94db684dc025971bbeac7d1c15cb4e2a9beebc4` |
| W with portability repair | `26bf7b4e6f037a8c325c9376776a12921f8ffff9` | `ad4fdf506f9834f23b06768c580f02e2e5164127810c89cab2c5e548d5784e9a` |
| Local candidate | Uncommitted changes on W | `8af231efe467ee632053b2f7446dcc5bd9465455f77975012b6b7bf992c99d48` |

The fingerprints use `tree_id` in `benchmark/paired_runtime.py` on sorted
package-relative Python file paths and SHA-256 digests. Line endings count.
The first push matches the frozen runtime used in the earlier CPU study.
Only the grouped attention path changed in the runtime between the two W commits.

## Numerical failures reproduced on W

**Grouped attention.** GitHub's Python 3.11 and 3.12 jobs found four failures
in `test_execution_work.py`. The previous fast path bypassed einsum planning
because two inputs give one contraction. The library can also change the actual
reduction used for that contraction. In [NumPy's einsum implementation](https://raw.githubusercontent.com/numpy/numpy/v2.5.0/numpy/_core/einsumfunc.py),
the optimized two-operand path uses batched matrix multiplication, and the
unoptimized path calls the C einsum kernel. The two paths can round differently.

I reproduced all four failures on both 2.4.6 and 2.5.4. The independent screen
covered 864 shapes for scores and the same 864 for values per installation.
It varied total length, KV heads, queries per head and head width. The oracle
was the original `optimize=True` computation for that installation. Counts below
are numbers of arrays with different bytes.

| NumPy | Plain score | Plain value | Direct matmul score | Direct matmul value |
| --- | ---: | ---: | ---: | ---: |
| 1.26.4 | 0 | 0 | 647 | 433 |
| 2.4.6 | 720 | 756 | 0 | 0 |
| 2.5.4 | 720 | 756 | 0 | 0 |

The repair in `runtime/cpu_engine.py::_grouped_decode` uses plain einsum before
2.3, including the tested 1.26.4. For 2.4 and 2.5 it puts the cache operand
first, contracts each head group and swaps the last two output axes, following
the library's operand order. This uses the shared KV heads directly. Other
series, including 2.3, retain the original optimized einsum. The test compares
both stages directly against the old oracle and checks whether either planned
at runtime. This is a compatibility policy for NumPy, independent of model name.
It cannot guarantee equality across unrelated BLAS builds.

**Hardware metadata.** The previous workflow asserted that SM 12.0 had Rubin
NVLink bandwidth. It failed against the actual architecture-only profile.
The workflow now checks Blackwell compute capability, 48 resident warps per
SM, 128 KiB shared memory per SM and 99 KiB per block, as specified in the
[NVIDIA Blackwell tuning guide](https://docs.nvidia.com/cuda/blackwell-tuning-guide/index.html).
Zero for board bandwidth in this profile means unknown. A catalog entry cannot
measure an installed board's links. Both the old failure and the revised
contract were reproduced locally. The isolated repair passed 46 selected
checks on each of Python 3.10, 3.11 and 3.12.

## Local candidate

**Writable results and cached scores.** Returning a single CPU FP32 row from
`forward` or `forward_step` could give a caller the same storage as the
continuation cache. The batched device API had the same problem. Five of nine
initial tests reproduced it. The profiler harness reproduced it on GPT-2,
GPT-Neo, Llama and Qwen2. All four passed after the change. PyTorch documents
[NumPy storage sharing](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.numpy.html)
and the [aliasing behavior of detach](https://docs.pytorch.org/docs/2.9/generated/torch.Tensor.detach.html).

- `runtime/torch_engine.py::_host_logits` creates a separate writable row only
  when a CPU FP32 export could alias the cache. It transfers the original dtype
  before widening on the host. The same helper covers the sharded and MLA
  executors in `torch_tensor_parallel.py` and `torch_state_engine.py`.
- A single-row public batch preserves an independent device cache. The cost
  is one extra row per sequence in this case. A CPU FP32 row costs four bytes
  per vocabulary item. This correctness fix carries a real memory cost.
- Multirow prefill already kept an independent final row. Private generation
  continues to share its one-row result. Tests mutate public results, check the
  cache and generate the next token with an empty prompt suffix.

**LayerNorm.** In the initial 16-request CPU profiles, inclusive normalization
time was 20.7% on GPT-Neo, 33.9% on GPT-2 and 31.0% on BERT. These are
instrumented shares. The new `runtime/normalization.py` follows the original
[two-pass formulation](https://arxiv.org/abs/1607.06450) and
[NumPy mean implementation](https://raw.githubusercontent.com/numpy/numpy/v1.26.4/numpy/core/_methods.py).
It computes the centered activation once and reuses it after variance has been
reduced. Arithmetic order, epsilon and affine terms are preserved. Irregular
broadcasts and mixed dtypes use ordinary NumPy promotion. The CPU decoder,
encoder, Mamba, Mamba2, MLA and RWKV executors use the helper when their
contract specifies LayerNorm. RMSNorm and T5 retain their own implementations.
The tested Mamba checkpoints use RMSNorm. Their timings do not validate a
LayerNorm speedup.

**Attention.** During single-query MHA decode, a time-major contiguous FP32 V
cache can supply a transposed view with unit stride along the head width.
The full key transpose remains in place. Removing it changed bits for cases
including 23, 127 and 1,025 tokens. The [matmul implementation can use BLAS](https://numpy.org/doc/1.26/reference/generated/numpy.matmul.html),
so mathematically equivalent layouts can follow different reduction paths.
Two sweeps covered 1,920 layouts and another 2,709 shapes per installation.
On NumPy 1.26.4, width one had mismatches. Versions 2.4.6 and 2.5.4 also
disagreed at widths two and three. The candidate only uses the V view at width
four or above. Tests include sliding windows, softcapping and odd lengths.
Prefill, other dtypes, irregular strides and grouped heads keep separate paths.

**RoPE.** The Torch half-split path now obtains two views with a single
[chunk operation](https://docs.pytorch.org/docs/2.9/generated/torch.chunk.html).
The rotated prefix is even by construction. Interleaved pairing remains
separate. Exact tests cover strided heads, partial and full rotation, batched
and unbatched layouts, FP32, FP16 and BF16 on CPU. The original dispatch
estimate failed ten live trace checks after this change. The measured count
fell from 38 to 37 host operations per reference block and from 1,234 to 1,202
for a 32-block step including sampling. The estimate in
`placement/model_profile.py` now reflects those counts. Host dispatches do
not establish GPU kernel counts or latency.

## Measurement design

The machine was a Windows x86-64 host with Intel family 6 model 186. The CPU
study used Python 3.10.11, Torch 2.9.1+cpu, NumPy 1.26.4, Transformers 4.57.3,
FP32, one computation thread, a single logical processor (6) and the CPU AVX2
artifact target. The target name alone does not prove execution of a specific
SIMD instruction.

Each independent replay started a baseline worker and a candidate worker.
Both verified the same AEG hashes. Each engine warmed twice, then ran 12 pairs
with alternating order. A decoder workload used 16 input IDs and eight greedy
tokens at batch one. Encoders returned hidden states. T5 ran its encoder and
decoder. Model loading, source verification and output hashing sit outside the
timed intervals. Each 32-family, two-engine, two-session comparison includes
1,536 pairs. Every pair matched the expected shape, dtype, executor and output
digest. The primary comparison uses the two `pushed` sessions. The earlier
`measured-a` and `measured-c` sessions use c375ec8 as their baseline.
`measured-b` spanned 31,139 seconds of wall time and was repeated. All of its
samples remain in the evidence. No outliers within the retained sessions
were deleted.

For each pair the speed ratio is baseline latency divided by local latency.
The report takes the median ratio per family, then the median across families
with equal weight. A ratio above one favors the candidate. The two latency
columns in the CSV are separate marginal medians and can give a different
direction from the paired ratio. The CSV includes quartiles, each session's
median ratio, faster pair counts and all incomplete families. Results are
descriptive. Small sample counts, variable load and one host limit inference.

## Source fidelity and coverage

The fresh diagnostic compile used the same fixture code, source hashes and
input IDs. Of 40 registry entries, 32 executed. The baseline and candidate
had identical prefill and cache digests and quality metrics in all 54 full
decoder comparisons. Across those comparisons the largest source-relative
absolute prefill error was 0.00002226 and the maximum cached versus
full-prefix error was below 0.00000054. Both maxima are rounded upward.
The eight greedy IDs matched the source in those probes.

- The 26 parity-listed decoder families have both full CPU and Torch CPU
  checks. Mamba and Mamba2 have full NumPy checks and a Torch CPU token-only
  check. Their registry restrictions remain in force.
- BERT, RoBERTa and ELECTRA have encoder hidden-state comparisons. T5 has a
  first decoder-row source comparison. The paired timings additionally check
  complete output digests against the earlier runtime.
- DeBERTa, ALBERT, RWKV and Jamba stopped on missing weight bindings.
  DeepSeek MLA, MiniMax, vision-language and Whisper were refused by the
  registry. Synthetic component tests for MLA and RWKV do not establish
  end-to-end checkpoint support.
- No new GPU or trained-checkpoint timing was taken. This study cannot answer
  whether these changes beat Inductor, vLLM, PyTorch or Transformers. It does
  not resolve the historical T4 GPT-Neo long-generation divergence.

## What changed inside a request

The [operation and request table](tables/decoder-ablation.csv) contains 27
within-worker comparisons. Each alternated old and new bound methods on the
same engine for 24 pairs. The default old methods came from c375ec8. Rows
marked GQA-only compare that baseline with the W repair. The unchanged T5
control gave a 1.002× median ratio. The output checks cover the warmups in
this attribution study. The separate process comparisons check every timed
output. Tracemalloc ran outside timing, with the median peak from three calls.

| Probe | Paired ratio | Faster pairs | Traced peak before → after, bytes |
| --- | ---: | ---: | ---: |
| GPT-Neo, eight tokens | 1.283× | 20/24 | 121,822 → 121,662 |
| GPT-Neo, one token | 1.157× | 19/24 | 107,262 → 107,102 |
| GPT-Neo, change normalization only | 1.322× | 22/24 | 121,822 → 121,662 |
| Falcon, eight tokens | 1.189× | 16/24 | 192,073 → 191,913 |
| BERT, encoding | 1.096× | 21/24 | 147,904 → 147,856 |
| Qwen3, eight tokens | 0.960× | 8/24 | 121,487 → 121,487 |
| Qwen3, Torch rotary change only | 0.944× | 9/24 | Unmeasured |
| LayerNorm, 512 × 1,024 | 1.822× | 24/24 | 4,235,784 → 4,232,560 |
| MHA, 1,024 cached positions, eight 64-wide heads | 1.239× | 16/24 | 4,273,940 → 2,176,788 |

Normalization alone reproduced the GPT-Neo benefit. Stage ratios cannot be
added. The one-token request excludes transport and tokenization. The full
attention operation saved exactly 2,097,152 bytes at 1,024 tokens, the size of
one V copy. Its interquartile speed ratio spanned 0.874–1.423×. The memory
effect was much clearer than the timing effect. At 128 positions the paired
ratio favored the view, but separate median latency rose from 586.8 to 596.2
microseconds. For LayerNorm, the isolated prototype initially suggested a
larger memory gain. The integrated implementation retained a variance
temporary and saved only 3,224 traced bytes at 512 × 1,024.

Traced allocation peaks exclude untracked native workspace and cannot
establish peak process RSS or device memory. The small differences in complete
request peaks are too small for a RAM savings claim. Separate CPU and Torch
tests of Qwen3 also show why eliminating a dispatch cannot establish a
request-level speedup.

## Performance against the pushed W revision

The two sessions lasted approximately 123 and 117 seconds including setup.
The [complete matrix](tables/decoder-optimization.csv) contains 80 rows,
including both executors for every entry that failed to build. A blank result
means no measurement. A direction repeats only if both sessions point the
same way. Counts refer to families. Subsets overlap.

| Scope | Families | Median paired ratio | Faster twice | Mixed | Slower twice | At least 18 faster pairs out of 24 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| NumPy and native CPU | 32 | 1.0570× | 20 | 10 | 2 | 8 |
| Torch CPU | 32 | 1.0114× | 10 | 17 | 5 | 2 |
| NumPy, LayerNorm consumers | 14 | 1.1384× | 13 | 1 | 0 | 7 |
| NumPy, parity-listed decoders | 26 | 1.0570× | 16 | 8 | 2 | 5 |
| Torch CPU, parity-listed decoders | 26 | 1.0130× | 9 | 13 | 4 | 2 |

| Fixture | NumPy and native CPU | Faster pairs | Torch CPU | Faster pairs |
| --- | ---: | ---: | ---: | ---: |
| GPT-Neo | 1.1325× | 17 | 1.0387× | 14 |
| GPT-2 | 1.1109× | 17 | 1.0036× | 12 |
| Falcon | 1.1633× | 21 | 0.9099× | 9 |
| BERT | 1.1209× | 19 | 0.9628× | 11 |
| Qwen3 | 0.9624× | 11 | 0.9971× | 12 |
| Phi-3 | 0.9500× | 11 | 0.9402× | 11 |
| Mixtral | 0.9668× | 12 | 0.8859× | 10 |
| OLMoE | 0.8810× | 10 | 0.8899× | 8 |

For sensitivity, comparing the same candidate against the initial c375ec8
push gave median ratios of 1.0408× for NumPy and 1.0211× for Torch CPU.
The earlier two sessions saw seven and two respective repeated slowdowns.
Both baselines and the interrupted session remain separately identifiable in
the local replay archive. Differences across these sessions caution against
treating a single run or a family-wide median as a product guarantee.

### Following up on regressions

I replayed all seven cases that were slower twice against W. Each follow-up
used the same loaded model and changed only the implicated bound methods.
Twenty blocks alternated ABBA and BAAB order. Within each block the ratio
uses the sum of the two old times divided by the sum of the two new times.
Every generated sequence matched. This isolates method changes more closely
than two independent processes, at the cost of sharing a warmed interpreter.

| Path | Separate workers | Same process | Longer rotary repeat, 60 blocks |
| --- | ---: | ---: | ---: |
| NumPy Qwen3 | 0.962× | 0.980× | Inapplicable |
| NumPy Phi-3 | 0.950× | 1.027× | Inapplicable |
| Torch Mixtral | 0.886× | 1.007× | 1.014× |
| Torch Falcon | 0.910× | 0.996× | 1.005× |
| Torch MPT | 0.941× | 1.013× | No rotary calls |
| Torch OLMoE | 0.890× | 0.968× | 1.033× |
| Torch T5 | 0.919× | 1.007× | Unchanged engine |
| Torch Qwen3, additional control | 0.997× | 1.013× | 0.993× |

The CPU Qwen3 and Phi-3 probes counted four calls into the NumPy attention
block per request, all during prefill. Their ordinary single-row decode used
the native streaming kernel. They use RMSNorm, so neither the new LayerNorm
nor the V-view optimization ran. MPT made no calls to the changed rotation
method and T5 used unchanged code. Separate-worker timing clearly contains
variation independent of the edits. The slower timings remain in the tables.

OLMoE's rotary-only change was faster in 5 of 20 blocks, then 35 of 60 on
repeat. Each active Torch fixture used the rotated path 32 times per request.
The evidence supports fewer host dispatches and exact output for these
inputs. It is insufficient for a reliable Torch end-to-end performance claim.
The local rotary candidate remains experimental. The strongest result is
the repeated CPU LayerNorm improvement together with the measured reduction
in temporary storage for the NumPy MHA fallback.

Across full source probes, the largest per-position KL divergence was below
1.58 × 10⁻¹¹, the smallest cosine similarity exceeded 0.9999999993 and the
largest absolute relative perplexity change was below 3.20 × 10⁻⁷. These
metrics cover only the supplied synthetic prefixes.

## Reproduction

Run the following in a clean checkout with the CPU test dependencies. The
local evidence package includes its own replay guide, source snapshots, one
deduplicated set of synthetic artifacts, per-worker records and the validation
scripts. A new checkout of W alone includes only the portability repair.
Use the local candidate source and a fresh output path to repeat the changes.

```powershell
$env:PYTHONPATH = (Resolve-Path src).Path + ";" + (Get-Location).Path
$env:OMP_NUM_THREADS = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:MKL_NUM_THREADS = "1"
$env:CUDA_VISIBLE_DEVICES = ""
$env:AETHER_TORCH_DTYPE = "float32"
python -B -m benchmark.architecture_matrix build/recheck-source.json
python -B -m benchmark.paired_runtime prepare build/recheck-pairs
python -B -m benchmark.paired_runtime compare build/recheck-pairs --before build/decoder-optimization/portability --src src --rounds 12
python -B -m pytest -q -o addopts="" tests/unit/test_numpy_execution_storage.py tests/unit/test_decoder_output_ownership.py tests/unit/test_dispatch_roof.py tests/unit/test_execution_work.py tests/unit/test_speculative_torch_execution.py
```

The direct benchmark command does not set process affinity. To duplicate the
recorded CPU placement use `replay_head.py` and the detailed instructions
in the evidence package. The standard paired harness accepts two source
directories and never needs a precompiled trained checkpoint.

## Verification and remaining decisions

The [CI run on W](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/51251615777)
finished with 24 successful jobs. The macOS 3.10 and 3.11 jobs needed a retry
after GitHub reported unavailable hosted runners. The separate
[Security run](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/51251615761)
also passed. These jobs cover 26bf7b4. The later candidate was tested locally.

| Local verification | Passed | Skipped | Scope |
| --- | ---: | ---: | --- |
| Python 3.10, NumPy 1.26.4 and Torch CPU | 1,461 | 29 | Selected runtime, compiler, placement, artifact and integration suites. Skips require accelerator hardware. |
| Python 3.11 and NumPy 2.4.6 | 158 | 54 | Focused contracts in a separate environment without Torch. |
| Python 3.12 and NumPy 2.5.4 | 158 | 54 | Same focused selection without Torch. |
| Ownership, dispatch, attention and speculative execution | 126 | 0 | Overlaps the wider Python 3.10 selection. |

The NumPy path is the strongest candidate for a follow-up review. Keep the
cache fix separate from speed claims because independent writable rows have
a cost. Evaluate Torch rotation with trained weights, independent CPU
machines and accelerator traces before making a performance claim. Preserve
the original T4 evidence and record any new device run separately. Neither
timing instability nor missing hardware warrants weakening numerical gates.
