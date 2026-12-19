# Aether Runtime implementation status

## CPU projections, position limits and benchmark reporting

Dense CPU decode uses the same encoded projection path as prefill. The
[native CPU validation](docs/mission-native-q.md) covers cached INT8 queries
and FP32 buffer ownership. Torch placement uses the learned table height
before sharding. Both Torch executors check bounds before lookup and both
hybrid executors check a whole chunk before changing their cache. The
[benchmark report](benchmark/suite/README.md) identifies comparisons across
different hardware classes, generation lengths and precision settings.
The CPU tests exercise sharding with two logical CPU devices. Physical
multi-GPU verification remains open.

At [`4983c3c`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50383117264)
the full Linux CPU job passed 5,614 tests with 51 skips and 45,352 of 57,500
lines covered (78.873%). The dense and Mamba jobs compared actual execution
with original Hugging Face outputs. A separate [Qwen3-0.6B integration run](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50383306768)
compiled an FP32 artifact with numerical admission and generated through the
public CLI. The [Linux benchmark smoke job](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50383316447)
generated 128 tokens. These results describe the named jobs at this revision.
They do not establish accelerator parity or a general speedup.

Core installation requires `tokenizers>=0.19.0,<1`. The 1.0.0 release lacked
the tokenizer methods the loader uses to verify added tokens and vocabulary
IDs. The [security workflow](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50383117129)
enforces the dependency audit and high-severity Bandit checks. Its report
also records medium-severity findings for separate review.

## Earlier validation through 2026-10-25

The [dense FP32 loader follow-up](docs/mission-dense-load.md) reuses private
payloads while keeping existing decoder callers independent. All 17 ownership
checks and 552 related tests pass. A controlled 27M source comparison uses the
same certified artifact and checked-hash bytecode caches for both readers:
observed RSS load delta decreases by **10,244,096 bytes** and sampled load-phase
peak RSS by **6,393,856 bytes**. Logical weight/KV size and CPU saved logits are
unchanged. Load time is effectively flat; an earlier apparent **14.79%** gain
was confounded by source-cache state and is not claimed. All four decode
medians are lower in the final run, with 27M changes **-3.11%/-0.80%**. General
generation timing non-regression remains open.

[All 24 CI jobs at `d277e3d`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/40121721368)
pass; security passes separately. The complete hosted suite returns **5,560
passed, 51 skipped, zero failures**, with **78.812777439%** line coverage. This
is three covered lines below the initial dense baseline and fifteen below an
intermediate run on the same production source tree; the variation is retained
and unexplained. Actual tiny/27M CPU, Torch CPU and ONNX CPU source checks,
cached continuation, SDK/streaming and CLI pass. All 14 current Mamba-2 and
nine current Mamba-1 controls also pass. The complete local run returns
**5,564 passed, 43 skipped, three failures** (two existing MCP HTTP cases and
unchanged RAM admission), with **78.831926190%** covered lines. The isolated
RAM check remains blocked before allocation; no guard or test was relaxed.
The linked report retains raw data, losses, all 22 dispositions and hardware
tiers. Packed execution, mapped inference weights and trained-model quality
are not established by this change.

A [Mamba-2 clamp-dispatch follow-up](docs/mission-mamba2-source-parameters.md#clamp-dispatch-profiling-follow-up)
targets measured NumPy wrapper overhead while preserving the correct source
bounds. All 151 focused controls pass; all 14 same-artifact A/B contracts retain
exact logits, prefix state/history and continuation logits. Local bounded
traced peaks decrease by **168/336 bytes** for short/long prompts. Local timing
is mixed with broad spreads; no general speed claim is assigned. The complete
local run returned **5,542 passed, 42 skipped, three failures**: two existing
MCP HTTP cases and RAM admission before audit-worker execution. That worker
check passed separately without relaxing its guard. Coverage rose to
**78.8267038%**; module Ruff/mypy diagnostics are unchanged. Hosted validation
against the already-correct bounded runtime passed all 23
[CI jobs at `621e84b`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/40083133823),
with security passing separately. The complete hosted run returned **5,536
passed, 51 skipped, zero failures**, with **78.8145182%** line coverage.
All 14 Mamba-2 and nine Mamba-1 contracts passed original-HF admission and
actual API/CLI checks. Every Mamba-2 saved logit array is byte-identical to the
correct baseline. Bounded-case decode medians improved in **11/14** rows,
with observed changes **-1.24% to +6.25%**; full spreads and control losses are
retained. Broader timing non-regression and peak-RSS validation remain open.

The [Mamba-2 source-parameter correction](docs/mission-mamba2-source-parameters.md)
preserves declared convolution activation and time-step bounds through the
authenticated AEG header and actual CPU/Torch execution. The final regression
fails 18 cases on the retained old source; corrected validation passes 70 cases
and 151 broader controls. Six actual old/new compiler/reader jobs preserve
default logits and refuse unsupported new semantics in the older reader. The
complete local run returned **5,543 passed, 42 skipped, two existing MCP HTTP
failures**. Coverage was **78.7674095%**, slightly below the prior local run;
local non-reduction remains open. Local default generation medians were
**0.17% and 2.13% longer** with overlapping spreads; traced allocation peaks
were unchanged. [Hosted CI at `5c14973`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/40076617018)
passed all 23 jobs, and security passed separately. Its complete run returned
**5,536 passed, 51 skipped, zero failures**, with **78.8144150%** line coverage.
All 14 Mamba-2 contracts and nine Mamba-1 controls passed original-HF admission,
actual CPU/Torch CPU, public API/streaming and CLI checks. ReLU contracts
recovered **16/16 greedy IDs per executor**; logical weight/state/history bytes
are unchanged. The six bounded-SiLU contracts decoded **2.30–6.20% slower**
while executing the formerly omitted clamp; timing non-regression remains open.
The linked record retains every spread, losses, all 22 pass dispositions and
hardware tiers; no trained-model or accelerator promotion is implied.

The Mamba-2 activation profiling follow-up replaces masked piecewise sigmoid
evaluation with the equivalent stable log-sigmoid identity. A randomized
interleaved local comparison favored it; all 112 focused checks pass with no
new module lint/type diagnostics. Its complete local run returned **5,470
passed, 42 skipped, five failures**: the two existing HTTP cases, RAM admission
and two small exact-equality differences in unchanged Torch paths. The latter
three passed separately, without relaxing tests; their full-run failures remain
recorded. Local coverage was **78.7886185%**; local non-reduction remains open.
[Hosted CI at `bd3db30`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/40071277073)
passed all 23 jobs, and security passed separately. Its complete run returned
**5,466 passed, 51 skipped, zero failures**, with **78.7921054%** line coverage,
matching the recorded epsilon hosted run. On that same Xeon worker, six tiny
Mamba-2 contracts passed original-HF/CPU/Torch CPU admission and API/CLI checks;
decode medians increased **4.36–12.63%** and first-output medians decreased
**1.10–9.60%** against the pre-fix runtime. Logical weights/caches are unchanged;
local traced allocation medians also decreased, without a peak-RSS claim. See the
[profile, raw series and limits](docs/mission-mamba2-stability.md#profiling-follow-up-stable-log-sigmoid).

The [Mamba-2 finite-input correction](docs/mission-mamba2-stability.md) removes
CPU SiLU/softplus clipping that changed valid source equations. Five final
regressions fail on the exact prior runtime; focused validation passes 112
cases, including original-HF and independent matrix controls. The complete
local run returned **5,473 passed, 42 skipped, two existing MCP HTTP failures**,
with **78.8040446%** line coverage. All 14 new cases passed; the local suite
remains red. A strict local subprocess comparison was refused for live RAM,
so no speed or resident-memory improvement is assigned to that attempt.
[Hosted CI at `5dbe26d`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/39903522524)
passed all 23 jobs; security passed separately. Its complete suite returned
**5,466 passed, 51 skipped, zero failures**. All six Mamba-2 contracts and nine
Mamba-1 controls passed original-HF/CPU/Torch CPU admission and actual API/CLI
checks. The three stress contracts recovered **16/16 greedy IDs per executor**
from **2–4/16**. Logical weight/cache bytes remain unchanged. Decode medians
were **0.29–5.61% lower**; reducing stable-activation overhead remains active
work. Hosted coverage was **78.7848675%**, slightly below the previous hosted
run despite more covered Mamba-2 lines. The linked record retains losses,
spreads and the open coverage criterion.

The [normalization-epsilon correction](docs/mission-normalization-epsilon.md)
preserves explicit zero in the shared loader. Its final regression failed 12
cases against the unchanged prior runtime; focused validation now passes 102
cases with two optional DirectML skips, including actual Llama CPU/Torch/ONNX
and Mamba-2 CPU/Torch comparisons against original HF. The first strict local
benchmark refused a Torch worker for insufficient live RAM; no benchmark
success or memory improvement is inferred from the focused checks. Its complete
local run returned **5459 passed, 42 skipped, two existing MCP HTTP failures**;
all 31 new cases passed and line coverage rose to **78.7816445%**. The local
suite remains red. [Hosted CI at `51c0394`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/39874203000)
passed all 23 jobs; security passed separately. Its complete CPU suite returned
**5452 passed, 51 skipped, zero failures**, with **78.7921054%** line coverage.
Three Mamba-2 source contracts and all nine Mamba-1 controls passed original-HF,
CPU/Torch CPU, public API/streaming and CLI checks. The zero-epsilon correction
improves numerical fidelity with unchanged logical weight/cache bytes; observed
tiny-model decode medians were slightly lower and first-output latency higher.
The linked report retains raw
spreads and limits; broader mission work remains open.

The previous measured [CI at `ad77e08`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/39747608124)
passed all 23 jobs and security passed separately. Nine untrained FP32 Mamba-1
contracts passed original-HF/CPU/Torch CPU admission, public generation/streaming
and CLI checks; both Mamba-2 controls passed too. The complete hosted suite
returned **5421 passed, 51 skipped, zero failures**, with **78.7439192%** line
coverage. The complete local run returned **5427 passed, 42 skipped, three
failures** (RAM admission and two HTTP-framing cases), with **78.7264834%** line
coverage. [Measurements, losses and limits](docs/mission-mamba1-fidelity.md) retain
all runs. These synthetic checks do not promote trained-family or accelerator
grades; full-package style/type checks remain advisory.

Supported CPU AEG compilation, integrity verification, reload and generation have
executed on an Intel Core i5-1334U running Windows. The last complete green
local run at `edc7d8f` passed **5,320 tests with 42 skips**, with Torch and
Transformers installed; line coverage was **78.7295039%**. A separate explicit
pass-audit integration run passed one case; it is not included in that full-run
count. The [convolution correction report](docs/mission-mamba-convolution.md)
records measured memory/numerical results and mixed timing observations.
[CI at that exact revision](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/39437929183)
passed all 22 jobs. Hosted core tests do not generally install Torch/HF, and
repository-wide style/type checks remain advisory. The two formerly failing
local MCP HTTP cases passed without a product change; this does not establish
an environment fix. Mamba-2's distinct learned normalization and output bias
now have independent matrix and real CPU/Torch CPU regressions; its new strict
original-HF CI comparison passed on two untrained FP32 source fixtures, including
both public CPU backends and the CLI. All 23
[CI jobs at `1c6b718`](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/39546525959)
passed. The complete local run returned 5,330 passed, 42 skipped and three
failures (the two local MCP HTTP cases and an unchanged timing guard); a focused
followup passed the timing guard but retained the HTTP failures. Raw local line
coverage was 78.6650129%, so full-local-green and the coverage criterion remain
open. See
[scope and execution evidence](docs/mission-mamba2-normalization.md).
The expanded hosted Linux job at `2bb08d2` subsequently passed the complete
suite with Torch, Transformers, server/format extras and CPU ONNX Runtime:
**5,324 passed, 51 skipped, zero failures**, with **78.6772413%** line coverage.
[All 23 CI jobs passed](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/39554606771).
That job now enforces a measured 78.6% line-coverage floor; differing platform
and optional-dependency skips remain explicit in the linked record.
These are functional checks, not production or
throughput certification. Exact environment, evidence, known failures and the
22-pass matrix are in [the validation record](docs/mission-validation.md).

| Area | Current evidence and remaining work |
|---|---|
| Portable AEG | Compile/save/load/generate and graph/manifest integrity checks execute on CPU. Compatibility depends on model operators and the selected backend contract. |
| Engine execution | CPU and Torch own handwritten forward passes. Graph fusion alone does not change their schedules; see [the architecture note](docs/mission-architecture-note.md). |
| Precision | Stored tensors can be transformed. The dense loader reconstructs FP32 projections; mmap and small artifact size do not prove quantized execution or low resident weight memory. |
| Passes 1–22 | Only P3 remains enabled by default; other passes require explicit selection. The [policy report](docs/mission-default-policy.md) records all 22 dispositions, actual consumers and unresolved checks. Full benefit, composition, idempotency and functional verification remain in progress. |
| Compiler failure admission | Reported optimizer failures now reject compilation before targeting or destination mutation. Original failure details survive; existing artifacts and diagnostic pipeline reports are preserved. This is separate from mandatory numerical quality gating. |
| Legacy tree speculation | Fabricated candidates removed; unsupported drafting fails closed. Manual verification requires target evidence. [Migration and tests](docs/legacy-speculation.md). |
| Executable speculation | Explicit draft/target execution and cache tests pass. Medusa/self-speculation require separate review; no blanket distribution or acceleration guarantee is claimed. |
| Quality gate | Default compilation measures original FP32 HF against actual CPU and Torch CPU AEG execution before publication. Loader/backend/cache admission requires bound evidence; diagnostics waive absence only. Real tiny public API/CLI execution passed. ONNX/accelerator checks, trained-model/corpus quality, transformed references and runtime adaptation remain unfinished; see [scope and costs](docs/mission-numerical-admission.md). |
| Model families | [The graded family registry](SUPPORTED_MODELS.md) distinguishes parity checks, execution-only coverage, known divergence and refused families. Nine untrained Mamba-1 contracts pass original-HF/CPU/Torch CPU, API and CLI checks; its trained-family grade remains unchanged. See [measurements](docs/mission-mamba1-fidelity.md). Trained Mamba/Mamba-2, RWKV-7 and Jamba still need broader validation/correction. |
| KV and batching | Real storage and runtime tests exist. Bounded memory, eviction, copy-on-write and long-running serving require per-path measurement; a pool implementation alone does not prove end-to-end behavior. |
| Hardware | [The maintained matrix](hardware_validation_matrix.json) separates recorded execution, compilation checks and incomplete integration. Historical Intel UHD DirectML evidence is scoped and dated; other accelerator paths need their own execution records. |
| Static checks | Critical Ruff passes at baseline. Full Ruff and full-package mypy fail (5,341 source lint findings and 1,796 type errors with the recorded tools). Narrow passing checks do not clear those errors. |
| Performance | Tiny/MoE synthetic default-policy A/Bs restored native decode dispatch with higher observed decode medians and exact A/B logits/tokens. TTFT results were mixed; no general latency or resident-memory improvement is certified. Trained/larger-model measurements remain open. |

To contribute execution evidence, use `aether hardware detect --json` followed by
`aether hardware validate TARGET --execute --json` with the matching backend
installed. Report actual placement and numerical parity; detection, emulation,
compile-only checks and production validation are different claims.

The previous September status report's blanket completion, expected speedup and
algorithm guarantees have been superseded by this evidence-based record. Its
history remains in Git.
