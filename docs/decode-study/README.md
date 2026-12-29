# CPU generation and memory study

This study compares the working tree on W with commit `3728cac5b22eb9225ee0d28388119ccf46c88bc4` and a separately built llama.cpp. The strongest generation evidence concerns **Pythia-70M on a two-thread Intel CPU**. All three trained checkpoints improved their median in the short revision test. The ranking against llama.cpp depends on the workload and the gap between requests. A separate [Native startup study](Native-startup.md) measures a later change to packaged library loading.

## Short requests

Each rate is eight generated tokens divided by median request duration in seconds. Each trial used a batch of one, 32 input IDs, eight greedy output IDs and FP32 computation. Both arms were resident in separate processes pinned to the same two logical processors. Four warmup rounds preceded 20 measured rounds. A seeded order and its reverse formed each pair of rounds. Gaps were outside the timers. The comparison includes prefill and generation, excluding model loading, IPC and tokenization.

| Checkpoint | Prior packed Torch | Current packed Torch | Change | Rounds with lower latency | Within-run spread of change |
|---|---:|---:|---:|---:|---:|
| Pythia-14M | 263.83 | 287.33 | +8.91% | 15/20 | −0.34% to +60.65% |
| Tiny-LLM | 479.94 | 508.87 | +6.03% | 10/20 | −0.84% to +16.10% |
| Pythia-70M | 68.29 | 76.94 | +12.68% | 17/20 | +9.24% to +16.48% |

The revision trial paused 250 ms before each request. The next table reports **two separate comparisons** against llama.cpp. Use numbers from the same schedule to compute a speed ratio.

| Checkpoint | Aether, no pause | llama.cpp, no pause | Aether, 250 ms pause | llama.cpp, 250 ms pause | Change with pause | Within-run spread of change with pause |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-14M | 357.63 | 229.03 | 293.79 | 326.93 | −10.14% | −18.65% to +2.39% |
| Tiny-LLM | 552.78 | 405.86 | 475.34 | 464.84 | +2.26% | −4.17% to +21.07% |
| Pythia-70M | 83.77 | 59.36 | 78.93 | 66.16 | +19.31% | +14.98% to +23.14% |

The no-pause trial alternated runtimes. A worker that just returned may still have active threads. Pool spin, CPU frequency, memory pressure and scheduling could all affect this setup. No hardware counters isolated the cause. The pause is a sensitivity test. Neither schedule represents a dedicated server under sustained load. The spread is the central 95% of 5,000 resamples of the ten adjacent order-balanced pairs with replacement. It only measures within-run variation. The two smaller models need additional independent sessions before treating their smaller gains as reliable. Tail latency also matters. Pythia-70M revision p95 rose from 147.24 to 152.86 ms despite the better median.

See [individual samples](evidence/requests.csv), [latency distributions](evidence/performance.csv), [paired resampling](evidence/paired-spread.csv), [identity receipts](evidence/provenance.csv) and [numerical gates](evidence/numerical.csv). The final schedules have a `final/` prefix. The other schedules preserve results before the last dispatch change. For example, earlier Pythia-14M revision medians were 295.78 for the candidate and 306.57 for the control.

## What changed

* **Lossless CPU packing.** [The native kernel](../../src/aether/kernels/native_cpu.py) uses F16C conversion and AVX2 integer checks to verify an exact widen back to FP32, including signed zero. It rejects nonfinite values and any mismatch. [Native vocabulary packing](../../src/aether/runtime/native_projection.py) reuses bounded scratch storage, retaining the NumPy implementation on unsupported layouts. The portable AEG and weight files are unchanged.
* **Biased projections.** [Packed Torch](../../src/aether/runtime/packed_decode.py) independently checks each weight and its actual bias against the installed linear operator on signed inputs in two shapes. Only matching pairs can enter the one-row FP32 kernel with the separate bias add. A matrix whose storage or arithmetic fails qualification stays on the reference path. Larger requests expand one matrix at a time into request-local FP32 scratch. The probes test the arithmetic implementation on a finite set of inputs. They cannot establish equality on every possible input. Packing stays opt-in, guarded by ISA, MKL, thread count, dtype, layout, ownership, inference and determinism checks.
* **Head-only execution.** When the vocabulary matrix alone was packed, [the block dispatcher](../../src/aether/runtime/torch_engine.py) still checked every block projection. With zero expansion workspace needed by the layers, it now binds the ordinary linear operation once per pass. Pythia-14M met this condition. No benchmark model name enters the runtime.
* **Rotary positions.** For single-position, non-interleaved CPU FP32 rotation with at least three layers, negate the first half of a private sine table once per position. Swap the two halves of the rotating prefix and retain separate products and an add. Preserve unrotated channels and distinct local/global tables. Existing overrides and other layouts retain the original path.
* **Greedy selection.** Large contiguous FP32 CPU rows use the indices from a row maximum. Small, strided and accelerator rows retain their earlier reductions. This helper also serves [state models](../../src/aether/runtime/torch_state_engine.py), hybrid decoders and [Torch seq2seq](../../src/aether/runtime/torch_transformer_engine.py). PyTorch documents first-index resolution for both [max](https://docs.pytorch.org/docs/2.9/generated/torch.max.html) and [argmax](https://docs.pytorch.org/docs/2.9/generated/torch.argmax.html). Tests check ties and nonfinite edge cases. Stochastic generation retains its sampling and stopping code.
* **Encoder-decoder reuse.** [Native T5](../../src/aether/runtime/seq2seq_engine.py) and Torch T5 consume the same allocation policy. During one generation, each admitted layer projects the unchanged encoder states to keys and values once. The cap is the smaller of 8 MiB and one encoder attention score matrix, rounded down to whole pairs. There is no reuse between prompts or for a single output token. Release the selected row's reference to the prior prefix logits before computing the next prefix. This still recomputes decoder self-attention.

### Ablations and limits

On one loaded Pythia-14M adapter, 40 randomized rounds per arm produced 331.01 tok/s with both earlier operations, 344.98 with the row reduction, 337.53 with the rotary change, 340.08 with both and 349.42 with both plus direct block binding. The [samples](evidence/head-dispatch.csv) include four excluded warmups per arm. This exploratory Python override test has wrapper overhead. Use the source-revision comparisons above for end-to-end conclusions.

The [T5 fixture](replay/seq2seq.py) used two warmup and 20 measured rounds per arm, alternating the bounded policy and zero cache slots. All generated sequences of 12 IDs matched their corresponding controls. These [timings](evidence/seq2seq.json) use deterministic synthetic weights. They provide no evidence about trained T5 response quality.

| Width / layers / prompt | Retained K/V | Native median ms, off → on | Torch median ms, off → on |
|---|---:|---:|---:|
| 32 / 2 / 32 | 16 KiB | 6.23 → 5.91 | 7.11 → 7.24 |
| 128 / 3 / 128 | 256 KiB | 44.80 → 39.54 | 23.30 → 21.96 |
| 256 / 4 / 256 | 1 MiB | 227.56 → 205.63 | 68.51 → 58.41 |

The smallest Torch fixture regressed by 0.13 ms. The memory bound limits additional residency and does not guarantee a latency reduction. More shape measurements are needed to choose a lower cutoff. The accelerated packed path is specific to eligible CPUs. There are no new accelerator speed measurements, and this study does not rerank Inductor, KVLM or vLLM.

## Longer requests in isolated workers

Each engine ran alone in a fresh process. The first block used a seeded order and the second reversed it. Each worker performed a first request, a warmup, 15 timed requests, 15 separate one-token requests and a separate step profile. Each block had its own PyTorch eager reference and logit captures. Each cell below shows the two block medians in order, in generated tokens per second, with 128 prompt IDs and 16 generated IDs. The final column compares the current candidate to llama.cpp using **all 30 request times** for each engine.

| Model | Old packed Torch | New packed Torch | llama.cpp | PyTorch eager | Pooled new / llama.cpp |
|---|---:|---:|---:|---:|---:|
| Pythia-14M | 120.95 / 156.79 | 333.28 / 297.80 | 301.50 / 298.23 | 186.72 / 55.47 | 316.32 / 299.85 |
| Tiny-LLM | 492.16 / 485.44 | 421.65 / 549.71 | 482.75 / 368.76 | 333.54 / 311.32 | 473.71 / 441.10 |
| Pythia-70M | 44.33 / 56.71 | 72.86 / 45.30 | 52.80 / 42.17 | 46.08 / 38.90 | 56.49 / 50.43 |

Tiny-LLM was slower than the old revision in the first block and faster in the second. Pooled speed fell 3.5% from 491.04 to 473.71 tok/s. Both versions used two packed matrices, the same workspace and the same number of expansion and native calls. The comparison does not isolate a causal regression. The unusually low Pythia-14M baseline also had unusually low resident memory. System pressure is a plausible contributor. Pythia-70M's second block recorded 149.57 ms per one-token request on current Aether versus 89.21 ms on llama.cpp. The first block recorded 46.81 versus 87.58 ms. A one-token request is a proxy for first-token latency. The separate step profile also shows a remaining weakness. Pythia-14M cached decode favored llama.cpp in both blocks, at 384.37 and 330.99 tok/s versus 320.09 and 313.42. Per-step instrumentation has overhead. Avoid projecting these numbers onto very long generations.

The first Pythia-70M process group ended during llama.cpp measurement. Its [partial records](evidence/long-interrupted.csv) remain unqualified. The two complete blocks use a fresh directory. See [block measurements](evidence/long-blocks.csv), [requests](evidence/long-requests.csv), [inputs](evidence/long-bindings.csv) and [parity](evidence/long-numerical.csv).

## Longer requests in paired workers

I repeated 128 input IDs and 16 outputs with two resident workers and the same 250 ms pause as the short test. Each comparison below used four warmups and 20 measured rounds. The first three numerical columns compare revisions. The next three come from separate trials against llama.cpp. All rates are generated tokens per second.

| Model | Prior | Current | Change | Current paired with llama.cpp | llama.cpp | Change vs llama.cpp |
|---|---:|---:|---:|---:|---:|---:|
| Pythia-14M | 291.79 | 299.03 | +2.48% | 278.22 | 278.53 | −0.11% |
| Tiny-LLM | 433.75 | 449.97 | +3.74% | 453.20 | 448.26 | +1.10% |
| Pythia-70M | 59.68 | 64.84 | +8.66% | 65.91 | 57.95 | +13.73% |

Pythia-70M finished sooner in 16/20 rounds against llama.cpp. Its resampled advantage ranged from 3.34% to 39.49%. The p95 latency favored llama.cpp at 438.97 ms versus 484.96 ms for Aether. Both smaller comparisons spanned zero, as did the Pythia-70M comparison against the previous revision. Tiny-LLM switched direction relative to the isolated revision experiment. Each plan needs testing under the intended service load.

See the longer [timings](evidence/long-pairs/performance.csv), [resampling](evidence/long-pairs/paired-spread.csv), [requests](evidence/long-pairs/requests.csv), [quality checks](evidence/long-pairs/numerical.csv) and [input identities](evidence/long-pairs/provenance.csv).

## Memory cost

These values come from the two longer isolated blocks. Working sets are the mean of two readings after timing. Peaks are the larger process peak through the load checkpoint. All units are MiB. Windows may trim a process's working set. Mapped pages, physical residency, live model storage, private commit and peak working set describe different things.

| Model | Old after timing | New after timing | llama.cpp after timing | Old load peak | New load peak |
|---|---:|---:|---:|---:|---:|
| Pythia-14M | 162.80 | 247.59 | 110.64 | 271.73 | 277.84 |
| Tiny-LLM | 247.99 | 247.42 | 89.95 | 277.14 | 273.93 |
| Pythia-70M | 399.51 | 350.49 | 257.51 | 536.73 | 494.52 |

On Pythia-70M exactly 24 additional biased matrices qualified. Total stored weight savings against FP32 increased from 98.25 to 134.25 MiB. This accounts for 36 MiB exactly and requires up to 4 MiB more FP32 prefill scratch. The working-set change cannot all be attributed to packing. In the earlier two-block study the corresponding loaded working sets were 390.7 and 349.7 MiB, with packed load peaks of 536.3 and 497.6 MiB. The ordinary Torch peak there was about 485 MiB. The packed load can temporarily need more memory. llama.cpp kept a lower measured working set on all three models.

| Model | Private commit before / after / llama.cpp, MiB | Adapter setup before / after / llama.cpp, seconds |
|---|---:|---:|
| Pythia-14M | 274.79 / 275.26 / 144.85 | 11.13 / 2.83 / 0.29 |
| Tiny-LLM | 307.46 / 307.80 / 117.35 | 2.79 / 2.91 / 0.05 |
| Pythia-70M | 467.48 / 464.87 / 150.86 | 7.02 / 8.96 / 0.32 |

These are means of two isolated workers per arm. Setup includes framework imports and adapter creation. Mapping and lazy loading can move costs to the first request. The Pythia-70M private commit difference was 2.61 MiB. The two observations cannot establish the cause of the longer setup. The follow-up [profiles](Native-startup.md) show substantial variability.

## Numerical checks

Each of the nine short final comparisons passed the existing numerical gate and matched all timed and warmup greedy IDs. The three revision comparisons reproduced all **72/72** stored FP32 arrays byte for byte across free-running, teacher-forced and full-prefix histories. The longer isolated comparison reproduced **288/288** additional arrays against the prior revision. Against original PyTorch the short packed Torch free and forced histories had maximum absolute error 0.005068, maximum KL 6.13e−8 and maximum absolute relative perplexity change below 0.0078%. The isolated longer histories reached maximum absolute error 0.020142, maximum KL 9.65e−8 and absolute relative perplexity change below 0.0073%. Small rounding differences remain. These fixed histories are probes and do not measure response usefulness or corpus perplexity.

The 128-input paired revision experiment matched another 144 stored arrays. In total **504/504 saved FP32 arrays** were byte-identical to the prior revision on the final short, isolated long and paired long runs. An [independent check](replay/verify_logits.py) loaded and compared all 22,278,144 values and recorded [array digests](evidence/logit-hashes.csv). This includes repeated histories. Comparisons against the source model use the numerical gate above.

The [extended replay](evidence/stress.csv) used 256 and 512 prompt IDs, plus 1,024 on Pythia or 1,008 on Tiny-LLM to leave room for its 16 outputs. Batch prompts used different rotations of the 32 IDs with 8 outputs each at batch 2, 4, 8 and 16. Both Torch modes matched 864/864 IDs apiece. Both Native modes matched 144/144 apiece in single-stream runs. Native multi-request generation is unsupported by this adapter, accounting for 24 explicit unsupported rows. All 18 packed versus ordinary long-prefix logit arrays matched byte for byte.

A separate [MiniLM encoder replay](evidence/minilm.json) compared the admitted all-MiniLM-L6-v2 artifact against the original local FP32 BERT checkpoint on four lengths from 32 through 512. Native and Torch passed all checks. The largest absolute difference across both engines was 2.87e−6 for hidden states and 1.66e−7 for pooler outputs, rounded up. The repeated admission IDs do not test sentence-retrieval quality.

The [CPU portability replay](evidence/families.csv) passed 36 diagnostic fixtures and 5,616 batched decoder IDs. DeepSeek MLA, MiniMax, VLM and Whisper remain unsupported in the registry. The archived diagnostic AEGs were compiled with a CUDA target tag and replayed on CPU. This checks loading and semantics on CPU only. It supplies no GPU execution evidence.

## Rejected experiments and reproducibility limits

The initial attempt to host both engines in one process encountered incompatible OpenMP runtimes. The replacement isolates them using subprocesses. A Windows sandbox initially denied pipe creation. These attempts supplied no performance observations. Exploratory alternatives using a second pool worker or a different reduction order were not promoted. The [earlier blocks](evidence/early-blocks.csv), [raw timings](evidence/early-requests.csv), [receipts](evidence/early-bindings.csv) and [numerical tests](evidence/early-numerical.csv) preserve the pre-final experiment, including losses for Native and ordinary Torch. All 48 workers passed the gate. The 432 matching array checks there concern an intermediate source snapshot. Earlier copied job headers are input provenance only. Use each worker's executor tree hash for the runtime identity.

The old Python runtime tree starts with `fa567501510d`, the intermediate isolated build with `d1838c4f323c`, the first resident build with `a33861e7a316` and the timed generation build with `391fbbb5a3e3`. The subsequent Native loader build starts with `7be4a9bbab13`. The receipts contain the full digests. The machine used an Intel Core i5-1334U, Windows x64, Python 3.10.11, Torch 2.9.1+cpu, Transformers 4.57.3 and NumPy 1.26.4. llama.cpp was b13741 at `96585a55b40f7262bffabb0093e13ed3de24f4e7`, with F32 GGUF weights and cache, zero GPU layers and flash attention disabled. All generation controls used identical integer prompts within a model and workload. The control did not use quantization or speculation. Other llama.cpp builds and configurations may differ.

## Family-wide CPU checks

The [registry comparison](evidence/family-comparison.csv) links each family to a named executor, its observed fast paths, output digest and each timing experiment. The 36 supported fixtures used short synthetic models on one logical processor with one Torch thread. They test dispatch and regression risk. They cannot establish performance against llama.cpp or behavior on a full checkpoint. Each decoder request generated eight IDs. For encoders the timed operation was encoding. The check compared the selected encoder observable against saved source values. For T5 it checked the source's first greedy ID and compared the complete generated sequence between revisions. The other generators checked all eight IDs against the source. Every observed output digest matched its counterpart across the revisions.

* In [isolated blocks](evidence/family-latency/comparison.csv), the candidate had a lower median in both blocks on eight fixtures, a higher median in both on ten, and a different winner in each block on eighteen. Model order was reversed for the second block.
* In [24 paired requests](evidence/family-pairs/comparison.csv), the candidate had a lower median on 25/36. In an independent [48-pair repeat](evidence/family-pairs-repeat/comparison.csv), it had a lower median on 23/36. Seventeen improved on both runs, fourteen switched direction and five were slower on both. Those five were OLMoE, GLM-4, ALBERT, T5 and Mamba-2. The unweighted median of the 36 per-fixture throughput changes was +1.70% then +0.47%. The rates of different tasks are never pooled. Qwen2 alone had a positive lower resampling bound in both experiments. No negative upper bound repeated. These are exploratory checks without multiple-comparison adjustment.
* The [untimed trace](evidence/dispatch.csv) counted 720 row maxima in 744 greedy calls across three requests per generator. Thirty families used the new reduction. T5 kept the existing reduction for its small vocabulary. Nineteen families used the signed rotation a total of 1,533 times. The diagnostic T5 prompt was too short to admit a cross-attention pair under its memory budget. The five encoders ran neither change. Small variations on these controls help show the uncertainty in all comparisons.

### Greedy selection ablation

GLM-4 declined by 5.89% then 2.46% in paired revision trials. The second resampled range included zero. The dispatch trace showed a row maximum on every generation step and no signed rotation. I then switched only the greedy reduction within a single loaded executor. Both arms used the same Python call boundary. GLM-4 measured +0.96% and +2.51% with the new reduction. Both ranges included zero. This does not explain the earlier losses. GLM-4 remains an open regression check. Its observed results do not justify a family-specific override.

I ran this check on all 31 generators. In [48 pairs](evidence/reduction/comparison.csv) the new path had a higher median throughput in 17. In [96 pairs](evidence/reduction-repeat/comparison.csv) it had a higher median in 12. T5 kept its short-row fallback. Phi-3 fell 5.59% in the first trial then rose 0.31% in the second. BLOOM fell 0.98% then 3.54%. The only negative resampling upper bounds were Phi-3 in the first run and BLOOM in the second. There was no repeated family-level evidence of a consistent advantage from the reduction alone. These fixtures spend little time selecting tokens.

An independent two-thread CPU microbenchmark measured a single 50,304-column row at 186.09 µs for argmax and 37.63 µs for row maximum, excluding the dispatcher. For 512 columns the order reversed at 3.80 and 5.02 µs. The [raw kernel samples](evidence/reduction-kernels.json) record 16 rounds of 12 calls each. This supports the direction of a vocabulary-size guard. The end-to-end evidence remains workload dependent.

## Placement and regression tests

The first full run surfaced 11 failed assertions in [the dispatch estimator tests](../../tests/unit/test_dispatch_roof.py). The tests subtracted the cost of one layer from three and divided by two. The two depths now run different algorithms. The new tests difference adjacent depths within each schedule, repeat each structural adjustment on both schedules and check a full 32-layer step on both. The portable schedule still predicts 37 operations per block plus 17 fixed. With one signed table and all layers using a single combined Q/K rotation, the measured CPU counts are 35 per block plus 20 fixed. One clone, slice and negation prepare the table. A roll replaces split, negation and concatenation in each block. At 32 layers these totals are 1,201 and 1,140 ATen calls. These counts include views, greedy selection and token handoff. They are not GPU launch counts.

The placement profile still targets the portable schedule. The [backend sharding decision](../../src/aether/backends/torch_backend.py) is made before creating a non-CPU executor. It would be incorrect to apply the CPU discount to a multi-GPU placement. The tests use the existing custom rotation hook to run the portable rotation on CPU. No production code detects the test environment.

The two non-overlapping pytest groups completed with 2,281 passed and 41 skipped, then 4,075 passed and 40 skipped after correcting the trace comparison. The latter group initially had 4,054 passes, 11 failures and 40 skips. The new schedule tests added ten cases. A focused run covering dispatch and placement passed 166 tests. Four process tests skipped for Windows IPC permissions passed separately. The opt-in public compile, load, and runtime audit passed separately, including its comparison with compiler fusion disabled. Combining these disjoint outcomes gives **6,361 passed, 76 skipped, zero remaining failures**. Skips include network and dataset requirements, unavailable accelerator hardware, optional packages, and two synthetic fixtures missing runnable weights. An earlier timing assertion also failed narrowly in a focused run and passed on repeat and in the full group. Original failed runs are retained in the local evidence archive.

See [reproduction instructions](Reproduction.md) for both partitions, dependency choices and the benchmark controls.
