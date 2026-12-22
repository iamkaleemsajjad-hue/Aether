# CPU projection storage and inference on a memory-constrained laptop

21 December 2026 · working copy on W · base `11545d105653d04fe2cbf93ed8be3dd0532b1a06`

## Interpretation

The clearest improvement is removal of duplicate CPU weights. Private committed memory fell across the three tested models. The warm timings depend heavily on what else was happening on the laptop. Do not treat the trial-to-trial differences as a change in model quality or a universal speed ranking. Inductor compiled the decode forward pass only. The first Qwen3 Inductor run followed the two smaller Aether repeats, not the first block of manual and Transformers workers. Trial letters identify each engine's own process order. Large time gaps between runs preclude a controlled speedup claim.

The before Qwen3 worker reported a 1,585-second loading interval, far beyond the completed controls. The system also stopped responding to the session during this interval. The underlying reason is unknown. The load value is retained but excluded from any inference about load speed. The second Qwen3 Transformers process also spanned a long interruption and timed out before it could complete its correctness checks. Its partial samples are retained and ineligible for ranking. The three timed calls in the pre-change Qwen3 Aether worker followed a warmup, took 6.47 to 17.35 seconds, and incurred 4,045,155 process page faults. Even the warm median should be treated as a memory-pressure observation. There is no second run of that high-memory control. The Qwen3 Inductor worker also incurred 5,255,860 page faults across three measured requests. That result describes a memory-constrained execution, under memory pressure.

## Where the runtime gained and lost

* SmolLM2 had a small warm-rate gain in trial A and a small loss in trial B against the previous runtime. These movements were smaller than the spread of the edited worker's three samples in each trial. The first one-token proxy got worse in A. Both edited workers matched the reference IDs. Both recorded higher rates than manual PyTorch and Transformers. The first Inductor result was within the edited runtime's timing spread.
* GPT-Neo's largest verified memory saving came from avoiding separate execution-layout feed-forward copies as well as the packed QKV copy. Aether was behind compiled decode in trial A and ahead in trial B. The edited runtime's own rate changed from 2.27 to 6.52 tokens/s between those processes, so the reversal does not establish which runtime is generally faster. Inclusive projection ranges were far larger than the activation range on this CPU. The comparison does not isolate the speed of a particular compiler pass.
* Qwen3's 151,936-way output projection and transformer matrices dominated the instrumented request. Removing duplicate matrices did not make Aether beat manual PyTorch in either trial. Transformers was faster in the completed comparison. The smaller Inductor rate coincided with a high process page-fault count. There is no evidence of a general Inductor limitation.
* The two larger models had nearly unchanged process peak RSS between Aether builds in trial A. The lower private commitment and the direct measurements of retained weights are distinct from peak physical residency. There was no Qwen3 or SmolLM2 first-token improvement in the first comparison.

## Matched short requests

Warm generated tokens per second. Each value is eight divided by the median duration in seconds. Before denotes the uncommitted runtime at the start of the CPU investigation. After includes shared storage, guarded projection selection and uniform position views. Both use the same Torch AEG executor on CPU. The native NumPy executor has a separate execution path.

| Model | Trial | Before | After | PyTorch manual | Transformers | Inductor decode |
| --- | --- | --- | --- | --- | --- | --- |
| SmolLM2 135M | A | 4.06 | 4.17 | 3.31 | 3.68 | 4.12 |
| SmolLM2 135M | B | 11.27 | 10.81 | 8.39 | 9.26 | 6.50 |
| GPT-Neo 350M | A | 2.25 | 2.27 | 1.85 | 1.80 | 4.32 |
| GPT-Neo 350M | B | 2.58 | 6.52 | 1.10 | 1.47 | 1.58 |
| Qwen3 0.6B | A | 0.66 | 1.06 | 1.09 | 1.28 | 0.31 |
| Qwen3 0.6B | B | Unmeasured | 1.15 | 1.83 | Unqualified | Unmeasured |

| Model | Trial | Throughput Δ | One-token latency Δ | Before MiB | After MiB | Private Δ | First faults before | First faults after |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2 135M | A | +2.9% | +12.0% | 1,059.75 | 740.75 | -30.1% | 127,254 | 2,833 |
| SmolLM2 135M | B | -4.1% | -1.1% | 1,059.75 | 740.21 | -30.2% | 2,637 | 2,395 |
| GPT-Neo 350M | A | +0.8% | -4.2% | 3,509.09 | 1,585.98 | -54.8% | 1,180,239 | 586,146 |
| GPT-Neo 350M | B | +153.1% | -80.6% | 3,509.68 | 1,585.54 | -54.8% | 724,754 | 245,796 |
| Qwen3 0.6B | A | +59.9% | +6.2% | 4,302.55 | 2,506.05 | -41.8% | 3,662,385 | 1,347,905 |

The private and first-fault pair table includes only trial letters with both builds measured. For Qwen3 the second optimized run has no matching second pre-change worker. Absolute values for that run remain in the detailed table.

The one-token column is a wall-clock proxy from separate one-token requests. It is sensitive to prefill and sampling. It does not measure streaming delivery. Negative latency and memory changes are favorable. A decrease in private memory does not imply the same reduction in RSS. The memory comparison here uses private committed process bytes immediately after load.

## All samples and process memory

| Model | Trial | Executor | Load s | First 8 s | 1 ID ms | Warm ms | Min ms | Max ms | Private load | Private warm | RSS warm | Peak RSS | Faults |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2 135M | A | Before | 23.74 | 3.98 | 579.55 | 1,971.18 | 1,941.17 | 2,000.82 | 1,059.75 | 1,054.59 | 543.21 | 743.32 | 7,734 |
| SmolLM2 135M | A | After | 10.40 | 3.23 | 649.01 | 1,916.52 | 1,592.05 | 2,688.43 | 740.75 | 744.76 | 562.49 | 697.16 | 1,592 |
| SmolLM2 135M | A | PyTorch manual | 56.07 | 3.36 | 682.95 | 2,417.73 | 2,082.83 | 3,411.67 | 958.66 | 947.43 | 535.70 | 583.47 | 9,580 |
| SmolLM2 135M | A | Transformers | 53.90 | 2.25 | 561.49 | 2,175.42 | 2,030.12 | 2,520.11 | 958.82 | 946.95 | 539.34 | 825.23 | 9,176 |
| SmolLM2 135M | A | Inductor decode | 53.86 | 85.05 | 637.74 | 1,940.02 | 1,575.64 | 2,114.67 | 976.86 | 1,076.69 | 547.23 | 775.80 | 5,419 |
| SmolLM2 135M | B | Before | 4.62 | 1.25 | 244.05 | 709.96 | 637.56 | 744.36 | 1,059.75 | 1,055.09 | 997.77 | 1,001.02 | 3,001 |
| SmolLM2 135M | B | After | 4.46 | 1.22 | 241.37 | 740.26 | 622.93 | 830.63 | 740.21 | 744.66 | 679.04 | 730.12 | 1,698 |
| SmolLM2 135M | B | PyTorch manual | 12.39 | 0.84 | 210.52 | 953.52 | 775.19 | 1,085.91 | 958.77 | 946.84 | 796.78 | 1,115.01 | 3,651 |
| SmolLM2 135M | B | Transformers | 10.04 | 0.88 | 201.91 | 863.77 | 820.74 | 921.43 | 959.25 | 947.58 | 862.91 | 1,115.42 | 3,973 |
| SmolLM2 135M | B | Inductor decode | 16.38 | 122.43 | 374.31 | 1,230.95 | 1,197.20 | 1,266.73 | 977.89 | 1,078.88 | 544.96 | 1,115.68 | 3,405 |
| GPT-Neo 350M | A | Before | 40.66 | 51.29 | 1,323.89 | 3,555.12 | 3,330.39 | 3,692.14 | 3,509.09 | 3,522.38 | 1,370.66 | 1,371.66 | 25,754 |
| GPT-Neo 350M | A | After | 29.52 | 8.12 | 1,268.77 | 3,525.19 | 3,387.95 | 3,870.59 | 1,585.98 | 1,618.03 | 1,370.38 | 1,374.61 | 223,773 |
| GPT-Neo 350M | A | PyTorch manual | 40.39 | 11.86 | 1,634.33 | 4,314.73 | 4,057.12 | 4,561.19 | 2,005.80 | 2,044.07 | 1,380.15 | 1,381.90 | 56,221 |
| GPT-Neo 350M | A | Transformers | 49.55 | 27.96 | 1,781.81 | 4,436.87 | 4,409.67 | 4,960.94 | 2,005.48 | 2,044.44 | 1,383.00 | 1,385.00 | 62,729 |
| GPT-Neo 350M | A | Inductor decode | 49.96 | 98.89 | 534.87 | 1,852.66 | 1,733.21 | 2,178.94 | 2,023.85 | 2,158.05 | 1,388.49 | 1,389.93 | 12,214 |
| GPT-Neo 350M | B | Before | 30.14 | 8.82 | 1,905.86 | 3,102.89 | 2,526.79 | 3,600.42 | 3,509.68 | 3,522.97 | 1,370.91 | 1,448.80 | 21,974 |
| GPT-Neo 350M | B | After | 15.08 | 2.83 | 369.14 | 1,226.18 | 1,221.81 | 1,272.38 | 1,585.54 | 1,617.70 | 1,392.18 | 1,395.72 | 2,755 |
| GPT-Neo 350M | B | PyTorch manual | 95.13 | 57.47 | 2,382.56 | 7,259.88 | 5,522.88 | 7,516.27 | 2,005.78 | 2,043.69 | 1,378.98 | 1,381.32 | 61,234 |
| GPT-Neo 350M | B | Transformers | 67.87 | 89.39 | 1,585.22 | 5,425.13 | 3,893.46 | 5,781.77 | 2,005.27 | 2,044.19 | 1,370.87 | 1,385.02 | 62,064 |
| GPT-Neo 350M | B | Inductor decode | 34.67 | 117.58 | 2,240.81 | 5,055.64 | 4,799.47 | 5,661.34 | 2,024.32 | 2,154.06 | 1,384.95 | 1,388.73 | 52,286 |
| Qwen3 0.6B | A | Before | 1,585.39 | 91.39 | 2,491.51 | 12,122.12 | 6,466.09 | 17,346.98 | 4,302.55 | 4,329.23 | 2,291.66 | 2,300.28 | 4,045,155 |
| Qwen3 0.6B | A | After | 44.68 | 17.89 | 2,645.95 | 7,582.37 | 5,641.04 | 7,653.49 | 2,506.05 | 2,532.75 | 1,498.55 | 2,301.38 | 949,062 |
| Qwen3 0.6B | A | PyTorch manual | 68.45 | 23.66 | 3,773.84 | 7,337.39 | 7,253.30 | 8,841.12 | 2,919.11 | 2,930.72 | 2,292.36 | 2,304.14 | 718,523 |
| Qwen3 0.6B | A | Transformers | 76.51 | 51.87 | 2,411.32 | 6,247.26 | 6,169.79 | 8,827.94 | 2,918.67 | 2,930.21 | 2,297.41 | 2,306.08 | 627,461 |
| Qwen3 0.6B | A | Inductor decode | 40.83 | 106.95 | 3,439.36 | 25,695.35 | 18,612.71 | 32,691.24 | 2,937.43 | 3,061.04 | 2,296.98 | 2,313.05 | 5,255,860 |
| Qwen3 0.6B | B | After | 43.85 | 50.02 | 2,636.09 | 6,962.32 | 5,850.49 | 7,823.07 | 2,506.36 | 2,534.18 | 2,294.66 | 2,301.25 | 535,217 |
| Qwen3 0.6B | B | PyTorch manual | 157.53 | 168.73 | 812.24 | 4,364.93 | 4,198.94 | 5,648.40 | 2,918.99 | 2,930.64 | 2,293.79 | 2,305.88 | 510,732 |
| Qwen3 0.6B | B | Transformers (timeout) | 14,884.40 | 15.32 | – | 9,012.71 | 5,082.79 | 97,422.34 | 2,918.38 | 2,930.38 | 2,296.66 | 2,307.35 | 4,880,653 |

Memory columns are in MiB. Peak RSS is the process high-water mark through the last timed call, including initialization. Private bytes account for committed memory even when pages are absent from the working set. Faults are Windows process counters across three warm calls. These totals include soft faults and cannot establish disk reads. Trials ran sequentially. Trial B included long gaps between Aether and framework workers. Cold timing starts after model load and includes first-use work. The three warm calls follow one cold and one extra warmup. No outliers were removed. See the raw call records for the complete sequence.

## Numerical checks

| Model | Trial | Greedy IDs | Identical to before¹ | Max abs | MAE | Max KL | Min cosine | PPL Δ | Final cache max abs |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2 135M | A | True | True | 2.289e-05 | 3.745e-06 | 7.549e-12 | 1.0000000000 | -1.84e-06 | 2.575e-05 |
| SmolLM2 135M | B | True | True | 2.289e-05 | 3.745e-06 | 7.549e-12 | 1.0000000000 | -1.84e-06 | 2.575e-05 |
| GPT-Neo 350M | A | True | True | 8.583e-05 | 9.905e-06 | 4.935e-11 | 1.0000000000 | -6.54e-07 | 5.722e-05 |
| GPT-Neo 350M | B | True | True | 8.583e-05 | 9.905e-06 | 4.935e-11 | 1.0000000000 | -6.54e-07 | 5.722e-05 |
| Qwen3 0.6B | A | True | True | 1.955e-05 | 2.259e-06 | 1.367e-11 | 1.0000000000 | -8.53e-07 | 1.264e-05 |
| Qwen3 0.6B | B | True | True | 1.955e-05 | 2.259e-06 | 1.367e-11 | 1.0000000000 | -8.53e-07 | 1.264e-05 |

¹ Exact equality compares all eight full-vocabulary, teacher-forced FP32 vectors between each edited run and the first pre-change Aether worker. Other logit metrics compare the new executor with the first Transformers reference at the same histories. All eight generated IDs on every full call and the first ID on every one-token call must match the reference. Final cache error compares cached versus recomputed logits on the eighth teacher position. The existing gate requires identical teacher top choices, max KL ≤ 0.01, minimum cosine ≥ 0.999, absolute relative PPL drift ≤ 1% and MAE ≤ 0.1. Only short trained-model probes were run. No inference about unrestricted generation or the earlier T4 long-context failure follows.

## Isolating the memory cost

| Model | Separate MiB before | Separate MiB after | Private before | Private after | Matmuls ms | Vocab ms | Request ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| SmolLM2 135M | 265.78 | 0.00 | 1,057.15 | 739.39 | 463.44 | 82.61 | 752.51 |
| GPT-Neo 350M | 1,056.00 | 0.00 | 3,507.84 | 1,584.55 | 2,005.24 | 361.84 | 2,724.03 |
| Qwen3 0.6B | 1,120.00 | 0.00 | 4,300.93 | 2,503.75 | 2,424.08 | 1,172.44 | 4,029.00 |

This separate storage-only ablation inspects the actual CPU buffers with NumPy shares_memory before and after promotion. It counts QKV, gate/up and standalone gate and down projection payloads that do not share their host arrays. Private bytes include other allocations. The last three columns are inclusive wall ranges from one separately instrumented pre-change request. They include dispatch and any OS delays. They are neither GPU measurements nor isolated kernel timings.

The measurements concern the Torch CPU executor with native kernel preparation disabled. Portable layout preparation can perform one group-sized temporary concatenation for encoded or nonadjacent weights. The benefit on those input formats, GPU upload cost and total accelerator memory still need end-to-end measurement.

The old loader owned separate FP32 matrices. The portable executor packed them into additional contiguous tensors while the CPU host held the originals. GPT-Neo also paid for contiguous transposes of two rectangular feed-forward matrices in each block. The new loader reads adjacent dense FP32 payloads into disjoint views. For eligible decoded groups it arranges those views one group at a time. Rectangular Conv1D weights preserve their logical shape while the execution transpose becomes contiguous. CPU FP32 accepts a group only when it covers a common writable allocation in order. Other cases use the existing copying path. This uses [PyTorch's shared NumPy storage contract](https://docs.pytorch.org/docs/stable/generated/torch.from_numpy.html).

## Projection selection

| Rows | Candidate | Bit-exact cases | Time / reference |
| --- | --- | --- | --- |
| 1 | padded_rows | 0/15 | 3.13 |
| 1 | transposed | 15/15 | 1.06 |
| 1 | addmm | 15/15 | 1.05 |
| 32 | padded_rows | 12/12 | 1.10 |
| 32 | transposed | 0/12 | 0.91 |
| 32 | addmm | 12/12 | 1.07 |

Nine randomized timing rounds on first-layer matrices and embedding projections used seeded random FP32 activations. Multirow tests omit the vocabulary head. The time ratio is the median of per-shape median ratios. Only the projection operator was timed. CPU FP32 excludes padding and multirow transposition before timing or cache reuse. Version 3 invalidates older strategy records. Uniform position spans take read-only views. Ragged batches gather per-row positions. The CPU screen does not modify accelerator eligibility. A separate grouped-attention experiment failed bitwise comparisons and was kept out of the runtime.

## BF16 conversion experiment

A separate conversion test expanded a 6,144 x 1,024 BF16 payload using synthetic bit patterns. In two independent processes per method, the previous cast and shift used an additional 48.03 MiB at peak working set. Shifting in the private widened array used 24.03 MiB. Median conversion times in milliseconds over 12 repetitions were 69.42 and 62.34 before, and 45.83 and 37.44 after. This tests conversion only. The FP32 generation results above predate this separate change and do not exercise it. The same allocation rule is used for BF16 decoding in AEG, GGUF and the MLX loader. See [NumPy left shift](https://numpy.org/doc/1.26/reference/generated/numpy.left_shift.html).

## Verification

Of 28 timed workers, 27 completed the timing and numerical checks. One timed out. Each completed Inductor run reported one graph, no graph breaks and a static cache capacity of 40. All six edited Aether runs produced identical teacher vectors to the pre-change reference for their model. The maximum absolute difference from Transformers across those six comparisons was 8.583e-5.

The standalone replay command was also exercised on the trained SmolLM2 AEG and a synthetic two-row fixture. SmolLM2 reported zero additional projection bytes across QKV, gate/up, attention output and down projection. It matched all expected IDs. The replay checks storage and IDs with a separate request schedule, so its timings are not combined with the controlled workers.

The focused suite ran 796 tests successfully with no skips or failures. The broad selection includes loader and projection storage, quantization, ragged and uniform batches, rotary positions, tensor parallelism, cache handoff, model families, numerical admission, security and benchmark recovery. These are local checks. The full CI matrix and fresh GPU trials remain unmeasured. An earlier test observed only load_tensor and missed grouped payloads. It failed, then was revised to check the actual blob allocation and byte offset for six matrices across both paths. The original failing log is retained.

## Limits and reproduction

* Intel Core i5-1334U, Windows, 7.69 GiB installed usable RAM, CPU AVX2, CPython 3.10.11, PyTorch 2.9.1+cpu and Transformers 4.57.3. Two worker compute threads, one Torch interop thread, batch one, 32 prompt IDs, eight new IDs, greedy FP32, no early stopping, fresh KV per call. Each worker ran alone in a new Python process. The laptop was also in use during the experiment. Available memory and scheduling varied. The three requests share a process, so their spread cannot demonstrate a statistically stable speedup.
* Previous locally compiled FP32 AEGs were deliberately reused to isolate execution. The laptop failed the standard compilation admission memory preflight. These diagnostic artifacts do not establish release admission. No model precision, checkpoint, gate threshold or default admission policy changed.
* Static Inductor uses eager prefill and compiled full-graph decode at capacity 40. Its compiler cache can contain earlier compilations. Only warm inference is compared. No vLLM, GPU, long-context or larger-batch trained result is inferred here.
* For a portable replay on an existing dense AEG, run `python -m benchmark.projection_study --aeg MODEL.aeg --request request.json --out run.json --repeats 3` with the source checkout on PYTHONPATH. The request contains a prompt array and an expected array of eight raw reference IDs. For an explicitly diagnostic artifact, add `--diagnostic`. Keep separate outputs for each build. This storage probe is independent from the full timings above.
* The evidence bundle includes the independent workers, timing logs, original IDs, full-vocabulary arrays, source fingerprints and analysis scripts. Run `python -B build/cpu-runtime-study/report.py` from this study's workspace to rebuild the tables.

| Worker | Outcome | Passed short checks |
| --- | --- | --- |
| qwen-transformers-b | timeout | False |

| Model | Checkpoint revision | AEG manifest SHA-256 |
| --- | --- | --- |
| HuggingFaceTB/SmolLM2-135M-Instruct | 12fd25f77366fa6b3b4b768ec3050bf629380bac | ac3b096e56723031d69e9e7427a7c69096c3a7a2f376dc162ea62813eba499ce |
| SummerSigh/GPTNeo350M-Instruct-SFT | 41ffbc30deb85c1f54a12f95dccc197642cf8752 | 66dcd08093d87dab8ab7592e60116a8202a7e1f0916720ace8f9c9e95ba96b35 |
| Qwen/Qwen3-0.6B | c1899de289a04d12100db370d81485cdf75e47ca | 2fef81f4bfad50ab9c2a4e3233be607ea8b3840b6709559a60433865172c600f |

| Module | Before SHA-256 | After SHA-256 |
| --- | --- | --- |
| core/weight_store.py | 3a95f93c6fd929cbfcd11f89c218357990b7f97470ab988efc807d91bf0e3e96 | 9224cdd5b98a1db472284cc94761583af9bf0d466def966670af38ebc34695ac |
| runtime/aeg_loader.py | 22c0f44fd97e1af8d3ab7f7fd6f11d7f9e24c512ac26437a39e129c00c53ea15 | ee5a2ff08523f187d2cb8edc50c9d9d0f1422ea632b2c51e15d8cb3b9cde4e32 |
| runtime/torch_engine.py | 66d59a8f3602057da098b8814a1ab34a940ca5cff6a8192377bd3898bd75a427 | d74afca6a92b082944adf1191eae4d3eb39a5d95f281d9e7fa0750cc0838fc1b |
| runtime/kernel_strategy.py | b9dd51b2fee325a5d045f4288e546fe30bd969e1d480e50de543df851206b39c | 5dff2dcc89c9788bb334d67b40da839f41487c66d54dfffbb4a801c653832797 |
