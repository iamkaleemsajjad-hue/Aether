# CPU admission, recurrent execution and trained-model checks

The [six-engine follow-up with llama.cpp and Transformers](Aether-llama-cpp-CPU.md) uses this same trained Pythia-70M checkpoint. It includes both default Windows scheduling and a repeat on two fixed physical cores.

This investigation started at W revision `e603f50c6379f77fa5e92605a9031f0ca104824b`. All new measurements below were made in a local working tree. The host was an Intel Core i5-1334U on Windows, with Python 3.10.11, NumPy 1.26.4, PyTorch 2.9.1+cpu and Transformers 4.57.3. These numbers do not characterize the reported Debian Xeon host. No accelerators were used.

## What the initial failures mean

[GitHub Actions run 52089061665](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/52089061665) had two distinct test failures. The security workflow was separate.

* **Encoder arithmetic.** A NumPy 2 run reproduced three failures in the blocked attention comparison. The dense reference divided by a double scalar while the in-place kernel stored a single-precision result. Both now specify the FP32 divisor. All three cases passed locally under NumPy 2.5.4 with the original equality check. See [NumPy's scalar promotion change](https://numpy.org/doc/stable/numpy_2_0_migration_guide.html).
* **GPT-Neo probe.** The Ubuntu Torch job compared a SHA-256 from the instrumented pass to a separately executed model. The mismatch did not reproduce locally in 105 seed/thread combinations. The test now verifies every stored digest against the actual captured bytes. It also checks the independent model's complete next-token logit vector with zero relative tolerance and an absolute tolerance of 1e-6, checks the winning ID, and retains the operator-difference checks. The exact cause of that runner's mismatch is unresolved. [PyTorch documents numerical variation between equivalent computations](https://docs.pytorch.org/docs/2.9/notes/numerical_accuracy.html).

## Checkpoint contracts

| Reported checkpoint | Diagnosis and current test boundary |
|---|---|
| Pythia-70M | Six legacy GPT-NeoX masks in the real checkpoint are byte-valued lower triangles. Its FP16 scalar mask sentinel is negative infinity. Verify layer, name, dimensions, storage and all mask entries in strips. Only the exact sentinel is allowed. No learned integer weight is excused. |
| BLOOM-560M | The source can lack an absolute position table. Fixed ALiBi probes are bounded to 4,096 positions without claiming this as a trained context limit. The local check used a small BLOOM fixture. |
| BERT-base | Load the complete pretraining class if its next-sentence head is present. Validate the exported encoder, including its pooler if present. |
| RoBERTa-base | Check that the saved INT64 position buffer is exactly the configured sequence. A masked-LM backbone with no learned pooler emits token states. |
| ALBERT-base-v2 | Select the original encoder or masked-LM class according to the tensor names. Retain shared layers and reject incomplete required weights. |
| ELECTRA-small | A discriminator checkpoint uses the appropriate pretraining reference. Its discriminator classification head is outside the AEG backbone comparison. |
| DeBERTa-v3-xsmall | Relative attention remains unsupported. Absolute-attention tests do not qualify the v3 checkpoint. |
| FLAN-T5-small | Validate the encoder and decoder together. Teacher labels are shifted behind the decoder start ID. A nonzero start ID is rejected by this executor. The fixture covers gated GELU. |
| MPT, Jamba, RWKV | Use the declared MPT sequence bound, a CPU-compatible Jamba source path and the executor's stateful forward interface when a step method is absent. |
| Qwen3-0.6B | The reported preflight lacked enough free RAM. The compiler now releases serialized buffers before candidate workers. Host headroom, process ownership, source digests and rejection on insufficient RAM remain in force. The Xeon outcome needs a fresh run. |
| Mamba-130M, Mamba2-130M | The runtime tests here cover the recurrence on fixtures. The trained Mamba speed deficit and the remote Mamba-2 timeout remain unverified locally. |

The reference worker loads original local SafeTensors with custom code disabled. It still checks missing, unexpected and mismatched tensors. It compares the tokenizer and both AEG executors. An encoder must match all positions, dimensions and finite elements with `abs(error) <= 1e-4 + 1e-4 * abs(reference)`, global maximum error at most 0.001, and minimum per-row cosine at least 0.99999. A trained pooler is checked separately. A missing measurement fails validation. These are FP32 regression limits. They do not establish retrieval accuracy, classification accuracy, instruction quality or task-head parity.

The implementation follows the original [BERT](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/bert/modeling_bert.py), [GPT-NeoX](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt_neox/modeling_gpt_neox.py), [BLOOM](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/bloom/modeling_bloom.py) and [T5](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/t5/modeling_t5.py) source contracts. A serialized tokenizer can contain the last caller's truncation and padding settings. Packaged tokenization clears them once, then applies the request's own choices. Attention masks distinguish inserted padding from a valid token with the same ID.

## Evidence by checkpoint and test method

The [family measurements](tables/cpu-admission-fixtures.csv) cover 30 causal decoders, five encoders and T5. The local sweep ran the actual reference and candidate functions in the same process, verified the staged AEG and reloaded it. It used seeded synthetic checkpoints, eight input IDs, four labels and eight greedy steps for each generative model. Each CPU executor matched 248 of 248 greedy IDs. The five encoders were evaluated by hidden state, with pooled outputs checked where the source contained a pooler. This tests model contracts and serialization. It does not measure isolated worker RAM or prove trained accuracy. Durations include test setup.

Two real checkpoints were also inspected independently of this sweep. [Isolated admission records](tables/cpu-checkpoint-admission.json) include source and artifact hashes, complete gate metrics, worker peaks and failed attempts. On this memory-constrained host the first small BERT attempt reached the Torch worker with only 610,693,120 bytes available. The same fixture passed in 43.36 seconds on retry. Initial trained runs also stopped at the memory gate. The successful retries used unchanged reserves and 256 MiB of required headroom. Elapsed time includes the complete compiler call, integrity check and reload.

* **EleutherAI/pythia-70m** at `a39f36b100fe8a5377810d56c3f4789b9c53ac42`. The 166,029,852-byte SafeTensors file had SHA-256 `ebfa4e2f18696ebd83716a0d39fe2c025f2ff8483f72a83ca59c475692fc9d15`. After buffer validation, independent diagnostic runs on the CPU and Torch CPU executors each matched 96 of 96 HF greedy IDs over three prompts. Maximum absolute logit error was 0.01001 and the largest absolute relative perplexity change was about 0.00941%. An ordinary compilation attempt found 938,377,216 available bytes against 1,209,449,408 reserved for the worker plus 268,435,456 headroom. It correctly refused publication. Diagnostic comparisons alone cannot certify an AEG.
* **sentence-transformers/all-MiniLM-L6-v2** at `c9745ed1d9f207416be6d2e6f8de32d1f16199bf`. The real tokenizer carried a saved 128-token padding policy. After clearing the persisted policy, the three probes had 10, 12 and 16 positions. The maximum hidden-state errors against HF were 1.55e-6 (native) and 1.52e-6 (Torch CPU). Ordinary admission passed in 35.92 seconds on the initial hidden-state check. That run preceded the additional pooler check. A MiniLM measurement cannot establish BERT-base or sentence-embedding task accuracy.

### Final mandatory admission with fresh worker processes

| Checkpoint | Verified FP32 tensors | Complete run | Native CPU vs source | Torch CPU vs source |
|---|---:|---:|---|---|
| Pythia-70M | 100 | 48.75 s | 96/96 IDs, max absolute logit error 0.01306 | 96/96 IDs, max absolute logit error 0.01001 |
| MiniLM-L6-v2 | 103 | 27.16 s | Max hidden error 1.37e-6, pooler 1.49e-7 | Max hidden error 1.52e-6, pooler 1.38e-7 |

Both AEGs were published and reloaded in the final runs. Pythia's largest absolute relative perplexity changes across three short probes were 0.01451% and 0.00941%, respectively. The native worker differed slightly from the diagnostic comparison. MiniLM passed on all 38 positions and all three pooled vectors. The Pythia HF, native CPU and Torch CPU worker peak RSS measurements were 770,908,160, 371,822,592 and 542,158,848 bytes. The corresponding MiniLM observations were 429,154,304, 158,056,448 and 325,287,936 bytes. The workers run sequentially. Adding their peaks would misstate the required RAM.

The isolated admissions preceded the last native GELU change. In a [post-change MiniLM check](tables/minilm-encoder-cpu.json), the admitted encoder processed repeated input IDs at 128, 256 and 512 positions. Native token states and pooled vectors matched their pre-tiling FP32 bits in all three cases. The maximum absolute error relative to Transformers across these lengths was 2.81e-6 for native token states and 2.87e-6 for Torch CPU token states, rounded up. The largest pooled error was below 1.35e-7. These repeated inputs exercise the full position range of the backbone. They do not test sentence retrieval.

## Trained SmolLM2 comparison

[Individual timed calls, IDs, hashes and process counters](tables/smollm2-admission-cpu.csv) cover SmolLM2-135M-Instruct revision `12fd25f77366fa6b3b4b768ec3050bf629380bac`. The 32 input IDs and eight fixed greedy outputs are identical across engines. Each process used two threads, batch one and FP32. The three timed requests followed a first request and another warmup. Separate one-token requests estimate time to first token. The static Inductor control compiled decode with capacity 40, one graph, no breaks and stable warm captures. The dynamic attempt ended before collecting a complete sample. Aether used the same previously built diagnostic FP32 AEG for both CPU executors. This run predates the final native attention scratch change.

| Executor | Warm output tokens/s | One-token median, ms | First request, ms | Peak working set through timing, MiB | Max teacher logit error vs eager |
|---|---:|---:|---:|---:|---:|
| Eager PyTorch, manual loop | 3.65 | 595 | 2,338 | 1,046 | 0 |
| Aether native CPU | 2.84 | 840 | 2,730 | 729 | 0.0000601 |
| Aether Torch CPU | 3.39 | 547 | 2,742 | 735 | 0.0000229 |
| Inductor, static decode | 4.02 | 772 | 83,248 | 934 | 0.0000172 |

Inductor had the highest median throughput in this initial block. Aether Torch had the shortest warm one-token request. Its first request excludes offline AEG compilation. Inductor compiled during the first request. These are separate processes under memory pressure, with different starting free RAM and page-fault counts. Peak working set measures residency. The ranking is descriptive and cannot isolate the contribution of fusion, caches or a compiler pass. All four returned the same eight generated IDs and the same top token at eight teacher positions. Longer outputs can diverge.

Two further blocks reused this diagnostic FP32 AEG. The first included the single-token attention and projection changes. The repeat ran Inductor, Torch CPU, native CPU and eager in that order. The table gives medians of three warm eight-token requests and three separate one-token requests. The peak is the process high-water working set in the repeat through timing.

| Executor | First rerun, tok/s | Repeat, tok/s | Repeat one token, ms | Repeat peak working set, MiB |
|---|---:|---:|---:|---:|
| Eager PyTorch | 14.29 | 10.23 | 202 | 1,115 |
| Aether native CPU | 5.53 | 9.47 | 279 | 729 |
| Aether Torch CPU | 13.91 | 10.46 | 284 | 735 |
| Inductor static decode | 11.05 | 10.55 | 156 | 1,114 |

The Aether Torch ranking against Inductor reversed between blocks. The 0.09 tok/s gap on repeat is small relative to the observed variability. Even the unchanged eager control ranged from 3.65 to 14.29 tok/s. No causal end-to-end gain can be assigned to the runtime edits from these blocks. The 32-token SmolLM2 GQA workload does not exercise the long-context MHA packing path. The AEG used for these timings was produced in diagnostic mode and is not evidence of new mandatory admission.

A native joint QKV and gate/up experiment used 60 zero-copy groups on this AEG. All twelve requests matched the previous full logit hash. Five warm observations per arm gave medians of 7.91 and 6.00 tokens/s for separate and grouped projections. An earlier pilot had reversed that direction. The experimental grouping was removed. These forward-step trials used a different execution schedule and must not be pooled with the comparison above.

## Trained Pythia-70M comparison

[Workload, raw requests, compiler counters and per-position comparisons](tables/pythia-admission-cpu.json) use the freshly admitted Pythia AEG. The source tokenizer produced the first 32 IDs and the next eight fixed labels from the recorded passage. Each CPU process generated eight greedy tokens without EOS stopping, in FP32 at batch one with two threads. The first block ran eager, native, Torch CPU and Inductor in sequence. The second reversed that order. Each process ran a first request, another warmup, three timed requests and three one-token requests. The Inductor control used eager prefill, compiled decode and a 40-position static cache. Both blocks recorded one graph, zero breaks and no new graph during timed requests. Repeated processes could reuse the on-disk compilation cache.

| Executor | First block, tok/s | Repeat, tok/s | Repeat one token, ms | Repeat peak working set, MiB | Max teacher error vs eager |
|---|---:|---:|---:|---:|---:|
| Eager PyTorch | 34.43 | 52.13 | 33.45 | 743 | 0 |
| Aether native CPU | 22.57 | 28.10 | 64.57 | 482 | 0.002686 |
| Aether Torch CPU | 42.40 | 61.65 | 25.42 | 489 | 0.001709 |
| Inductor static decode | 43.48 | 38.50 | 55.98 | 743 | 0.001099 |

Each run matched all eight free-running IDs and all eight teacher top choices against eager. The largest per-position KL measured for Aether Torch was 5.71e-8. The Torch executor won against eager twice. Its ranking against Inductor changed between blocks. The native executor trailed both controls twice. The working sets include framework loading and any compilation within each process. These measurements cannot be extrapolated to Xeon, to longer completions, or to GPU execution.

The three additional real source attempts for SmolLM2, Qwen3 and GPT-Neo were rejected by the HF memory preflight before new publication. The Qwen3 worker estimate was 6,613,600,372 bytes plus 268,435,456 bytes headroom, with 1,164,017,664 bytes available. Releasing staged AEG tensors can reduce the later candidate phase only. The HF reference runs before ingestion. The earlier diagnostic SmolLM2 timing is explicitly separate.

### Longer input on the same admitted Pythia AEG

The short comparison above preceded the last GELU change. The [longer comparison](tables/pythia-long-cpu.json) ran after it. The same 32 IDs were repeated 32 times, with the same eight fixed labels and an independent greedy rollout. The two process orders, FP32, thread count, batch size and sample counts were unchanged. The static Inductor capacity was 1,032 positions. Both processes reported one compiled decode graph and zero graph breaks. Rates divide eight generated tokens by total request time including prefill.

| Executor | First block, tok/s | Reverse order, tok/s | Reverse one token, ms | Reverse peak working set, MiB | Max teacher error vs eager |
|---|---:|---:|---:|---:|---:|
| Eager PyTorch | 6.03 | 9.80 | 627.68 | 743 | 0 |
| Aether native CPU | 1.87 | 3.22 | 2,199.37 | 529 | 0.007325 |
| Aether Torch CPU | 9.86 | 9.66 | 650.23 | 548 | 0.005127 |
| Inductor static decode | 5.89 | 8.54 | 735.66 | 782 | 0.002930 |

All eight processes matched the eight generated IDs and eight teacher top choices. Aether Torch finished ahead of Inductor twice but fell slightly behind eager in the reverse order. The native executor was slowest in both blocks. The native optimizations below cannot explain the Torch executor's ranking. A separate one-token request sometimes took longer than a complete eight-token request under load. Subtracting those independent medians would give an invalid decode estimate. The following paired experiment measures stages within each request.

### Isolating the native CPU changes on trained weights

The [paired records](tables/pythia-paired-cpu.json) compare the earlier and changed `CPUExecutionEngine` methods in one process. The runner uses the same verified Pythia AEG, native kernel provider, greedy loop and token history. Each request starts with an empty cache. The 1,024-token workload repeats the exact 32 input IDs 32 times to stress the cache. It is not a long-context understanding task. The eight output distributions were captured outside timing. The baseline and candidate FP32 byte hashes agreed at every position in both workloads. Each warm request also had to return the same IDs. The two arms alternated order. Tracing ran separately.

The initial ablation changed only attention and linear projections. At 32 tokens the baseline and candidate medians were 31.05 and 28.68 tokens/s across six pairs. A 20-pair repeat gave 35.12 and 34.99. At 1,024 tokens median request time went from 4,301 to 3,717 ms, but the traced peak remained about 102 MiB. This led to a separate examination of activation storage.

On plain GELU the existing CPU error-function polynomial generated several full-size temporary arrays. In a seeded FP32 trial at 1,024 × 2,048, the original expression traced 67,109,764 bytes and took 108.75 ms. Chunks of 16,384 elements traced 8,914,208 bytes and took 20.99 ms. The 32,768 and 65,536 element alternatives took 26.15 and 32.36 ms. Each median used seven observations. The change preserves the existing polynomial and operation order. It does not replace the error function with tanh. The runtime shares this helper between decoder and encoder plain GELU. Only contiguous FP32 arrays with at least 65,536 elements use tiling. Smaller, strided and tanh cases retain their earlier paths.

The final paired run changed all three methods. All times below are medians in milliseconds. First token includes prompt processing. Decode includes the next seven steps. The medians of the two parts need not sum to the median total.

| Input and pairs | First token, before → after | Decode, before → after | Request, before → after | Traced peak bytes, before → after | Faster pairs |
|---|---:|---:|---:|---:|---:|
| 32, eight pairs | 74.67 → 71.14 | 154.12 → 156.90 | 231.30 → 227.90 | 3,350,305 → 2,390,708 | 5/8 |
| 32, 20-pair repeat | 58.28 → 56.48 | 127.12 → 126.61 | 184.77 → 182.92 | 3,350,393 → 2,392,578 | 11/20 |
| 1,024, eight pairs | 3,075.72 → 2,326.87 | 217.37 → 190.25 | 3,289.61 → 2,525.68 | 107,026,589 → 55,054,712 | 7/8 |

For the 1,024-token workload, the ratio of median request times yields 23.2% lower latency and 30.2% higher request throughput. The two medians correspond to 2.43 and 3.17 output tokens/s, including prefill. Traced peak allocations fell 48.6%. Most of the time difference was in prefill. The 20-pair short repeat moved from 43.30 to 43.74 tokens/s, with a median paired latency change of only −0.1%. These observations support a bounded memory improvement and a local long-prompt speed improvement. They do not establish a consistent short-prompt speedup. The framework comparisons use their own generation APIs. Do not combine their samples with these paired method timings.

### Final four-engine replay on the admitted Pythia checkpoint

The [second comparison protocol](tables/pythia-trained-replay-cpu.json) uses the runtime after the native changes and the NumPy copy experiment below. Two blocks ran five warm trials per process after two initial requests. A seeded shuffle placed the four engines in native, Torch CPU, manual, Inductor order. The second block reversed this order. A small change to the driver added the reverse flag and environment fields between runs. Both source tree hashes, checkpoint bindings, workloads, seeds and framework versions agree. All four workers loaded PyTorch. Memory includes the Python process, libraries and framework state. The benchmark used 32 source tokens and eight output tokens at batch one, FP32 and two CPU threads.

| Executor | First block, tok/s | Reverse, tok/s | One-token ms, first / reverse | Process peak MiB, first / reverse |
|---|---:|---:|---:|---:|
| Eager PyTorch, cached | 32.78 | 34.44 | 45.1 / 66.7 | 744 / 745 |
| Aether, bundled CPU kernels | 17.10 | 26.39 | 167.3 / 91.7 | 481 / 482 |
| Aether Torch CPU | 42.54 | 46.33 | 43.9 / 42.1 | 489 / 488 |
| Inductor, static decode | 29.66 | 28.44 | 63.3 / 57.5 | 743 / 745 |

All eight workers passed. They agreed on every generated ID, checked each continuation position against cached and full-prefix logits and compared the teacher and free histories. The maximum teacher logit error relative to eager was 0.002686 for native Aether, 0.001709 for Aether Torch and 0.001099 for Inductor, rounded up. Inductor compiled only decode with one graph, 338 captured calls and no breaks or warm graph changes. The on-disk compiler cache was reusable. One-token requests are a separate latency probe.

The Torch-backed AEG led these two blocks. Its execution code was unchanged in this round. The native implementation was slower than both controls and had the lowest peak working set. The earlier short comparison had a different winner in one block. Workload length, available memory and run order matter. Eight greedy tokens are too few to conclude general quality equivalence or sustained decoding superiority.

## Memory and recurrence

* The compiler stages the weight blob once. A metadata-only save verifies the original blob and index hashes. Accessing the returned staging dictionary rehydrates it after integrity checks. The compile test counts actual writes and rejects intervening changes. Peak RAM savings depend on the checkpoint, allocator and evaluation callbacks.
* The Mamba update uses its two owned discretization products as scratch, leaving the incoming state unchanged. NumPy FP32 operator order is unchanged. For an isolated update with batch one, 1,536 channels and 16 states, traced peaks were 597,208 and 269,960 bytes. With batch four, 768 channels and 32 states, peaks were 2,372,824 and 865,928 bytes. The single-stream median in this run increased from 1,616 to 1,697 microseconds. Batch four fell from 6,177 to 3,802 microseconds. These microbenchmarks do not establish a model-level speedup.
* Mamba-2 broadcasts within a head group and reuses the input update for the readout. Tests compare the state and output against explicit head repetition. See [Gu and Dao, Mamba](https://arxiv.org/abs/2312.00752), [Dao and Gu, State Space Duality](https://arxiv.org/abs/2405.21060), and [NumPy broadcasting](https://numpy.org/doc/stable/user/basics.broadcasting.html).
* A layer-major Mamba prefill experiment with four synthetic layers and 24 positions produced the same final state. At width 768 it took 745 ms versus 694 ms in token order. It overlapped another job. This inconclusive schedule stays outside the runtime.

### CPU attention and projection workspace

[Raw paired samples](tables/cpu-workspace.json) compare the CPU engine at `e603f50` with the working copy using the same installed NumPy provider. The runner asserts identical FP32 bits, including signed zeros, before recording timings. Both arms use identical seeded arrays. The 11 rounds alternate order. Tracing is enabled only for a separate single operation. Timing overlapped the local test suite. Small changes and even the direction of some comparisons can reflect contention. These peaks exclude model weights and measure traced allocations, not process RSS or CUDA memory.

| Operation | Traced bytes before | Traced bytes after | Median ms before | Median ms after |
|---|---:|---:|---:|---:|
| MHA decode, 8 heads, 32 keys | 72,356 | 68,524 | 0.072 | 0.062 |
| MHA decode, 8 heads, 1,024 keys, local 256 | 2,207,252 | 567,332 | 5.982 | 4.843 |
| GQA decode, 8/2 heads, 1,024 keys | 210,741 | 143,701 | 0.540 | 0.587 |
| GQA decode, 8/2 heads, 4,096 keys, local 256 | 533,301 | 266,581 | 2.231 | 2.083 |
| GQA prefill, 8/2 heads, 128 tokens | 1,724,796 | 1,089,464 | 3.715 | 3.754 |
| MHA prefill, 8 heads, 384 tokens, local 128 | 8,086,216 | 7,256,368 | 27.324 | 26.643 |
| MHA decode, 16 heads, 2,048 keys | 8,704,564 | 673,828 | 40.161 | 34.508 |
| MHA decode, 13 heads, 2,051 keys, local 256 | 7,092,859 | 650,200 | 16.541 | 11.131 |
| Biased projection, 1 × 768 → 3,072 | 25,980 | 25,980 | 1.077 | 0.961 |
| Biased projection, 49 × 768 → 3,072 | 1,238,396 | 636,188 | 11.434 | 11.710 |
| Biased projection, 256 × 768 → 3,072 | 6,325,628 | 3,179,804 | 73.831 | 66.963 |
| Biased projection, 1,024 × 128 → 512 | 4,228,448 | 2,131,200 | 11.111 | 9.645 |

The MHA decode path used to transpose the full key history into a temporary dense array. For contiguous FP32 keys of at least 2 MiB with multiple heads, it now packs whole heads into a 512 KiB workspace, or one complete head if larger. Each head sees the same rows and reduction order. A pilot compared 256, 512 and 1,024 KiB tiles. Small shapes kept the original layout. GQA keeps its separate contraction. Dense single-token attention omits the mask only when every absolute key position is visible and neither a window nor a sparse plan applies. Temporary query and key copies are released before softmax. Private score arrays are reused when the result type permits it.

The scratch layout uses [NumPy's matrix product with an explicit destination](https://numpy.org/doc/1.26/reference/generated/numpy.matmul.html) and [copying into a preallocated array](https://numpy.org/doc/1.26/reference/generated/numpy.copyto.html). It still reads all keys. It does not reduce the persistent KV cache or alter the configured window.

For biased, multi-row projections the built-in FP32 SGEMM owns its result. It now adds the bias in place. An external kernel can return a borrowed view, so it keeps the allocating add. A single-row pilot regressed from 2.348 to 2.441 ms, so one-row projections also retain the original implementation. The final table includes three slower medians and an unchanged single-row control. Operator results cannot establish a change in generated tokens per second.

To replay, run from a checkout containing both revisions with the following shell environment. The baseline argument must refer to trusted Python code. The benchmark imports that file alongside the current implementation.

```bash
export OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
mkdir -p build/cpu-workspace
git show e603f50c6379f77fa5e92605a9031f0ca104824b:src/aether/runtime/cpu_engine.py > build/cpu-workspace/before.py
python -m benchmark.cpu_workspace --baseline build/cpu-workspace/before.py --out build/cpu-workspace/samples.json
python -m benchmark.paired_cpu_decode --baseline build/cpu-workspace/before.py --artifact build/admission-trained/gpt_neox/model.aeg --workload docs/gpu-research/tables/pythia-admission-cpu.json --rounds 8 --lengths 32 1024 --out build/cpu-workspace/paired.json
python -m benchmark.paired_cpu_decode --baseline build/cpu-workspace/before.py --artifact build/admission-trained/gpt_neox/model.aeg --workload docs/gpu-research/tables/pythia-admission-cpu.json --rounds 20 --lengths 32 --out build/cpu-workspace/short-repeat.json
```

### Checking which decode kernel actually ran

The measurements in the preceding tables were collected before the last change to the NumPy key transpose. The [copy-order experiments](tables/pythia-cache-layout-cpu.json) isolate this last change. Both arms already include the tiled GELU and bounded whole-head packing above. In the earlier transpose, successive reads for one channel can be thousands of bytes apart. The new path copies 64 positions at a time into the same scratch space. It still computes a single complete dot product for each key. The mechanism follows [Intel's description of loop blocking for locality](https://www.intel.com/content/www/us/en/developer/articles/technical/loop-optimizations-where-blocks-are-required.html). The stride condition is a measured dispatch heuristic on this host. No cache miss counters were collected.

Two randomized pilots tried 32, 64, 128 and 256 positions and the previous whole transpose. For 16 heads, width 64 and 2,048 keys the median time for packing and computing scores fell from 14.48 to 2.77 ms with 64 positions. With 13 heads, width 73 and 1,025 keys it rose from 0.93 to 1.05 ms. The implementation restricts the change to already eligible dense MHA key packs with a row stride divisible by 2,048 bytes, at least 128 positions and at least 32 channels. Other layouts retain their previous copy. Across 15 pairs of full attention calls the 16-head case fell from 30.00 to 8.18 ms while the traced peak increased by 124 bytes.

On the same trained Pythia AEG the experiment used 1,024 input IDs and 24 greedy outputs. The two arms alternated. The cache began empty for each request. Every generated ID and every FP32 logit byte matched between the two arms in each provider. The table gives medians. The traces report allocations during one independent request.

| Provider | Pairs | First token, ms | Following 23 steps, ms | Total, ms | Output tokens/s | Traced bytes |
|---|---:|---:|---:|---:|---:|---:|
| Bundled native | 10 | 2,251 → 2,418 | 609 → 636 | 2,864 → 3,036 | 8.38 → 7.90 | 55,054,600 → 55,054,600 |
| NumPy fallback | 8 | 3,030 → 2,998 | 1,607 → 1,229 | 4,683 → 4,191 | 5.13 → 5.73 | 55,054,296 → 55,054,392 |

The first row led to an execution-path check. In two instrumented pairs of 40 cached steps the bundled provider called the edited helper **zero times**. Pythia takes the existing native streaming attention branch. The timing regression remains in the record as a control. The NumPy provider called the helper 240 times per arm and request, once per step in each of six layers. Eight additional pairs reused a copy of the same prefilled cache, excluded copying and instrumentation from timings, and matched 40 complete logit vectors. Median accumulated step time fell from 3,263 to 2,335 ms on the NumPy path. All eight pairs improved, as did all eight full requests. The equivalent native control varied from 1,656 to 1,847 ms despite bypassing the change. Do not extrapolate these results to a native-kernel speedup. The fallback still took longer than the native control.

The matched intermediate source in the local evidence bundle is `build/newstudy/cpu_before_pack.py` with SHA-256 `6ebb1ac21c20d5284af736b77b1a140b7b8ce82f983a81bfe86398dca843ee8b`. To replay only this change, use that file as the trusted baseline. Omit `--reference-kernels` and change the output path to repeat the native control. Use ten pairs for the control.

```bash
python -m benchmark.paired_cpu_decode --reference-kernels --baseline build/newstudy/cpu_before_pack.py --artifact build/admission-trained/gpt_neox/model.aeg --workload docs/gpu-research/tables/pythia-admission-cpu.json --rounds 8 --lengths 1024 --outputs 24 --out build/cpu-workspace/pack-fallback.json
```

### Mamba-2 source validation

The [Transformers 4.57.3 CPU implementation](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/mamba2/modeling_mamba2.py) pads uncached input to an SSD chunk and materializes a product with dimensions batch, chunks, chunk length, chunk length, heads and state size. For one 256-token chunk, 24 heads, 128 states and FP32 that single product would be 768 MiB. This is a shape calculation. The original agent log does not prove which operation timed out.

On one seeded four-layer fixture, repeated full prefixes took 11.52, 11.55, 11.23 and 10.66 seconds. Cached HF proposals followed by one independent uncached causal replay took 1.72, 1.62, 1.59 and 1.53 seconds. Each rollout generated the same 16 IDs. The maximum full-prefix versus replay logit difference was 0.00000396. Other local work overlapped these paired measurements. They measure the reference schedule only.

The implementation limits replay to one chunk and a bounded logit matrix. It requires agreement on every top token and a signal margin larger than both 0.0001 and eight times the measured per-position cache error. Close choices or disagreements trigger the original per-prefix reference. Every fixed-label logit and perplexity check still uses the original uncached forward. Worker progress and timeout errors now distinguish reference and candidate stages and include memory counters.

## Regression coverage and limits

The three offline test groups passed with 192 tools tests, 5,504 unit tests and 543 integration, hardware, security and related tests. There were 23, 46 and 12 skips respectively. The groups ran across an active development session. After the last attention change a separate 40-test selection passed, including the added tail-head test, biased projections, buffer validation, recurrent state, checked SSD replay and all eight architecture admission cases. These counts overlap. A new 36-family sweep also passed. An earlier in-process BLOOM test had failed Windows directory publication with access denied. The test now loads a separately verified copy of the packaged DLL because the simulated worker remains alive while the stage is renamed. Normal compilation retains the separate-process and atomic publication paths.

After the final GELU change, 204 focused tests passed. A separate Python 3.12 and NumPy 2.5.4 selection passed 11 checks. The first sandboxed attempt encountered two Windows access errors during native compiler discovery. A rerun with compiler access passed. These counts overlap the earlier groups.

The 36-family sweep was repeated after GELU and before the final large-cache transpose. Those fixtures do not reach the transpose threshold. After that change and the addition of the trained comparison driver, 193 focused tests passed, including score comparisons at 512, 513, 1,024 and 1,025 positions, and checks for graph retracing, invalid distributions with matching greedy IDs and unavailable reference measurements. An additional eight tests passed with Python 3.12 and NumPy 2.5.4 after a fresh temporary directory resolved two pytest lock errors. These selections overlap. There was no further full-suite run.

The hosted CI jobs were not rerun. This host did not test CUDA, ROCm, Metal, the reported Xeon, trained FLAN-T5, trained BLOOM or trained Mamba-2. The first-generation Mamba result is still a loss on the supplied Xeon measurements. Relative-attention DeBERTa is outside the supported subset. The data cannot justify a general speed advantage over Inductor or vLLM.

## Reproduce the admission checks

Use the repository's test and model dependencies with Transformers 4.57.3 and a compatible CPU PyTorch. Run from this source checkout. Every output directory must be new. The runner keeps failures in its summary and exits nonzero when any attempted compilation fails.

```bash
python -m pip install --no-deps -e .
python -m benchmark.admission_matrix --out build/admission-bert --only bert
python -m benchmark.admission_matrix --out build/admission-all
python -m benchmark.admission_matrix --out build/admission-trained --source gpt_neox /path/to/pythia-70m --source bert /path/to/minilm
```

Use complete local model snapshots containing config, tokenizer and SafeTensors weights. Fixture generation runs in a separate process, followed by ordinary strict compilation, integrity verification and reload. The default matrix exercises small randomly initialized models. A registered family can contain unsupported variants even when its fixture passes. The four explicitly unsupported families stay labeled unsupported.

### Reproduce the trained CPU comparison

Use a C++ toolchain for TorchInductor and the versions above. On Windows run in an x64 developer shell. The following Bash commands start from new output directories and obtain only the five files listed in the recorded Pythia workload. The download requires network access. The comparison uses local files and verifies the source, tokenizer and admitted AEG. Keep the same Inductor cache for the two blocks.

```bash
export TORCHINDUCTOR_COMPILE_THREADS=1 AETHER_DECODE_CALIBRATION=1
export TORCHINDUCTOR_CACHE_DIR="$PWD/build/cpu-inductor"
SOURCE=build/pythia-70m
ARTIFACT=build/pythia-verified/gpt_neox/model.aeg
IDS=docs/gpu-research/tables/pythia-admission-cpu.json
python - "$SOURCE" "$IDS" <<'PY'
import json, sys
from pathlib import Path
from huggingface_hub import snapshot_download

work = json.loads(Path(sys.argv[2]).read_bytes())["workload"]
snapshot_download(work["repo"], revision=work["revision"], allow_patterns=list(work["files"]), local_dir=sys.argv[1])
PY
python -m benchmark.admission_matrix --source gpt_neox "$SOURCE" --out build/pythia-verified
python -m benchmark.trained_cpu --source "$SOURCE" --artifact "$ARTIFACT" --workload "$IDS" --out build/forward --threads 2 --rounds 5
python -m benchmark.trained_cpu --source "$SOURCE" --artifact "$ARTIFACT" --workload "$IDS" --out build/reverse --threads 2 --rounds 5 --reverse
```

For a different trained decoder supply its own strictly admitted FP32 AEG, original local checkpoint, and JSON with integer `prompt` and `labels` arrays. The number of labels sets the fixed generation length. Use at least two labels. This driver covers the standard CPU decoder executor. Encoders, state-space and sequence-to-sequence models require their own timing protocols. Raw worker measurements are provisional. Consult `summary.json` for qualification and each worker's `quality.json`, `traces/` and `worker.log` for failures. Preserve failed runs and use a new directory for retries.
