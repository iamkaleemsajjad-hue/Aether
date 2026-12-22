# Aether forensic audit of the December Tesla T4 experiment

**Verdict.** A single T4 executed all successful inference workers. Three fresh FP16 builds passed host admission. The experiment measured 180 of 189 planned timing combinations. **Zero** have complete paired memory, correctness and timing evidence. The missing memory run prevents a claim of superior efficiency. The short output probes also missed long-generation differences.

This is a retrospective reconstruction of an exported experiment. New CPU runs and changes in the uncommitted working tree are identified separately. The following documents form one investigation.

|Question|Evidence and decision|
|---|---|
|Which engine won each comparison?|[Performance](Aether-Performance-Comparison.md) and [all workloads](tables/historical-timings.csv)|
|Why did the device peaks grow?|[Memory](Aether-GPU-Memory-Architecture.md) and [allocator-event reconstructions](tables/historical-profile-peaks.csv)|
|What actually ran on the device?|[Launch attribution](Aether-Kernel-Optimization-Research.md) and [per-phase counts](tables/historical-kernel-phases.csv)|
|Which outputs changed?|[Numerical contract](Aether-Numerical-Correctness-Report.md), [all distribution checks](tables/historical-quality.csv), [operator comparisons](tables/cpu-gpt-neo-operators.csv) and [isolated decode interventions](tables/cpu-gpt-neo-decode.csv)|
|What should change?|[Compiler research](Aether-Compiler-Architecture-Research.md), [design](Aether-Next-Generation-Architecture.md) and [roadmap](Aether-Implementation-Roadmap.md)|
|Which parts were implemented and tested?|[Engineering changes](Aether-Engineering-Changes.md), [validation](Aether-Regression-Test-Report.md), [model matrix](tables/model-family-evidence.csv), [initial trials](tables/cpu-calibration-trials.csv), [final CPU verification](tables/cpu-calibration-verification.csv) and [grouped attention](tables/cpu-grouped-decode-trials.csv)|
|Which primary sources informed decisions?|[Research bibliography](Aether-Research-Bibliography.md)|

## Chain of custody

The original is the local folder `Aether benchmark on tesla T4/`. It stays outside version control. The private workspace `build/t4-forensics/` contains an independent, byte-checked copy in `evidence/`, the location reference in `original.txt`, the notebook, host and package manifests, separate source archive and extraction, scripts and recalculations. The supplied folder contains **3,430 files totalling 1,198,253,038 bytes**. The SHA-256 of the ordered per-file manifest `sha256.json` is `f26bb5c05d6dd128cb54e164e1556fea5a196fe833400813feb455ae0a799799`. The local Git archive `source.zip` hashes to `ef451ba99eb65be7c1abf1ee5c567f06aec828344a51b21ea05b2ac155a914de`. A hash establishes the bytes available at audit time. It cannot attest to events before export.

The private `snapshot.py check` rereads the originals, `replay.py` recomputes from the copy using the preserved source, and `tables.py` selects derived fields for the tables above. `cell-audit.json` preserves every cell's source, counts, clocks and diagnostic messages. `worker-audit.json` indexes logs. `provenance.json` records digests and joins. `timings.csv`, `numerical-replay.json`, `profile-summary.csv`, `kernel-inventory.csv` and `phase-kernels.csv` retain details behind the reports. The copy is never a destination for a runner.

### Which revision ran

|Identity|Evidence|
|---|---|
|Earlier intended release source|`768c1a30598e841955b8a5b18bd0314232c53453`, four commits behind the measured revision|
|Measured source|[W at 11545d1](https://github.com/iamkaleemsajjad-hue/Aether/tree/11545d105653d04fe2cbf93ed8be3dd0532b1a06), Git tree `606d680f3b78ca778818570b6021ef621c6adcef`|
|Previous executor control|`e96aaa3b97f7f2bfb15dec604b626bc615bcbbf8` in a separate worktree. It consumed the same new artifact. This isolates executor changes only.|
|Working tree under review|W at the measured HEAD plus local edits listed in the engineering report. The new implementation has no published revision or T4 result.|

The notebook bootstrap fetched the repository notebook and substituted the full W SHA for its embedded pin. The log shows a single-branch W clone, detached checkout, matching HEAD and an editable install resolving to `/tmp/aether-39fuebgj/Aether/src/aether/__init__.py`. Its freeze identifies the full measured SHA. The reported `aether-runtime==1.3.0` is package metadata. The task used a separate interpreter for vLLM. The 12 preserved protocol files match the corresponding checkout text. Experiment, environment and worker revisions agree. No evidence of stale imports emerged.

The compiler creates an output directory from each pinned local source. The notebook shows duration, tensor counts and successful admission. Manifest content re-serialized from each compiler record yields the digest seen in the consuming records. AEG executable payloads and original weight files were absent from the export. The manifests and log trail support fresh builds, but a byte-level rehash of those AEG payloads is impossible. Independent local checkpoint comparisons covered the archived SHA-256 sets for SmolLM2 (12 files), Qwen3 (7) and GPT-Neo (8).

|Model and repository|Exact source revision|FP16 tensor count|AEG MiB|Host compile seconds|
|---|---|---:|---:|---:|
|HuggingFaceTB/SmolLM2-135M-Instruct|`12fd25f77366fa6b3b4b768ec3050bf629380bac`|272|260.26|64.53|
|Qwen/Qwen3-0.6B|`c1899de289a04d12100db370d81485cdf75e47ca`|311|1,449.30|254.02|
|SummerSigh/GPTNeo350M-Instruct-SFT|`41ffbc30deb85c1f54a12f95dccc197642cf8752`|316|681.87|156.84|

## Notebook reconstruction

On 20 December 2026 UTC the first recorded execution began at 03:11:23. The last ended at 12:44:03. The file `notebook13a5e92e00.ipynb` has 24 cells, including one empty cell. Execution counts differ from the 15 benchmark stages.

|Execution count|Action and surviving evidence|
|---|---|
|1–2|Runner, physical device selection and source verification. Two cards enumerated. Physical index 1, UUID `GPU-0f0d4c74-e0f6-6140-615a-a475d19ccac7`, visible alone as `cuda:0`.|
|3–5|Managed CPython 3.12.11, Torch 2.8.0+cu128, Transformers 4.57.3, Triton 3.4.0, vLLM 0.10.2 separately. Host Python 3.13 and Torch 2.11+cu130 served as an initial probe. Both managed environments completed FP16 matmul. The uv system flag warning did not change the verified interpreter.|
|6–8|Historical snapshots, token IDs, separate previous source, fresh artifacts and printed admission data. Host compilation and CPU numerical admission are distinct from GPU inference.|
|9–11|Quality workers, pandas inspection and warmup in new processes. GPT-Neo is unsupported in the pinned vLLM route. Sampled zero utilization during setup coexists with verified on-device generation.|
|12|Timing from 04:03:33 to 11:33:32. Two process blocks, seeded engine order then its reverse. Three warmups per shape per block followed by ten measured requests.|
|13–14|Execution numbers absent from the saved cells. Worker records establish an earlier memory attempt. Its initiating action and the reason for its interruption are unknown.|
|15|Another invocation of the memory stage rejected the existing record in about 0.10 seconds. It never restarted the measurement.|
|16–18|Kernel profiling, ablations and validation ran independently after the memory failure.|
|19–22|Audit table, plots, timing table and partial memory table. An exported graph does not certify eligibility.|
|23–25|Summary, download link and archive creation. The original validation result remained incomplete.|

### Recovery diagnosis

`records/smol-memory-manual-0.json` contains seven completed cells followed by a KeyboardInterrupt during the batch-2, 256-in, 128-out probe. Batch 1, 256-in, 32-out was never measured in that worker. The seven completed cells survive in two memory CSVs. The other twenty workers are absent. The first record is parseable because the runner wrote checkpoints. The next `run.launch` rejected any existing path. There is no logged CUDA OOM diagnosis in this failure. A cancelled cell, an external interruption and other causes cannot be distinguished by a KeyboardInterrupt alone.

The original **215** issues comprise five unsupported worker attempts, one interrupted worker, 20 missing memory workers, 173 measured rows without memory, seven partial unqualified rows and nine missing timing comparisons. These are overlapping levels of evidence. The revised validator labels the nine unsupported rows directly. The same complete-comparison count remains zero.

## Independent checks

* Joined 127 worker records to jobs and logs. Checked source metadata digests on all 124 post-download records. Every successful inference worker (115) supplied the expected UUID, resident weights, FP16 placement and CUDA logits during prefill and decode. This does not exclude CPU scheduling, postprocessing or other host work.
* Reconstructed 3,600 timed requests from raw samples and compared medians, throughput and actual IDs to the exported results. Replayed 60 evaluable tests from 2,880 saved arrays. Three vLLM cases have no GPT-Neo outputs. The replay uses the archived numerical definitions. Cross-checks on raw histories and error thresholds are described in the numerical report.
* Matched event counts, device ordinal and summed kernel durations in 20 load and 20 generation traces. The additional attribution pass associates kernels with their CPU launch correlation, retaining unknown events. The export contains no Nsight hardware-counter session.

## Source architecture map

The snapshot inventory parses 630 Python files, including 306 under `src` and 217 under tests. The local `source-inventory.json` indexes files, imports and definitions. The audit traced the following paths in detail. Inventory coverage does not establish behavioral coverage of every function.

|Boundary|Implementation under `src/aether/`|What executes and what can go wrong|
|---|---|---|
|Source and IR|`compiler/compiler.py`, `compiler/stage1_ingestion/` and the architecture registry|Map source classes, weights, dimensions, position semantics, tied heads and tokenizers. Reject variants whose contracts cannot be expressed. A registry alias alone cannot certify a model.|
|Graph rewrites|`compiler/stage2_optimizer/`|Optimizer and pass modules describe transformations and policy. A plan needs a consumer and an executed ablation before it receives performance credit.|
|Target selection|`backends/hardware_detector.py`, `compiler/stage3_targeting/hardware_profile.py`, `kernel_emitter.py` in that stage|Detect device and plan code or portability. Native source templates live inside the tree. The preserved manifests explicitly select portable PyTorch targeting `cuda_sm70`. Actual hardware was SM 7.5.|
|Packaging and admission|`compiler/weight_quantizer.py`, `compiler/numerical_admission.py`, `compiler/publication.py`, `core/aeg_format.py` and `core/quality_gate.py`|Storage conversion, integrity metadata and comparison against the source. The benchmark used FP16. No separate INT4 or INT8 conclusions follow.|
|Loading and dispatch|`runtime/aeg_loader.py`, `runtime/cpu_engine.py` and `runtime/torch_engine.py`|Load weights, validate, bind a CPU executor or transfer to a device. Research workers release host weights after binding. AEG size, unique GPU tensors and total process memory differ.|
|Dense generation|`runtime/torch_engine.py` and `runtime/kernel_strategy.py`|Packed projections, position handling, attention, residual and feed-forward, cache update, final projection, sampling and readback. The major measured allocation path occurs before the useful prefill work.|
|Other modes|`runtime/torch_state_engine.py`, `runtime/torch_transformer_engine.py` and hybrid paths|Recurrent transitions, encoders, cross-attention and expert routing have different state contracts. The dense single-token experiment does not certify them.|
|Evidence|`benchmark/research_t4/` at repository root|Source and environment in protocol, execution in adapters and workers, capture in equivalence and telemetry, aggregation in report. Tests and workflow jobs gate software invariants separately from hardware performance.|

The best supported statement is narrow. The archived portable FP16 Aether executor exceeded the Transformers generation rate on the sampled T4 workloads. Inductor led the two GQA models. GPT-Neo has long-context and output qualification failures. Comparative warmed GPU memory, post-change GPU speed, hardware portability and universal model equivalence remain unknown.
