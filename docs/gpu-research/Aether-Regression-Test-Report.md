# Aether regression and hardware qualification

**Decision on 20 December 2026.** Keep the calibration and measurement changes under review. The focused CPU checks pass. Release qualification is incomplete. The archived study predates these changes, and there is no post-change CUDA run.

## Local test record

The base is W at `11545d105653d04fe2cbf93ed8be3dd0532b1a06`. The working tree is uncommitted. The machine is a Windows x86-64 host with about 7.7 GiB physical RAM. The principal test environment uses CPython 3.10.11, Torch 2.9.1+cpu, Transformers 4.57.3 and NumPy 1.26.4. Tests use two Torch/OMP and MKL threads, one OpenBLAS thread and offline model access. The host's OpenTelemetry API and SDK were different versions. The repeat runs use an isolated matched 1.39.1 installation. No project requirement or memory threshold was lowered.

The following runs overlap. Each count belongs to one invocation. Logs and JUnit XML share the indicated stem under the ignored `build/t4-forensics/` directory.

|Run|Passed|Failed|Skipped|Interpretation|
|---|---:|---:|---:|---|
|`core`|5,722|3|12|First CPU sweep. Synchronization barrier, telemetry and Unicode subprocess failures. 20 deselected.|
|`validation-core`|5,749|2|11|Second CPU sweep. 20 deselected. Unicode memory guard and a source-inspection assertion. Development was still in progress.|
|`final-focused`|320|0|1|Calibration, hardware, benchmark, recovery, batched generation, experimental attention, telemetry and security.|
|`final-ttft`|138|0|0|Clean process including pipelined readback, projection strategy, recovery and attention tests.|
|`unicode-verified`|1|0|0|Standalone Python 3.10 compile and run in a Unicode path with an ASCII parent.|
|`pass-audit-py312-verified`|35|1|1|Additional 3.12 audit matrix. The subprocess hit the available-memory guard.|
|`py312-unicode`|1|0|0|The same 3.12 case passed alone in 114.58 seconds.|
|`review-validation`|342|0|1|Combined run after the reference timing and CSV export changes.|
|`forensic-validation`|345|0|1|Adds interrupted chart, ablation provenance and nine-shape memory scheduling tests. Includes the four-path GPT-Neo diagnostic.|
|`recovery-validation`|346|0|1|Final focused run including 19 security tests and repeated interruption. 32.03 seconds. The real T4 probe was skipped. Two SWIG deprecation warnings.|

These outcomes do not establish a green full-suite or hosted CI run. Earlier Python 3.12 attempts encountered temporary-directory lock permissions during setup. A fresh accessible test directory resolved those setup failures. The remaining full-run failures and their isolation are material.

* **Backend barrier.** A failing synchronization call must prevent a timing decision. The calibrator returns failure to the caller, which can fall back to the reference. The hostile-backend test passes.
* **Unicode path.** The child compiler was refused admission with `memory_headroom_exhausted` under host memory pressure. In the 3.12 sweep the estimate was 406,938,624 bytes plus the 128 MiB reserve, with 457,613,312 available. Both standalone retries kept the original guard. A larger, otherwise idle CI worker should verify the whole sweep.
* **Pipelined loop.** The failing assertion searched inspected Python source for the readback ordering. File contents changed while that run was active. Both fresh runs found the expected order. The earlier failure's exact cause remains unresolved. This is a source-order assertion and cannot establish physical overlap on a GPU.
* **Telemetry.** The original SDK 1.39.1 and API 1.45.2 were inconsistent. The trace-ID test passed with the isolated matching versions. That environment difference is a prerequisite for reproducing this result locally.

The CI selection for syntax and undefined names passed across the source, tests, examples, benchmarks, scripts and tools. The public stub check, Git whitespace check and selected Ruff security rules on the runtime and diagnostic modules passed. Hosted workflows and a complete advisory lint and typing cleanup were outside this run. Bandit, Nsight and a CUDA device were unavailable on this host.

## Evidence and failure injection

The revised report generator was run against the private December copy and separately against the three historical CPU exports in `research/t4/evidence/50467416342/raw/`. All four CPU rows in each export qualified under their historical protocol. This exercises backward compatibility. The T4 results below count workload rows, including multiple batch sizes that can share one logit probe.

|T4 check|Pass|Fail|Unsupported|Incomplete or absent|
|---|---:|---:|---:|---:|
|Timing|180|0|9|0|
|Timing device evidence|180|0|9|0|
|Numerical probe|170|10|9|0|
|Generation IDs including controls|169|11|9|0|
|Paired memory|0|0|9|9 incomplete and 171 not measured|
|Full qualification|0|—|—|189 without complete evidence|

There are seven surviving partial memory measurements and 206 diagnostics in the revised replay. The historical 215 included nine unsupported comparisons as missing timings. Neither interpretation qualifies an incomplete worker. The [forensic audit](Aether-Complete-Forensic-Audit.md) reconciles the counts and chronology.

On disposable copies, a negative reference duration previously let three comparison rows qualify. An empty export also left a previous CSV row visible. The shared timing validator now rejects the damaged control for every pair, and the writer atomically replaces empty exports with a header. Both cases reproduce in `tests/tools/test_research_recovery.py`. Other tests cover drift, incomplete workers, changed profile content, concurrent writers, failed numerical admission, missing allocator counters and changed IDs. Tests for an explicit retry preserve original attempts. They simulate filesystem and process state. No live hosted interruption was manufactured.

Three additional failure cases were reproduced. Plotting threw `FileNotFoundError` when the numerical file was missing. The revised plotter uses validated rows, archives obsolete panels and records the gap. A simulated meter yielded its result object from the context manager. The warm path originally accessed the wrapper instead, unlike the cold path. Both now use the entered object. The scheduler test checks every workload for one cold request, three warmups and an independent measurement. Finally, interrupting a retry between the job and launch record writes left a conflicting old attempt. The prior record now moves into the attempt archive before a new job is published. A second resume retains its original bytes.

## Model and execution matrix

The [40-family evidence table](tables/model-family-evidence.csv) joins the existing [architecture audit](../../research/universal/architecture_matrix.csv) with the actual GPU probes. Its layer counts, widths, layouts and numerical errors describe the historical fixtures. Listed variants and aliases do not inherit checkpoint validation.

|Registry grade|Coverage|Limits|
|---|---|---|
|`parity_verified`, 26|Small decoder fixtures including dense, grouped, single-KV and MoE variants|Only SmolLM2, Qwen3 and GPT-Neo have trained T4 measurements here. None completed paired memory qualification.|
|`runs`, 6|BERT, RoBERTa, ELECTRA and T5 reached execution. ALBERT and DeBERTa stopped in compilation in the recorded trial.|No general parity or throughput claim.|
|`known_incorrect`, 4|Mamba and Mamba2 reached execution. RWKV and Jamba stopped at compilation.|Do not certify these state transitions or hybrid paths.|
|`unsupported`, 4|DeepSeek MLA, MiniMax, vision-language and Whisper were refused by the registry.|A planning label cannot override refusal.|

OPT has no row in this inventory. Additional encoders, vision models and other unlisted architectures remain independent work. For the three trained T4 cases, Aether passed 3/3, 3/3 and 2/3 probes respectively. GPT-Neo needs long-context and repeated generation investigation. The two-layer FP16 CPU diagnostic for the 386-token prefix reproduced the previous full-stack run's first two records exactly after refactoring. Six full-stack forced-prefix tests exercised all four final-token paths at positions 130, 143 and 323 in FP16 and FP32. No intervention changed the local top ID. The CPU source itself differed from the archived T4 reference at 323. [Numerical details](Aether-Numerical-Correctness-Report.md).

|Validation axis|Evidence|Outstanding|
|---|---|---|
|CPU execution|Real x86-64 software tests, three FP32 decoder fixtures, FP16 and FP32 operator probes, trained GPT-Neo operator replay|Separate instruction-set, NUMA, ARM and trained end-to-end qualification|
|Device execution|Archived one-T4 FP16 CUDA inference. Historical device and numerical data were replayed on the host.|All changed GPU paths, including the T4. No new CUDA, ROCm, Metal, Intel XPU or DirectML execution result.|
|Batch and sequence|Archived 1/2/4/8/16 at 256/128, other historical lengths at B1. Local grouped operator at batches 1 and 4 and histories 32/256/1024/2048. Calibration fixture at 128/8.|Batches above 16, a full cross-product including 512-input cases, distinct prompts, sustained serving, long-context memory pressure and real streaming.|
|Precision|FP16 archive, CPU FP32 fixtures and FP16 operator checks|BF16 and quantized deployment claims including INT8 and INT4. No precision change was authorized.|

See [hardware selection](Aether-Compiler-Architecture-Research.md), [CPU layout trials](tables/cpu-grouped-decode-trials.csv) and [performance evidence](Aether-Performance-Comparison.md). The promotion gate requires identical raw histories, explicit reference logit checks, counterbalanced warm trials and paired cold and warm memory on the actual device. A failed or absent item keeps the candidate experimental.

## Reproduction

Use a fresh process with the repository and `src` on `PYTHONPATH`. Keep optional framework and checkpoint versions fixed. Where supported, give the compiler enough physical memory for the unchanged reserve. From the repository root the two principal selections are

```sh
python -B -m pytest tests -q --no-cov --tb=short -o addopts="" -m "not slow and not network and not gpu and not cuda and not metal and not rocm" --timeout=180
python -B -m pytest tests/unit/test_otlp_conformance.py::test_sdk_bridge_preserves_aether_trace_ids tests/unit/test_hardware_portability.py tests/unit/test_decode_strategy.py tests/unit/test_decode_kernel_selection.py tests/unit/test_riscv_and_hardware.py tests/tools/test_research_t4.py tests/tools/test_research_recovery.py tests/unit/test_batched_inference.py tests/tools/test_attention_experiments.py tests/security tests/unit/test_ttft_efficiency.py -q --no-cov --tb=short -o addopts="" --timeout=180
python -B -m pytest tests/tools/test_pass_audit.py::test_worker_compiles_and_runs_unicode_paths_with_ascii_parent -q --no-cov -o addopts="" --timeout=180
```

Use new output paths for any reruns. Preserve JUnit XML, skipped-test reasons and logs alongside the exact source manifest. The [engineering guide](Aether-Engineering-Changes.md) describes safe protocol 2 recovery.
