# Engineering changes and reproduction guide

Base `11545d105653d04fe2cbf93ed8be3dd0532b1a06` on W. All edits are local. No source commit, push, tag, public release, new serving route or dependency installation into the project is part of this patch. The numerical thresholds and original benchmark notebook remain unchanged.

The local review bundle `build/t4-forensics/Aether-GPU-Research.zip` contains the reports, derived tables, changed files and selected dependencies for reading the experiments. Its `working-tree.sha256.json` identifies the base, lists local edits and fingerprints the included files. This is a review snapshot. Running it requires the rest of the checkout and the stated dependencies. The original Kaggle evidence, private checkpoint files and machine-specific caches are excluded.

## Runtime and compiler

Paths in this table begin at `src/aether/`.

|File|Change, rationale and remaining risk|
|---|---|
|`runtime/torch_engine.py`|`_projection_probe_shapes` now enumerates contiguous, bias-free consumers of `_matmul`. `_resolve_projection` uses signed probes, reference fallback and no unused vocabulary or MoE work. `_forward_device` handles deterministic-algorithm changes. `generate_batch` includes private, disabled-by-default deferred greedy readback for a bounded no-stop request. Rotary table checks survive optimized Python. Optional device/RSS probe failures are observable in debug logs. The numerical and timing risks are documented separately.|
|`runtime/kernel_strategy.py`|`ShapeClass.of` adds exact geometry to version 2 keys. `projection_workspace_bytes` estimates temporary storage before probe construction. `choose`, `_resolve`, `_measure` and `_time_candidate` reject unsafe timing and non-equivalent kernels. `_synchronize` reports failure. Persistent alternative revalidation checks the representative tensor without retiming. No unmeasured shape inherits the largest tactic.|
|`backends/hardware_backends.py`|Correct the NVIDIA SM 12.0 family label in the backend description.|
|`backends/hardware_detector.py`|Keep SM 12.0 identification aligned with Blackwell in detection metadata.|
|`core/constants.py`|Correct the public display label while preserving target IDs.|
|`compiler/aeg_format_v2.py`|Correct the SM 12.0 description. Artifact identifiers and wire format stay intact.|
|`compiler/stage3_targeting/hardware_profile.py`|Remove unsupported board throughput, capacity and interconnect guesses from the SM 12.0 profile. Use published architectural shared-memory limits. No FlashAttention performance assumption.|
|`compiler/stage2_optimizer/pass16_green_energy.py`|Skip an energy estimate for SM 12.0 without board-specific power and bandwidth. Emit the reason. No speed or energy gain claimed.|

The original calibration allocated full-vocabulary prefill outputs even though the head directly called `_linear`. The unused allocation is structurally removed. The remaining upper bound covers probe tensors, not an entire allocator or vendor workspace. The strategy screen is stricter on its own inputs and is not a proof for every weight or history. [Memory accounting](Aether-GPU-Memory-Architecture.md) and [before/after data](Aether-Performance-Comparison.md) distinguish observed results and pending GPU validation.

## Benchmark infrastructure

|File under `benchmark/`|Purpose and observed defect|
|---|---|
|`projection_study.py`|Run a seeded full-generation CPU fixture in an isolated process with process high-water marks, seven repeated latencies, original IDs and prefill digest.|
|`grouped_decode_study.py`|CPU-only operator comparison using native, grouped and native-again order. Report raw durations and positive allocator activity separately.|
|`research_t4/recovery.py`|Separate controller and worker locks, identity checks, capture hashes, completed-shape checks and archival of superseded attempts. The original duplicate guard left no recovery path.|
|`research_t4/run.py`|`launch`, `execute` and `_execute` create versioned jobs. `inspect_environment` probes in a short-lived process and records the isolated vLLM installation plus execution flags. Compare Git, checkpoint, manifest, environment, physical GPU, path, seed and prior executor identity. Add explicit resume and retry.|
|`research_t4/worker.py`|`run_job` records interrupted state, verifies input digests and admission, preserves partial cells, separates first-shape and warmed request memory, warms the exact profile workload, records actual strategies, checks interventions and saves additional ablation evidence.|
|`research_t4/telemetry.py`|Synchronize before the initial snapshot and CUDA peak reset. Keep polling and phase probes separate from throughput workers.|
|`research_t4/report.py`|`aggregate` retains descriptive measurements and exposes timing, device, source, compilation, numerical, token and memory status. Require valid oracle timings, stable outputs, paired memory, valid cache and graph evidence where applicable. Include block medians, variation, intervention provenance and unsupported rows. `csv_table` atomically refreshes exports, including header-only results for absent measurements.|
|`research_t4/adapters.py`|Bind the two new private experimental paths only in designated ablation workers. The control still uses TorchAEGEngine.|
|`research_t4/grouped_attention.py`|View groups of query heads as independent rows of a KV head. Masked, local, softcapped, ALiBi, MHA and prefill work stay on the original path. No production selection.|
|`research_t4/neo_diagnostics.py`|`history`, `inspect_blocks` and `_attention_pair` reconstruct a real checkpoint prefix, require a matching eager block and separate errors without accumulating unrelated changes. `_Prefix`, `_decode_block` and `_decode_logits` hold past states fixed, substitute attention and GELU independently, verify restoration and compare the complete vocabulary at a requested continuation position.|
|`research_t4/trace_attribution.py`|Stream large GPU traces, pair kernel correlations to the launch thread and label unmatched events. Reconcile every generation record's kernel count.|

## Recovery contract for future experiments

`protocol.save` already used a temporary sibling followed by replacement. Protocol 2 preserves that behavior and adds whole-worker recovery. The runner still rejects existing destinations without explicit recovery. Download and compilation always require fresh work. A partial JSON result cannot override a missing or conflicting independent job identity. Terminal failed and unsupported records remain unless explicitly retried. A successful worker with a genuine numerical difference is an observation. A retry cannot be used to select a favorable output.

A restarted process receives new strategy and Inductor cache directories. Older job, record, log and trace files are retained in `attempts/<worker>/<attempt>/`, separate from active records. A stage lock and a worker lock prevent concurrent writers and orphan races. Preserved successful workers are reused only when required files and job identity agree. Corrupted experiment metadata or changed hardware requires a fresh experiment. A notebook reset that removes temporary sources, the prior checkout or AEGs cannot be repaired by a results ZIP alone.

After an authorized clean revision of this patch is available, start a **new** trial from that source and record its exact SHA. The historical notebook intentionally pins an older revision. Use a new copy of its setup with the authorized pin, including the same base and optimized interpreters. The runner requires the verified source and the same folders on resume. In a Kaggle session with `PY`, `WORK`, `OUT`, `REPO` and `run` already initialized, the following resumes the interrupted stage of a protocol 2 experiment.

```python
run(PY, "-m", "benchmark.research_t4.run", "memory",
    "--work", WORK, "--out", OUT, "--resume", cwd=REPO)
```

Add `--retry-failed` only to deliberately repeat failed or unsupported workers and retain their history. Repeat validation, plotting and reporting after recovery. Plotting uses the validated numerical rows. If a panel no longer has observations, its earlier image is retained under `attempts/figures/`. A separate digest binds an ablation to its original Transformers trace, so rerunning quality can invalidate an old ablation. No recovery command should target the December folder. Its original protocol lacks the new identity fields. Missing measurements require a new paired trial. Recompute from raw jobs and report failed attempts alongside replacements.

## Tests, documentation and rollback

### Portable CPU follow-up on 21 December 2026

The [CPU projection study](Aether-CPU-Projection-Study.md) records the independent
Windows CPU experiment. It uses previously compiled diagnostic FP32 artifacts.
The original Tesla T4 records predate these changes.

* `core/weight_store.py` and `runtime/aeg_loader.py` assemble compatible projection
  groups in loader-owned storage. Adjacent raw FP32 matrices share one read.
  Encoded data still goes through its codec. Portable dense loads arrange
  rectangular feed-forward weights so their execution transposes are contiguous.
* `runtime/torch_engine.py` checks the owner, strides, dtype, offsets and full
  extent before allowing CPU FP32 to reuse the storage. Other uploads still
  allocate a destination. Uniform batches can broadcast contiguous position
  ranges. Uneven batches retain per-sequence gathers.
* `runtime/kernel_strategy.py` excludes padded CPU FP32 candidates and transposed
  multirow CPU FP32 products. Both the live tuner and persisted choices use
  the same filter. The strategy key advances to version 3.
* `quantization/formats.py` and the GGUF and MLX readers in
  `compiler/stage1_ingestion/` shift widened BF16 codes in their own private
  uint32 allocation. This preserves the FP32 bit patterns without a second
  output-sized temporary.
* `benchmark/projection_study.py` accepts a dense AEG and a reference-ID
  request. `tests/unit/test_projection_storage.py`, `test_dequantize_ownership.py`,
  `test_decode_strategy.py` and `tests/tools/test_cpu_projection_study.py` check
  storage, layout, exact values and reporting.

These edits leave the on-disk format and public loader signatures unchanged.
The local experiment retains the pre-change modules and hashes for replay.
To isolate calibration alone, use the existing `AETHER_DECODE_CALIBRATION=0`
control in a new process. That switch does not change storage layout.

### Earlier GPU protocol work

* `tests/unit/test_decode_strategy.py` covers exact geometry, budget, admission, barriers, persistence, deterministic control and missing rotary tables. `tests/unit/test_decode_kernel_selection.py` exercises selection, fallback, no unused head, stops and token behavior. `tests/unit/test_riscv_and_hardware.py` checks the corrected profile.
* `tests/tools/test_research_recovery.py` exercises partial jobs, environment drift, unsupported and failed states, duplicate writers, archive preservation, changed traces, corrupted raw data, memory and numerical isolation. `tests/tools/test_attention_experiments.py` covers MQA/GQA, batch shapes, reserved storage, masked fallbacks and asynchronous trace correlation.
* `.gitignore` protects the local Tesla T4 folder. `benchmark/README.md` links to the eleven reports and derived tables under `docs/gpu-research/`. Private forensic files, checkpoint downloads, interpreter overlays, traces and test logs remain inside ignored `build/t4-forensics/`.
* Run `AETHER_DECODE_CALIBRATION=0` in a fresh process for a reference projection control. To reproduce the previous algorithm, use the saved clean snapshot or a separate checkout of the measured SHA and a new cache directory. Neither option mutates the original evidence. The grouped and deferred variants are benchmark-only. No production feature flag or public entry point was added.

See the [regression report](Aether-Regression-Test-Report.md) for measured validation and incomplete work. The server's legacy Rubin-named routes, speculative future hardware profiles, MLA planning labels, full cross-backend qualification, an executable general-purpose arena planner and the causal T4 layer replay remain open.
