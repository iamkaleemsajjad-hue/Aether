# Engineering review and release boundaries

## Verdict

Aether has two independent CPU executors with measured, workload-specific improvements. The strongest repeatable evidence in this experiment concerns the **optional Native output projection**. Across six model and shape combinations its median paired latency ratio favored packing by 1.143× to 1.520×. This corresponds to roughly 12.5% to 34.2% less time when converting each reported ratio to its reciprocal. The effect applies only after the lossless representation, instruction set and local reduction checks pass. It is a comparison against the same ordinary executor.

The three final trained comparisons favor Aether Torch over the measured compiled-decode control for median request throughput. llama.cpp remains a particularly strong baseline for decode, memory and the two smaller models. The independent Vulkan result uses a different numerical contract. No CPU-to-GPU ranking, cross-platform speed claim, full-graph Inductor claim or general model quality guarantee is warranted.

Read the [executive summary](Aether-Universal-Optimization-Research.md), [all isolated results](Aether-Competitive-Benchmark-Report.md), [sensitivity and longer replay](Aether-Extended-Numerical-Replay.md) and [reproduction guide](Reproduction.md) together.

## Provenance and scope of review

| Item | Recorded identity or boundary |
|---|---|
| Development base | Branch W at e603f50c6379f77fa5e92605a9031f0ca104824b with local changes already present before this round |
| Historical control | Local tag v1.3.5 at 768c1a30598e841955b8a5b18bd0314232c53453, runtime replay on the same admitted artifacts |
| Immediate prior | A backup of 772 files made before this round. Its Python runtime digest was 134c1a045ac16ea4bc1712dc12c35e7f20c601c255dd8358d483a36b2768a4f4 |
| Measured final runtime | 1d522d6e3136208a1d3e8c8b7ba9334f89cec8c593eda5c60c19b43751c0878a |
| Measured benchmark Python | 9410a215241f886ba26c410ea121834cffe34aa8df03b49025b280de1b3402c5 |
| Source archive | build/universal-inference/final-source.zip, SHA-256 20d8765a5b3ddc278d215b5c371ce4c5fcc758956102ebe5ad920486584c1938. All 734 payloads were read back. Both measured Python digests match. |
| Raw evidence | build/universal-inference/Aether-Universal-Inference-Evidence.zip, with CHECKSUMS.json and an adjacent SHA-256 file. It preserves earlier snapshots, original arrays, tool output, logs, derived tables and reports. No learned checkpoints or compiled libraries are distributed. |
| Historical experiment | The separate Aether benchmark on tesla T4 directory remains ignored under the root .gitignore. It was not used to validate the local CPU changes. No branch was merged, tagged, committed or pushed in this round. |

[Inventory](tables/source-files.csv) covers 699 source files and notebooks across runtime, tests, benchmark, scripts and tools. [Import edges](tables/import-edges.csv) contains 8,550 records. The source comparison identifies 668 identical files, 19 additions and nine modifications relative to the immediate backup. Three historical notebooks lacked a backup digest and were marked accordingly. Static indexing is not line-by-line proof of semantic correctness. The [KVLM inventory](tables/kvlm-source.csv) covers 155 pinned external files. The comparison does not attribute older admission or architecture fixes already present in the working tree to this round.

## Implementation and rollback

Paths in this table are relative to the checkout. Runtime modules are relative to src/aether. New paths leave ordinary execution available. No new mandatory serving dependency was introduced.

| Source | Prior behavior and change | Safety, evidence and rollback |
|---|---|---|
| kernels/native_cpu.py | Added independently gated row and column binary16 storage readers. The column projection widens adjacent values to FP32 and accumulates in the locally checked order. | Requires a compatible ISA and local symbol. Revert to the original FP32 BLAS route when unsupported. A different reduction failed the initial equality test. |
| runtime/native_projection.py | Adds an explicit private column-head layout with bounded encoding, tied-table handling and separate untied embedding packing. | Require input bit round-trip, signed probes, finite output and local speed check. [Six paired Native workloads](Aether-Native-Performance-Report.md) improved. Conversion peak rose. Disable the packed arm or load a new ordinary engine. |
| runtime/cpu_engine.py | Retains ordinary provider dispatch, allows the qualified vocabulary route, avoids copying the already overwritten RoPE region and permits in-place bias only for a private output. | Multi-row use restores the ordinary FP32 layout. Trained end-to-end and unit tests cover correctness. Individual write savings are not isolated speed results. |
| runtime/packed_decode.py | Extends exact upper-word storage with exact binary16 and selective embedding expansion. Retires the previous head before building a second table. | Keeps existing MKL, layout, thread, inference-mode and provider checks. One shorter shape had a losing median. Use ordinary Torch for an ineligible plan. |
| runtime/onnx_export.py | Streams ordered external initializer slabs, shares equal effective masks in a single call and avoids an unconsumed final step on a private cache. | Four matching Pythia-70M export hashes and a reproduced boundary case. Caller-owned cache progress is retained. See [export memory](Aether-Memory-Optimization-Report.md). |
| runtime/spec_decode.py and runtime/torch_engine.py | Limit verifier conversion to needed suffixes and fork live state with append capacity instead of duplicating excess storage. | Causal verification and isolated cache ownership are preserved. The ordinary generator is the reference route. No independent GPU claim. |
| runtime/prompt_lookup.py | Adds bounded request-local suffix search, target verification, mismatch correction, cache replay and cost-based backoff. | Explicit block execution only. Block size one gives the serial control. Repeat-rich inputs helped, ordinary prompts yielded zero accepted proposals. See [limitations](Aether-Speculative-Decoding-Report.md). |
| benchmark/trained_cpu.py and benchmark/graph_cpu.py | Independently time ordinary, packed, source, compiled, GGUF and graph paths. Verify CPU devices and artifact binding. | Missing or failed paths remain visible. First call, one-output, request and separate step measurements stay distinct. ORT and OpenVINO both use Aether graphs with host KV. |
| benchmark/lookup_cpu.py and benchmark/kvlm_gpu.rs | Measure the target lookup comparison and a standalone pinned KVLM core experiment. | Keep speculation separate. KVLM results do not qualify for the FP32 CPU ranking. |
| tools/prepare_trained_cpu.py and tools/verify_gguf_weights.py | Reconstruct pinned source inventories and verify conversion mappings including GPT-NeoX QKV and Llama rotated Q/K. | Checked all 17 files offline and 97,483,328 learned values across three models. Fail closed on unsupported layouts. Online fresh installation is not independently certified. |
| tools/paired_storage.py, tools/paired_uncertainty.py and tools/trained_cpu_windows.py | Alternate the first layout in balanced pairs, quantify order sensitivity, select physical cores and record affinity. | Original measured launcher is preserved. Resampling describes a single worker, not deployment variation. |
| tools/trained_cpu_report.py and tools/verify_paired_continuations.py | Verify parent records against original worker data, recompute rates and step medians, replay raw logits and independently check the extended workload. | Raw revalidation reproduced all four published experiment CSVs byte for byte. Missing arrays, recompiled graphs, missing Native kernels and mismatched IDs cannot qualify. |
| tools/plan_trained_cpu.py | Estimate load plus request costs from matching, eligible evidence within a supplied memory budget. | All 12 decisions reproduced. Only produces a local suggestion. It does not install executable code, select a production backend or enforce a memory limit. |

The corresponding regressions are tests/unit/test_aeg_onnx_export.py, test_native_projection.py, test_packed_decode.py and test_prompt_lookup.py, plus tests/tools/test_paired_continuations.py, test_paired_uncertainty.py, test_trained_cpu_report.py and test_trained_cpu_sources.py. The local backup is the rollback reference for default-path changes. Review diffs by file before adopting or reverting any change because unrelated work predates the backup.

## Validation ledger

| Check | Result | Interpretation |
|---|---|---|
| First repository suite, all-tests.log | 6,292 passed, 81 skipped, one failed | The Unicode worker compiled successfully. Its numerical stage reported 521,183,232 bytes available against 403,081,728 estimated plus 134,217,728 headroom. It fell short by 15.37 MiB. No limit was lowered. |
| Tools and security, tools-security-rerun.log | 246 passed, 23 skipped | The same Unicode worker test passed with sufficient free memory. |
| Standalone repository rerun, regression-standalone.log | 6,307 passed, 81 skipped, two warnings in 584.75 s | Overall exit code zero. Hardware, network and optional dependency skips remain untested. The Unicode test completed in 8.93 s. |
| Further report, pairing and provenance checks, replay-guard-tests.log | 33 passed | Includes late changes to recording checks and resampling after full-suite collection. The counts overlap and should not be added. |
| Generated model fixtures | 36 of 36 executable families passed a CPU probe and load | 248/248 generated decisions per CPU candidate and five encoder probes. Four additional registry entries are unsupported. [Per-family records](tables/fixture-metrics.csv). |
| Trained work | Three dense decoder comparisons plus separate MiniLM hidden-state verification | The 30 latest control rows passed 32+8. Seven identified blocks supply 70 qualifying rows. Nine older rows remain incomplete. All 36 release-replay workers passed their tolerance gates. |
| Additional trained stress check | 60 passing Aether rows, 21 reference rows and 24 unsupported Native batch rows | Every tested single-stream and Torch batch ID matched PyTorch. The [separate workload ledger](tables/stress-validation.csv) covers 105 rows. No timing rank. |
| Derived statistics | 79 recorded engine rows replayed, including nine incomplete. All four CSVs reproduced. | No imputation of absent timings. Probe equivalence is separate from quality on real tasks. |

The full evidence archive has SHA-256 a06d1677ca844100d7a5620cd67f4731bbb9d796fb3d8d537bfba943b66ad20c. A subsequent review changed two dictionary constructors in tests/unit/test_prompt_lookup.py to equivalent literals. The smaller source-and-reports archive includes that test-only cleanup, the current inventory and the final review log. Neither runtime nor benchmark Python digest changed. Its 47-test review passed in 5.25 seconds. The CI syntax and undefined-name checks and public API stub check passed locally. On changed Python files the broad advisory Ruff profile reports 241 diagnostics, down from 243 for the backed-up files. These remain in native_cpu.py, cpu_engine.py, spec_decode.py and torch_engine.py. The diagnostic categories all existed before these edits.

No fresh GitHub Actions run is implied by local tests. Native instruction dispatch on other CPUs, device execution, stress under service concurrency, model-specific quality and published claims all need separate validation.

## Failures and what remains open

1. **Cold memory.** Encoding overlaps the existing source. The largest measured load increase over ordinary execution was about 52 MiB on Pythia-70M. Do not enable packing on a budget that covers only its steady state. Validate a staged or persistent sidecar independently before changing this tradeoff.
2. **Speed regressions.** Pythia-14M Torch packing lost four percent or more in some individual trials, with a median paired ratio of 0.982. Ordinary Tiny-LLM Torch also lagged v1.3.5 in both orderings. More process blocks under controlled clocks and measurement of Python dispatch, cache misses and bandwidth are needed to explain the regression. No unsupported cause is assigned.
3. **Earlier incomplete attempts.** Tiny-LLM encountered a RAM guard and a missing tokenizer asset. A complete source later passed without bypassing admission. The first nine-engine pilot lacks a benchmark digest. Performance during the Rust build is labeled exploratory. Stock KVLM rejected the Pythia vocabulary and over-requested Tiny-LLM context. Only an explicitly adapted copy ran the latter.
4. **Numerics.** Bit-preserving storage is distinct from identical reduction order for all possible inputs. Signed probes, trained trajectories and source tolerances constrain the observed rows. Distributional quality on new corpora, very long continuations and stochastic decoding across devices remains open.
5. **Portability.** CPU AEG reuse succeeded on the compatible tested paths. There is no new cross-machine executable cache, verified CUDA or ROCm result, general Vulkan executor, compatible DFlash/DSpine draft, or matched vLLM/TensorRT-LLM experiment. The [hardware matrix](Aether-Hardware-Compatibility-Matrix.md) and [family matrix](Aether-Model-Family-Validation-Matrix.md) retain those limits.

The appropriate next decision is to validate the eligible CPU layouts on independent machines and larger real checkpoints. Preserve the original source and each experimental arm until that validation supports a deployment default.
