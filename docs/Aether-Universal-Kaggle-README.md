# Aether universal optimization study on one Tesla T4

[Download the 15 executable cells](https://raw.githubusercontent.com/iamkaleemsajjad-hue/Aether/W/benchmark/Aether-Universal-Optimization.ipynb) · [Read the benchmark code](../benchmark/research_t4) · [Inspect the earlier CPU trials](../research/t4/evidence)

**Run the current notebook from W.** The v1.3.5 tag predates uniform FP16 packing and the device audit. All three [FP16 artifacts passed CPU numerical admission](../research/universal/fp16-admission/README.md). GPU execution and kernel results for this revision still need a physical T4 trial. The [September notebook](../benchmark/results/benchmark_results.ipynb) and [first study](Aether-inference-study.docx) are historical evidence. The Linux comparisons in this release use CPUs. [Read the complete evidence index](../research/universal/README.md).

### Reproducing the rotary experiment

The original notebook checks out a fixed revision. That revision predates
the [version 3 rotary experiment](gpu-research/Aether-Decode-Kernels.md#gpu-experiment-and-acceptance).
To evaluate a checkout containing version 3, pin its full commit in cell 2,
verify the detached source and start a **new** output directory. The worker
rejects uncommitted experiment code. Retain the original notebook and its
outputs for historical replay. Avoid mixing records across protocol versions.

Stage 12 adds a separate `fused_rotary` ablation on SmolLM2 and Qwen3.
Check its per-layout bitwise comparisons and measured call counts before
using timing results. GPT-Neo uses learned positions and has no such trial.
The default Aether path remains the control.

## Start from a clean Kaggle session

1. Download the linked file as `Aether-Universal-Optimization.ipynb`. In Kaggle Code, create a new notebook and use **File → Import Notebook** to upload it. Enable Internet access and a Tesla T4 accelerator. Check your accelerator quota and free scratch space. No input dataset, token for these public models, local AEG or preinstalled Aether package is required.
2. Start with a fresh kernel. Run cells 1–4 in order before importing a CUDA library in any other cell. On a two-T4 host, the first allowed T4 is selected by default and every child must see exactly one matching UUID as logical device 0. The other device must stay unused. There is no CPU fallback in this notebook.
3. Inspect the GPU name, PCI address, UUID, driver, free memory, CUDA runtime, Torch version, Python, CPU and RAM printed by cell 1. Check the exact Git hash, both package checks and the editable import path printed by cells 2–4. Keep both environments separate. If the optimized installation fails, its traceback and failed workers remain part of the output.
4. Run cells 5–15 in order in the same session. A complete trial loads many independent workers and writes large traces. Do not launch another job on the selected GPU. If using **Save Version → Save & Run All**, that is a separate full run. Download its own ZIP and preserve its job identity. A session timeout can destroy scratch files.
5. In the **Output** panel, download the file matching `aether-*-results.zip` under `/kaggle/working`. Read `validation.json` and `SUMMARY.md` before any figure. Keep the full directory for incomplete runs. A ZIP alone does not certify a comparison.

## How to tell which GPU ran inference

For physical GPU 1, set `T4_INDEX = 1` in cell 1 **before running anything**. Leave it at `None` for automatic selection. The notebook respects the inherited visibility mask. A request outside the allocation fails. Use a fresh session for any change. [CUDA visibility](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html) renumbers the selected card as logical `cuda:0`. Match UUIDs across processes. A second idle GPU is expected.

* Cell 1 runs a synchronized FP16 matrix multiplication. Cells 3 and 4 repeat it in the actual worker environments. This checks the installation only.
* Cells 5 and 6 perform host downloads, graph conversion, serialization and CPU admission. An idle GPU here is normal.
* From cell 7 each successful inference worker runs an extra untimed two-token request after its measurements. The audit observes the original device tensors at the Aether forward return, Transformers forward return or vLLM logits producer. It checks the worker UUID, parameter residency, live CUDA allocations and both prefill and decode logits. The audit verifies a short request for that worker. It cannot establish that every operator of every timed shape ran on the GPU.
* During long quality and warmup jobs the launcher prints device-wide memory and [sampled utilization](https://docs.nvidia.com/deploy/nvidia-smi/index.html). A zero sample can miss short work. Timing workers do not run this poll. Inspect cell 11 traces for actual kernel events where available.
* Cell 13 exports `gpu_audit.csv`. Check `status`, `verified` and `uuid`, then check `qualified` in `benchmark_results.csv`. Qualification requires matching evidence for candidate and reference across both timing blocks, memory and quality. A successful device probe alone cannot qualify speed results. The raw `generation_device` record includes the two logits shapes, dtypes, allocated bytes, process ID and token IDs.
* GPT-Neo may be rejected by the [vLLM 0.10.2 registry](https://github.com/vllm-project/vllm/blob/v0.10.2/vllm/model_executor/models/registry.py). Keep unsupported records. A GPT-NeoX substitution would change the workload. Inspect failed Inductor comparisons even when greedy IDs match.

## Other computers

Use `aether hardware detect` to inspect inventory. For a compatible source model or portable AEG, `Runtime()` prefers available accelerators. To require a device, use `Runtime(RuntimeConfig(execution_devices=["cuda:0"]))` for CUDA or ROCm, or `["mps"]` for Apple MPS. Import both classes from `aether`. A compatible Torch build and driver are required. Inspect `result.metrics.kernel_target` and `result.metrics.extra` after generation. Explicit CPU requests and CPU-only artifact contracts remain supported. The Kaggle workload intentionally rejects other hardware.

## Source identity and installation

The notebook runs the following checkout in a new temporary directory. The detached parent worktree at `e96aaa3b97f7f2bfb15dec604b626bc615bcbbf8` is the previous-executor control. It consumes the **same newly built artifact** as the current executor. A shallow clone can lose this history.

```bash
git clone --branch W --single-branch https://github.com/iamkaleemsajjad-hue/Aether.git Aether
cd Aether
git checkout --detach 6b48cc1742493920e208c2c460417139017c5e82
git rev-parse HEAD
```

Cell 3 installs uv 0.9.18 in scratch, creates Python 3.12.11 environments and installs the exact Linux wheels in [base.txt](../benchmark/research_t4/base.txt) and [optimized.txt](../benchmark/research_t4/optimized.txt). It installs Aether from the detached source with `uv pip install --python <base-python> --no-build-isolation --no-deps -e <checkout>`, runs `pip check` and checks the resolved module path. Both locks target Torch 2.8.0, CUDA 12.8 and Transformers 4.57.3. Dependency resolution is distinct from a successful device test. Keep the driver and actual versions in the results.

Cell 4 tests vLLM 0.10.2 in the second environment. This release supports Turing and lists native Llama and Qwen3 implementations. The current TensorRT-LLM hardware matrix excludes Turing. GPT-Neo is different from GPT-NeoX. The worker attempts the original GPT-Neo checkpoint and records a failed or fallback implementation explicitly. See the [implementation and source review](../research/t4/references.md). Native vLLM results require actual parameter placement on the selected card, full logits and matching IDs. Its preallocated pool uses a 0.40 utilization target, one tensor-parallel rank, no prefix caching, a 1,536-token context limit and at most 16 sequences. That pool is part of its footprint.

| Snapshot in cell 5 | Immutable revision | Model class |
|---|---|---|
| HuggingFaceTB/SmolLM2-135M-Instruct | `12fd25f77366fa6b3b4b768ec3050bf629380bac` | LlamaForCausalLM |
| Qwen/Qwen3-0.6B | `c1899de289a04d12100db370d81485cdf75e47ca` | Qwen3ForCausalLM |
| SummerSigh/GPTNeo350M-Instruct-SFT | `41ffbc30deb85c1f54a12f95dccc197642cf8752` | GPTNeoForCausalLM |

Cell 5 checks revision, architecture and Git or LFS digests, then freezes the prompt IDs, continuation and SHA-256 of each selected file. Workers verify the same local snapshots offline. Cell 6 uses `CompilerConfig(targets=["cuda_sm70"], precision="FP16", quality_mode="require_hf")` and a fresh output path per model. The portable SM70 contract covers the T4’s SM75 capability. Compilation verifies the tensor index, selected target, manifest, source tokenizer and admission report. Review actual storage types separately from effective compute precision. Admission runs source and candidate checks and does not by itself verify the CUDA executor.

## Exact execution order

The linked notebook contains every command, including setup and export. After cell 4, these are the calls in cells 5–15. The `stage` helper runs `<base-python> -m benchmark.research_t4.run <name> --work <scratch> --out <output>` from the checked-out repository. Run each cell once. The first call creates the directories and later calls reject changed revisions and reused worker records.

| Cell | Notebook command | Evidence to inspect |
|---|---|---|
| 5 | `stage("download")` | Three source manifests and original input IDs |
| 6 | `stage("compile")` | Duration, bytes, peak process tree, tensor index, gate and target |
| 7 | `stage("quality")` | Greedy IDs, first mismatch, teacher and free logits, fresh versus cached prefixes |
| 8 | `stage("warmup")` | Independent calibration probes, separate from measured calls |
| 9 | `stage("time")` | Cold shape, warmups, per-request times, all output rows and one-token probes |
| 10 | `stage("memory")` | Loading, incremental peaks, KV and phase probes where accessible |
| 11 | `stage("kernel")` | Separate instrumented workers and compressed Kineto traces |
| 12 | `stage("ablation")` | QKV packing, gate packing, output projection and activation storage toggled individually |
| 13 | `stage("validate")` | Missing jobs, errors, mismatched IDs, qualification and raw tables |
| 14 | `stage("plot")` | Plots and the ledger of available measurements |
| 15 | `stage("report")` | Executive summary, final device inventory and downloadable archive |

## Which engine ran

The experimental checkout contains both the protocol and runtime. The notebook pins the last executable revision. Publication files live on W. The immutable [worker source](https://github.com/iamkaleemsajjad-hue/Aether/tree/6b48cc1742493920e208c2c460417139017c5e82/benchmark/research_t4) defines each workload.

| Record key | What the worker runs | What can disqualify a result |
|---|---|---|
| reference | Original Torch model with explicitly eager attention and cached manual greedy selection | Requested attention differs from the resolved implementation |
| manual | Original Torch model with default attention and manual cached greedy selection | May resolve to eager and overlap the reference. Inspect the recorded backend |
| transformers | The same model with GenerationMixin.generate | Any unmatched row, token count or policy |
| inductor | Dynamic full-graph forward through torch.compile, Inductor default mode, fresh compiler cache, one compile thread, 32 recompilations maximum | Graph break, exhausted guards, no captured operations or graph creation inside warm trials |
| vllm | Separate vLLM process with tensor parallel size one | Unsupported architecture, fallback class, missing raw logits or unavailable allocator |
| aether | Portable Torch execution from the freshly compiled AEG | Missing admission, mixed placement or invalid storage |
| prior | Previous executor loading the same AEG | Mismatched artifact or source digest |

The Inductor cold-shape time includes any lazy compilation. The CPU recovery experiment uses fixed 40-slot decode for two architectures. It is a separate experiment. The notebook uses dynamic full forward on CUDA. A device mismatch, failed worker or unsupported checkpoint must stay visible. Inspect the worker logs and graph counts before attributing any effect to compilation.

## Read the experiment fairly

All six engine configurations receive identical unpadded token IDs, ordinary causal positions, greedy decoding, cache enabled and fixed output length with EOS stopping disabled. Transformers uses its generation API. The manual control drives the same Hugging Face class with a cached loop. Both use last-logit projection where exposed. No timed text decoding or re-tokenization is allowed. The previous Aether executor is an extra control, excluded from competitor rankings.

* For each checkpoint, use 256 input and 128 output tokens at batches 1, 2, 4, 8, 16. Add single requests at 32/128, 1,024/128, 256/32 and 256/512. Record aggregate and per-user throughput. Each of two process blocks uses a seeded order, reversed in the second block. Every shape gets a first call, three warmups, ten synchronized measurements and five separate one-token requests per block. The first call on a new shape may follow other shapes.
* Quality uses 16 continuation positions at each of the three input lengths. Compare raw vocabulary rows in float64 and retain per-position KL, cosine, absolute and relative error, perplexity, top-two margin and top-1 match. The gate requires maximum KL ≤ 0.01, minimum cosine ≥ 0.999, mean absolute error ≤ 0.1, absolute relative perplexity drift ≤ 1%, matching top-1 predictions for all scored positions and identical greedy IDs. The timing audit checks every generated row. A vLLM hook failure can leave normalized log probabilities for diagnosis only. A passed short probe does not establish long-context quality.
* The one-token latency is a separate synchronized request. The per-output-token estimate subtracts that median from the full median and divides by the remaining tokens. Neither is a streamed timestamp. Separate prefill and cached-step probes include host logit readback where available. P95 needs 20 observations and P99 needs 100. Bootstrap intervals describe the sampled calls, which share two workers. They cannot measure host-to-host variability.
* RSS is sampled. Summed process-tree RSS can count shared pages twice. Torch allocated, reserved, inactive splits, KV backing storage and device-wide NVML samples have different scopes. Treat missing counters as unavailable. Inspect in-process allocator visibility for vLLM. Kernels can overlap, profiler ranges can nest and Python launch intervals are not GPU idle time. SM occupancy and DRAM bandwidth need independent hardware counters.
* Interpret the Pareto frontier only within a qualified model and shape. Check precision, placement, source, admission, memory, greedy agreement and fallback status. A starred plot series is descriptive only. An ablation with no active mechanism or mismatched IDs cannot establish a quality-preserving speedup.

## Outputs and recovery

The ZIP contains `benchmark_results.json` with raw workers, `benchmark_results.csv`, `memory_results.csv` when memory exists, `compilation_results.json`, `correctness_results.json`, `validation.json`, `environment.json`, source manifests, job specifications, records, logs, traces, kernel profiles and figures. Store the archive with the Kaggle version ID. Large source weights, interpreters and AEG binaries live in scratch and are rebuilt from the pinned inputs.

| Symptom | Action |
|---|---|
| No T4, wrong UUID, driver or CUDA initialization error | Restart with a compatible T4 image. Retain the failing inventory. Never substitute a P100, use another visible GPU or bypass the guard. |
| Network, wheel or dependency error | Check Kaggle Internet access, scratch capacity and wheel availability. Keep the install log. Changing a pin requires a separate versioned experiment. |
| Missing snapshot, hash mismatch, failed admission or unsupported class | Inspect `sources`, `records` and `benchmark_logs`. Retain the failing worker. Never switch revision or relax admission. |
| Out of memory or interrupted process | Preserve partial outputs. Inspect per-stage peaks, non-Torch users and pool reservation. A smaller matrix or changed pool belongs to a separate diagnostic run. |
| No CUDA trace, access denied or missing counter | Inspect Kineto and CUPTI errors. Keep host ranges and synchronized timing. Leave device metrics unavailable. |
| Timeout or duplicate output | Save existing files before restarting. With the original session still alive, run cells 13–15 on the partial records if available. Start a new trial from cell 1 for a clean repetition. |

## Compare with the new CPU runs

See the [model matrix](../research/universal/architecture_matrix.csv) and [trained measurements](../research/universal/benchmark_results.csv). The local matrix uses untrained fixtures. The CPU trials use separate hosts, FP32 and batch one. Neither provides an estimate of T4 speed. The notebook retains the full nine-shape workload for all three real checkpoints. A timeout leaves partial evidence and may require a new Kaggle session. A partial run must keep its own identity.

## Independently executed CPU checks

[Run 50465934213](../research/t4/evidence/50465934213) preserves a failed GPT-Neo admission. [Run 50467416342](../research/t4/evidence/50467416342) repeated the suite after validating legacy masks. The second run uses FP32, batch one, a 32-token prompt and eight generated IDs. Its fourth row per model is the earlier executor. It provides no vLLM or T4 results. The [workflow](../.github/workflows/t4-cpu-evidence.yml), [collector](../research/t4/collect_cpu.py), [initial audit](../research/t4/initial-audit.md) and [local paired experiments](../research/t4/local/paired_cpu.json) document that separate evidence.
