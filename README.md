<p align="center">
  <a href="https://aethercompiler.vercel.app/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="logo/aether-dark.svg">
      <source media="(prefers-color-scheme: light)" srcset="logo/aether-light.svg">
      <img alt="Aether Runtime Logo" src="logo/aether-light.svg" width="336" style="max-width: 100%;">
    </picture>
  </a>
</p>

<h1 align="center">Aether Runtime</h1>

<p align="center">
  <strong>Compile supported models. Run portable AEG artifacts on compatible backends.</strong>
</p>

<p align="center">
  Aether is an open-source AI model compiler and high-performance inference runtime.<br>
  It ingests supported model graphs from HuggingFace, GGUF, SafeTensors, and ONNX and produces a portable<br>
  <strong>Aether Execution Graph (AEG)</strong> containing the graph, weights, and execution contracts.<br>
  CPU AEG execution is framework-free; accelerator execution requires a compatible installed backend.<br>
  Hardware profiles describe compilation targets, with executable, portable, and planning-only status recorded separately.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg?style=flat-square" alt="License: Apache 2.0"></a>
  <a href="pyproject.toml"><img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python 3.10+"></a>
  <a href="benchmark/results/BENCHMARK_RESULTS.md"><img src="https://img.shields.io/badge/GPTNeo_B16-1%2C563_tok%2Fs-orange?style=flat-square&logo=speedtest&logoColor=white" alt="GPT-Neo batch 16 aggregate throughput"></a>
  <a href="benchmark/results/BENCHMARK_RESULTS.md"><img src="https://img.shields.io/badge/GPTNeo_B16_vs_Transformers-3.19x-brightgreen?style=flat-square" alt="GPT-Neo batch 16 versus Transformers"></a>
  <a href="hardware_validation_matrix.json"><img src="https://img.shields.io/badge/Hardware-NVIDIA_%7C_AMD_%7C_Apple_%7C_CPU-purple?style=flat-square" alt="Hardware"></a>
</p>

<p align="center">
  <a href="#benchmark-evidence">📊 <b>Benchmark Results</b></a> &bull;
  <a href="#quick-start">⚡ <b>Quick Start</b></a> &bull;
  <a href="#4-stage-compiler-pipeline">⚙️ <b>Architecture</b></a> &bull;
  <a href="#supported-hardware-targets">🖥️ <b>Hardware Targets</b></a> &bull;
  <a href="#installation">📦 <b>Installation</b></a> &bull;
  <a href="docs/">📚 <b>Documentation</b></a>
</p>

---

## Verified execution and current validation

Supported checkpoints compile to an integrity-verified AEG. CPU inference can
then run without Torch or Transformers. The [validation history](IMPLEMENTATION_STATUS.md)
records measured coverage, skipped hardware tests and model-specific limits.
See the [architecture](docs/mission-architecture-note.md) for the execution paths.

Dense CPU attention now shares one normalized input across Q, K and V. The
[native CPU tests and measurements](docs/mission-native-q.md) cover INT8 query
scales, zero points and FP32 output allocation. Learned position embeddings
retain their table limits through Torch placement and sharding. Calibration
reserves space for the decode step that follows prefill.

Hardware evidence uses three tiers: ✅ recorded physical execution with date and
scope; 🔬 reference/emulation/compile-time checks; 🛠 implemented and awaiting
hardware validation. Incomplete adapters remain explicit. The [generated target
table](#supported-hardware-targets) includes historical Intel UHD DirectML evidence.
Help us validate additional devices with `aether hardware validate TARGET --execute --json`.
Functional tests and recorded benchmarks have separate scopes; neither is a
production-readiness certification.

Default compilation now selects BF16 precision assignment; the other 21 passes
require explicit opt-in. The [measured default-policy correction](docs/mission-default-policy.md)
records exact synthetic A/B numerics, restored native CPU decode dispatch,
artifact reductions and mixed TTFT results. Larger trained-model speed and
component-memory improvements remain to be established.
Ordinary compilation now measures original FP32 Hugging Face output against the
actual CPU and Torch CPU AEG before publishing it. Ordinary loading requires the
bound report. Compilation needs Torch/Transformers; admitted CPU execution remains
framework-free. Explicit diagnostic mode supports uncertified development and
legacy artifacts without waiving recorded failures.
See [the original admission study](docs/mission-numerical-admission.md) and
[the CPU checkpoint follow-up](docs/gpu-research/Aether-CPU-Admission-Validation.md).
Both CPU executors matched 96/96 greedy token IDs on Pythia-70M. MiniLM-L6-v2
passed checks on 38 hidden-state positions and three pooled vectors. The
encoder checks cover the exported backbone. Task accuracy, larger checkpoints
and accelerator execution require independent evaluation.

## Benchmark evidence

**December optimization study.** The [matched FP32 comparison](research/universal/README.md)
measured 32 input tokens and eight generated IDs at batch one. On their
respective Linux hosts, SmolLM2 went from 25.38 to 28.30 tokens/s, Qwen3
from 8.16 to 9.16 and GPT-Neo from 6.45 to 10.56. The baseline here is
the first original-executor run. GPT-Neo still trailed both framework
controls on that host. The [raw samples](research/universal/benchmark_results.json)
include a repeat of the original executor, longer workloads and failed attempts.

- [Research paper](docs/Aether-Universal-Optimization-Research.docx) and [engineering report](docs/Aether-Universal-Optimization-Engineering.docx)
- [Architecture audit](research/universal/architecture_matrix.csv) and [hardware evidence](research/universal/hardware_matrix.csv)
- [Six-configuration Kaggle notebook](benchmark/Aether-Universal-Optimization.ipynb) and [one-T4 guide](docs/Aether-Universal-Kaggle-README.md)
- [FP16 checkpoint admission](research/universal/fp16-admission/README.md) covers all three models on CPU. For a new GPU run, use the six-configuration notebook above and check `gpu_audit.csv` for observed prefill and decode placement.

**Earlier CPU study and single-T4 protocol.** The [pinned CPU run](research/t4/evidence/50467416342)
compiled all three source checkpoints. At batch one with 32 input and eight
output tokens, Aether used less sampled inference RSS than both Hugging Face
controls. It led throughput on Qwen3 only and took longer for a one-token
request on all three. The [earlier attempt](research/t4/evidence/50465934213)
includes a GPT-Neo admission failure and different rankings. These are short
FP32 CPU trials. The new GPU and vLLM comparisons still require a T4 run.

- [Updated research paper](docs/Aether-Inference-Research-Updated.docx) and [engineering changes](docs/Aether-Engineering-Changes.docx)
- [Single-T4 notebook](benchmark/Aether-Inference-Benchmark.ipynb) and [fresh Kaggle instructions](docs/Aether-Kaggle-Benchmark-README.md)
- [Implementation audit](research/t4/initial-audit.md), [research sources](research/t4/references.md) and [paired CPU measurements](research/t4/local/paired_cpu.json)

**What was measured.** The [executed Kaggle notebook](benchmark/results/benchmark_results.ipynb)
records Aether **1.2.8a0**, PyTorch **2.10.0+cu128** and Transformers **5.0.0**.
The host had two Tesla T4s. Each isolated worker could see **one T4** and used
two pinned CPU threads. Requests used greedy decoding, FP16 compute, three
warmups and ten measured calls per setting. The tables describe that September
2026 run. The current checkout has different compilation and validation costs.

**Single requests.** Each row uses a 256-token prompt and 128 output tokens.
Rates include prefill. Within each triple the order is Aether, the manual
PyTorch loop, then Transformers `generate`.

| Checkpoint | Aether tok/s | PyTorch loop tok/s | Transformers tok/s | Time to first token (ms) | GPU reserved (GiB) |
|---|---:|---:|---:|---:|---:|
| SmolLM2-135M-Instruct | 46.18 | 27.32 | 27.06 | 52 / 40 / 43 | 0.633 / 0.318 / 0.295 |
| Qwen3-0.6B | 48.21 | 21.93 | 23.01 | 50 / 50 / 50 | 2.277 / 1.576 / 1.502 |
| GPTNeo350M-Instruct-SFT | 110.77 | 40.06 | 41.27 | 22 / 26 / 28 | 1.143 / 0.863 / 0.836 |

**Batching.** At batch 16, GPT-Neo reached **1,562.72 aggregate tok/s** or
**97.67 tok/s per request**. The manual loop reached 476.01 aggregate tok/s
and Transformers reached 489.17. The narrowest advantage was Qwen3 at batch
16, with 273.35 versus 241.03 tok/s for Transformers. Across 27 matched
settings, the median Aether throughput ratio was 2.04× against the manual
loop and 1.94× against Transformers. These ratios describe these three
models on this machine.

**Trade-offs.** Both baselines use Hugging Face model classes. The manual
loop drives the model and KV cache directly. The other calls `generate`.
Aether loads a compiled AEG and runs its own schedule, using PyTorch operators
on the measured GPU path. It reserved more GPU memory in all three rows and
took longer to deliver SmolLM2’s first token. Peak process RSS was a median
21.8% higher across the 54 pairwise comparisons. The three 64-token greedy
probes matched decoded text, with Aether IDs reconstructed from text.
Those probes cannot establish general quality parity. Equal compute dtype
also leaves room for differences in weight rounding.

### Memory work on W

The dense CPU path now processes prefill attention in query tiles, shares
existing KV heads, reuses the NumPy softmax output, and projects only the
last position for generation. Full-logit calls still return every position.
Torch keeps compact final logits and releases prefill temporaries earlier.
The changes leave weight formats and KV precision intact.

On a deterministic FP32 CPU fixture with 512 positions, eight query heads
and two KV heads, traced peak attention allocations fell from **41.01 to
8.76 MiB**. For 256 positions and an 8,192-token vocabulary, Torch retained
**32 KiB** for the final row, down from **8 MiB**. All eight greedy tokens
matched. The test measures specific allocations on CPU. A fresh T4 comparison
is needed to quantify device-wide savings.

A two-layer Jamba test also removed unused placeholder matrices. Per-layer
storage fell from 9,792 to 4,960 bytes on each tested executor. The same
artifact returned identical logits within each executor across the change.
This preserves the tested behavior, including any pre-existing differences
from a source model. The family support grades below still apply.

The [hosted pass audit](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50458244244)
rebuilt 36 cases and exercised 25 single-pass retries on untrained fixtures.
All 25 kept graph and file contents stable, up from 15. Some passes correctly
skipped unsupported inputs. Approximate cache passes still changed outputs.

- [Compiler retry and numerical results](docs/measurements/pass-retries-2026-12.json)
- [Hybrid layer storage](docs/measurements/hybrid-storage-2026-12.json) and [measurement script](tools/measure_hybrid_storage.py)
- [Research report and methods (Word)](docs/Aether-inference-study.docx)
- [Recomputed notebook tables](docs/measurements/kaggle-2026-09-audit.json) and [extraction script](tools/audit_kaggle_results.py)
- [Paired CPU samples](docs/measurements/prefill-memory-2026-12.json) and [measurement script](tools/measure_memory_paths.py)
- [Kaggle runbook](docs/benchmark-kaggle.md) and [archived benchmark report](benchmark/results/BENCHMARK_RESULTS.md)

---

## Core Principles

| Principle | Implementation |
|-----------|---------------|
| **Compile once, run anywhere** | Portable graphs and weights execute through declared compatible executable/portable contracts and installed adapters; `plan_only` is compilation metadata, not an execution engine |
| **Framework-free CPU execution** | Admitted CPU AEGs run without Torch/Transformers. Normal compilation needs both for original-HF validation; planning and explicitly diagnostic compilation remain framework-free |
| **Hardware capability evidence** | Separates detected devices, available vendor runtimes, implemented backends, and physical execution validation |
| **Multi-GPU placement** | Plans compatible selected meshes using memory capacity and workload cost; physical multi-GPU execution needs a supporting backend and validation |
| **Framework-free native kernels** | C++ kernels compiled at runtime: INT4-GEMV, FlashAttention-2, fused RMSNorm+SwiGLU+Linear, GeGLU, RoPE, OpenMP parallel SGEMM |

---

## 4-Stage Compiler Pipeline

```
Model (HuggingFace / GGUF / SafeTensors / ONNX)
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ Stage 1: Ingestion & Architecture Detection                     │
│  • Reads config.json / GGUF header / SafeTensors metadata       │
│  • Detects registered architecture families and aliases       │
│  • Outputs: AEG-IR computation graph + ModelArchitecture        │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ Stage 2: Optimizer (22 registered passes)                       │
│  • Pass flags select execution independently                  │
│  • Default: P3 precision assignment (BF16)                     │
│  • Other passes: explicit experimental/functional requests     │
│  • Failed reports reject public compilation                   │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ Stage 3: Hardware Targeting                                    │
│  • Select backend contracts and available kernel variants      │
│  • Distinguish executable, portable and planning-only targets  │
│  • Target labels alone do not establish hardware validation   │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────────────────────────┐
│ Stage 4: AEG Packaging                                          │
│  • Encode tensors in their selected storage formats            │
│  • Package graph, weights, tokenizer and actual payloads       │
│  • Preserve versioning and graph/manifest integrity chain      │
└─────────────────────────────────────────────────────────────────┘
        │
        ▼
  AEG artifact (.aeg/) — executes through compatible declared contracts
```

Sensitivity reports identify weight reconstruction error or a labeled text
entropy proxy; the proxy is not measured model perplexity. Automatic precision
assignment currently uses BF16 storage, which can round higher-precision source
weights and still requires workload evaluation. Explicit formats are opt-in;
storage format does not establish the selected engine's arithmetic precision.
The CPU/Torch engines own their forward schedules. Experimental IR fusion does
not establish fused engine execution; see [pass flags and consumers](docs/optimizer-passes.md).

---

## Quick Start

```bash
pip install "aether-runtime[transformers-frontend]"

# Compile a public model to a self-contained CPU AEG (also usable on GPU hosts)
aether compile HuggingFaceTB/SmolLM2-135M-Instruct --target cpu_avx2 --precision fp32 --output smollm2.aeg

# Inspect the compiled artifact
aether inspect smollm2.aeg

# Run inference
aether run smollm2.aeg --prompt "Explain quantum entanglement." --max-tokens 128

# Benchmark performance
aether bench smollm2.aeg --max-tokens 128 --output results.json

# Optional API server
pip install "aether-runtime[server]"
aether serve smollm2.aeg --port 8080
```

Use `cpu_neon` on ARM. The example requests FP32. Omit `--precision` for
automatic assignment or replace `fp32` with `q4_k_m` or `q8_0` to request
quantization. Every ordinary compile must pass the numerical gate, so lossy
opt-ins can be refused. Use representative `--quality-dataset` probes
and separate task-quality evaluation. For accelerator execution, install the backend your
artifact needs (portable CUDA/ROCm/MPS AEGs use `aether-runtime[pytorch]`) and
compile with the target reported by `aether hardware detect`.

Automatic dispatch uses a ready accelerator only when the model/artifact permits
that execution path, and otherwise uses compatible CPU execution. Hardware
inventory remains visible when optional GPU SDKs are missing. Detection,
dependency readiness, actual execution tests and production validation are
reported independently. See the [completion audit](docs/cli-hardware-completion-audit.md)
and [CLI validation matrix](docs/cli-command-validation.md) for measured results
and feature prerequisites.

### Python API

```python
from aether import Compiler, CompilerConfig, Runtime

# Compile with an original-HF reference (Torch and Transformers required)
compiler = Compiler(CompilerConfig(targets=["cpu_avx2"], precision="FP32"))
artifact = compiler.compile(
    "HuggingFaceTB/SmolLM2-135M-Instruct", output_path="smollm2.aeg"
)
print(artifact.root)

with Runtime() as runtime:
    response = runtime.generate(
        str(artifact.root), "Explain quantum entanglement.",
        max_tokens=128, apply_chat_template=True,
    )
    print(response.text)
    print(response.metrics.to_dict())

# Run compiled AEG
from aether.backends import GenerationRequest, get_backend

backend = get_backend("aether_cpu")
backend.load_model("smollm2", aeg_path=str(artifact.root))
try:
    result = backend.generate(GenerationRequest(
        model_id="smollm2",
        prompt="What is quantum entanglement?",
        max_tokens=128,
        extra={"apply_chat_template": True},
    ))
    print(result.text)
    print(result.metrics)
finally:
    backend.unload_model("smollm2")
```

---

## Multi-GPU Execution (Hardware-Aware Placement Planner)

When more than one device is present, Aether does not assume it should use them. It
**plans**: it measures the machine, reads the model's exact tensor geometry out of the
AEG, and judges every structurally admissible placement on two separate axes.

```bash
aether plan model.aeg --batch 4 --context 8192 --intent balanced
```

```
FEASIBILITY  binding device     1x cuda:0      TP=2/cap      PP=2/bal
  C_safe           GiB           12.96         12.96         12.96
  static S         GiB           15.51          7.88          7.88
  transient T      GiB            0.51          0.44          0.44
  margin z*sigma    GiB           0.17          0.15          0.15
  KV budget K      GiB           -3.23          4.49          4.49
  tokens_max                          0        74,724        74,724
  verdict                    INFEASIBLE      feasible      feasible

PERFORMANCE  decode/token     1x cuda:0      TP=2/cap      PP=2/bal
  bandwidth roof    ms           51.20         25.60         51.20
  dispatch roof     ms           27.16         59.75         27.16
  predicted TPOT    ms           51.20         61.16         51.22
  binding roof                bandwidth      dispatch     bandwidth
```

**Feasibility is a residual, not a comparison.** KV cache is the elastic term, so it is
what is *left over*:

```
C_safe(d) = min(free(d) - external(d), total(d)*kappa) - R_fixed(d)
K(d)      = C_safe(d) - static(d) - (transient(d) + z*sigma(d))
tokens_max = min_d floor(K(d) / kv_per_token(d))
```

That turns "does it fit" into a capacity, which is what lets Aether answer *"batch size
just changed"* without replanning and report the context ceiling at load time instead of
discovering it as an OOM. `kappa` is the only percentage in the model, and its job is to
absorb driver growth — not to test fit. `R_fixed` (CUDA context, cuBLAS workspace,
collective buffers) is **measured**, not modelled, and `sigma` is the standard deviation
of this device's own past prediction errors, so **the safety margin shrinks as evidence
accumulates.**

**Performance is three roofs, not two.** A Python-dispatched runtime has a ceiling the
roofline model does not contain, and for small-model decode it is the binding one:

```
t_stage = max( FLOPs/(theta_flops*u) , bytes/theta_bw , n_ops*t_dispatch )
```

A separate placement experiment measured Qwen3-0.6B at 41.96 tok/s on one T4 — 23.8 ms/token. The two-roof model
predicts 3.75 ms and therefore *recommends sharding*. The model was never near its
bandwidth roof, and TP roughly doubles the host op count: predicted 53 ms, measured ~2×
slower. The third roof is what makes the planner get this right, and it also produces the
useful advice — *dispatch-bound at 23.8 ms against a 3.8 ms bandwidth roof; capture CUDA
graphs, don't add GPUs.*

**Two structural laws prune the search** before any ranking happens, which is why
planning takes under a millisecond for 8 devices instead of Gurobi-hours:

- **Homogeneity** — a TP group's devices must be within a *derived* throughput ratio of
  each other: `max(1 + sigma, heads*sigma - 1)`, the wider of the throughput-measurement
  noise floor and the ratio at which rounding a shard to a whole attention head breaks
  the planner's own error bar. A TP group is a barrier twice per layer, so the slowest
  member sets the pace on every layer. The bound *tightens as calibration accumulates*,
  and a measured crossover — recorded whenever a heterogeneous group misses its
  water-filled prediction — overrides the derivation outright. CPUs and mismatched GPUs
  never join one, by arithmetic rather than by name.
- **Fabric alignment** — a TP group may not cross a fabric class. Heterogeneity is
  expressed *across* pipeline stages, where each runs at its own pace.

Both laws are *structural*: they ask whether a group can be balanced, never whether
widening is worthwhile. That question belongs to the ranking lane, and keeping it there is
what stops the generator from deleting the only plan a too-large model has.

**Asymmetric splits are water-filling, and the objective is phase-dependent.** For a
16 GB + 24 GB pair holding a 21 GiB model, the capacity-optimal split is **33.8 / 66.2**
— which holds 74,724 KV tokens against 30,425 for a naive 50/50. Not 50/50, not
memory-proportional, not bandwidth-proportional: the constrained optimum.

| Sizing | Objective | Rule |
|--------|-----------|------|
| TP shard fractions | `min max t_i` | water-fill ∝ θ, capped |
| PP layers, throughput | `min max t_i` | water-fill ∝ θ, capped |
| **PP layers, latency** | **`min Σ t_i`** | **greedy — fastest device first** |

**A tie goes to fewer devices.** A wider plan is accepted only when its predicted gain
exceeds the planner's own error bar, which makes "use the minimum hardware necessary" a
consequence of the cost model rather than a preference. The same 34B model on two NVLink
A100s is selected as `TP=2` (1.97× faster, 4.6× the KV) under a graph-captured runtime and
`1× cuda:0` under an eager one — one formula, opposite answers, both correct.

Nothing is reactive: there is no OOM-and-retry path. An impossible workload is refused
before the load with the arithmetic and the fixes that would change the answer. Telemetry
feeds a calibration ledger keyed by device signature *and* backend build, so the next
prediction is tighter — never the current placement.

**The first run calibrates itself.** With no ledger entry there is no measured `sigma`, so
the planner runs one forward pass at the workload ceiling after the weights are resident,
reads peak allocated and `cuda_used - torch_reserved`, and folds both in — one profile run
for the *chosen* plan, not one per candidate. An allocation failure during that pass is
recorded as evidence the prediction was low rather than raised, because the pass exists to
protect the process. Set `AETHER_PLAN_BOOTSTRAP=0` to skip it; the record then says the
margin is uncalibrated instead of pretending otherwise.

**`t_dispatch` is verified, not trusted.** It belongs to the runtime build, so its ledger
key carries the interpreter, the framework and its CUDA build, Aether's own version and the
execution mode — and because no key can capture every change, a fresh probe reconciles
against the stored value on every census and replaces it when they diverge by 2×. The
record also prints the dispatch cost at which the verdict would flip (*"PP=2 would win
above 44.1 us/op"*), so a mis-keyed value cannot bias the answer silently even if it slips
past both defences.

Full design, including the fourteen stress-tested scenarios and what would falsify it:
[`docs/architecture-execution-planner.html`](docs/architecture-execution-planner.html).
Implementation: [`src/aether/placement/`](src/aether/placement/).

```python
from aether.placement import ExecutionPlanner, Intent, WorkloadEnvelope
from aether.placement.model_profile import profile_from_manifest

planner = ExecutionPlanner(profile_from_manifest(manifest))
decision = planner.plan(WorkloadEnvelope(
    batch_target=4, context_target=8192, generate_target=512, intent=Intent.BALANCED,
))
print(decision.render())                    # the full derivation
print(decision.selected.tokens_max)         # capacity, not a boolean
print(decision.plan.device_ids)             # which devices, and why
```

Explicit experimental Pass 6 can emit sharding plans for inspection; ordinary
compilation omits those files. Runtime device placement uses its separate
execution planner. The presence of a P6 plan does not prove distributed execution.

**Which collective runs where — precisely.** "No NCCL" is true of two of the three paths, and the difference matters:

| Execution mode | Collective | NCCL / `torch.distributed`? |
|----------------|-----------|------------------------------|
| CPU, multi-process | `SocketCollective` — ring reduce-scatter + all-gather over TCP | **Not required.** Verified across real processes up to 8 ranks. |
| Single-process, multi-GPU | `aether.parallelism.p2p_ring` — one-shot / two-shot / ring over CUDA-ROCm peer-to-peer device copies | **Not required.** This is the path the tensor-parallel executor uses. |
| Multi-process or multi-node GPU | NCCL (CUDA) or RCCL (ROCm) via `torch.distributed` | **Required.** Aether does not reimplement inter-node GPU transport, and asking for this backend on a host without it fails closed. |

The peer-to-peer path picks its schedule per call from the α–β cost model, using the
detected link latency and bandwidth — because no single schedule is right at both
ends of the size range:

```
one-shot   α + (P−1)·D/B            volume (P−1)·D        — small payloads, latency-bound
two-shot   2α + 2(P−1)/P·D/B        volume 2(P−1)/P·D     — large payloads, fully peer-connected
ring       2(P−1)·α + 2(P−1)/P·D/B  volume 2(P−1)/P·D     — meshes without full peer access
```

Crossover, from setting the first two equal: `D* = α·P·B / ((P−1)(P−2))` for `P > 2`.
At `P = 2` one-shot is never worse — same volume, half the hops.

Every collective fails closed. A ring that loses a peer raises `CollectiveError`
rather than returning an approximation. Reductions run in a fixed device order, so
results are bit-reproducible and every device gets identical bytes.

```python
from aether.parallelism.p2p_ring import P2PRingCollective

collective = P2PRingCollective(["cuda:0", "cuda:1", "cuda:2", "cuda:3"])
reduced = collective.all_reduce(per_device_partials)   # every device: the full sum
root    = collective.reduce_to_root(per_device_partials)  # tree, ceil(log2 P) rounds
print(collective.stats()["requires_nccl"])            # False
```

References: Patarasuk & Yuan, *JPDC* 69(2), 2009 (ring bandwidth bound); Thakur,
Rabenseifner & Gropp, *IJHPCA* 19(1), 2005 (algorithm choice by message size);
Shoeybi et al., arXiv:1909.08053 §3.3 (why this all-reduce dominates TP cost).

---

## Hardware Detection

```python
from aether.runtime.hardware import HardwareDetector

print(HardwareDetector().detect().to_dict())
```

The target catalog includes the following profiles; detection reports queried device evidence, with execution readiness and validation stated separately: NVIDIA CUDA (sm70–sm130), AMD ROCm (RDNA3, CDNA3/4/5), Apple Metal (M1–M5), Intel OpenVINO (NPU/GPU), Qualcomm QNN, RISC-V NPUs (SiFive X160, XuanTie C930, MIPS S8200), Xilinx FPGA, and CPU (AVX-512, AVX2, NEON, ternary).

---

## Native CPU Kernel Stack

The Aether CPU engine can compile a cached C++ shared library when a supported
compiler is available. ISA and OpenMP availability determine the native build;
unsupported instructions are not enabled from a target label alone. The
following kernels also have reference paths. Performance depends on the model,
precision, toolchain and host:

| Kernel | Description | Research Basis |
|--------|-------------|----------------|
| `aether_int4_gemv` | Packed INT4 GEMV; smaller weight payload than INT8, with format overhead | GGML Q4_0 (2023), GPTQ (2022) |
| `aether_qgemv_affine` | INT8 affine-quantized GEMV | Frantar et al. 2022 |
| `aether_flash_attn` | FlashAttention-2 online softmax (O(seq·d) memory) | Dao, NeurIPS 2023 |
| `aether_rmsnorm_linear` | Optional RMSNorm + one projection; dense Q/K/V reuse a shared normalized input | Zhang & Sennrich 2019, eq. (4) |
| `aether_rmsnorm_swiglu_linear` | Fused RMSNorm + full SwiGLU FFN (0 intermediate buffers) | Shazeer 2020, ClusterFusion 2025 |
| `aether_geglu` | GeGLU for Gemma/Gemma-2 FFN | Hendrycks 2016, Google Gemma 2024 |
| `aether_swiglu` | SwiGLU activation (Llama/Qwen/Mistral) | Shazeer 2020 |
| `aether_rope` | Rotary position embedding in-place | Su et al. 2021 |
| `aether_sgemv` | FP32 GEMV specialized for single-token decode | BLIS (Van Zee 2015) |
| `aether_sgemm` | Cache-blocked FP32 SGEMM (prefill) | BLIS tile layout |
| `aether_softmax` | Numerically stable row-wise softmax | Standard |
| `aether_rmsnorm` | Double-accumulation RMSNorm | Zhang & Sennrich 2019 |
| `aether_argmax` | Greedy token selection (OpenMP reduction) | Standard |

A compiler is optional for supported CPU AEG execution. Failed compilation is
reported visibly and the NumPy reference path remains available; neither path
establishes support for an otherwise unsupported model operator.

---

## Supported Model Families

Aether classifies **40 architecture families**, reached through **164** model-name
and Hugging Face architecture-class spellings. Support is graded, because "it
runs" and "its logits match the reference" are different claims:

| Level | Families | Meaning |
|-------|---------:|---------|
| ✅ Parity-verified | **26** | Decoder families with historical prefill and decode checks against Transformers on small reference fixtures |
| 🟡 Runs, not gated | **6** | Five encoder contracts and one sequence-to-sequence contract with incomplete checkpoint coverage |
| 🔬 Known-incorrect | **4** | Historical numerical gaps or incomplete import paths for Mamba, Mamba-2, RWKV and Jamba |
| ❌ Refused | **4** | Detected and then rejected at compile time rather than producing a wrong artifact (DeepSeek MLA, MiniMax, VLM, Whisper) |

The [registry](src/aether/core/model_families.py) lists **36 families with engine
paths**. The [original CPU study](docs/gpu-research/Aether-Runtime-Portability.md)
found four weight binding failures. The [new artifact replay](docs/gpu-research/Aether-Portable-Execution.md)
checks each family including ALBERT, absolute-position DeBERTa, scalar RWKV
and Jamba. It compiles once per random FP32 fixture, checks the artifact hash
and compares both CPU executors with the source model. Accelerator execution
requires separate hardware tests. See the [family results](docs/gpu-research/tables/portable-replay.csv)
and the [trained checkpoint timings](docs/gpu-research/tables/portable-trained.csv).
The [CPU decoder comparison](docs/gpu-research/tables/portable-decoder-workloads.md)
reports all 78 random-weight workloads, including missing Inductor results.

```bash
aether models              # the full graded matrix
aether models --counts     # just the numbers
```

Fine-tunes can share an execution path when the operator contract matches.
Architecture detection alone cannot qualify a checkpoint. Verify its exact
weights, attention schedule, tokenizer, precision and device before deployment.
See [SUPPORTED_MODELS.md](SUPPORTED_MODELS.md) for the per-family matrix with the
distinguishing numerics Aether derives from each checkpoint.

### The 26 parity-verified families

| Family | Models | Distinguishing contract |
|--------|--------|-------------------------|
| Llama 3.x | Llama-3.1-8B, 3.2-1B/3B, 3.3-70B | GQA + SwiGLU + RMSNorm + RoPE (baseline) |
| Qwen 2 / 2.5 | Qwen2-7B/72B, Qwen2.5, CodeQwen | GQA + SwiGLU, schedule-gated sliding window |
| Qwen 3 | Qwen3-0.6B → 72B | per-head Q/K-norm, decoupled `head_dim` |
| Qwen 3 MoE | Qwen3-MoE | experts **without** top-k renormalization |
| Mistral | Mistral-7B v0.1–v0.3, Ministral | GQA + SwiGLU |
| Mixtral | Mixtral-8x7B/8x22B | top-2 of 8 experts **with** renormalization |
| Gemma 2 | Gemma-2-2B/9B/27B | ×√H embeddings, (1+w) norms, sandwich norm, logit soft-caps, GeGLU |
| Gemma 3 (text) | Gemma-3-1B/4B/12B/27B | Gemma 2 + separate local rotary base |
| GPT-2 | GPT-2 117M–1.5B, DialoGPT | Conv1D layout, GELU-tanh, learned positions |
| GPT-Neo | GPT-Neo 125M/1.3B/2.7B | **unscaled attention**, local/global schedule |
| GPT-NeoX | GPT-NeoX-20B, Pythia 70M–12B | 25% partial rotary, head-interleaved QKV, parallel residual |
| GPT-J | GPT-J-6B | interleaved rotary, parallel residual |
| Phi-3 / Phi-4 | Phi-3-mini/small/medium, Phi-4 | fused QKV, LongRoPE factor tables |
| Falcon | Falcon-7B/40B | per-KV-group interleaved QKV, parallel residual |
| BLOOM | BLOOM 560M–176B, BLOOMZ | **ALiBi**, embedding LayerNorm |
| MPT | MPT-7B/30B | ALiBi, nested `attn_config` spellings |
| StarCoder2 | StarCoder2-3B/7B/15B | GQA, GELU-tanh, `layer_types` window |
| Cohere / Command-R | Command-R/R+/A, Aya Expanse | interleaved rotary, `logit_scale` |
| OLMo 2 | OLMo-2-7B/13B | **post-norm** block, full-projection Q/K-norm |
| OLMoE | OLMoE-1B-7B | full-projection Q/K-norm, unnormalized experts |
| StableLM | StableLM-2, StableLM-3B | 25% partial rotary |
| Granite | Granite-3.x, Granite Code | embedding/residual/attention/logit multipliers |
| EXAONE 4 | EXAONE-4-32B | post-norm, **NoPE global layers** |
| SmolLM 3 | SmolLM3-3B | interleaved NoPE layers |
| GLM-4 | GLM-4-9B/32B | interleaved + 50% partial rotary, GLM sandwich norm |
| Nemotron | Nemotron-4, Nemotron-Mini | `LayerNorm1P`, squared-ReLU FFN |

---

## Supported Hardware Targets

The registry includes executable, portable, and planning-only targets. A target
name does not establish that an executable vendor kernel is installed. Inspect
an AEG's `kernels.variant_status` and use `aether hardware detect` to check the
current host. See [runtime selection](docs/runtime.md) for the execution contract.

Detection reports hardware and runtime evidence; it does not certify execution.
Run `aether hardware validate cpu_generic --execute --json` for an offline CPU
AEG test, or replace the target with your detected GPU target and select its
installed backend. Execution and production validation are separate statuses.
See [hardware reporting and validation](docs/hardware-feedback-validation.md).

CUDA/ROCm/Metal AEG execution currently requires a matching PyTorch runtime.
An explicitly authorized dense-decoder AEG can also execute through semantic
ONNX export, including DirectML; generation, streaming and cached decode were
tested on an Intel Windows GPU. Vendor provider/operator support remains a
separate load-time check. Native CUDA, QNN/ANE, RISC-V NPU, FPGA and TensorRT-LLM
adapters retain incomplete integration and report unavailable.
See [runtime execution, precision and cache integration](docs/runtime-feature-integration.md)
for real phase workers, persistent sessions, explicit drafts and tested limits.

<!-- BEGIN GENERATED HARDWARE EVIDENCE -->
<!-- Generated by tools/render_hardware_readme.py; edit hardware_validation_matrix.json. -->
| Target | Hardware | Evidence tier | Technique and scope |
|---|---|---|---|
| `cpu` | Generic CPU | ✅ Recorded hardware execution | 2026-10-18: Physical i5-1334U, Windows AMD64; offline compile/save/reload/generate, cached decode and reference parity tests. Python 3.10.11, NumPy 1.26.4, Torch 2.9.1+cpu, Transformers 4.57.3, ORT 1.23.2; synthetic fixtures, no production claim |
| `directml` | Intel UHD Graphics through ONNX Runtime DirectML | ✅ Recorded hardware execution | 2026-10-14: Historical Intel UHD FP32 ONNX and supported dense AEG prefill/cached decode; DmlExecutionProvider attribution, CPU fallback disabled. ORT DirectML 1.24.4, driver 32.0.101.7085; not rerun in the current CPU environment |
| `cpu_avx512` | CPU AVX-512 | 🔬 Compile-time checks | Compilation recorded; execution pending |
| `amd_mi350x` | AMD MI350X | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm100` | NVIDIA Blackwell (B200) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm100_gb300` | NVIDIA Blackwell Ultra (GB300) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm120` | CUDA compute capability 12.0 planning profile | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm130` | CUDA compute capability 13.0 planning profile | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm70` | NVIDIA Volta (V100) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm80` | NVIDIA Ampere (A100) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm89` | NVIDIA Ada Lovelace (RTX 4090) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm90` | NVIDIA Hopper (H100) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `metal_m1` | Apple M1 | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `metal_m3` | Apple M3/M4 | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `rocm_cdna3` | AMD CDNA3 (MI300X) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `rocm_cdna5_mi455x` | AMD CDNA5 (MI455X) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `rocm_rdna3` | AMD RDNA3 (RX 7900 XTX) | 🛠 Implemented; awaiting hardware validation | Help us validate with the matching runtime and device |
| `cuda_sm100_tee` | NVIDIA Blackwell CC (Confidential Computing) | 🚧 Integration incomplete | Requires NVIDIA Confidential Computing hardware + CC attestation |
| `fpga_ternary` | Ternary BitNet FPGA | 🚧 Integration incomplete | Ternary FPGA backend not implemented |
| `fpga_xilinx_vu9p` | Xilinx Alveo U250 FPGA | 🚧 Integration incomplete | FPGA backend not implemented |
| `openvino_gpu` | Intel OpenVINO GPU | 🚧 Integration incomplete | OpenVINO package not installed; Aether task-specific inference adapter is incomplete |
| `openvino_npu` | Intel OpenVINO / NPU | 🚧 Integration incomplete | OpenVINO package not installed; Aether task-specific inference adapter is incomplete |
| `qualcomm_cloud_ai100` | Qualcomm Cloud AI 100 | 🚧 Integration incomplete | QNN backend not implemented beyond target profile |
| `qualcomm_qnn` | Qualcomm QNN NPU | 🚧 Integration incomplete | QNN backend not implemented beyond target profile |
| `riscv_cervell` | Cervell NPU RISC-V | 🚧 Integration incomplete | No Cervell hardware available |
| `riscv_mips_s8200` | MIPS/Wave S8200 | 🚧 Integration incomplete | No MIPS S8200 hardware available |
| `riscv_sifive_x160` | SiFive X160 RISC-V | 🚧 Integration incomplete | No SiFive X160 hardware available |
| `riscv_xuantie_c930` | XuanTie C930 RISC-V | 🚧 Integration incomplete | No XuanTie C930 hardware available |
| `tensorrt_llm` | NVIDIA TensorRT-LLM | 🚧 Integration incomplete | Engine loading and inference runner are incomplete; SDK presence is insufficient |
<!-- END GENERATED HARDWARE EVIDENCE -->

This evidence table comes from [the maintained catalog](hardware_validation_matrix.json).
Run `python tools/render_hardware_readme.py` after editing the catalog;
`python tools/render_hardware_readme.py --check` detects drift. Live hardware
detection is a separate snapshot. CPU ISA aliases and other planning profiles
are listed in [`src/aether/core/constants.py`](src/aether/core/constants.py).

---

## Phase 5 — Observability

Aether emits **OTLP directly** — the wire protocol, not a JSON file that resembles
it. `trace_id`/`span_id` widths, typed `AnyValue` attributes (`intValue` as a
string, per the protobuf JSON mapping), `timeUnixNano` events, per-span `kind`,
real gzip when `Content-Encoding: gzip` is advertised, W3C `traceparent`
propagation, trace-ID-ratio sampling, and the standard `OTEL_*` environment
variables. No dependency is needed for any of it; conformance is pinned by
[`tests/unit/test_otlp_conformance.py`](tests/unit/test_otlp_conformance.py).

```python
from aether.observability.otel import AetherTracer, OTLPExporter, MetricsCollector

tracer = AetherTracer(service_name="aether-prod", sample_rate=0.01)
exporter = OTLPExporter()          # honours OTEL_EXPORTER_OTLP_ENDPOINT/HEADERS/TIMEOUT
exporter.export_to_endpoint(tracer)

metrics = MetricsCollector()
exporter.export_metrics_to_endpoint(metrics)   # real explicit-bucket histograms
```

Joining a trace that started upstream, and a span that records its own failure:

```python
with tracer.span("aether.prefill", traceparent=request.headers.get("traceparent")) as span:
    span.add_event("kv_built", {"blocks": 128})
```

**Routing through an existing OpenTelemetry SDK pipeline** — span processors,
resource detectors, propagators, exporters configured by the host application —
is the one thing that needs the dependency:

```bash
pip install "aether-runtime[otel]"
```

```python
from aether.observability.otel_sdk import OpenTelemetryBridge, is_available

if is_available():
    OpenTelemetryBridge("aether-prod").emit_all(tracer.get_finished_spans())
    # spans keep Aether's trace_id, so they correlate rather than duplicating
```

```python
from aether.observability.ci_pipeline import CIEvalPipeline
from aether.observability.gates import DriftMonitor, ABRolloutController

pipeline = CIEvalPipeline(aeg_path='model.aeg', max_regression=0.02)
report = pipeline.run_and_save('eval_report.json', benchmarks=['hellaswag', 'mmlu', 'gsm8k'])

ctrl = ABRolloutController('exp-001', candidate_percent=0.01)
monitor = DriftMonitor(baseline_win_rate=0.80, alert_drop=0.05, min_samples=20)
```

**Prometheus metrics:** `aether_request_total`, `aether_ttft_ms{quantile=p50|p95|p99}`, `aether_tokens_per_second`, `aether_kv_hit_rate`, `aether_eagle_accept_rate`

---

## Content Credentials (C2PA)

`aether sign` writes a real [C2PA](https://c2pa.org) manifest store to
`provenance/c2pa.manifest` inside the package — not a hash chain with C2PA-shaped
field names:

* a **`c2pa.claim.v2` claim** in deterministic CBOR (RFC 8949 §4.2.1), referencing
  every assertion by hashed URI;
* an **assertion store** with the hard binding, `c2pa.actions.v2`,
  `c2pa.ingredient.v3` for the source checkpoint, and the compiler-pass chain;
* a **`COSE_Sign1` claim signature** (RFC 9052), detached, with the signer's X.509
  chain in the `x5chain` protected header;
* the tree serialized as **JUMBF** boxes (ISO/IEC 19566-5);
* a **`c2pa.hash.collection.data` hard binding** — one digest per file, so
  verification reports *which* file changed.

Ed25519 (RFC 8032), CBOR, COSE and JUMBF are implemented in pure Python, so signing
works on a stock CPython install; `cryptography` is used when present for speed and
for the ECDSA algorithms.

```bash
aether sign   ./model.aeg                      # generates a key on first use
aether verify ./model.aeg                      # exits non-zero if integrity fails
aether verify ./model.aeg --trust-anchor ca.pem
```

Verification reports five checks independently — manifest present, structure,
claim signature, assertion hashes, file binding — because the failures mean
different things. **Integrity is not identity:** a self-signed manifest proves the
artifact is unmodified and says nothing about who produced it, and `aether verify`
states that rather than printing "verified".

Post-hoc signing changes package bytes and can invalidate numerical admission.
A workflow that both signs and recertifies the final AEG is still required; see
[the admission scope](docs/mission-numerical-admission.md).

---

## Phase 6 — Ecosystem

```python
from aether.ecosystem.sdks import TypeScriptSDKGenerator, GoSDKGenerator, RustSDKGenerator

TypeScriptSDKGenerator().write('./sdk/typescript/')   # aether-sdk.ts
GoSDKGenerator().write('./sdk/go/')                   # aether_client.go
RustSDKGenerator().write('./sdk/rust/src/')           # aether_client.rs
```

---

## CLI Reference

| Command | Description |
|---------|-------------|
| `aether compile <model>` | Compile model to AEG package |
| `aether inspect <path.aeg>` | Show AEG package summary |
| `aether bench <path.aeg>` | Measure one greedy generation |
| `aether benchmark <path.aeg>` | Measure repeated generation runs |
| `aether serve <path.aeg>` | Start inference server |
| `aether eval <path.aeg>` | Run eval gate CI check |
| `aether hardware` | Show hardware profile |
| `aether models` | Show the graded model-family support matrix |
| `aether plan <path.aeg>` | Show the hardware-aware placement decision and its derivation |
| `aether hub push NAMESPACE/NAME path.aeg` | Upload to the configured Hub server |
| `aether hub pull NAMESPACE/NAME output.aeg` | Download from the configured Hub server |
| `aether sign <path.aeg>` | Sign with C2PA Content Credentials (CBOR claim + COSE_Sign1 + JUMBF) |
| `aether verify <path.aeg>` | Verify the claim signature, assertion hashes, and per-file binding |

Generate SDK clients through the Python APIs shown above. The
[complete CLI matrix](docs/cli-command-validation.md) records each command's
tested behavior and prerequisites.

---

## Installation

```bash
# Core runtime (no PyTorch, no CUDA required)
pip install aether-runtime

# With PyTorch for .pt/.pth model ingestion
pip install "aether-runtime[pytorch]"

# Normal compilation with original-HF numerical admission
pip install "aether-runtime[transformers-frontend]"

# Development/test/server tools and PyTorch frontend
pip install "aether-runtime[full]"
```

---

## Testing

```bash
pip install -e ".[test]"
python -m pytest tests/ -v                                     # All tests
python -m pytest tests/unit/test_native_cpu_kernels.py -v     # CPU kernels
python -m pytest tests/unit/test_phase5_observability.py -v   # Observability
python -m pytest tests/unit/test_phase6_ecosystem.py -v       # Ecosystem SDKs
python -m pytest tests/unit/test_v31_elite_extensions.py -v   # v3.1 extensions
```

> **Run the suite serially.** `test_e2e_compile_run_cpu.py` and `test_v31_features.py` share the `~/.aether` cache; parallel pytest workers race on it.
>
> Tests requiring optional frameworks or live hardware skip when those dependencies
> are absent. Network tests are disabled unless `AETHER_RUN_NETWORK_TESTS=1` is set.

---

## Research Citations

| Feature | Research |
|---------|----------|
| INT4 GEMV | Gerganov GGML Q4_0 (2023), Frantar GPTQ (2022) |
| FlashAttention-2 | Dao et al., NeurIPS 2023 |
| Operator Fusion | ClusterFusion, NeurIPS 2025 |
| SwiGLU / GeGLU | Shazeer 2020 (GLU Variants); Hendrycks & Gimpel 2016 |
| BLIS SGEMM tiles | Van Zee & van de Geijn, TOMS 2015 |
| VRAM-weighted TP | Megatron-LM (Shoeybi et al. 2019); DeepSpeed (Rasley et al. 2020) |
| MoE Expert Routing | Zipf prior: Zoph et al. 2022; Fedus et al. 2022 |
| Sparse Attention | MInference (Microsoft, NeurIPS 2024) |
| KV Eviction | StreamingLLM (2023), ScissorHands (2024), SnapKV (2025) |
| Ring Attention | Ring Attention (2023), Striped Attention (2023) |
| YaRN RoPE | YaRN (2023), LongRoPE (2024) |
| Speculative Decoding | EAGLE-2 (2024), Medusa (2024) |
| CUDA Graphs | vLLM CUDA Graphs Dispatcher (2026) |
| Process Reward Model | Let's Verify Step by Step (2023), OmegaPRM (2025) |
| IP Fingerprinting | MetaFinger (2024), ADV-TRA (2025) |
| EU AI Act Compliance | Article 50 — AI content transparency obligations |
| Fleet Scheduling | Helium (2026), MuxWise SLO-aware scheduling (2026) |
| Disaggregated Serving | DistServe (2024), Mooncake (2024) |

---

## License

Apache 2.0

*Aether Runtime — portable model artifacts with explicit execution contracts.*
