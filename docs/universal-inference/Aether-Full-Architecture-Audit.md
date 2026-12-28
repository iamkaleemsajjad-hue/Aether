# Source and execution audit

The [file inventory](tables/source-files.csv) identifies the reviewed Python, notebook and native sources by digest, with the local pre-change digest alongside. The [import graph](tables/import-edges.csv) records file, line, module and imported symbols, including local and conditional imports. This is a static graph. It does not prove calls ran, resolve dynamic imports or enumerate the operators inside embedded C++ and shader strings.

## Execution flow

~~~mermaid
flowchart TD
  SOURCE[Local checkpoint and tokenizer] --> IN[Stage 1 ingestion and weight mapping]
  SOURCE --> HF[Independent HF reference worker]
  IN --> IR[Graph and tensor metadata]
  IR --> OPT[Stage 2 analysis and transformations]
  OPT --> TARGET[Stage 3 target selection and emission]
  TARGET --> STAGE[Staged AEG with weights and manifest]
  STAGE --> PROBE[CPU and Torch candidate workers]
  HF --> GATE[Numerical admission]
  PROBE --> GATE
  GATE -->|pass| PUB[Atomic publication]
  GATE -->|fail| ERR[No certified artifact]
  PUB --> VERIFY[Integrity, quality and task checks]
  VERIFY --> LOAD[AEG loader]
  LOAD --> CPU[Native CPU and NumPy BLAS]
  LOAD --> TORCH[Torch device executor]
  LOAD --> OTHER[Encoder, seq2seq and state engines]
  LOAD --> EXPORT[Explicit ONNX export for eligible dense decoders]
  EXPORT --> ORT[Two graph sessions and host KV]
  CPU --> KV[Request-owned KV or recurrent state]
  TORCH --> KV
  KV --> ID[Target sampling and stopping]
  ID -->|continue| KV
  ID --> OUT[Original IDs and tokenizer]
~~~

The arrows show data and admission dependencies. Reference capture precedes candidate evaluation. The benchmark also uses a raw PyTorch reference, a compiled Torch decode control, framework generation and external GGUF preparation. These do not consume the AEG.

## Component boundaries

| Source, relative to src/aether | Classification in this study | Evidence and risk |
|---|---|---|
| compiler/compiler.py, compiler/stage1_ingestion, core/model_families.py | Implemented and tested on CPU subsets | Model class, task, tokenizer and state buffers matter independently. Missing tokenizer assets blocked a trained source. |
| compiler/numerical_admission.py, evaluation/admission_worker.py, core/quality_gate.py | Verified on the trained CPU paths | Both the preflight RAM refusal and a successful reference run were observed. Generated fixture workers also ran in process. |
| compiler/stage2_optimizer/optimizer.py | Implemented, partial runtime attribution | Operator fusion, sensitivity, precision assignment, KV and routing passes also describe plans. Count a fusion only when the executor and trace confirm it. |
| compiler/stage3_targeting, compiler/publication.py, core/aeg_format.py | CPU exercised, accelerator emission unverified here | Target descriptors and auxiliary binaries have different portability boundaries. |
| backends/registry.py, placement/planner.py, placement/ledger.py | Implemented, limited validation | A loadable package or cached decision does not prove actual hardware execution. |
| runtime/aeg_loader.py, runtime/cpu_engine.py, kernels/native_cpu.py | Verified CPU paths and measured bottleneck | C++ kernels coexist with NumPy/BLAS. Default dense FP32 SGEMM delegates to the installed BLAS. |
| runtime/torch_engine.py, runtime/kernel_strategy.py | Verified CPU paths, GPU results unavailable | Device tensors, per-shape calibration and eager tensor dispatch. Host logit capture changes timing. |
| runtime/packed_decode.py, runtime/native_projection.py | Opt-in, locally measured | Exact representation and arithmetic order are separate checks. A load probe cannot certify all inputs. |
| runtime/spec_decode.py, runtime/spec_generation.py, runtime/prompt_lookup.py | Partial | Draft verification, transactional state and experimental target-only lookup. No trained DFlash or DSpine integration. |
| runtime/onnx_export.py | CPU verified on supported graphs | Two graphs share external initializers. Host KV materialization remains expensive. |
| backends/native_cuda_backend.py, cuda, hardware_backends.py | Unverified or incomplete by target | See the [hardware audit](Aether-Hardware-Support-Audit.md). |

## Structural risks

Separate implementations of normalization, masking, position encoding and cache updates exist in CPU, Torch and graph lowering. A common format cannot force their equations to match. Keep cross-executor comparisons and restrict unimplemented graph features. Trace the operator that executes before crediting a compiler pass. The existing registry reports a broader set than the trained checkpoint evidence permits.

The review found no basis for a blanket leak or zero-copy claim. RSS can include loaded libraries, memory-mapped weights, private allocations and page eviction. A true leak determination needs repeated resident-worker measurements after allocator stabilization.
