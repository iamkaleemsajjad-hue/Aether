# AEG portability and execution artifacts

## Source to execution

The compiler normalizes source configuration and weights, builds graph metadata, runs optimization and targeting stages, stages the package and subjects it to numerical admission. The runtime validates the resulting artifact before model-specific construction. See compiler/compiler.py, compiler/numerical_admission.py, core/aeg_format.py and runtime/aeg_loader.py. A successful compile does not demonstrate that every optional backend can lower the model.

| Object | Scope | Reuse condition |
|---|---|---|
| Source snapshot and tokenizer | Model revision | Match source binding and all tokenization inputs. |
| Admitted AEG model, manifest and tensor data | Compatible loaders for the recorded task and arithmetic | Verify package integrity, admission, model semantics, tensor layout and supported operations. A manifest can carry a target hint. It is unsafe to interpret it as an instruction-set guarantee. |
| Target-specific native library or device binary | Compiler, ABI and process features | Validate provider, CPU features or device architecture and build. Never run a binary selected solely by an AEG target string. |
| CPU packed matrices | Private engine lifetime | Re-encode local tensors only after checking exact representation, shape and reduction. No serialized pointers, no mutation of published weights. |
| Runtime strategy choices | Device, backend build and projection shape | kernel_strategy.py separates CUDA from HIP, considers shape, phase and dtype, and checks candidates. Recheck on a changed machine. |
| Derived graph pair | Manifest digest, export contract, FP32 and context bound | benchmark/graph_cpu.py verifies both graphs, the shared weights and contract before and after the run. Select a provider independently. |
| External GGUF | Source digest and verified conversion | Competing-engine input. Independent of the AEG and its optimizers. |

The same trained AEG supplied Native and Torch and was the input for both graph-provider experiments. The [job receipts](tables/jobs.json) retain the hashes. The Pythia-70M export produced byte-identical contract, decode, prefill and weight files before and after streaming. This demonstrates CPU reuse for these exports. It gives no evidence that every GPU backend or operator variant can load these artifacts.

## Invalidation and publication

A runtime plan must never substitute its own admission. The existing placement ledger and shape calibration are distinct from a cache of executable code. The new packed matrices are intentionally process-local. For a future persisted packing cache, bind the artifact and semantic graph hashes, exact output contract, ABI, compiler flags and version, operator set, adapter state, backend build, architecture, runtime features, thread policy and packing version. Separate load-time admissibility from workload-specific timing. Write a staged payload and digest, verify before publication and discard stale entries on a mismatch. Retaining the original execution path makes rollback possible even if a machine cannot load the optimized sidecar.

This study does not implement a new universal executable cache or establish cross-device binary compatibility. It leaves the AEG serialization contract intact.
