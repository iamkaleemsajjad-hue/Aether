# Execution paths and controls

| Path | Selection | State and arithmetic | Qualification |
|---|---|---|---|
| Native CPU | trained_cpu native | CPUExecutionEngine, bundled or local C++ library, NumPy BLAS | Record actual native_kernels flag. Original path available. |
| Native column head | trained_cpu --packed, native_packed row | Local guarded C++ vocabulary GEMV, host FP32 layers | Explicit opt-in. Refuse wrong layout, unsupported ISA, inexact weights, different local order or slower probe. |
| Torch CPU | trained_cpu torch_cpu | TorchAEGEngine with host weights when aliased | Separate from the HF control. |
| Torch packed CPU | trained_cpu --packed, torch_packed row | Torch plus optional C++ FP32 projection and lossless storage | Refusal or zero observed packed calls cannot pass. |
| HF manual | manual | Eager HF forward and cached manual loop | Primary source of original IDs and distributions. |
| Transformers | --transformers | HF generate | One-token latency uses the generation API. Incremental diagnostics use forward. |
| Inductor | inductor | Eager prefill and compiled forward for static-cache decode | Captured calls required. Warm graph breaks or recompilation disqualify. |
| llama.cpp | --llama-dir and --llama-bridge | Native GGUF CPU bridge, FP32 weights and fresh request | Verify source binding and GGUF layout. Separate teacher and full-prefix replay slots. |
| ONNX Runtime | --onnx-dir | Aether FP32 graphs, CPUExecutionProvider | Host masks, incremental KV copies and graph calls included. |
| OpenVINO | --onnx-dir and --openvino | Same graphs, CPU plugin, f32 inference hint, one stream | Benchmark adapter only. This is not OpenVINO GenAI. |
| KVLM core | kvlm_gpu.rs example | GGUF, GPU device, F16 KV, optional copy or draft | Different execution precision. No eligible Pythia CPU result. |
| CUDA, ROCm, Metal, native CUDA, integrations | Existing registry and explicit backends | Subject to installed providers and per-model constraints | No replacement, promotion or implicit success from CPU execution. |

The optional CPU experiments do not modify the default engine preference. The AEG remains unchanged when the loader constructs a private packed executor. A failed optional row stays in the data. The [competitive results](Aether-Competitive-Benchmark-Report.md) distinguish the generated-ID gate from the timing metric.
