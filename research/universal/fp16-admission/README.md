# FP16 checkpoint admission on Linux CPU

[Run 50507356832](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50507356832) at `d7729d1e3640341e2be8c6f9cde9d702b0b0f765` compiled the [three immutable sources](../../../benchmark/research_t4/protocol.py) for the portable `cuda_sm70` target. The runner used CPU Torch 2.8.0 and Transformers 4.57.3. Each linked file is the original compilation report.

| Checkpoint | FP16 tensors | Compile seconds | Greedy matches | Maximum KL | Largest absolute relative perplexity change |
|---|---:|---:|---:|---:|---:|
| [SmolLM2](smol.json) | 272 | 33.39 | 192/192 | 4.89e-11 | 0.000250% |
| [Qwen3](qwen.json) | 311 | 143.99 | 192/192 | 8.29e-11 | 0.000246% |
| [GPT-Neo](neo.json) | 316 | 76.12 | 192/192 | 2.39e-4 | 0.6623% |

These totals count the same three 32-token probes on two CPU executors. Maxima span all six candidate comparisons per model. The gate compares the packed artifact with source inference. Repeated prompts limit generalization. No CUDA inference, GPU speed or end-to-end quality claim follows from these measurements.

The previous uniform FP16 request still passed embedding, output, global normalization, learned position and bias parameters through BF16 defaults. This can round source values before conversion to FP16. The compiler now applies the explicit dense format throughout. The benchmark rejects mixed storage. The original admission thresholds remain in force.

To reproduce, run the [pinned checkpoint workflow](../../../.github/workflows/t4-cpu-evidence.yml) and inspect its three cross-compile jobs. For physical T4 measurements use the [Kaggle procedure](../../../docs/Aether-Universal-Kaggle-README.md).
