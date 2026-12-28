# Trained CPU comparison

## Latest isolated block

Batch one, 32 prompt IDs and eight fixed greedy outputs, two logical CPUs on distinct performance cores. Units are generated tokens per second, calculated as 8,000 divided by the median request time in milliseconds. The same weights, prompt IDs and continuation labels are used within a column. The numerator is eight generated IDs times 1,000. The displayed rates use the unrounded median latencies. All 30 final rows passed the full comparison gate for this short workload.

| Engine | Pythia-14M | Tiny-LLM | Pythia-70M |
|---|---|---|---|
| native | 99.20 | 243.07 | 26.26 |
| native_packed | 139.53 | 278.59 | 28.59 |
| torch_cpu | 208.00 | 232.47 | 49.48 |
| torch_packed | 179.05 | 410.83 | 58.04 |
| manual | 105.62 | 262.49 | 37.12 |
| transformers | 95.27 | 214.74 | 38.85 |
| inductor | 153.43 | 173.04 | 39.86 |
| llama_cpp | 278.13 | 415.61 | 53.05 |
| onnxruntime | 62.46 | 82.86 | 22.13 |
| openvino | 126.98 | 203.86 | 32.78 |

On these three runs the opt-in packed Torch path exceeded the compiled decode control in every column. Ordinary Torch won on Pythia-14M among the Aether paths. The llama.cpp control led both smaller checkpoints. Its Tiny-LLM margin over packed Torch was about one percent, below the resolution justified by these variable observations. Native did not beat Inductor everywhere. These are descriptive results, with one final isolated worker per engine and checkpoint. They are not a statistical assertion about machines, power states, other workloads or full-graph Inductor.

## Per-phase diagnostics and memory

| Model | Engine | Request ms | p95 ms | One output ms | First step ms | Decode tok·s⁻¹ | ITL ms | RSS MiB | Peak MiB |
|---|---|---|---|---|---|---|---|---|---|
| Pythia-14M | native | 80.65 | 130.07 | 14.13 | 10.77 | 158.83 | 6.46 | 111.9 | 111.9 |
| Pythia-14M | native_packed | 57.33 | 94.97 | 9.65 | 14.03 | 152.92 | 6.67 | 87.4 | 125.9 |
| Pythia-14M | torch_cpu | 38.46 | 47.67 | 5.97 | 7.27 | 197.69 | 4.77 | 273.4 | 273.4 |
| Pythia-14M | torch_packed | 44.68 | 89.90 | 6.31 | 9.96 | 179.29 | 5.36 | 246.1 | 279.2 |
| Pythia-14M | manual | 75.74 | 124.66 | 7.30 | 9.15 | 152.70 | 6.48 | 398.7 | 421.3 |
| Pythia-14M | transformers | 83.97 | 256.89 | 15.12 | 10.82 | 108.53 | 8.92 | 399.9 | 421.6 |
| Pythia-14M | inductor | 52.14 | 70.66 | 14.79 | 23.02 | 149.21 | 6.24 | 491.4 | 523.0 |
| Pythia-14M | llama_cpp | 28.76 | 36.34 | 6.15 | 7.36 | 272.18 | 3.51 | 93.2 | 93.2 |
| Pythia-14M | onnxruntime | 128.07 | 199.02 | 16.02 | 12.15 | 115.16 | 4.22 | 154.6 | 156.2 |
| Pythia-14M | openvino | 63.00 | 85.37 | 14.55 | 13.03 | 159.70 | 6.10 | 311.2 | 318.9 |
| Tiny-LLM | native | 32.91 | 37.51 | 6.38 | 7.50 | 218.08 | 4.23 | 108.8 | 112.1 |
| Tiny-LLM | native_packed | 28.72 | 53.54 | 3.03 | 8.65 | 245.77 | 3.84 | 85.5 | 122.9 |
| Tiny-LLM | torch_cpu | 34.41 | 41.66 | 5.25 | 4.86 | 274.51 | 3.67 | 272.2 | 272.2 |
| Tiny-LLM | torch_packed | 19.47 | 27.39 | 3.72 | 4.40 | 314.18 | 2.82 | 247.7 | 277.8 |
| Tiny-LLM | manual | 30.48 | 43.97 | 5.25 | 4.56 | 276.13 | 3.56 | 394.6 | 415.7 |
| Tiny-LLM | transformers | 37.25 | 40.70 | 6.69 | 6.54 | 178.64 | 5.54 | 394.8 | 415.5 |
| Tiny-LLM | inductor | 46.23 | 79.53 | 12.44 | 17.08 | 156.42 | 5.85 | 477.4 | 508.4 |
| Tiny-LLM | llama_cpp | 19.25 | 29.63 | 2.95 | 3.30 | 368.27 | 2.75 | 72.9 | 72.9 |
| Tiny-LLM | onnxruntime | 96.55 | 143.26 | 8.23 | 27.11 | 235.14 | 3.96 | 141.9 | 148.0 |
| Tiny-LLM | openvino | 39.24 | 45.91 | 8.48 | 8.53 | 265.81 | 3.63 | 254.0 | 257.9 |
| Pythia-70M | native | 304.63 | 394.17 | 122.50 | 71.46 | 44.18 | 22.59 | 326.6 | 328.7 |
| Pythia-70M | native_packed | 279.86 | 524.26 | 60.41 | 66.77 | 52.38 | 19.05 | 228.5 | 377.9 |
| Pythia-70M | torch_cpu | 161.67 | 191.44 | 41.86 | 34.68 | 52.33 | 17.72 | 488.2 | 489.8 |
| Pythia-70M | torch_packed | 137.85 | 193.72 | 29.47 | 33.20 | 64.41 | 15.29 | 391.0 | 535.8 |
| Pythia-70M | manual | 215.52 | 256.85 | 31.90 | 31.99 | 52.02 | 18.67 | 615.4 | 744.3 |
| Pythia-70M | transformers | 205.91 | 265.18 | 49.64 | 52.02 | 34.19 | 28.56 | 617.5 | 744.5 |
| Pythia-70M | inductor | 200.69 | 371.68 | 34.70 | 43.53 | 55.85 | 16.74 | 707.1 | 743.8 |
| Pythia-70M | llama_cpp | 150.81 | 208.98 | 28.28 | 30.12 | 68.71 | 14.14 | 239.2 | 239.2 |
| Pythia-70M | onnxruntime | 361.55 | 415.16 | 65.75 | 68.72 | 27.48 | 42.90 | 442.0 | 445.1 |
| Pythia-70M | openvino | 244.05 | 312.58 | 58.01 | 50.92 | 44.03 | 21.31 | 1029.2 | 1036.9 |

One output is the separate one-token request API. First step and inter-token latency (ITL) come from ten additional forward-step runs including host logits and argmax. Decode throughput excludes the first step. These traces do not reconstruct the timing of a fused generate API. Peak is the maximum process working set up to the end of timing, including loading. RSS is a subsequent snapshot. Initial load, cold requests, means, sample deviations, prompt rates, working set and private commit are in [blocks.csv](tables/experiments/blocks.csv). There were no power readings or hardware counters.

## Which metrics favor Aether

Each cell counts the final model blocks in which the Aether arm had the better observed value, out of three. Higher favors throughput. Lower favors time and memory. The counts do not weight by checkpoint size, imply statistical significance or select a different Aether backend for each model. The [936 direct comparisons](tables/metric-comparisons.csv) include the original values and signed percentage differences for every control. A positive percentage means a larger number regardless of whether larger is desirable.

| Control | Aether arm | Request tok/s | Request p95 | One-output latency | First step | Decode tok/s | Inter-token latency | RSS | Process peak | Private commit |
|---|---|---|---|---|---|---|---|---|---|---|
| Inductor | Native | 1 | 1 | 2 | 2 | 2 | 1 | 3 | 3 | 3 |
| Inductor | Native packed | 1 | 1 | 2 | 2 | 2 | 1 | 3 | 3 | 3 |
| Inductor | Torch | 3 | 3 | 2 | 3 | 2 | 2 | 3 | 3 | 3 |
| Inductor | Torch packed | 3 | 2 | 3 | 3 | 3 | 3 | 3 | 3 | 3 |
| llama.cpp | Native | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| llama.cpp | Native packed | 0 | 0 | 0 | 0 | 0 | 0 | 2 | 0 | 0 |
| llama.cpp | Torch | 0 | 1 | 1 | 1 | 0 | 0 | 0 | 0 | 0 |
| llama.cpp | Torch packed | 1 | 2 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

On Pythia-70M packed Torch processed 58.04 generated tokens per second over full requests versus 53.05 for llama.cpp. In the **separate step API** the ordering reversed. llama.cpp measured 68.71 decode tokens per second versus 64.41 for packed Torch. Its one-output request took 28.28 ms versus 29.47 ms, and its process high-water mark was 239.2 MiB versus 535.8 MiB. Different amounts of Python work and host logit transfer occur in the diagnostic and request APIs. Neither the request lead nor the step ordering alone identifies a kernel-level cause.

## Numerical evidence

| Model | Engine | Max abs | Max KL | Min cosine | PPL change fraction | Top-1 | Exact values vs source† |
|---|---|---|---|---|---|---|---|
| Pythia-14M | native_packed | 0.0029335 | 5.088e-08 | 1 | 1.7632e-05 | 1 | False |
| Pythia-14M | torch_packed | 0.0050678 | 5.2843e-08 | 1 | -4.6755e-05 | 1 | False |
| Pythia-14M | inductor | 0.0010605 | 3.996e-09 | 1 | -1.9988e-05 | 1 | False |
| Pythia-14M | llama_cpp | 0.002784 | 1.6868e-08 | 1 | -5.4764e-05 | 1 | False |
| Tiny-LLM | native_packed | 1.3351e-05 | 2.2487e-12 | 1 | -1.5966e-07 | 1 | False |
| Tiny-LLM | torch_packed | 7.6294e-06 | 5.4117e-13 | 1 | 9.3187e-08 | 1 | False |
| Tiny-LLM | inductor | 6.6757e-06 | 7.3337e-13 | 1 | 2.1945e-07 | 1 | False |
| Tiny-LLM | llama_cpp | 1.3828e-05 | 1.959e-12 | 1 | -2.6981e-08 | 1 | False |
| Pythia-70M | native_packed | 0.0026855 | 2.2601e-07 | 1 | 0.00010676 | 1 | False |
| Pythia-70M | torch_packed | 0.001709 | 5.7074e-08 | 1 | 7.2744e-06 | 1 | False |
| Pythia-70M | inductor | 0.0010986 | 4.8422e-08 | 1 | 2.6494e-05 | 1 | False |
| Pythia-70M | llama_cpp | 0.0015869 | 9.3019e-08 | 1 | 2.8877e-05 | 1 | False |

† The last field is the comparator’s exact-value flag against the source. It is separate from a byte comparison of stored arrays. Values rounded for display can hide very small differences. All 336 recorded packed and corresponding ordinary arrays matched byte for byte across the seven fully identified worker blocks. The comparison covers teacher-forced, free-running and fresh-prefix captures for eight steps each. A match against the unpacked executor does not imply bitwise equivalence to eager. The [per-probe CSV](tables/experiments/numerics.csv) includes relative error, KL divergence, cosine, top-1, drift and candidate and source cache comparisons. Eight labels are a probe, not a corpus quality estimate.

## Earlier runs and sensitivity

| Engine | Pythia-70M A | Pythia-70M reverse | Pythia-14M A | Tiny-LLM A |
|---|---|---|---|---|
| native | 35.43 | 44.67 | 98.26 | 198.78 |
| native_packed | 54.53 | 50.84 | 91.63 | 272.20 |
| torch_cpu | 55.59 | 51.18 | 115.74 | 186.88 |
| torch_packed | 68.82 | 69.49 | 116.80 | 235.52 |
| manual | 58.91 | 54.83 | 79.36 | 154.77 |
| transformers | 56.35 | 50.76 | 63.55 | 138.12 |
| inductor | 56.82 | 41.91 | 93.85 | 143.46 |
| llama_cpp | 52.33 | 47.74 | 160.94 | 292.79 |
| onnxruntime | 28.73 | 27.35 | 43.64 | 103.05 |
| openvino | 45.51 | 43.74 | 130.85 | 109.86 |

These blocks predate the change to reclaim the old head before allocating the input table. The two smaller A blocks overlapped a Rust build restricted to other logical CPUs, which can still affect package power and memory. They are exploratory. The two Pythia-70M blocks used opposite worker order. The final blocks ran after the Rust build. Uncontrolled clock and system activity remain. An earlier nine-arm pilot (measure-a) recorded 61.67 tok/s on llama.cpp versus 54.35 on packed Torch. It lacks the complete benchmark-tree digest, so all nine pilot rows are marked incomplete. The [raw calls](tables/experiments/requests.csv) retain those measurements.

## Controls and replay

The [job receipts](tables/jobs.json) include model source bindings, exact artifact and derived graph hashes, software versions, logical CPU IDs, order and runner source identifiers. The release tag and uncommitted worktree are different. The final runtime digest is 1d522d6e3136208a1d3e8c8b7ba9334f89cec8c593eda5c60c19b43751c0878a. See [step traces](tables/experiments/steps.csv), [KVLM on Vulkan](Aether-KVLM-Research.md), [reproduction instructions](Reproduction.md) and [release replay](Aether-Release-Replay.md).

Each fresh worker loaded its model, performed one first call, one warmup, ten consecutive timed calls and ten one-output requests. A seeded shuffle and its reverse determine engine order. Isolated blocks are not paired trials. No outliers were removed. The p95 is the nearest rank, so with ten observations it is the maximum. The Inductor control used eager prefill, a static cache, full-graph compiled decode with no measured graph breaks or retraces. A shared disk cache was allowed. Cold request time includes any lazy compilation in that process and cannot be called clean-cache compilation time. Model file loading, AEG compilation, GGUF conversion and ONNX export are outside request timing.
