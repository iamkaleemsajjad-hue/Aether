# Aether CPU inference study and one-T4 protocol

[Research paper](../../docs/Aether-Universal-Optimization-Research.docx) · [Engineering report](../../docs/Aether-Universal-Optimization-Engineering.docx) · [Kaggle notebook](../../benchmark/Aether-Universal-Optimization.ipynb) · [Run guide](../../docs/Aether-Universal-Kaggle-README.md) · [Primary references](references.md)

## Measured results

The confirmation used one Linux x86-64 runner per model, FP32, unpadded prompts, original token IDs, greedy decoding, no EOS stop, batch one and two numerical threads. Each comparison below uses the same runner for all engines **within one row**. Old A and old B are separate processes that loaded the same fresh AEG. Changes in the table are relative to the mean of the two original throughput medians. See the [full sample table](benchmark_results.csv) for the independent cold call, timing range and median absolute deviation. TTFT is streamed time to the first Aether ID. The frameworks have one-token proxies. RSS is the sampled inference peak in a separate request, rounded to MiB.

| Model, 32 in / 8 out | Old A tok/s | Revised | Old B | Change | Manual | Generate | TTFT ms, A → revised | RSS MiB, A → revised |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| SmolLM2 | 25.38 | 28.30 | 26.83 | +8.4% | 17.44 | 16.93 | 91 → 88 | 812 → 811 |
| Qwen3 | 8.16 | 9.16 | 8.38 | +10.7% | 9.21 | 9.03 | 283 → 281 | 2,584 → 2,579 |
| GPT-Neo | 6.45 | 10.56 | 6.75 | +60.0% | 12.75 | 12.83 | 643 → 336 | 1,665 → 1,660 |

The [confirmation](evidence/50486200119) also includes 256/16, 32/64 and 1,024/8. The revised median throughput exceeded both old runs in all twelve cells. At 1,024/8 Qwen3’s median inter-token gap rose 8.04% relative to the two old medians despite faster prefill. The earlier workspace policy regressed SmolLM2 at 256/16. The revised dispatch excludes that shape. No causal claim about compiler packing follows from the CPU timings.

### Separate optimized comparison

[Final control run](evidence/50490786867), 32/8, FP32, batch one. These hosts differ from confirmation. Do not combine their values to calculate speedups.

| Model | Eager reference | Manual | Transformers | Inductor | Aether | Aether / Inductor peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| SmolLM2 | 30.29 | 32.70 | 32.46 | 38.68 | 31.60 | 811 / 1,104 |
| Qwen3 | 6.18 | 6.62 | 6.62 | 6.86 | 8.59 | 2,578 / 2,890 |
| GPT-Neo | 15.40 | 14.97 | 15.06 | 16.31 | 12.30 | 1,659 / 2,195 |

The original PyTorch model serves as the eager reference. Manual uses its default attention and may coincide with eager. Generation calls the Transformers API. The CPU Inductor arm compiled one-token decode with reset static storage for SmolLM2 and Qwen3 and dynamic forward for GPT-Neo. Each final worker reported three graphs, no graph breaks and no retracing inside warm timings. Cold first requests for Inductor took roughly 31, 49 and 114 seconds respectively. The package retains the failed dynamic C++ builds and failed retracing trials. No vLLM or new GPU run was available here.

## Evidence index

- [Complete summary and raw timing samples](benchmark_results.json), [compact measurements](benchmark_results.csv) and [memory](memory_results.csv) cover seven studies and 21 model jobs. Failed cells have no qualified median. The two rejected static timing segments remain in their original records.
- [Compilation records](compilation_results.json) include original admission, manifests, hashes, elapsed time, memory and storage types. [Environments](environment.json) include OS, CPU capabilities and packages. Every model folder holds source hashes, original IDs, ordering, commands and logs. [All worker logs](benchmark_logs) includes failed attempts.
- [Distribution results](correctness_results.json) and [independent replay](replayed.json) retain original and tightened gate decisions. Every available comparison passed the replay. Missing traces following a failure remain missing. The full paired study checks eight continuation steps at input lengths 32, 256 and 1,024. The confirmation repeats the short distribution check and validates generated ID rows at every shape. Maximum absolute, relative, cosine, KL, perplexity, first divergence, margin and cache metrics are per position in the original records. No corpus-quality claim follows.
- [CPU attribution](kernel_profiles/cpu_inclusive.json) includes forward counts, inclusive timings, isolated real-input activation samples, native-kernel dispatch and KV bytes. Never sum overlapping parent and child intervals. No SM occupancy, CPU hardware-counter, GPU allocator or GPU bandwidth measurement was obtained.
- [Architecture matrix](architecture_matrix.csv), [detailed contracts](architecture_matrix.json), [variant inventory](variants.csv), [hardware evidence](hardware_matrix.csv) and [fixture records](fixtures) distinguish measured execution from declared support. The 40 families contain 109 example variants and 164 detection-key entries. The 26 parity-graded decoder fixtures passed CPU and Torch CPU checks. Four encoder or sequence-to-sequence fixtures ran, DeBERTa and ALBERT failed binding, Mamba and Mamba2 remain known incorrect despite narrow matches, RWKV and Jamba failed packaging, and four unsupported families were refused. OPT has no separate registry entry. Effective attention uses actual query and KV head counts. The generic GQA labels on GPT-Neo and GPT-NeoX disagree with the equal-head fixtures. Recompile historical BERT-style and T5 artifacts before evaluation.
- The first OLMoE fixture took 29.26 → 41.22 ms. Isolated CPU reruns measured 43.97 → 15.93 → 24.90 ms and Torch CPU measured 17.26 → 19.13 → 16.15 ms. Run order, calibration and host activity preclude a firm conclusion. The [fixture folder](fixtures) keeps all three reruns. Fixture memory is a Python trace peak, separate from process RSS.
- [Checksums](checksums.json) cover the machine-readable files and logs. The raw vocabulary arrays are retained in the separate local evidence archive and in the original GitHub job artifacts for their retention period. No weights or precompiled AEGs are included.

## Revision ledger

| Study directory | Actions run | Checkout | Purpose |
|---|---:|---|---|
| base | [50478152689](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50478152689) | 1e4a800 | Original runtime reproduction against e96aaa3 |
| paired | [50479854924](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50479854924) | 5c1b66f | Before, candidate, repeat, controls and full-prefix replay |
| compiled | [50480191418](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50480191418) | 769cd33 | Dynamic C++ compilation failed on two models |
| workspace | [50480578821](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50480578821) | 37f95bf | Private storage off, on, off with per-step output digests |
| static | [50485543198](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50485543198) | a5586cf | Static cache reallocation caused warm retracing on two models |
| confirm | [50486200119](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50486200119) | 324b3d7 | Shape-gated prefill and shorter temporary lifetimes |
| control | [50490786867](https://github.com/iamkaleemsajjad-hue/Aether/actions/runs/50490786867) | 3c66d29 | Reused static addresses, all three optimized controls |

The original runtime is e96aaa3b97f7f2bfb15dec604b626bc615bcbbf8. The final controls changed benchmark code alone. The preceding revision has identical runtime sources. The earlier report’s numbers and the September T4 notebook were kept separate. The new CUDA protocol requires exactly one selected physical T4 and six engine configurations plus the older Aether executor.

## Reproduce and audit

For the Linux CPU comparison, clone W with full history and check out the indicated revision. Use a clean Python 3.12 environment and empty paths. The published workers used 3.12.16. Inspect the exact environment for each run. The full-distribution paired run uses the default command. Use the final commands below at 3c66d29. The independent [paired](../../.github/workflows/universal-cpu.yml), [workspace](../../.github/workflows/workspace-cpu.yml) and [compiled](../../.github/workflows/compiled-cpu.yml) workflows install dependencies from the source checkout.

```bash
git clone --branch W --single-branch https://github.com/iamkaleemsajjad-hue/Aether.git Aether
cd Aether
git checkout --detach 3c66d2925241477f91eb7d58fcebfba50e159b69
python -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[formats,transformers-frontend]" transformers==4.57.3 numpy==1.26.4 huggingface-hub==0.36.0
export HF_HUB_DISABLE_XET=1 OPENBLAS_NUM_THREADS=2 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
for m in smol qwen neo
do
  python -m benchmark.universal_cpu "$m" "scratch/confirm-$m" "runs/confirm/paired-$m" --confirm
  python -m benchmark.universal_cpu "$m" "scratch/control-$m" "runs/control/compiled-$m" --controls
done
```

Each requested work and output leaf must be new. The worker adds the original revision as a detached Git worktree. The AEG is built from original sources with require_hf. Compare the complete record before interpreting any throughput. For an independent fixture run, use the checked-out source, Torch 2.9.1 CPU, NumPy 1.26.4, Transformers 4.57.3 and one BLAS thread. The published local fixtures used Windows Python 3.10. Set PYTHONPATH to the original src tree plus the harness checkout for the old executor. The recorded revision identifies the harness and runtime_revision identifies the runtime. The diagnostic compiler permits uncertified fixtures only for these tests.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m benchmark.architecture_matrix fresh-matrix.json
python -m benchmark.architecture_matrix fresh-olmoe.json --only olmoe
```

To replay the archived evidence, return to the publication checkout on W. From the project root, extract the local archive into a new directory called runs, or download each job with gh run download RUN_ID -D runs/STUDY_DIRECTORY. Place the fixture JSON files from this folder directly under runs. Keep failed jobs. Once the original arrays are available, run the following commands. The first regenerates the stricter comparisons. The second builds the tables from the original worker records. Do not combine original arrays with new timings.

```bash
python -m research.universal.replay runs rebuilt/replayed.json
python research/universal/collect.py runs --out rebuilt
python -m pytest -q --no-cov tests/tools/test_universal_study.py tests/tools/test_research_t4.py
```

Use the [one-T4 notebook guide](../../docs/Aether-Universal-Kaggle-README.md) for the separate FP16 experiment. Its outputs are independent of these CPU records.
