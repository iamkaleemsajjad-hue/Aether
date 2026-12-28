# CPU comparison with llama.cpp

**llama.cpp led both fixed-core blocks on Pythia-70M.** It also beat both Aether executors in both blocks under normal Windows scheduling. Aether's Torch CPU executor was competitive with Inductor when all workers were restricted to the same two physical cores. The native Aether executor trailed Inductor in every block.

## Results on 32 input and eight generated tokens

The [raw requests, CPU masks, source hashes and numerical summaries](tables/pythia-llama-cpu.json) cover one trained checkpoint, one prompt and four orderings. There were 24 independent worker processes. All qualified. Each worker used a two-thread budget at batch one with FP32 weights. Times begin with input IDs and end with output IDs. All eight tokens count toward throughput, and the clock includes prompt evaluation.

### Same two physical cores

The first and reverse columns show warmed output tokens per second in each order. The combined column divides eight by the median of all 18 warmed request times in seconds. One-token latency is the median of 18 separately timed one-token requests. Peak working set is the larger process peak across the two workers.

| Engine | First tok/s | Reverse tok/s | Combined tok/s | Eight tokens, ms | One token, ms | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | 55.84 | 53.63 | **54.71** | 146.2 | 32.5 | 239.3 |
| Aether Torch CPU | 48.00 | 39.54 | **46.51** | 172.0 | 35.2 | 491.7 |
| PyTorch Inductor | 41.72 | 39.82 | 40.19 | 199.1 | 41.5 | 744.4 |
| PyTorch eager | 33.72 | 43.42 | 36.18 | 221.1 | 36.0 | 745.3 |
| Transformers generate | 21.56 | 36.89 | 25.90 | 308.9 | 77.1 | 744.4 |
| Aether native | 17.39 | 30.80 | 25.47 | 314.1 | 89.7 | 328.2 |

Aether Torch CPU delivered **15.0% less throughput than llama.cpp** and **15.7% more than Inductor** when pooling these requests. The Inductor comparison changed direction. Aether was 15.1% ahead in the first order and 0.7% behind in reverse. In reverse, eager PyTorch also beat Aether Torch CPU. The first eight-token request after loading took 225 and 244 ms for Aether Torch CPU, 310 and 249 ms for llama.cpp and 11.82 and 16.57 seconds for Inductor, including first-use compilation. Disk caches could be warm. These first calls do not include model load or conversion.

### Normal Windows scheduling

We ran this pair first. Each block has five warmed requests per engine. The combined column uses all ten times. These are separate results because we changed the affinity, order seed and trial count for the follow-up.

| Engine | First tok/s | Reverse tok/s | Combined tok/s | Eight tokens, ms | One token, ms | Peak MiB |
|---|---:|---:|---:|---:|---:|---:|
| llama.cpp | 36.82 | 36.27 | **36.54** | 218.9 | 45.6 | 239.4 |
| PyTorch eager | 22.23 | 43.32 | 30.38 | 263.4 | 52.0 | 744.7 |
| PyTorch Inductor | 28.99 | 31.06 | 29.99 | 266.7 | 66.0 | 745.0 |
| Transformers generate | 18.08 | 38.21 | 24.03 | 333.0 | 62.6 | 744.7 |
| Aether Torch CPU | 25.92 | 14.16 | **17.97** | 445.1 | 90.1 | 491.7 |
| Aether native | 17.84 | 12.36 | 14.94 | 535.3 | 178.6 | 328.7 |

All four Inductor workers captured one decode graph with 338 captured operations, zero graph breaks and unchanged counters over the timed requests. Across all workers the available system memory at startup ranged from 838 to 1,593 MiB. The machine was shared with other applications. We did not isolate frequency, thermal limits, contention or paging. We kept every timing sample. There are only two processes per engine per scheduling policy. The change in throughput across policies cannot be attributed to core affinity alone. These measurements do not establish a durable lead across hosts, model sizes, quantization levels, longer contexts or GPUs.

The llama.cpp log reports a 268.66 MiB memory-mapped model buffer, a 6.00 MiB KV buffer with capacity 256 and an 8.26 MiB compute buffer. Its reported process peak is below the mapped model size. Working set measures resident pages and can omit file-backed pages. Treat these figures as observations of resident memory on this host. They cannot establish a minimum RAM requirement or identical accounting across runtimes.

### Numerical check

All 168 timed eight-token requests returned the same IDs, `[253, 8467, 310, 4797, 15, 187, 187, 3]`. Every first call, warmup and one-token probe agreed with the corresponding prefix. Replaying all 576 saved vocabulary rows reproduced all 24 quality reports. These are repeated measurements of **one** continuation. The table uses the worst error over all four processes of each engine. The cache column compares each engine's own cached logits against its fresh prefixes. The two columns on the right use the fixed teacher labels and eager PyTorch as reference.

| Engine | Teacher max abs | Free max abs | Cache max abs | Max KL | Absolute relative PPL drift |
|---|---:|---:|---:|---:|---:|
| llama.cpp | 0.001587 | 0.001709 | 0.001465 | 9.30e-8 | 0.00289% |
| Aether Torch CPU | 0.001709 | 0.001831 | 0.002075 | 5.71e-8 | 0.00073% |
| PyTorch Inductor | 0.001099 | 0.002563 | 0.002441 | 4.84e-8 | 0.00265% |
| PyTorch eager | 0 | 0 | 0.002563 | 0 | 0 |
| Transformers generate | 0 | 0 | 0.002563 | 0 | 0 |
| Aether native | 0.002686 | 0.004639 | 0.003174 | 2.26e-7 | 0.01068% |

For Transformers the timed IDs come directly from `generate`. The separate logit checks replay those histories through the underlying Hugging Face forward pass. Small FP32 differences survived the conversions and operator choices. Even eager PyTorch's cached and fresh results have small differences. The agreement here concerns the measured continuations and acceptance thresholds.

## What each engine runs

This comparison uses the trained [Pythia-70M checkpoint](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) on an Intel Core i5-1334U under Windows. Aether starts from W revision `e603f50c6379f77fa5e92605a9031f0ca104824b` plus the local CPU and benchmark changes. The evidence records the source tree hash. No GPU participates.

* **PyTorch eager** uses a cached manual greedy loop over the original Hugging Face model. This is the numerical reference for the timing comparison.
* **Transformers** uses the same source model with `generate`. Both Hugging Face routes use the model's resolved default attention backend.
* **Inductor** uses the same source weights, eager prefill and full-graph compiled decode with a reset static cache. It must capture a graph and keep the graph count and captured calls stable throughout the timed block, with zero graph breaks.
* **Aether native** reads the strictly admitted FP32 AEG and uses the bundled CPU kernels. **Aether Torch CPU** uses the same AEG with Torch operations. The benchmark no longer imports Torch just to call the native generator. Framework memory figures from the earlier four-engine study are therefore a separate experiment.
* **llama.cpp** uses the [official CPU build b13741](https://github.com/ggml-org/llama.cpp/releases/tag/b13741), its [GPT-NeoX converter](https://github.com/ggml-org/llama.cpp/blob/96585a55b40f7262bffabb0093e13ed3de24f4e7/conversion/gptneox.py) and the [native batch API](https://github.com/ggml-org/llama.cpp/blob/96585a55b40f7262bffabb0093e13ed3de24f4e7/include/llama.h). The benchmark sends token IDs to C++ and reads the raw output IDs. No server, text decoding, chat template, automatic BOS or round-trip tokenization is involved. The generated GGUF is 283,479,648 bytes. Conversion took 25.56 seconds outside inference. The bridge uses zero GPU layers, FP32 keys and values, and disables Flash Attention to keep the cache precision explicit. The Windows build loaded the Alder Lake CPU backend.

### Weight and output checks

The original learned values are FP16 and can be represented exactly in FP32. All six engines use FP32 model weights. We verified every one of the 70,426,624 values in all 76 learned GGUF tensors against the SafeTensors source after undoing the difference in QKV layout. Six causal-mask buffers, six mask sentinels and six rotary frequency buffers are recorded separately. The source and GGUF shapes need not be the same as Aether's 100 packaged tensors because the containers group projections differently. Only GPT-NeoX currently has this independent tensor-by-tensor check in the converter driver. The older generic suite's FP16 GGUF path is separate.

The same input IDs, fixed teacher labels, greedy sampling, batch one and two CPU threads apply to each process. The model always generates the requested count, including after an EOS ID. A new request clears the visible KV history. Reusing storage does not permit reusing a prompt. llama.cpp rounds the requested capacity up internally. The logs record the actual context size and KV bytes. A second context is created only after timing to keep cached and full-prefix numerical checks independent.

All timed and instrumented requests must agree on generated IDs. The existing [comparison code](../../benchmark/research_t4/equivalence.py) checks the full vocabulary on teacher-forced and free-running histories and compares cached and fresh-prefix results. It requires identical greedy IDs, full top-one agreement, maximum KL at most 0.01, absolute relative perplexity drift at most 1%, minimum cosine similarity 0.999 and mean absolute error at most 0.1. Qualification on a short continuation does not establish general model quality.

The first request and a second warmup precede five timed requests and five independent one-token probes per worker under default scheduling. Each fixed-core worker does nine of each. Throughput divides generated tokens by median request time, including prefill. One-token latency uses a separate request. Peak working set includes the runner, runtime, model loading and generation up to the last timed probe. It excludes the later logit captures. A file mapping can be only partly resident, so this metric cannot establish how much total storage or physical memory a runtime needs. The Inductor disk cache can persist between processes. Warm timings exclude offline compilation, conversion and cold setup.

## Reproduce on Windows

Use a fresh folder with this source revision and its local changes. Start in an x64 Visual Studio developer shell with Python 3.10, Git, GitHub CLI and MinGW g++ on PATH. The measured installation used NumPy 1.26.4, Torch 2.9.1+cpu and Transformers 4.57.3. Follow [the Pythia download and admission steps](Aether-CPU-Admission-Validation.md#reproduce-the-trained-cpu-comparison) to create the local source and strictly admitted AEG. The commands below assume their documented paths. The CPU build and its source must come from the same release. Only load trusted native libraries.

```powershell
$ErrorActionPreference = "Stop"
$root = "build/compare-llama"
$src = "build/pythia-70m"
$aeg = "build/pythia-verified/gpt_neox/model.aeg"
$ids = "docs/gpu-research/tables/pythia-admission-cpu.json"
$env:TORCHINDUCTOR_COMPILE_THREADS = "1"
$env:TORCHINDUCTOR_CACHE_DIR = "$PWD/build/cpu-inductor"
$env:AETHER_DECODE_CALIBRATION = "1"
$env:CXX = "cl"
New-Item -ItemType Directory -Path $root | Out-Null
git clone --branch b13741 --depth 1 --single-branch https://github.com/ggml-org/llama.cpp.git "$root/source"
if ((git -C "$root/source" rev-parse HEAD) -ne "96585a55b40f7262bffabb0093e13ed3de24f4e7") { throw "Wrong source" }
$zip = "llama-b13741-bin-win-cpu-x64.zip"
gh release download b13741 --repo ggml-org/llama.cpp --pattern $zip --dir $root
if ((Get-FileHash "$root/$zip").Hash -ne "dd28a4ee4d7915d3b41505f4d7319091707874d8fdfe9d1420a238f465793b03") { throw "Wrong binary" }
Expand-Archive "$root/$zip" -DestinationPath "$root/bin"
g++ -O3 -std=c++17 -shared -static -DLLAMA_SHARED -DGGML_SHARED "-I$root/source/include" "-I$root/source/ggml/include" benchmark/llama_cpu_bridge.cpp "$root/bin/llama.dll" "$root/bin/ggml.dll" -o "$root/bin/aether_llama.dll"
if ($LASTEXITCODE) { throw "Bridge build failed" }
python -m benchmark.llama_cpu --checkout "$root/source" --source $src --out "$root/verified"
if ($LASTEXITCODE) { throw "Inspect the conversion log" }
$common = @("--source",$src,"--artifact",$aeg,"--workload",$ids,"--threads","2","--transformers","--llama-dir","$root/verified","--llama-bridge","$root/bin/aether_llama.dll")
python -m benchmark.trained_cpu @common --rounds 5 --out "$root/first"
python -m benchmark.trained_cpu @common --rounds 5 --out "$root/reverse" --reverse
```

The first block shuffles the six engines using seed 1234. The second inverts the complete order. Use a fresh output directory for every attempt. Look at `summary.json` for qualification. Each engine retains `worker.log`, `record.json`, `quality.json` and `traces/` when available. A process that reports a timing before qualification can still fail. The driver returns nonzero on incomplete or failed comparisons.

### Repeat on fixed cores

Windows reported two physical cores in efficiency class 1, each with two logical processors, and eight single-thread cores in class 0. We used the first logical processor of each class 1 core. The local launcher in the evidence ZIP reads the Windows topology, restricts its own affinity, and samples the mask inherited by each child about once per second. These samples establish where the process could run. They cannot tell us where a thread was running at every instant.

```powershell
$fixed = @("--rounds","9","--seed","4321")
python build/llama-study/fixed_cores.py @common @fixed --out "$root/fixed-first"
python build/llama-study/fixed_cores.py @common @fixed --out "$root/fixed-reverse" --reverse
```

The following equivalent affinity setting needs only psutil. Use it instead of the previous two commands if you do not have the ZIP. Check the topology on your own host before choosing logical processors. This shorter version omits the mask log.

```powershell
$fixed = @("--rounds","9","--seed","4321")
$pin = "import psutil, sys, subprocess; psutil.Process().cpu_affinity([0,2]); sys.exit(subprocess.call([sys.executable,'-m','benchmark.trained_cpu',*sys.argv[1:]]))"
python -c $pin @common @fixed --out "$root/fixed-first"
python -c $pin @common @fixed --out "$root/fixed-reverse" --reverse
```
