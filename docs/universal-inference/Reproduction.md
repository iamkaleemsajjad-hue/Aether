# Reproduce the trained CPU study

## Which experiment this is

Use the source snapshot that accompanies this report. The smaller source-and-reports ZIP is ready to overlay at the root of a clean checkout. The original evidence archive includes the matching runtime and a copy of the tests before a two-line style cleanup. The base is W at e603f50c6379f77fa5e92605a9031f0ca104824b with local, unpublished changes. A fresh clone of that commit **by itself** lacks these changes. The earlier v1.3.5 tag is used only for the [separate executor replay](Aether-Release-Replay.md). The Kaggle T4 archive is neither an input nor an output of this experiment.

The evidence archive contains a final source snapshot (build/universal-inference/final-source.zip), prior sources, original harnesses, block jobs, worker records, raw traces and an integrity manifest. It omits model weights, generated binaries and build caches. Inspect the archive and compare its SHA-256 with the adjacent receipt before using it. To reproduce in a fresh Git working directory, extract the source snapshot as an overlay on a **new disposable** checkout of the base. Do not apply it over unrelated changes. Run from the root with Python importing src/aether from this tree. The [job receipts](tables/jobs.json) record the runtime and benchmark Python tree digests. If either differs, label the new experiment separately.

## Host and dependencies

The measurement machine was an Intel Core i5-1334U on 64-bit Windows. The comparison fixed two physical performance cores using one logical processor per core. Run in an x64 Visual Studio developer PowerShell with cl, MinGW-w64 g++, Git, GitHub CLI and Python 3.10.11. The following commands give the key measured package versions. They are not a lock of every build or transitive wheel. Save the actual environment for the new experiment. An independent clean Windows installation has not been certified.

~~~powershell
$root = Join-Path $PWD ("build/reproduce-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $root -ErrorAction Stop | Out-Null
py -3.10 -m venv "$root/env"
$env:PATH = "$root/env/Scripts;" + $env:PATH
python -m pip install "torch==2.9.1+cpu" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e . "numpy==1.26.4" "transformers==4.57.3" "tokenizers==0.22.2" "safetensors==0.7.0" "psutil==7.2.2" "sentencepiece==0.2.1" "onnx==1.22.0" "onnxruntime==1.23.2" "openvino==2025.4.0" "protobuf==5.29.6" "pytest==9.2.0" tiktoken pyyaml
if ($LASTEXITCODE) { throw "Dependency installation failed" }
python -m pip check
if ($LASTEXITCODE) { throw "Incompatible environment" }
python -m pip freeze | Out-File -Encoding utf8 "$root/environment.txt"
$env:PYTHONPATH = "$PWD/src;$PWD"
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:CXX = "cl"
$env:USE_TF = "0"
$env:USE_FLAX = "0"
$env:CUDA_VISIBLE_DEVICES = ""
$env:OMP_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:TOKENIZERS_PARALLELISM = "false"
$env:TORCHINDUCTOR_COMPILE_THREADS = "1"
$env:TORCHINDUCTOR_CACHE_DIR = "$root/inductor"
$env:AETHER_CACHE_DIR = "$root/cache"
$env:AETHER_TORCH_DTYPE = "float32"
$env:AETHER_DECODE_CALIBRATION = "1"
python -c "import aether,pathlib; from benchmark.paired_runtime import tree_id; P=pathlib.Path; print(aether.__file__); assert P(aether.__file__).resolve().is_relative_to(P('src').resolve()); print([tree_id(P(k),'*.py') for k in ('src/aether','benchmark')])"
if ($LASTEXITCODE) { throw "Wrong installation" }
~~~

## Prepare the external CPU control

The b13741 Windows archive and the converter are independently pinned. See the [original bridge instructions](../gpu-research/Aether-llama-cpp-CPU.md) for the experiment that introduced the control. This run uses ten warm samples and additional engines.

~~~powershell
git clone --branch b13741 --depth 1 --single-branch https://github.com/ggml-org/llama.cpp.git "$root/llama"
if ((git -C "$root/llama" rev-parse HEAD) -ne "96585a55b40f7262bffabb0093e13ed3de24f4e7") { throw "Unexpected converter" }
$zip = "llama-b13741-bin-win-cpu-x64.zip"
gh release download b13741 --repo ggml-org/llama.cpp --pattern $zip --dir $root
if ($LASTEXITCODE) { throw "Download failed" }
if ((Get-FileHash "$root/$zip").Hash -ne "dd28a4ee4d7915d3b41505f4d7319091707874d8fdfe9d1420a238f465793b03") { throw "Unexpected binary" }
Expand-Archive "$root/$zip" -DestinationPath "$root/bin"
g++ -O3 -std=c++17 -shared -static -DLLAMA_SHARED -DGGML_SHARED "-I$root/llama/include" "-I$root/llama/ggml/include" benchmark/llama_cpu_bridge.cpp "$root/bin/llama.dll" "$root/bin/ggml.dll" -o "$root/bin/aether_llama.dll"
if ($LASTEXITCODE) { throw "Bridge build failed" }
~~~

## Checkpoints, admission, derivation and timing

Run once per model. Set the key to p14, tiny or p70. The helper obtains only the files in the recorded admission inventory and verifies byte count and SHA-256 before publishing workload.json. For an existing local checkpoint add --source DIRECTORY to the preparation command and set $source to that original directory. The offline mode was independently exercised on all three sources. Source preparation does not run remote model code. The experiment reused an admitted Pythia-70M AEG. These instructions deliberately regenerate it. A fresh manifest need not have the historical byte digest.

~~~powershell
$key = "p14"
$family = if ($key -eq "tiny") { "llama" } else { "gpt_neox" }
$cap = if ($key -eq "p70") { 40 } else { 128 }
$case = "$root/$key"
python -m tools.prepare_trained_cpu $key --out "$case/inputs"
if ($LASTEXITCODE) { throw "Source verification failed" }
$source = "$case/inputs/source"
$job = "$case/inputs/workload.json"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
python -m benchmark.admission_matrix --source $family $source --out "$case/compiled"
if ($LASTEXITCODE) { throw "Inspect the admission record before timing" }
$aeg = "$case/compiled/$family/model.aeg"
python -m benchmark.llama_cpu --source $source --checkout "$root/llama" --out "$case/gguf"
if ($LASTEXITCODE) { throw "Conversion failed" }
python -m tools.verify_gguf_weights --source $source --checkout "$root/llama" --converted "$case/gguf" --out "$case/weights.json"
if ($LASTEXITCODE) { throw "No complete GGUF weight proof" }
python -m benchmark.graph_cpu --artifact $aeg --context $cap --out "$case/graph"
if ($LASTEXITCODE) { throw "Export failed" }
$common = @("--source",$source,"--artifact",$aeg,"--workload",$job,"--threads","2","--seed","1234","--rounds","10","--transformers","--packed","--onnx-dir","$case/graph","--openvino","--llama-dir","$case/gguf","--llama-bridge","$root/bin/aether_llama.dll")
python -m tools.trained_cpu_windows @common --out "$case/first"
$firstStatus = $LASTEXITCODE
python -m tools.trained_cpu_windows @common --out "$case/reverse" --reverse
$secondStatus = $LASTEXITCODE
python -m tools.trained_cpu_report "$case/first" "$case/reverse" --out "$case/recomputed"
if ($firstStatus -or $secondStatus -or $LASTEXITCODE) { throw "Partial comparison. Retain all records and inspect the failing worker." }
~~~

The Windows launcher checks accessible CPUs in one processor group and records observed child affinity. The exact original launcher is in the evidence bundle. The version in tools also respects pre-existing CPU restrictions. On a different host invoke benchmark.trained_cpu directly in a suitably pinned process and record that difference. Use fresh output names for retries. Leave failed attempts in place. Lacking a compatible library, CPU instruction set or packed path is a coverage gap. A timing from a failing row does not count.

For each trained control the worker reloads the model, times a first request, warms up and measures ten full and ten one-output requests. It then runs separate step profiles and numerical captures. The one-output request is a latency proxy, distinct from a streaming delivery timestamp. The same prompt and greedy output count apply to every engine. Inductor compiles static-cache decode, while its prefill remains eager. Report each block separately. Compilation and conversion have separate receipts. The final table uses the reverse blocks on the latest runtime. The archive preserves earlier revisions and concurrent-load attempts too.

## Isolate the experimental paths

~~~powershell
$block = "$case/reverse"
python -m tools.paired_storage $block --rounds 10 --out "$case/native.json"
if ($LASTEXITCODE) { throw "Native ablation failed" }
python -m tools.paired_storage $block --torch --rounds 10 --out "$case/torch.json"
if ($LASTEXITCODE) { throw "Torch ablation failed" }
$proof = @("--native-pairs","$case/native.json","--torch-pairs","$case/torch.json")
python -m tools.verify_paired_continuations $block @proof --out "$case/extended"
if ($LASTEXITCODE) { throw "Check extended verification before interpreting the longer workload" }
python -m tools.plan_trained_cpu $block @proof --requests 500 --peak-mib 600
if ($key -eq "p70") {
    python -m benchmark.lookup_cpu --artifact $aeg --workload $job --length 16 --rounds 10 --out "$case/lookup-native.json"
    python -m benchmark.lookup_cpu --artifact $aeg --workload $job --length 16 --rounds 10 --torch --out "$case/lookup-torch.json"
}
~~~

Each packed pair keeps both layouts in memory and balances the first arm. Read memory from the isolated workers. The extended verifier reloads the HF source and both ordinary Aether executors, checks all 16 greedy steps, and compares the new free-running FP32 digests against the two captures saved by each paired experiment. Repeated original continuation labels serve as a teacher-forced numerical stress test. Their perplexity is not a measure of general language quality. The planner is an offline replay. Do not interpret a projected 500-request cost as a measured service run.

## Check longer contexts and actual batches

The [standalone CPU stress runner](replay/stress.py) uses a trained job to locate the original checkpoint, matching AEG and precise code. Run it in an otherwise idle session after the corresponding reverse block, using the same two-thread environment. Keep Python assertions enabled. The input to the script is a directory name next to the script, not an absolute path. The runner creates a new stress-reverse directory there. It launches a fresh process for each of five arms.

~~~powershell
Copy-Item -LiteralPath docs/universal-inference/replay/stress.py -Destination "$case/stress.py"
python -B "$case/stress.py" reverse
if ($LASTEXITCODE) { throw "Inspect each exit.json, record.json and worker.log" }
~~~

The single-stream tests use 256, 512 and min(1,024, context limit minus 16) prompt IDs and 16 outputs. They retain FP32 vocabulary vectors along the source greedy history plus an independent free-running generation. Batches of 2, 4, 8 and 16 use distinct cyclic rotations of the 32 input IDs and eight outputs per sequence. These check IDs only. No speed ranking comes from this validation run. The Native arm reports batched cases as unsupported in this harness. Do not reinterpret those rows as successful batch measurements.

## Replay the archive without downloading models

From the root, extract the evidence bundle into a separate directory and set $evidence to that directory. File hashes cover the unmodified observations. These commands need NumPy and the corresponding benchmark scripts. They read the stored arrays and do not rerun inference.

~~~powershell
$raw = "$evidence/build/universal-inference"
python -m tools.trained_cpu_report "$raw/measure-a" "$raw/paired-a" "$raw/paired-b" "$raw/p14-a" "$raw/tiny-a" "$raw/final70" "$raw/p14-b" "$raw/tiny-b" --out "$root/archive-recomputed"
python -m tools.plan_trained_cpu "$raw/final70" --native-pairs "$raw/pairs-final70-native.json" --torch-pairs "$raw/pairs-final70-torch.json" --requests 500 --peak-mib 600
~~~

To recompute the paired sensitivity intervals, run the following command from the checkout containing this evidence.

~~~powershell
python -m tools.paired_uncertainty docs/universal-inference/tables/paired-storage.json --out "$root/paired-sensitivity.csv"
~~~

Compare the resulting four CSV files with [the original tables](tables/experiments/blocks.csv). The older pilot lacks a benchmark tree digest and stays incomplete. For the [release comparison](Aether-Release-Replay.md), the archived release.py script documents the original directory structure, CPU indices and worker order. A fresh replay requires fresh local job paths, the corresponding source trees, and appropriate physical cores on the new machine. Its absolute paths are historical observations.

## KVLM on an independent Vulkan adapter

The optional [KVLM runner](../../benchmark/kvlm_gpu.rs) is a separate experiment. Start from the [pinned repository](https://github.com/ankit1063/KVLM/tree/3a8ccb0dd8f4501138e4248e72d7a7ddfeb01f56). Use separate clean and working copies. The measured local build restricted the workspace to kvlm-core, disabled default features on its ureq dependency for offline local inputs and used a generated dependency lock. It did not build the desktop app. Use a local trusted model file. The external library packs floating weights and uses F16 cache.

~~~powershell
git clone https://github.com/ankit1063/KVLM.git "$root/kvlm"
git -C "$root/kvlm" checkout --detach 3a8ccb0dd8f4501138e4248e72d7a7ddfeb01f56
if ($LASTEXITCODE) { throw "Wrong KVLM revision" }
$kv = "$root/kvlm"
$kr = "$evidence/build/universal-inference/kvlm-run"
Copy-Item "$kr/Cargo.toml","$kr/Cargo.lock" -Destination $kv
Copy-Item "$kr/crates/kvlm-core/Cargo.toml" -Destination "$kv/crates/kvlm-core"
New-Item -ItemType Directory -Force "$kv/crates/kvlm-core/examples" | Out-Null
Copy-Item benchmark/kvlm_gpu.rs -Destination "$kv/crates/kvlm-core/examples"
$env:CARGO_PROFILE_RELEASE_LTO = "off"
$env:CARGO_PROFILE_RELEASE_CODEGEN_UNITS = "16"
$env:CARGO_PROFILE_RELEASE_DEBUG = "0"
$env:CARGO_PROFILE_RELEASE_OPT_LEVEL = "2"
cargo fetch --locked --manifest-path "$kv/Cargo.toml"
cargo build -j2 --offline --locked --release --example kvlm_gpu --manifest-path "$kv/Cargo.toml"
if ($LASTEXITCODE) { throw "Build failed" }
$runner = "$kv/target/release/examples/kvlm_gpu.exe"
& $runner "$root/tiny/gguf/model.gguf" "$root/tiny/reverse/job.json" 0 plain 10
~~~

The unmodified inference code rejected Tiny-LLM at its initial 2,048-token reservation. Preserve that failure. In the **isolated external checkout only**, change the initial m.reserve(2048)? call in crates/kvlm-core/src/gpu/model.rs to m.reserve(2048.min(m.context_limit()))? and rebuild with the same flags. Choose the verified Vulkan adapter index on your machine. The measured index was zero. The Tiny-LLM model limit remains 1,024. Run plain and copy separately and retain both standard error and JSONL output.

~~~powershell
cargo build -j2 --offline --locked --release --example kvlm_gpu --manifest-path "$kv/Cargo.toml"
if ($LASTEXITCODE) { throw "Adapted build failed" }
& $runner "$root/tiny/gguf/model.gguf" "$root/tiny/reverse/job.json" 0 plain 10 2> "$root/plain.err" | Out-File -Encoding utf8 "$root/plain.jsonl"
& $runner "$root/tiny/gguf/model.gguf" "$root/tiny/reverse/job.json" 0 copy 10 2> "$root/copy.err" | Out-File -Encoding utf8 "$root/copy.jsonl"
~~~

Check the reported adapter, driver, output count, token IDs and actual copy counters before computing warm medians. Exclude the first and warmup tags and use only timed rows. See [technical limitations](Aether-KVLM-Research.md). No Aether Vulkan speed comparison is valid here.

## Regression and family checks

Install the repository test extras in a separate test environment if needed. Preserve the inference environment lock. In the measured regression run the decode-calibration override was unset. Tests that require a network, CUDA, Triton or another missing device remain separate.

~~~powershell
Remove-Item Env:AETHER_DECODE_CALIBRATION -ErrorAction SilentlyContinue
python -B -m pytest tests -q -o addopts= --tb=short --strict-markers --disable-warnings -rs
python -B -m benchmark.admission_matrix --out "$root/family-workers"
~~~

The latter command runs the standard process-isolated family admission path and can require more time and memory than the in-process matrix used for the [36-family evidence](Aether-Model-Family-Validation-Matrix.md). The exact in-process harness is included as build/newstudy/matrix.py. Use only fresh result names. Retain unsupported, blocked and failed rows.
