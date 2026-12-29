# Reproducing the CPU measurements

Start with this working tree. The parent commit alone contains the comparison controller's dependencies but lacks the new optimizations and controller. Use a fresh output directory. Leave the original jobs, checkpoint files and portable bundle read-only.

## Inputs and controls

The [previous reproduction instructions](../universal-inference/Reproduction.md) describe the Windows toolchain, llama.cpp bridge build, checkpoint preparation, AEG compilation, GGUF verification and warmed PyTorch reference capture. Use that procedure for the input files and controls only. Use this study's source tree for the candidate. Before running, check the exact checkpoint revisions, GGUF, bridge and AEG identities against [provenance.csv](evidence/provenance.csv). Rebuilt AEG manifests can have different hashes. Record those as a new study. A comparison requires a trusted `benchmark.trained_cpu` directory with a successful manual capture, its job.json and the local files referenced by that job. These paths are machine-specific. Reconstruct the jobs on another host using the same prompts and labels in [the short receipts](evidence/provenance.csv) and [long receipts](evidence/long-bindings.csv). Do not point them at arbitrary untrusted libraries.

The opt-in backend setting for ordinary users of the Torch CPU backend is `AETHER_CPU_PACKED_DECODE=1`. The study uses the packed loader directly and rejects a refusal, an unexercised kernel or a different executor. Check the reported kernel and call count. Production loading can retain the ordinary path when a guard fails. A packed plan currently requires MKL reporting AVX2, at most two Torch threads, an eligible privately loaded FP32 decoder and compatible native kernels. Native CPU and the ordinary Torch paths remain independently selectable. No global thread or precision policy changed.

## PowerShell on the measurement host

Use the repository root and the same installed Python environment. Adapt the CPU affinity mask on a different host and record that change. The measurement host used processors 0 and 2. Avoid simultaneous jobs. These commands deliberately use a new directory each time.

~~~powershell
$study = Join-Path $PWD ("build/check-" + [guid]::NewGuid().ToString("N"))
New-Item -ItemType Directory -Path $study -ErrorAction Stop | Out-Null
git archive -o "$study/baseline.zip" 3728cac5b22eb9225ee0d28388119ccf46c88bc4 src/aether benchmark/trained_cpu.py
if ($LASTEXITCODE) { throw "Missing baseline revision" }
Expand-Archive -LiteralPath "$study/baseline.zip" -DestinationPath "$study/original"
$env:PYTHONPATH = "$PWD/src;$PWD/build/portable-decode/otel;$PWD"
$env:PYTHONUTF8 = "1"
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:HF_HUB_OFFLINE = "1"
$env:TRANSFORMERS_OFFLINE = "1"
$env:USE_FLAX = "0"
$env:USE_TF = "0"
$env:TOKENIZERS_PARALLELISM = "false"
$env:AETHER_TORCH_DTYPE = "float32"
$env:AETHER_DECODE_CALIBRATION = "1"
$env:AETHER_CACHE_DIR = "$study/cache"
$env:OMP_NUM_THREADS = "2"
$env:MKL_NUM_THREADS = "2"
$env:OPENBLAS_NUM_THREADS = "2"
$base = "$study/original/src"
$inputs = "build/universal-inference"
$common = @("--interleave","torch_packed","--rounds","20","--seed","3628","--cores","0","2")
foreach ($key in "p14-b","tiny-b","final70") {
    foreach ($name in "revision","burst","paced","long-revision","long-paced") {
        $job = if ($name.StartsWith("long-")) { "$inputs/long-$key" } else { "$inputs/$key" }
        $opts = @()
        if ($name.EndsWith("revision")) { $opts += @("--baseline-src",$base) }
        if ($name -ne "burst") { $opts += @("--settle-ms","250") }
        python -B -m tools.compare_cpu_revisions $job @common @opts --out "$study/final/$name/$key"
        if ($LASTEXITCODE) { Write-Warning "Unqualified $key $name. Keep its directory." }
    }
    python -B -m tools.compare_cpu_revisions "$inputs/long-$key" --baseline-src $base --engines torch_packed --out "$study/final/long/$key" --cores 0 2 --seed 3628 --rounds 15 --blocks 2
    if ($LASTEXITCODE) { Write-Warning "Unqualified isolated $key. Retain original output." }
}
~~~

The six extra long resident comparisons followed the isolated study in the original session. In a repeat, record the ordering of different experiments. Within each comparison keep both arms and all iterations. The reference arrays are read from the manual worker and bound by digest in the resident jobs. Isolated jobs generate a new reference for each block. The [controller](../../tools/compare_cpu_revisions.py) records failures and checks ordering, model inputs, source fingerprints, thread affinity, actual packed kernel use, fixed output IDs and full-logit gates. A measured worker is provisional until its enclosing comparison qualifies it.

## Correctness and fixture studies

The archived diagnostic bundle has its own externally supplied index digest. If regenerating the bundle with different inputs, review and record the new digest separately. Only the diagnostic fixture runs allow uncertified artifacts. The trained runs require admission.

~~~powershell
$bundle = "build/portable-decode/bundle"
$hash = "fff4c453b176236fbb0527485c2aa2f83640d6b4e0c34fb2266db0f71dfa0bb1"
python -B -m benchmark.portable_replay $bundle "$study/families-final.json" --device cpu --index-sha256 $hash
python -B docs/decode-study/replay/seq2seq.py "$study/seq2seq.json" --cores 0 2
Remove-Item Env:AETHER_DECODE_CALIBRATION -ErrorAction SilentlyContinue
python -B docs/decode-study/replay/family_latency.py $bundle "$study/family-latency" --baseline-src $base --index-sha256 $hash --core 0 --rounds 12
python -B docs/decode-study/replay/family_pairs.py $bundle "$study/family-pairs" --baseline-src $base --index-sha256 $hash --core 0 --rounds 24
python -B docs/decode-study/replay/family_pairs.py $bundle "$study/family-pairs-repeat" --baseline-src $base --index-sha256 $hash --core 0 --rounds 48
python -B docs/decode-study/replay/reduction.py $bundle "$study/reduction" --index-sha256 $hash --core 0 --rounds 48
python -B docs/decode-study/replay/reduction.py $bundle "$study/reduction-repeat" --index-sha256 $hash --core 0 --rounds 96
python -B docs/decode-study/replay/dispatch.py $bundle "$study/dispatch.csv" --index-sha256 $hash
$mini = "$HOME/.cache/huggingface/hub/models--sentence-transformers--all-MiniLM-L6-v2/snapshots/c9745ed1d9f207416be6d2e6f8de32d1f16199bf"
python -B docs/decode-study/replay/encoder.py $mini build/newstudy/strict-mini/bert/model.aeg "$study/minilm.json"
~~~

The first isolated runner is archived as `latency/isolated_runner.py` under the raw study directory. Its later optional synchronization callback runs before starting the timer. The paired script needs Windows local process pipes. The reduction experiment switches the helper before each request within a single process and restores it on exit. Run it alone.

The trained [stress replay](../universal-inference/replay/stress.py) reads a job next to its script and writes new per-case subdirectories. Copy it to the fresh directory, refresh the job bindings using the controller and use the same cache and dtype settings as the comparison.

~~~powershell
$env:AETHER_DECODE_CALIBRATION = "1"
Copy-Item -LiteralPath docs/universal-inference/replay/stress.py -Destination "$study/final/stress.py"
foreach ($key in "p14-b","tiny-b","final70") {
    python -B -c "from pathlib import Path;import sys;from tools.compare_cpu_revisions import _job;from benchmark.research_t4.protocol import save;save(Path(sys.argv[2])/'job.json',_job(Path(sys.argv[1]),16,[0,2]))" "$inputs/$key" "$study/final/$key"
    if ($LASTEXITCODE) { throw "Input verification failed" }
    python -B "$study/final/stress.py" $key
    if ($LASTEXITCODE) { Write-Warning "Inspect stress outputs for $key" }
}
~~~

## Raw table export and checks

The exact study archive includes the intermediate experimental runs. The main export reads those in addition to the final runs. Do not populate missing intermediate directories with reruns on another revision. The isolated export recognizes the interrupted `final70` and the complete `final70-repeat` directories, refusing to discard a completed comparison. The second command independently exports only the supplementary longer resident pairs.

~~~powershell
python -B docs/decode-study/replay/summarize.py build/decode-study "$study/export"
python -B docs/decode-study/replay/summarize.py build/decode-study "$study/long-pairs" --long-pairs
python -B docs/decode-study/replay/verify_families.py docs/decode-study/evidence "$study/rechecked-families.csv"
python -B docs/decode-study/replay/verify_logits.py build/decode-study "$study/rechecked-logits.csv"
Remove-Item Env:AETHER_DECODE_CALIBRATION -ErrorAction SilentlyContinue
Remove-Item Env:AETHER_TORCH_DTYPE -ErrorAction SilentlyContinue
$focus = Get-Content docs/decode-study/replay/test-selection.txt
python -B -m pytest @focus -q -o addopts= --tb=short --strict-markers --disable-warnings -rs --basetemp "$study/focus-tmp" -p no:cacheprovider
$rest = $focus | ForEach-Object { "--ignore=$_" }
python -B -m pytest tests @rest -q -o addopts= --tb=short --strict-markers --disable-warnings -rs --basetemp "$study/rest-tmp" -p no:cacheprovider
python -B -m pytest tests/unit/test_distributed_complete.py::TestMultiProcessDistributed -q -o addopts= --strict-markers -rs --basetemp "$study/ipc-tmp" -p no:cacheprovider
$env:AETHER_RUN_PASS_AUDIT_INTEGRATION = "1"
python -B -m pytest tests/tools/test_pass_audit.py::test_real_public_compile_audit_smoke -q -o addopts= --strict-markers -rs --basetemp "$study/public-smoke-tmp" -p no:cacheprovider
~~~

The fixture and trained-model timings are different experiments. Comparing them directly would mix model sizes, work performed, output length and executors.

## Native startup and final validation

Use the setup above, including the working directories and thread limits. Extract the recorded generation source from the study ZIP into a separate directory. It is the control for the native loader measurement. Check the source IDs against [Native startup](Native-startup.md) before interpreting a comparison. The full paired generation experiments and four profiled Torch loads ran before the last Native change. To reproduce their exact Python source, prepare a separate copy of the study repository with its `src/aether` directory taken from `timed-source.zip`. The replay scripts resolve their own repository root. Running those with the final source records a new tree ID. Never replace an archived input in place.

~~~powershell
Expand-Archive -LiteralPath "build/decode-study/timed-source.zip" -DestinationPath "$study/measured"
$env:AETHER_DECODE_CALIBRATION = "1"
$env:AETHER_TORCH_DTYPE = "float32"
python -B docs/decode-study/replay/startup.py build/universal-inference/final70 "$study/startup" --baseline-src $base --cores 0 2
if ($LASTEXITCODE) { throw "Packed adapter profile failed" }
python -B docs/decode-study/replay/native_load.py build/universal-inference "$study/native-load" --baseline-src "$study/measured/src" --cores 0 2 --rounds 10
if ($LASTEXITCODE) { throw "Review native-load records before comparing" }
Remove-Item Env:AETHER_DECODE_CALIBRATION -ErrorAction SilentlyContinue
Remove-Item Env:AETHER_TORCH_DTYPE -ErrorAction SilentlyContinue
python -B -m pytest tests/tools/test_profile_aeg_load.py tests/tools/test_portable_replay.py tests/unit/test_accelerator_bootstrap.py tests/unit/test_cpu_host_portability.py tests/unit/test_hardware_portability.py tests/unit/test_native_projection.py tests/unit/test_native_cpu_request_parity.py tests/unit/test_native_cpu_reproducibility.py tests/unit/test_native_cpu_kernels.py tests/unit/test_packed_decoder_views.py tests/unit/test_packed_decode.py tests/unit/test_packaged_cpu_startup.py -q -o addopts= --tb=short --strict-markers --disable-warnings -rs --basetemp "$study/native-final-tmp" -p no:cacheprovider
python -B -m benchmark.portable_replay $bundle "$study/families-loader.json" --device cpu --index-sha256 $hash
$env:AETHER_RUN_PASS_AUDIT_INTEGRATION = "1"
python -B -m pytest tests/tools/test_pass_audit.py::test_real_public_compile_audit_smoke -q -o addopts= --strict-markers -rs --basetemp "$study/loader-smoke-tmp" -p no:cacheprovider
python -B scripts/generate_stubs.py --check
python -B -m ruff check --select E9,F63,F7,F82 src/aether tests tools/compare_cpu_revisions.py docs/decode-study/replay
python -B -m ruff check docs/decode-study/replay tools/compare_cpu_revisions.py tests/tools/test_compare_cpu_revisions.py tests/unit/test_packaged_cpu_startup.py
git diff --check
~~~

The native comparison is intentionally strict. It rejects a host recompile, execution by the reference fallback, changed library bytes, a different executor, an absent discovery change or a cached logit difference. On systems without a matching packaged native kernel, retain the resulting failure as evidence and test host compilation separately. Use an absolute path to the trusted inputs if a worker's current directory differs from the parent.
