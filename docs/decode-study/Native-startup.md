# Loading packaged CPU kernels

**All 30 pairs loaded the same Native AEG faster after delaying compiler discovery.** This measures the time inside `load_engine_from_path` on Windows after Python imports. The comparison excludes model compilation, process launch, tokenization, and generation. The [generation study](README.md) used a separate opt-in packed Torch executor and an earlier source snapshot.

## Trained checkpoint results

Ten fresh processes per arm and checkpoint ran serially on an Intel Core i5-1334U, pinned to processors 0 and 2. Each pair used the same file, prompt and executable bytes. The seed was 4711 and the next pair reversed order. Windows file cache state and CPU frequency were uncontrolled. The p95 is the largest of ten values, so tail estimates are imprecise.

| Native FP32 checkpoint | Median ms before → after | Reduction | p95 ms before → after | Faster pairs | Median RSS after load, MiB before → after | Median peak RSS to load, MiB before → after |
|---|---:|---:|---:|---:|---:|---:|
| [Pythia-14M](evidence/native-load/p14-b.json) | 1299.59 → 525.00 | 59.60% | 1736.60 → 716.10 | 10/10 | 112.05 → 111.25 | 112.05 → 111.25 |
| [Tiny-LLM](evidence/native-load/tiny-b.json) | 1414.88 → 504.39 | 64.35% | 1845.02 → 896.31 | 10/10 | 109.12 → 108.37 | 113.63 → 112.88 |
| [Pythia-70M](evidence/native-load/final70.json) | 1778.36 → 1057.42 | 40.54% | 2232.94 → 1367.52 | 10/10 | 327.47 → 326.81 | 327.47 → 326.81 |

The small RSS shifts are less than 1 MiB. No material memory gain is established here. RSS describes the worker and can include shared pages. It excludes separate compiler processes. The [CSV](evidence/native-load/comparison.csv) also contains means, sample standard deviations and SHA-256 digests.

## Diagnosis and rejected alternative

The old [AEG loader](../../src/aether/runtime/aeg_loader.py) constructed the host provider and an independent copy before trying the bundled kernel. The first construction could run local compiler discovery including a throwaway build. For an already compatible native package, that work delayed the first load in a new process.

A diagnostic Pythia-14M load took 1.235 s with the packaged library. Suppressing discovery alone took 0.456 s but lost the native library because a Windows OpenMP dependency could no longer be resolved. The NumPy fallback returned the correct tokens. That attempt fails the executor requirement and contributes no timing to the table. The raw archive retains `native-baseline.log`, `native-nodev.log`, `native-direct.log` and `native-hint.log`.

## Implementation and rollback

1. `_prepare_native_kernels` now tries the existing artifact-local loader with a fresh provider that has no compiler. Package containment, a nonempty SHA-256 digest, host compatibility, binary verification and ABI binding still apply. This uses the existing trust policy for executable artifacts. A hash alone cannot establish the publisher of an untrusted AEG.
2. For MinGW on Windows, [the native provider](../../src/aether/kernels/native_cpu.py) can resolve the fixed name `g++` locally. The executable must be absolute, outside the current directory and agree with the recorded path, size and modification time. An artifact cannot designate an arbitrary DLL search path. The temporary hint only assists dependency lookup, following [Python DLL directory handling](https://docs.python.org/3.10/library/os.html#os.add_dll_directory) and [Windows dependency resolution](https://learn.microsoft.com/en-us/windows/win32/dlls/dynamic-link-library-search-order). The hint does not qualify a compiler for builds.
3. A Windows load failure still allows a retry with the discovered host toolchain. An unavailable or incompatible bundle retains host compilation and reference fallback. Invalid descriptors fail explicitly. The compiler singleton never owns a removable AEG library handle.
4. This change needs no package migration. To isolate or roll back the loading change, use the pre-loader snapshot in `timed-source.zip` with the same trusted AEG. The two Python source tree IDs below distinguish the builds even though both worktrees have the same parent commit.

| Measurement | Runtime Python tree SHA-256 |
|---|---|
| Before, also used for generation | `391fbbb5a3e3402d942d1e9df4a9b17ac4dd41cf1f3fea2cbcae3262da8177bb` |
| After, including deferred discovery | `7be4a9bbab13d0799097e7ce9376e8758e0f9d0ab7a8f2db88107bf28c63d0eb` |

## Verification

The [driver](replay/native_load.py) required CPUExecutionEngine, a live packaged native library and the correct provider discovery state. The two builds agreed on all eight greedy IDs and the digest of all concatenated cached FP32 vocabulary vectors in every process. IDs matched the stored eager reference as well. Against eager, the largest absolute logit errors were 0.003069, 0.00001383 and 0.004639 in table order. Maximum KL was 6.34 × 10⁻⁷ or less. These probes cover three prompts. They do not imply bitwise identity to eager or unchanged quality on arbitrary inputs.

The final [startup tests](../../tests/unit/test_packaged_cpu_startup.py) are included in 253 passing focused tests. The public compile and runtime smoke test passed separately. The final CPU replay reproduced every field of the earlier 40 family records, including 36 passing fixtures, 5,616 matching batch IDs and four unsupported entries. That check exercises model portability across the recorded executors. The 60 fresh Native workers supply the separate evidence for packaged native loading. This round has no physical GPU or second-OS startup timings.

## Why packed Torch still needs work

The earlier isolated Pythia-70M comparison measured mean packed Torch setup at 7.02 s before the generation changes and 8.96 s after. [Four diagnostic profiles](evidence/adapter-startup/input.json) subsequently examined the sources in reverse-balanced order. Times in seconds include nested work and profiler overhead. The columns overlap.

| Profile | Total adapter | AEG load | Prepare owned CPU decoder | Toolchain discovery | Qualify |
|---|---:|---:|---:|---:|---:|
| [Parent](evidence/adapter-startup/0-before.json) | 13.714 | 1.823 | 3.318 | 2.802 | 0.251 |
| [Generation build](evidence/adapter-startup/1-after.json) | 8.043 | 1.451 | 1.588 | 1.153 | 0.302 |
| [Generation build](evidence/adapter-startup/2-after.json) | 7.267 | 1.037 | 1.040 | 0.740 | 0.198 |
| [Parent](evidence/adapter-startup/3-before.json) | 8.326 | 1.144 | 2.126 | 1.316 | 0.346 |

The text profiles under `startup/*/callers.txt` in the raw archive give the discovery times. Each profile matched the saved greedy IDs. Four profiles cannot establish an improvement or explain all variation. Packed Torch deliberately opens the AEG with `prepare_native_kernels=False` and prepares its own qualified kernel. The Native change above does not remove that cost. See [reproduction](Reproduction.md) for the separate commands.
