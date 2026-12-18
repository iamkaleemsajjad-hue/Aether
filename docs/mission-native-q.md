# Native Q projection and output ownership

The dense CPU engine has two independently reproduced execution issues. This
area compares against `7d5f793`; the loader ownership correction is already in
that baseline. No optimizer pass or hardware tier is promoted by these changes.

## Confirmed code paths

The single-token native branch used `rmsnorm_linear` for Q and then normalized
the same input again for K/V. It neither eliminated the normalized array nor
used `_linear`, which resolves encoded projection scales/zero points and
request-local adapters. Prefill already used `_linear`.

`test_native_q_projection.py` constructs complete one-layer GQA decoders and
compares real prefill plus three cached steps against independently expanded
INT8 Q weights, `(codes - zero) * scale`. Before the correction, both NumPy
controls pass and both actual native cases fail on cached decode (41/41 logits
differ; observed maximum absolute difference reaches 1.4958138). After sharing
the normalized input through `_linear`, all four cases pass. This verifies
manual encoded-Q execution; loaded AEG projections remain decoded FP32 arrays.

The SGEMM wrapper normalizes operands to FP32 and then copies its already-FP32
BLAS result. The allocation regression observes a 524,512-byte traced peak for
a 262,144-byte result, in both one-row and four-row cases. Five dtype/layout
and independent-ownership controls pass before the correction. The intended
correction preserves conversion with `astype(..., copy=False)` on the fresh
matmul result. All seven ownership/allocation checks now pass; both measured
allocation cases stay within 327,680 bytes including their 262,144-byte result.

The native C++ kernels and their public symbols remain available. Dense
`forward`, including `forward_step` and generation, uses the shared projection
dispatch. The standalone fused kernel is an optional single projection, not a
fused Q/K/V schedule. No AEG schema or serialized weight changes are involved.

## Reference equations and reading

RMSNorm is `gain * x / sqrt(mean(x*x) + epsilon)` for the HF checkpoints under
test. Zhang and Sennrich's [paper, equation
(4)](https://arxiv.org/abs/1910.07467) defines the unstabilized RMS transform;
the [authors' TensorFlow reference](https://github.com/bzhangGo/rmsnorm/blob/master/rmsnorm_tensorflow.py)
and [HF 4.57.3 LlamaRMSNorm](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/llama/modeling_llama.py)
place epsilon inside the square root. The authors' Torch reference instead
adds epsilon after RMS; those stabilized functions are not interchangeable.
LayerNorm, unity-offset gains, normalization placement, Q/K head/full norms,
projection biases, LoRA and TTT retain their existing shared-path semantics.

[NumPy's matmul contract](https://numpy.org/doc/1.26/reference/generated/numpy.matmul.html)
returns a freshly allocated result when no output is supplied.
[astype](https://numpy.org/doc/1.26/reference/generated/numpy.ndarray.astype.html)
defaults to making a copy. The allocation tests also verify FP32 bits, writable
independent output storage, strided/transposed inputs and input conversions.

Related reading covers the complete CPU engine, the shared native/quantized
projection implementations, loader/codec ownership, hybrid reuse, direct
callers and relevant source/API/normalization/adapter/cache tests. The
[original architecture note](mission-architecture-note.md) still applies:
handwritten engines consume weights and execution contracts; graph fusion
alone is not executable acceleration.

## Measurement and validation contract

`python tools/benchmark_native_q.py --output result.json` requires a real native
provider and available RAM. It alternates the actual old Q-plus-normalization
operations with normalized-input reuse, using seven warmups, 51 paired timings
and 11 separate traced-allocation samples. A float64 equation checks both
outputs outside the timed region. This isolated operation does not establish
full-model tokens/s, TTFT or process RSS.

The dense HF harness now exercises generation in every measured fresh reader
process, with alternating role order, balanced source caches and a shared
certified artifact. Every process receives original-HF numerical/token/PPL
checks. Compare seven independent process medians separately from the seven
within-process repetitions; do not treat those repetitions as 49 independent
process trials. The CI baseline is pinned to `7d5f793`.

## Executed local operation measurements

Physical Intel Core i5-1334U, Windows build 26200, Python 3.10.11, NumPy 1.26.4,
one numerical thread, actual cached g++ native provider. The report retains
compiler flags, ISA/build identity and all samples. Median [min,max] is in
microseconds; traced peak ranges are bytes and include Python/NumPy overhead.

| Projection width | Fused Q then separate K/V norm | Reused norm and SGEMM | Old traced peak | Current traced peak |
|---|---:|---:|---:|---:|
| 64 | 35.6 [30.7,103.1] | 20.4 [16.9,242.8] | 3264–4648 | 2648–2760 |
| 512 | 149.8 [137.6,203.6] | 66.9 [60.8,97.4] | 6572–8428 | 6080–6192 |
| 1024 | 540.0 [485.8,1134.4] | 228.1 [198.5,343.1] | 10556–12244 | 10176 |

The current operation improves all three medians and traced peak ranges. The
64-wide current maximum latency is worse; the spread is retained. Maximum
query error against the float64 equation is 1.3278004e-6 for the current
operation and 2.9484083e-7 for the old one. These are Q vectors, not language
model logits or corpus quality. No process-RSS or generation-speed conclusion
is inferred from this operation benchmark.

The [initial operation run](measurements/native-q-local-before-sgemm.json)
showed higher current traced peaks at larger widths before SGEMM ownership
was corrected; retain it as the reason to address the output copy. The
[final operation samples](measurements/native-q-local-final.json) and
[local validation/provenance](measurements/native-q-local-validation.json)
retain the executed observations and the two source-file hashes.

The initial related run has **305 passed, two existing skips**. The correction
plus measurement tests have **11 passed**. Ruff/mypy pass on the four new or
touched benchmark/test files. The CPU engine's pre-existing findings remain
69 Ruff and 120 mypy diagnostics, with no added code/message findings.
The shared kernel module remains at 20 Ruff and 40 mypy findings, with no
added code/message diagnostics; the ownership test also passes Ruff/mypy.
The complete Q-only local run has **5,571 passed, 42 skipped, two failures**
in 421.731 s of JUnit time. Those failures are the existing JSON/SSE MCP HTTP
framing cases; the audit RAM admission and allocation controls pass without
relaxed guards. Line coverage is 45,259/57,438 = 78.796267280%; source-line
deletions and execution-path variation limit comparison to the prior run.
All **70** kernel/Q/ownership checks passed after both changes. The JSON files
record that initial experiment. Compiler executable names are retained without
local profile paths.

A later Windows integration run passed 127 focused tests with one CUDA skip,
including both HTTP modes, native Q, SGEMM, placement and hybrid cache checks.
The loopback fixture now sends correctly framed HTTP/1.1 chunks and a second
test covers fixed-length JSON and event-stream responses. The original
two failures above remain part of the historical measurement.

The [22-pass dispositions and hardware table](mission-dense-load.md#pass-and-hardware-disposition)
remain unchanged. This area adds physical Windows/native CPU regression and
operation measurements; additional accelerator execution, trained/corpus
quality, 8B performance, packed inference and long-context serving remain open.
