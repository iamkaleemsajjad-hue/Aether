# Kaggle Benchmark Runbook — Aether Runtime (3-Engine Setup)

Complete, cell-by-cell instructions for running the multi-engine benchmark on a
**Kaggle GPU notebook (2× Tesla T4, 4 vCPU, ~31 GiB RAM)**.

> **Aether is compiled from the cloned source code** — not from a pip release.
> The active engines measured are:
> 1. `transformers` — HuggingFace Transformers on PyTorch eager (reference baseline)
> 2. `pytorch_native` — Hand-written PyTorch decode loop, same weights as baseline
> 3. `aether` — Aether Runtime AOT compiler + runtime (subject under test)

---

## Kaggle Notebook Settings

In the right-hand panel of your Kaggle notebook:
- **Accelerator**: `GPU T4 x2`
- **Language**: `Python`
- **Internet**: `On` (required for git clone and model weights download)
- **Persistence**: `Files only` (optional, preserves output files across sessions)

---

## Cell 1 — Clone and Install Aether from Source

Record the exact source revision before installing. This example pins the
runtime build on W that includes both the prefill and hybrid storage changes.
For a new comparison, substitute the full
commit under test and use a fresh output directory for each build. The
historical September notebook cloned a moving branch. Its exact checkout
cannot be inferred from the notebook upload commit.

```python
# Clone the repository
!git clone --branch W https://github.com/iamkaleemsajjad-hue/Aether.git /kaggle/working/aether
%cd /kaggle/working/aether

!git checkout --detach 412737c73dc380b0022b6806226319e057bbeb42
!git rev-parse HEAD
!pip install -q -e ".[transformers-frontend,benchmark]"

# Install benchmark measurement dependencies (telemetry, plotting, formatting)
!pip install -q -r benchmark/requirements.txt
```

---

## Cell 2 — Verify Environment & CUDA Detection

Confirm that CUDA is available, Tesla T4 GPUs are detected, and Aether is running from the cloned source.

```python
%cd /kaggle/working/aether

import sys
# Ensure the cloned source 'src' is first in sys.path in the Jupyter kernel
if "/kaggle/working/aether/src" not in sys.path:
    sys.path.insert(0, "/kaggle/working/aether/src")

# Clear namespace package cache if aether was imported before sys.path was set
if "aether" in sys.modules and getattr(sys.modules["aether"], "__file__", None) is None:
    del sys.modules["aether"]

import torch
import aether

print(f"PyTorch version : {torch.__version__}")
print(f"CUDA available  : {torch.cuda.is_available()}")
print(f"GPU device count: {torch.cuda.device_count()}")
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i}: {p.name} | VRAM: {p.total_memory/1024**3:.1f} GiB | Compute: sm_{p.major}{p.minor}")

print(f"Aether path     : {aether.__file__}")
assert aether.__file__ and "/kaggle/working/aether" in aether.__file__, "Aether must be loaded from cloned source!"
print("\n[OK] Environment verified.")
```

---

## Cell 3 — Smoke Benchmark (Quick End-to-End Test ~2-3 min)

Runs the smallest real benchmark across all 3 engines to verify the pipeline, model downloads, and metric reporting before launching the full run.

```python
%cd /kaggle/working/aether

!python benchmark.py \
    --smoke \
    --output-dir /kaggle/working/bench_smoke
```

---

## Cell 4 — Run Full Benchmark

Choose one of the following runs:

### Option A: Standard Fast Run (~15–20 minutes)
Benchmarks the charter models across common batch sizes and sequence lengths:

```python
%cd /kaggle/working/aether

!python benchmark.py \
    --batch-sizes 1,2,4,8 \
    --prompt-tokens 32,256 \
    --output-tokens 32,128 \
    --measure-iters 5 \
    --output-dir /kaggle/working/benchmark_results
```

### Option B: Comprehensive Full Run (~45–60 minutes)
Runs all models across the complete parameter sweep matrix:

```python
%cd /kaggle/working/aether

!python benchmark.py \
    --engines aether,pytorch_native,transformers --devices 1 --threads 2 \
    --precision fp16 --batch-sizes 1,2,4,8,16 --prompt-tokens 32,256,1024 \
    --output-tokens 32,128,512 --warmup-iters 3 --measure-iters 10 --seed 1234 \
    --output-dir /kaggle/working/benchmark_results
!pip freeze > /kaggle/working/benchmark_results/environment.txt
```

Record the GPU UUID, power state and other device users before and after each
run. Check the per-model revisions, resolved attention backend, artifact weight
index, tokenizer IDs, actual output lengths and cache flags. Archive the raw
JSON, logs and exact command. Compare sampled RSS, peak allocated, reserved
and post-warmup incremental device bytes separately. Repeat in reverse order
on the same physical device. Compare raw generated IDs and teacher-forced
logits separately before interpreting a speedup as quality preserving.

---

## Cell 5 — Display Benchmark Report & View Results

Display the generated markdown report directly inside your Kaggle notebook:

```python
from IPython.display import Markdown, display
from pathlib import Path

report_path = Path("/kaggle/working/benchmark_results/reports/BENCHMARK_REPORT.md")
if not report_path.exists():
    # Fallback to smoke run if full run wasn't executed
    report_path = Path("/kaggle/working/bench_smoke/reports/BENCHMARK_REPORT.md")

if report_path.exists():
    display(Markdown(report_path.read_text(encoding="utf-8")))
else:
    print("Report file not found. Check output directory.")
```

---

## Cell 6 — Preview Generated Comparison Charts

View the latency and throughput charts generated by the benchmark:

```python
import glob
import matplotlib.pyplot as plt
import matplotlib.image as mpimg

graph_dir = "/kaggle/working/benchmark_results/graphs"
charts = sorted(glob.glob(f"{graph_dir}/*.png"))

if not charts:
    charts = sorted(glob.glob("/kaggle/working/bench_smoke/graphs/*.png"))

print(f"Found {len(charts)} chart(s):")
for chart_path in charts:
    print(f"Displaying: {chart_path}")
    img = mpimg.imread(chart_path)
    plt.figure(figsize=(10, 6))
    plt.imshow(img)
    plt.axis('off')
    plt.show()
```
