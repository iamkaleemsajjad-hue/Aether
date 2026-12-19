"""Paired CPU experiments. One physical Linux host per checkpoint, one process per engine.

Run with python -m benchmark.universal_cpu MODEL WORK OUT. No precompiled inputs.
The pre-change executor is loaded directly from a detached checkout on the same AEG.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import os
import random
import statistics
import subprocess
import sys
import time
import traceback
import tracemalloc
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from .research_t4.protocol import (
    HF_ENGINES,
    MODELS,
    ROOT,
    data,
    digest,
    environment,
    revision,
    save,
    verify,
)
from .research_t4.run import launch

BASE = "e96aaa3b97f7f2bfb15dec604b626bc615bcbbf8"
# No padding. Each pair is (input tokens, newly generated IDs).
SHAPES = ((32, 8), (256, 16), (32, 64), (1024, 8))
SCRATCH = ("separate", "reuse", "separate_again")
CONFIRM = False


def compare_brackets(rows, control="before", current="candidate", repeat="repeat"):
    """Flag unfavorable changes beyond the two same-host control medians' drift."""
    by_cell = {(r["engine"], r["prompt"], r["output"]): r for r in rows}
    result = []
    for engine, p, n in by_cell:
        if engine != current or not all((v, p, n) in by_cell for v in (control, repeat)):
            continue
        a, b, c = (by_cell[v, p, n] for v in (control, current, repeat))
        for metric in ("ms", "first_ms", "itl_ms", "peak_rss", "tok_s"):
            x, y, z = a.get(metric), b.get(metric), c.get(metric)
            if not all((x, y, z)):
                continue
            mid, drift = (x + z) / 2, abs(x - z)
            worse = (mid - y if metric == "tok_s" else y - mid) > drift
            result.append(
                dict(
                    prompt=p,
                    output=n,
                    metric=metric,
                    controls=[x, z],
                    measured=y,
                    change_pct=100 * (y / mid - 1),
                    review=worse,
                )
            )
    return result


def probe(engine, ids, n):
    """Count and time actual leaf calls. A forward range includes its children."""
    import numpy as np

    from aether.runtime.cpu_engine import KVCache

    totals, calls = Counter(), Counter()
    phase = "prefill"
    activation = []
    sizes = {}
    forwards = []
    layers = engine.weights.layers

    def intercept(target, key, tag, stack):
        original = getattr(target, key)

        def measured(*args, **kwargs):
            nonlocal phase
            label = tag
            if tag == "forward":
                phase = "prefill" if not forwards else "decode"
                forwards.append(int(np.size(args[0])))
            if tag == "linear":
                label = args[2][1] if len(args) > 2 else "vocab"
            if tag == "gelu" and not activation:
                activation.append(args[0].copy())
            name = phase + "/" + label
            t = time.perf_counter_ns()
            value = original(*args, **kwargs)
            totals[name] += time.perf_counter_ns() - t
            calls[name] += 1
            if tag == "forward":
                cache = value[1]
                sizes[phase] = {
                    "kv_allocated": sum(
                        x.nbytes for x in cache.keys + cache.values if x is not None
                    ),
                    "kv_live": sum(
                        x[: cache.stored_lengths[i]].nbytes
                        for xs in (cache.keys, cache.values)
                        for i, x in enumerate(xs)
                        if x is not None
                    ),
                    "length": cache.length,
                }
            return value

        stack.enter_context(patch.object(target, key, measured))

    with contextlib.ExitStack() as stack:
        for name in (
            "forward",
            "_linear",
            "_gelu",
            "_attention",
            "_norm",
            "_head_norm",
            "_apply_rope",
            "_sample",
            "_ffn_activation",
        ):
            intercept(engine, name, name.lstrip("_"), stack)
        intercept(KVCache, "append", "kv", stack)
        intercept(engine.kernels, "flash_attn", "native_attention", stack)
        for op in ("softmax_owned", "swiglu_owned", "softmax", "swiglu"):
            if hasattr(engine.kernels, op):
                intercept(engine.kernels, op, op, stack)
        tokens = list(map(int, engine.generate_iter(ids, max_tokens=n)))
    report = dict(
        elapsed_ns=totals,
        calls=calls,
        forwards=forwards,
        cache=sizes,
        ids=tokens,
        layers=len(layers),
        native=engine.kernels.is_native,
    )
    if activation:
        # Isolate the expensive operator on a real layer input. This probe changes no outputs.
        x = activation[0]
        cubic = x**3
        report["activation_input"] = dict(
            shape=x.shape,
            dtype=str(x.dtype),
            unequal_cubes=int(np.count_nonzero(cubic != x * x * x)),
        )
        report["isolated_ms"] = {}
        for name, op in (
            ("gelu", lambda: engine._gelu(x)),
            ("power", lambda: x**3),
            ("products", lambda: x * x * x),
            ("tanh", lambda: np.tanh(x)),
        ):
            op()
            samples = []
            for _ in range(11):
                start = time.perf_counter_ns()
                op()
                samples.append((time.perf_counter_ns() - start) / 1e6)
            report["isolated_ms"][name] = samples
    return report


def execute(model, work, out, variant, rec, baseline):
    import numpy as np
    import torch

    import aether
    from .research_t4.adapters import Aether, HF
    from .research_t4.equivalence import capture
    from .research_t4.telemetry import Meter

    expected = work / "baseline" if baseline else ROOT
    assert Path(aether.__file__).resolve().is_relative_to(expected / "src")
    assert not torch.cuda.is_available()
    torch.set_num_threads(2)
    meta = data(out / "sources" / (model + ".json"))
    path = verify(model, work, meta)
    artifact = work / "aeg" / (model + ".aeg")
    source = variant in HF_ENGINES
    rec.update(
        checkpoint=meta["revision"],
        source_digest=digest(out / "sources" / (model + ".json")),
        revision=BASE if baseline else revision(),
        threads=torch.get_num_threads(),
        numpy=np.__version__,
        torch=torch.__version__,
        precision="float32",
        artifact=None if source else digest(artifact / "manifest.json"),
    )
    with Meter() as meter:
        capacity = 40 if variant == "inductor" and model in ("smol", "qwen") else None
        adapter = (
            HF(path, "cpu", variant=variant, static_capacity=capacity)
            if source
            else Aether(artifact, "cpu")
        )
    rec.update(loading=meter.result, engine_info=adapter.metadata(), cells=[])
    if not source:
        engine = adapter.engine
        if variant in SCRATCH:
            engine.reuse_prefill_buffers = variant == "reuse"
            rec["reuse"] = engine.reuse_prefill_buffers
        rec["native"] = engine.kernels.is_native
        rec["cpu_features"] = {
            k: bool(v)
            for k, v in np.core._multiarray_umath.__cpu_features__.items()
            if k.startswith(("AVX", "FMA", "NEON"))
        }

    def request(ids, n, *, stop_at_yield=False, return_cache=False):
        start = time.perf_counter_ns()
        marks = []
        if source:
            tokens = adapter.generate(ids, n, 1)[0]
        else:
            iterator = engine.generate_iter(
                np.asarray(ids),
                max_tokens=n,
                temperature=0.0,
                cache_callback=(lambda _: None) if return_cache else None,
            )
            tokens = []
            for token in itertools.islice(iterator, n) if stop_at_yield else iterator:
                marks.append(time.perf_counter_ns())
                tokens.append(int(token))
        end = time.perf_counter_ns()
        assert len(tokens) == n
        result = dict(ids=tokens, ms=(end - start) / 1e6)
        if marks:
            result.update(
                first_ms=(marks[0] - start) / 1e6,
                after_yield_ms=(end - marks[-1]) / 1e6,
                gaps_ms=[(y - x) / 1e6 for x, y in zip(marks, marks[1:])],
            )
        return result

    def prompt(n):
        return meta["prompts"][str(n)]["ids"]

    for p, n in SHAPES:
        ids = prompt(p)
        cell = dict(prompt=p, output=n, samples=[])
        rec["cells"].append(cell)
        try:
            cell["cold"] = request(ids, n)
            cell["warmup"] = request(ids, n)
            if variant == "inductor":
                rec["compilation_graphs"] = adapter.compilation()
            for _ in range(7 if (p, n) == SHAPES[0] else 3):
                cell["samples"].append(request(ids, n))
            if variant == "inductor" and adapter.compilation() != rec["compilation_graphs"]:
                raise ValueError("Inductor tracing during timing")
            cell["one"] = [request(ids, 1) for _ in range(1 if CONFIRM and p == 1024 else 3)]
            with Meter() as meter:
                cell["probe"] = request(ids, n)
            cell["memory"] = meter.result
            if variant in SCRATCH:
                # Hash all logits at all sampled greedy histories, including
                # prefill. Independent from the timed generator and profiler.
                cache = None
                cell["logit_digests"] = []
                for i, token in enumerate(cell["cold"]["ids"]):
                    inputs = ids if not i else [cell["cold"]["ids"][i - 1]]
                    logits, cache = engine.forward(np.array(inputs), cache, last_only=True)
                    assert np.isfinite(logits).all() and int(logits[-1].argmax()) == token
                    cell["logit_digests"].append(hashlib.sha256(logits.tobytes()).hexdigest())
                del cache, logits
                tracemalloc.start()
                try:
                    cell["traced"] = request(ids, n)
                    cell["traced_peak"] = tracemalloc.get_traced_memory()[1]
                finally:
                    tracemalloc.stop()
            if not source and (p in (32, 256) or variant in SCRATCH or CONFIRM) and n < 32:
                cell["profile"] = probe(engine, np.asarray(ids), n)
                if CONFIRM and variant == "candidate" and p == 1024:
                    assert cell["profile"]["calls"].get("prefill/softmax_owned"), (
                        "missing tiled dispatch"
                    )
                if CONFIRM and variant == "candidate" and p == 256 and model == "smol":
                    assert not cell["profile"]["calls"].get("prefill/softmax_owned")
                    assert not cell["profile"]["calls"].get("prefill/swiglu_owned")
            if baseline and n == 8 and p == 32:
                cell["stop_at_yield"] = [request(ids, n, stop_at_yield=True) for _ in range(5)]
            if variant == "candidate" and (p, n) in SHAPES[:2] and not CONFIRM:
                cell["ablations"] = {}
                for knob in ["terminal"] + (["cubic"] if engine.gelu_cubic_products else []):
                    attempts = []
                    for disabled in (True, False, True):
                        with patch.object(
                            engine,
                            "gelu_cubic_products",
                            engine.gelu_cubic_products and not (knob == "cubic" and disabled),
                        ):
                            attempts.append(
                                dict(
                                    disabled=disabled,
                                    products=engine.gelu_cubic_products,
                                    samples=[
                                        request(
                                            ids, n, return_cache=knob == "terminal" and disabled
                                        )
                                        for _ in range(3)
                                    ],
                                )
                            )
                    cell["ablations"][knob] = attempts
            cell["status"] = "ok"
        except Exception:
            cell.update(status="failed", error=traceback.format_exc())
        save(out / (variant + ".json"), rec)
    if variant != "repeat" and variant not in SCRATCH:
        for p in [32] if CONFIRM else dict.fromkeys(p for p, _ in SHAPES):
            # Align the free and teacher histories before comparing logits.
            capture(adapter, prompt(p), meta["labels"][:8], out / "traces" / variant / str(p))
    if variant == "inductor":
        info = rec["compilation_graphs"] = adapter.compilation()
        if not info["graphs"] or info["breaks"] or not info["calls"]:
            raise RuntimeError("missing full-graph Inductor evidence")
    assert all(c["status"] == "ok" for c in rec["cells"])


def child(model, work, out, variant, baseline):
    rec = dict(variant=variant, model=model, status="running")
    try:
        execute(model, work, out, variant, rec, baseline)
        rec["status"] = "ok"
    except Exception:
        rec.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        save(out / (variant + ".json"), rec)


def evaluate(out, variants):
    """Use complete, original ID arrays including warmups and latency probes."""
    from .research_t4.equivalence import compare

    issues, rows, quality = [], [], {}
    jobs = {v: data(out / (v + ".json")) for v in variants if (out / (v + ".json")).exists()}
    scratch = tuple(variants) == SCRATCH
    ref = jobs.get("separate" if scratch else "transformers", {})
    for v in variants:
        job = jobs.get(v, {})
        if job.get("status") != "ok":
            issues.append(f"{v} failed, inspect its log")
        if job.get("source_digest") != ref.get("source_digest"):
            issues.append(f"{v} checkpoint mismatch")
        if v not in HF_ENGINES and job.get("artifact") != jobs.get(
            "before", jobs.get("candidate", ref)
        ).get("artifact"):
            issues.append(f"{v} artifact mismatch")
        for i, (p, n) in enumerate(SHAPES):
            try:
                c = job["cells"][i]
                assert c["status"] == "ok" and (c["prompt"], c["output"]) == (p, n)
                expected = ref["cells"][i]["samples"][0]["ids"]
                assert len(expected) == n
                samples = c["samples"]
                assert len(samples) == (7 if i == 0 else 3)
                exact = all(
                    r["ids"] == expected
                    for r in [
                        *samples,
                        c["cold"],
                        c["warmup"],
                        c["probe"],
                        *c.get("stop_at_yield", []),
                    ]
                )
                exact &= all(r["ids"] == expected[:1] for r in c["one"])
                if scratch:
                    exact &= c["traced"]["ids"] == expected
                    exact &= c["logit_digests"] == ref["cells"][i]["logit_digests"]
                    if (
                        v == "reuse"
                        and p >= 1024
                        and not c["profile"]["calls"].get("prefill/softmax_owned")
                    ):
                        issues.append(f"scratch dispatch missing {p}/{n}")
                if "profile" in c:
                    exact &= c["profile"]["ids"] == expected
                for trials in c.get("ablations", {}).values():
                    exact &= all(s["ids"] == expected for trial in trials for s in trial["samples"])
                if not exact:
                    issues.append(f"{v} {p}/{n}: sequence divergence")
                elapsed = [r["ms"] for r in samples]
                gaps = [t for r in samples for t in r.get("gaps_ms", [])]
                rows.append(
                    dict(
                        engine=v,
                        prompt=p,
                        output=n,
                        ids_equal=exact,
                        ms=statistics.median(elapsed),
                        tok_s=statistics.median(n * 1000 / x for x in elapsed),
                        one_ms=statistics.median(r["ms"] for r in c["one"]),
                        first_ms=statistics.median(r["first_ms"] for r in samples)
                        if gaps
                        else None,
                        itl_ms=statistics.median(gaps) if gaps else None,
                        cv=statistics.stdev(elapsed) / statistics.mean(elapsed),
                        peak_rss=c["memory"]["peak_rss"],
                    )
                )
            except Exception:
                issues.append(f"{v} {p}/{n} incomplete: {traceback.format_exc()}")
        if v == "repeat" or scratch:
            continue
        for p in [32] if CONFIRM else dict.fromkeys(p for p, _ in SHAPES):
            try:
                traces = out / "traces"
                check = compare(traces / "transformers" / str(p), traces / v / str(p))
                quality[f"{v}/{p}"] = check
                if not check["passed"]:
                    issues.append(f"{v}/{p} quality")
            except Exception:
                issues.append(traceback.format_exc())
    review = compare_brackets(rows, *SCRATCH) if scratch else compare_brackets(rows)
    save(out / "summary.json", dict(issues=issues, rows=rows, quality=quality, review=review))
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf8") as log:
            print(
                "### CPU inference medians\n\n|Engine|Shape|tok/s|ms|RSS MiB|IDs equal|\n|---|---|---:|---:|---:|---|",
                file=log,
            )
            for r in rows:
                print(
                    f"|{r['engine']}|{r['prompt']}/{r['output']}|{r['tok_s']:.2f}|{r['ms']:.2f}|{r['peak_rss'] / 2**20:.1f}|{r['ids_equal']}|",
                    file=log,
                )
            print(
                "\nReview flags exceed observed control drift. They are descriptive, not significance tests.\n",
                file=log,
            )
            for r in review:
                if r["review"]:
                    print(
                        f"- {r['prompt']}/{r['output']} {r['metric']} {r['change_pct']:+.2f}%",
                        file=log,
                    )
    for row in rows:
        print(row)
    if issues:
        raise RuntimeError(issues)


def main():
    global SHAPES, CONFIRM
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("work", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--variant")
    parser.add_argument("--baseline-only", action="store_true")
    parser.add_argument("--scratch", action="store_true")
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Full ID grid with eight-position 32-token distribution probe",
    )
    parser.add_argument("--controls", action="store_true", help="32/8 compiled PyTorch comparison")
    args = parser.parse_args()
    CONFIRM = args.confirm
    if args.controls:
        SHAPES = SHAPES[:1]
    if args.scratch:
        SHAPES = (SHAPES[0], SHAPES[1], SHAPES[3])
    os.environ.update(
        CUDA_VISIBLE_DEVICES="",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        AETHER_TORCH_DTYPE="float32",
    )
    m = args.model
    work, out = args.work.resolve(), args.out.resolve()
    if args.variant:
        child(m, work, out, args.variant, args.variant in ("before", "repeat"))
        return
    work.mkdir(parents=True)
    out.mkdir(parents=True)
    env = environment(True)
    if sys.platform == "linux":
        env["cpu_details"] = subprocess.check_output(["lscpu"], text=True)
    save(out / "host.json", env)
    subprocess.run(
        ["git", "worktree", "add", "--detach", str(work / "baseline"), BASE], cwd=ROOT, check=True
    )
    for phase in ("download", "compile"):
        status = launch(work, out, m, phase, "aether", 0, True)
        if status["status"] != "ok":
            raise RuntimeError(f"{phase} failed")
    variants = ["manual", "transformers"]
    random.Random(1234 + list(MODELS).index(m)).shuffle(variants)
    tests = ["before"] if args.baseline_only else ["before", "candidate", "repeat"]
    variants.insert(1, tests[0])
    variants[2:2] = tests[1:]
    if args.controls:
        variants = [*HF_ENGINES, "candidate"]
        random.Random(713 + list(MODELS).index(m)).shuffle(variants)
    if args.scratch:
        variants = list(SCRATCH)
    save(out / "order.json", variants)
    for v in variants:
        src = work / "baseline" / "src" if v in ("before", "repeat") else ROOT / "src"
        child_env = dict(
            os.environ,
            PYTHONPATH=os.pathsep.join((str(src), str(ROOT))),
            PYTHONNOUSERSITE="1",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TORCHINDUCTOR_COMPILE_THREADS="1",
            TORCHINDUCTOR_CACHE_DIR=str(work / "compiler-cache" / v),
        )
        with (out / (v + ".log")).open("w") as log:
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "benchmark.universal_cpu",
                    m,
                    str(work),
                    str(out),
                    "--variant",
                    v,
                    *(["--controls"] if args.controls else []),
                    *(["--scratch"] if args.scratch else []),
                    *(["--confirm"] if args.confirm else []),
                ],
                cwd=ROOT,
                env=child_env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(v, proc.returncode, flush=True)
    evaluate(out, variants)


if __name__ == "__main__":
    main()
