"""Measure phases outside timed inference. Missing counters stay absent."""

from __future__ import annotations

import functools
import gzip
import json
import os
import shutil
import threading
import time
import tracemalloc
from collections import Counter
from contextlib import ExitStack, contextmanager
from unittest.mock import patch

import psutil
import torch


def sync():
    if torch.cuda.is_initialized():
        torch.cuda.synchronize()


def memory():
    row = {"rss": psutil.Process().memory_info().rss}
    if torch.cuda.is_initialized():
        stats = torch.cuda.memory_stats()
        row.update(
            allocated=torch.cuda.memory_allocated(),
            reserved=torch.cuda.memory_reserved(),
            peak_allocated=torch.cuda.max_memory_allocated(),
            peak_reserved=torch.cuda.max_memory_reserved(),
            inactive_split=stats.get("inactive_split_bytes.all.current"),
            allocation_retries=stats.get("num_alloc_retries"),
            total=torch.cuda.get_device_properties(0).total_memory,
        )
    return row


class Meter:
    """Sample current process and its descendants. Shared pages can be counted twice."""

    def __init__(self):
        self.proc = psutil.Process()
        self.stop = threading.Event()
        self.peak = self.tree_peak = self.samples = 0
        self.nvml = None
        self.gpu = []
        selected = os.environ.get("T4_UUID", os.environ.get("CUDA_VISIBLE_DEVICES", ""))
        if os.environ.get("CUDA_VISIBLE_DEVICES") and selected.startswith("GPU-"):
            try:
                import pynvml as nv

                nv.nvmlInit()
                self.handle = nv.nvmlDeviceGetHandleByUUID(selected)
                self.nvml = nv
            except Exception as exc:
                self.nvml_error = repr(exc)

    def sample(self):
        rss = self.proc.memory_info().rss
        tree = rss
        try:
            for child in self.proc.children(recursive=True):
                try:
                    tree += child.memory_info().rss
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        self.peak = max(self.peak, rss)
        self.tree_peak = max(self.tree_peak, tree)
        self.samples += 1
        if self.nvml:
            try:
                used = self.nvml.nvmlDeviceGetMemoryInfo(self.handle).used
                util = self.nvml.nvmlDeviceGetUtilizationRates(self.handle)
                self.gpu.append([time.time(), used, util.gpu, util.memory])
            except Exception as exc:
                self.nvml_error = repr(exc)
                self.nvml = None

    def poll(self):
        while not self.stop.wait(0.02):
            self.sample()

    def __enter__(self):
        sync()
        self.start = memory()
        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        self.sample()
        self.thread = threading.Thread(target=self.poll, daemon=True)
        self.thread.start()
        self.t = time.perf_counter()
        return self

    def __exit__(self, *args):
        self.stop.set()
        self.thread.join()
        sync()
        s = time.perf_counter() - self.t
        self.sample()
        end = memory()
        self.result = dict(
            seconds=s,
            before=self.start,
            after=end,
            peak_rss=self.peak,
            tree_rss_upper=self.tree_peak,
            samples=self.samples,
            nvml_samples=self.gpu,
            nvml_error=getattr(self, "nvml_error", None),
        )
        if self.gpu:
            self.result["device_used_peak"] = max(x[1] for x in self.gpu)
        for k in ("allocated", "reserved"):
            if k in self.start and k in end:
                self.result["incremental_" + k] = end["peak_" + k] - self.start[k]
        if self.nvml:
            self.nvml.nvmlShutdown()


def measured(call):
    sync()
    t = time.perf_counter_ns()
    out = call()
    sync()
    return (time.perf_counter_ns() - t) / 1e6, out


def phase_memory(engine, prompt, count, batch):
    """Count real KV storage and separate prefill/decode using one untimed request."""
    rows = {}
    target = getattr(engine, "model", None)
    method = "forward"
    if target is None and hasattr(engine, "engine"):
        target = engine.engine
        method = "_forward_device" if hasattr(target, "_forward_device") else "forward"

    def boundary(obj):
        if not rows:
            sync()
            rows["prefill"] = memory()
            if torch.cuda.is_initialized():
                torch.cuda.reset_peak_memory_stats()
        cache = getattr(obj, "past_key_values", None)
        if cache is None and isinstance(obj, tuple):
            cache = obj[1]

        def arrays():
            if hasattr(cache, "layers"):
                for layer in cache.layers:
                    yield getattr(layer, "keys", None)
                    yield getattr(layer, "values", None)
            elif hasattr(cache, "values") and hasattr(cache, "keys"):
                yield from cache.keys
                yield from cache.values

        sizes = {}
        for a in arrays():
            if torch.is_tensor(a):
                buf = a.untyped_storage()
                sizes[buf.data_ptr()] = buf.nbytes()
            elif hasattr(a, "nbytes"):
                sizes[id(a)] = a.nbytes
        if sizes:
            rows["kv_storage_bytes"] = sum(sizes.values())

    with ExitStack() as stack:
        if target is not None:
            original = getattr(target, method)

            @functools.wraps(original)
            def traced(*args, **kwargs):
                res = original(*args, **kwargs)
                boundary(res)
                return res

            stack.enter_context(patch.object(target, method, traced))
        sync()
        if torch.cuda.is_initialized():
            torch.cuda.reset_peak_memory_stats()
        tracemalloc.start()
        try:
            engine.generate(prompt, count, batch)
            sync()
            rows["traced_peak_bytes"] = tracemalloc.get_traced_memory()[1]
            rows["decode" if target is not None else "whole_request"] = memory()
        finally:
            tracemalloc.stop()
    return rows


@contextmanager
def ranges(engine):
    """Instrument a separate request, without modifying the timed implementation."""
    from torch.profiler import record_function

    with ExitStack() as stack:

        def wrap(target, key, label):
            fn = getattr(target, key, None)
            if fn is None:
                return

            @functools.wraps(fn)
            def run(*args, **kwargs):
                tag = label
                if tag == "pass":
                    ids = kwargs.get("input_ids", args[0] if args else None)
                    tag = "prefill" if ids is not None and ids.shape[-1] > 1 else "decode"
                if tag == "projection" and len(args) >= 2:
                    tag = roles.get(id(args[1]), "projection")
                with record_function("aether-study/" + tag):
                    return fn(*args, **kwargs)

            stack.enter_context(patch.object(target, key, run))

        roles = {}
        if hasattr(engine, "engine"):
            target = engine.engine
            for layer in getattr(target, "layers", []):
                if isinstance(layer, dict):
                    for name in (
                        "qkv_weight",
                        "q_proj",
                        "k_proj",
                        "v_proj",
                        "gate_up_weight",
                        "up_proj",
                        "gate_proj",
                        "down_proj",
                        "o_proj",
                    ):
                        if layer.get(name) is not None:
                            roles[id(layer[name])] = name
            for name, tag in [
                ("_attention", "attention"),
                ("_append_kv", "kv_update"),
                ("_sample_device", "sampling"),
                ("_matmul", "projection"),
                ("_activation", "activation"),
                ("_project_logits", "vocabulary"),
                ("_forward_device", "pass"),
                ("_linear", "projection"),
                ("_ffn_activation", "activation"),
            ]:
                wrap(target, name, tag)
            if not hasattr(target, "_forward_device"):
                wrap(target, "forward", "pass")
        if hasattr(engine, "model"):
            wrap(engine.model, "forward", "pass")
            # Injecting Python calls into the submodules invalidates a compiled graph.
            modules = () if getattr(engine, "compiled", False) else engine.model.named_modules()
            for name, module in modules:
                label = name.rsplit(".", 1)[-1]
                if label in {
                    "self_attn",
                    "mlp",
                    "attention",
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "lm_head",
                    "o_proj",
                }:
                    wrap(module, "forward", label)
        yield


def profile(call, path, engine=None):
    """Keep original Kineto trace and aggregate actual GPU events by category."""
    path.parent.mkdir(exist_ok=True, parents=True)
    activities = [torch.profiler.ProfilerActivity.CPU]
    if torch.cuda.is_initialized():
        activities.append(torch.profiler.ProfilerActivity.CUDA)
    with ExitStack() as stack:
        if engine is not None:
            stack.enter_context(ranges(engine))
        with torch.profiler.profile(activities=activities, profile_memory=True) as p:
            with torch.profiler.record_function("aether-study/" + path.stem):
                result = call()
                sync()
    p.export_chrome_trace(str(path))
    events = json.loads(path.read_text(encoding="utf8", errors="replace"))["traceEvents"]
    totals = Counter()
    counts = Counter()
    launches = []
    for event in events:
        key = event.get("name", "")
        cat = event.get("cat", "")
        if event.get("ph") != "X":
            continue
        if cat == "kernel":
            label = "kernel"
        elif cat == "gpu_memcpy":
            label = key.split("(")[0].strip()
        elif cat == "cuda_runtime" and "Launch" in key:
            label = "launch_api"
            launches.append(event["ts"])
        elif cat == "cuda_runtime" and "Synchronize" in key:
            label = "sync_api"
        elif key.startswith("aether-study/") or "scaled_dot_product" in key:
            label = key
        else:
            continue
        totals[label] += event.get("dur", 0)
        counts[label] += 1
    with path.open("rb") as src, gzip.open(str(path) + ".gz", "wb") as dst:
        shutil.copyfileobj(src, dst)
    path.unlink()
    allocations = Counter()
    for a in p.key_averages():
        if a.self_cpu_memory_usage > 0:
            allocations[a.key] += a.self_cpu_memory_usage
    return result, dict(
        events=dict(counts),
        sum_us=dict(totals),
        kernels_visible=bool(counts["kernel"]),
        launch_start_intervals_us=[b - a for a, b in zip(sorted(launches), sorted(launches)[1:])],
        positive_cpu_self_bytes=dict(allocations),
        trace=path.name + ".gz",
    )
