"""Audit raw results without silently removing unfavorable or incomplete cases."""

from __future__ import annotations

import csv
import itertools
import math
import random
import shutil
import statistics

from .protocol import ENGINES, MATRIX, MODELS, SEED, data, save, verified_inference


def quantile(values, q):
    a = sorted(values)
    p = (len(a) - 1) * q
    return a[int(p)] + (p - int(p)) * (a[math.ceil(p)] - a[int(p)])


def interval(values):
    rng = random.Random(SEED)
    medians = [statistics.median(rng.choices(values, k=len(values))) for _ in range(1000)]
    return [quantile(medians, q) for q in (0.025, 0.975)]


def csv_table(path, rows):
    if not rows:
        return
    with path.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


def pareto(rows, metric):
    eligible = [r for r in rows if r["qualified"] and r.get(metric) and r["engine"] != "prior"]
    for r in eligible:
        r["frontier"] = not any(
            (s[metric] <= r[metric] and s["tokens_s"] >= r["tokens_s"])
            and (s[metric] < r[metric] or s["tokens_s"] > r["tokens_s"])
            for s in eligible
        )


def validate_sample(sample, b, n):
    if not (
        math.isfinite(sample["ms"])
        and sample["ms"] > 0
        and len(sample["ids"]) == b
        and all(
            len(row) == n and all(type(i) is int and i >= 0 for i in row) for row in sample["ids"]
        )
    ):
        raise ValueError("invalid IDs, row count, timing or generation length")


def aggregate(out):
    cfg = data(out / "experiment.json")
    cpu = cfg["cpu"]
    env = data(out / "environment.json")
    checks = data(out / "correctness_results.json")
    records = [data(p) for p in sorted((out / "records").glob("*.json"))]
    jobs = {}
    errors = []
    for j in records:
        key = (j["model"], j["stage"], j["engine"], j["block"])
        if key in jobs:
            raise ValueError(f"duplicate worker {key}")
        jobs[key] = j
        if j["status"] != "ok":
            errors.append(f"{key}: {j.get('error', 'worker stopped')[-320:]}")
        if cfg["commit"] != j["commit"] or j["cpu"] != cpu:
            raise ValueError("mixed experiment")
        if j.get("revision") and j["revision"] != MODELS[j["model"]][1]:
            raise ValueError("mixed checkpoints")
        if not cpu and j.get("hardware") and j["hardware"]["uuid"] != env["gpu"]["uuid"]:
            raise ValueError("mixed GPUs")
        if not cpu and j["stage"] not in ("download", "compile") and j["status"] == "ok":
            if not verified_inference(j, env["gpu"]["uuid"]):
                errors.append(f"{key}: missing or invalid prefill/decode GPU evidence")

    def lookup(model, phase, engine, block=0):
        return jobs.get((model, phase, engine, block), {})

    engines = list(ENGINES[:3]) if cpu else [*ENGINES, "prior"]
    if cpu and any(j["engine"] == "prior" for j in records):
        engines.append("prior")
    grid = [(1, 32, 8)] if cpu else MATRIX
    blocks = 1 if cpu else 2
    rows = []
    memory = []
    for model in cfg["models"]:
        for phase in (
            ["download", "compile", "quality", "time", "kernel"]
            if cpu
            else [
                "download",
                "compile",
                "quality",
                "warmup",
                "time",
                "kernel",
                "memory",
                "ablation",
            ]
        ):
            expected = ["aether"] if phase in ("download", "compile") else engines
            if phase == "ablation":
                expected = ["aether", "split_qkv", "split_gate", "extra_product", "full_projection"]
            for eng, block in itertools.product(expected, range(blocks if phase == "time" else 1)):
                if not lookup(model, phase, eng, block):
                    errors.append(f"missing {model}/{phase}/{eng}/{block}")

        def find_cell(j, b, p, n):
            cells = [
                c for c in j.get("cells", []) if (c["batch"], c["prompt"], c["output"]) == (b, p, n)
            ]
            if len(cells) != 1 or cells[0]["status"] != "ok":
                return None
            return cells[0]

        for b, p, n in grid:
            group = []
            for eng in engines:
                row = dict(
                    model=model,
                    engine=eng,
                    batch=b,
                    prompt=p,
                    output=n,
                    status="incomplete",
                    qualified=False,
                )
                rows.append(row)
                group.append(row)
                try:
                    workers = [lookup(model, "time", eng, i) for i in range(blocks)]
                    cells = [find_cell(w, b, p, n) for w in workers]
                    if not all(cells):
                        raise ValueError("timing absent or failed")
                    ref = lookup(model, "time", "transformers")
                    refcell = find_cell(ref, b, p, n)
                    reference = refcell["samples"][0]["ids"] if refcell else None
                    mw = lookup(model, "time" if cpu else "memory", eng)
                    mc = find_cell(mw, b, p, n)
                    samples = [s for c in cells for s in c["samples"]]
                    if any(len(c["samples"]) != (3 if cpu else 10) for c in cells):
                        raise ValueError("wrong repeat count")
                    for s in samples:
                        validate_sample(s, b, n)
                    for c in cells:
                        for s in c["one_token"]:
                            validate_sample(s, b, 1)
                    same = all(s["ids"] == reference for s in samples)
                    diff = None
                    if reference:
                        for i, s in enumerate(samples):
                            for j, (ref_ids, actual) in enumerate(
                                zip(reference, s["ids"], strict=True)
                            ):
                                pos = next(
                                    (
                                        k
                                        for k, (a, b_) in enumerate(
                                            zip(ref_ids, actual, strict=True)
                                        )
                                        if a != b_
                                    ),
                                    None,
                                )
                                if pos is not None and diff is None:
                                    diff = f"sample={i},row={j},token={pos}"
                        same = same and all(
                            s["ids"] == reference
                            for c in cells
                            for s in [c["cold_shape"], *c["warmups"]]
                        )
                        same = same and all(
                            s["ids"] == [ids[:1] for ids in reference]
                            for c in cells
                            for s in c["one_token"]
                        )
                    row["first_difference"] = diff
                    ms = [s["ms"] for s in samples]
                    rates = [b * n * 1000 / x for x in ms]
                    ci = interval(rates) if len(ms) >= 10 else [None, None]
                    info = workers[0]["engine_info"]
                    expected_precision = "float32" if cpu else "float16"
                    for worker in workers:
                        if worker["engine_info"]["precision"] != expected_precision or worker[
                            "engine_info"
                        ]["device"] != ("cpu" if cpu else "cuda:0"):
                            raise ValueError("device or precision mismatch")
                        if not cpu and worker["hardware"]["uuid"] != env["gpu"]["uuid"]:
                            raise ValueError("missing physical device")
                    quality = checks.get(f"{model}/{eng}/{p}", {})
                    one = statistics.median(x["ms"] for c in cells for x in c["one_token"])
                    steps = [x for c in cells for x in c.get("cached_step_with_host_logits_ms", [])]
                    pre = [
                        c["prefill_with_host_logits_ms"]
                        for c in cells
                        if "prefill_with_host_logits_ms" in c
                    ]
                    row.update(
                        status="measured",
                        tokens_s=statistics.median(rates),
                        user_tokens_s=statistics.median(rates) / b,
                        latency_ms=statistics.median(ms),
                        n=len(ms),
                        ttft_proxy_ms=one,
                        cold_shape_ms=statistics.median(c["cold_shape"]["ms"] for c in cells),
                        tpot_estimate_ms=(statistics.median(ms) - one) / (n - 1),
                        prefill_ms=statistics.median(pre) if pre else None,
                        step_ms=statistics.median(steps) if steps else None,
                        cv=statistics.stdev(ms) / statistics.mean(ms),
                        ci_low=ci[0],
                        ci_high=ci[1],
                        p95_ms=quantile(ms, 0.95) if len(ms) >= 20 else None,
                        p99_ms=quantile(ms, 0.99) if len(ms) >= 100 else None,
                        ids_equal=same,
                        probe_pass=quality.get("passed", False),
                        precision=info["precision"],
                        load_s=statistics.median(w["loading"]["seconds"] for w in workers),
                    )
                    paired = all(
                        w.get("source_digest") == ref.get("source_digest")
                        and w.get("source_digest")
                        and w.get("status") == "ok"
                        for w in workers + [mw, lookup(model, "quality", eng)]
                    )
                    if eng == "inductor":
                        paired = paired and all(
                            w.get("compilation_graphs", {}).get("graphs")
                            and w["compilation_graphs"].get("breaks") == 0
                            and w["compilation_graphs"].get("calls")
                            for w in workers + [mw, lookup(model, "quality", eng)]
                        )
                    if not cpu:
                        uuid = env["gpu"]["uuid"]
                        # A comparison also depends on the reference that supplied
                        # its IDs and raw logits. Validate both sides on the same GPU.
                        row["gpu_uuid"] = uuid
                        row["verified_gpu"] = all(
                            verified_inference(w, uuid)
                            and w.get("status") == "ok"
                            and w.get("source_digest") == ref.get("source_digest")
                            and not w.get("engine_info", {}).get("fallback")
                            for name in {eng, "transformers"}
                            for w in [lookup(model, "time", name, i) for i in range(blocks)]
                            + [lookup(model, phase, name) for phase in ("memory", "quality")]
                        )
                        paired = paired and row["verified_gpu"]
                    if eng in {"aether", "prior"}:
                        paired = paired and all(
                            w.get("artifact_digest")
                            and w.get("artifact_digest") == workers[0]["artifact_digest"]
                            for w in workers + [mw, lookup(model, "quality", eng)]
                        )
                        paired = paired and lookup(model, "compile", "aether").get("status") == "ok"
                    if not mc or not mc.get("memory"):
                        raise ValueError("memory unavailable")
                    mem = mc["memory"]
                    phase = mc.get("phases", {})
                    fields = dict(
                        rss=mem["peak_rss"],
                        load_rss=mw["loading"]["peak_rss"],
                        prefill_rss=phase.get("prefill", {}).get("rss"),
                        decode_rss=phase.get("decode", {}).get("rss"),
                        kv_bytes=phase.get("kv_storage_bytes"),
                        traced_peak=phase.get("traced_peak_bytes"),
                        nvml_used=mem.get("device_used_peak"),
                        tree_rss=mem["tree_rss_upper"],
                    )
                    if not cpu and not mw.get("incomplete_allocator"):
                        for kind in ("allocated", "reserved"):
                            fields.update(
                                {
                                    f"{kind}_before": mem["before"].get(kind),
                                    f"{kind}_peak": mem["after"].get("peak_" + kind),
                                    f"{kind}_delta": mem.get("incremental_" + kind),
                                    f"{kind}_prefill": phase.get("prefill", {}).get("peak_" + kind),
                                    f"{kind}_decode": phase.get("decode", {}).get("peak_" + kind),
                                }
                            )
                    memory.append(
                        dict(model=model, engine=eng, batch=b, prompt=p, output=n, **fields)
                    )
                    peak = fields.get("rss" if cpu else "allocated_peak")
                    row.update(
                        **fields, tokens_per_gib=row["tokens_s"] * 2**30 / peak if peak else None
                    )
                    if not cpu and eng in {"aether", "prior"}:
                        storage = (
                            lookup(model, "compile", "aether")
                            .get("compilation", {})
                            .get("storage", [])
                        )
                        row["stored_types"] = ",".join(storage)
                        paired = paired and storage == ["FP16"]
                    row["qualified"] = bool(
                        same
                        and paired
                        and quality.get("passed")
                        and checks.get(f"{model}/transformers/{p}", {}).get("passed")
                        and mc["probe"]["ids"] == reference
                        and peak
                        and not info.get("fallback")
                    )
                    if not row["qualified"]:
                        errors.append(f"{model}/{eng}/{b}/{p}/{n}: unqualified")
                except (ValueError, KeyError, TypeError, IndexError) as exc:
                    row["reason"] = str(exc)
                    errors.append(f"{model}/{eng}/{b}/{p}/{n}: {exc}")
            pareto(group, "rss" if cpu else "allocated_peak")
            a = next(r for r in group if r["engine"] == "aether")
            compile_s = lookup(model, "compile", "aether").get("compilation", {}).get("seconds")
            if a["qualified"] and compile_s is not None:
                for r in group:
                    if r["qualified"] and r["latency_ms"] > a["latency_ms"]:
                        r["aether_break_even_requests"] = max(
                            1,
                            math.ceil(
                                1000
                                * (compile_s + a["load_s"] - r["load_s"])
                                / (r["latency_ms"] - a["latency_ms"])
                            ),
                        )
    ablations = []
    for w in records:
        if w["stage"] != "ablation":
            continue
        baseline = lookup(w["model"], "ablation", "aether")
        if not cpu and not all(
            j.get("status") == "ok" and verified_inference(j, env["gpu"]["uuid"])
            for j in (w, baseline)
        ):
            continue
        for c in w.get("cells", []):
            if c["status"] != "ok":
                continue
            key = [c[k] for k in ("batch", "prompt", "output")]
            control = next(
                (
                    s
                    for s in lookup(w["model"], "ablation", "aether").get("cells", [])
                    if [s[k] for k in ("batch", "prompt", "output")] == key and s["status"] == "ok"
                ),
                None,
            )
            if not control:
                continue
            ids = control["samples"][0]["ids"]
            median = statistics.median(s["ms"] for s in c["samples"])
            ref = statistics.median(s["ms"] for s in control["samples"])
            k = w["engine"]
            info = lookup(w["model"], "ablation", "aether")["engine_info"]
            active = not (
                (k == "split_qkv" and not info["qkv"])
                or (k in {"split_gate", "extra_product"} and not info["gates"])
            )
            ablations.append(
                dict(
                    model=w["model"],
                    variant=k,
                    batch=key[0],
                    median_ms=median,
                    active=active,
                    change_pct=100 * (median / ref - 1),
                    ids_equal=all(s["ids"] == ids for s in control["samples"] + c["samples"]),
                )
            )
    return dict(
        experiment=cfg, rows=rows, errors=errors, ablations=ablations, workers=records
    ), memory


def plot_results(out, result):
    """Generate each panel from measured values. Write an availability ledger."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = out / "figures"
    path.mkdir(exist_ok=True)
    cpu = result["experiment"]["cpu"]
    rows = [r for r in result["rows"] if r.get("tokens_s")]
    base = [
        r for r in rows if r["batch"] == 1 and (cpu or (r["prompt"] == 256 and r["output"] == 128))
    ]
    metric = "rss" if cpu else "allocated_peak"
    ledger = {}

    def finish(name, fig):
        fig.tight_layout()
        fig.savefig(path / (name + ".png"), dpi=150)
        plt.close(fig)
        ledger[name] = "measured"

    def bars(name, pairs, unit):
        entries = [(key, val) for key, val in pairs if val is not None]
        if not entries:
            ledger[name] = "no applicable measurements"
            return
        fig, ax = plt.subplots(figsize=(10, max(3, len(entries) * 0.28 + 1)))
        names, vals = zip(*entries)
        ax.barh(range(len(vals)), vals, color="#036b77")
        ax.set_yticks(range(len(vals)), names, fontsize=8)
        ax.set_xlabel(unit)
        ax.set_title(name.replace("_", " ").title() + "   |   descriptive measurements")
        finish(name, fig)

    def label(r):
        return f"{r['model']} / {r['engine']}" + ("" if r.get("qualified") else " *")

    for name, key, unit in [
        ("throughput", "tokens_s", "aggregate output tokens/s"),
        ("latency", "latency_ms", "generation ms"),
        ("memory", metric, "peak bytes"),
        ("compilation_break_even", "aether_break_even_requests", "requests for Aether vs control"),
        ("time_to_first_token", "ttft_proxy_ms", "warm one-token request ms"),
    ]:
        bars(name, [(label(r), r.get(key)) for r in base], unit)
    bars(
        "prefill_vs_decode",
        [
            (label(r) + " " + tag, r.get(key))
            for r in base
            for tag, key in (("prefill", "prefill_ms"), ("cached step", "step_ms"))
        ],
        "ms including logit readback",
    )
    checks = data(out / "correctness_results.json")
    bars(
        "numerical_equivalence",
        [
            (name, x.get("reports", {}).get("teacher", {}).get("max_kl"))
            for name, x in checks.items()
        ],
        "maximum position KL in nats",
    )
    bars(
        "ablation",
        [
            (
                f"{r['model']} / {r['variant']} b{r['batch']} {'' if r['ids_equal'] else '*'}",
                r["change_pct"],
            )
            for r in result["ablations"]
            if r["active"] and r["variant"] != "aether"
        ],
        "change in latency (%) when disabled",
    )
    bars(
        "kernel_time",
        [
            (j["model"] + "/" + j["engine"], j.get("profile", {}).get("sum_us", {}).get("kernel"))
            for j in result["workers"]
            if j["stage"] == "kernel"
        ],
        "summed GPU kernel microseconds",
    )
    bars(
        "operator_attribution",
        [
            (j["model"] + "/" + j["engine"] + " " + name.split("/")[-1], v)
            for j in result["workers"]
            if j["stage"] == "kernel"
            for name, v in j.get("profile", {}).get("sum_us", {}).items()
            if name
            in {
                "aether-study/attention",
                "aether-study/activation",
                "aether-study/kv_update",
                "aether-study/vocabulary",
                "aether-study/qkv_weight",
            }
        ],
        "inclusive host microseconds, ranges can overlap",
    )
    for m in result["experiment"]["models"]:
        mr = [r for r in rows if r["model"] == m]
        bars(
            "model_" + m,
            [
                (f"{label(r)} b{r['batch']} p{r['prompt']} n{r['output']}", r["tokens_s"])
                for r in mr
            ],
            "aggregate tokens/s",
        )
        valid = [r for r in base if r["model"] == m and r.get(metric)]
        if valid:
            fig, ax = plt.subplots(figsize=(8, 4))
            for r in valid:
                ax.scatter(
                    r[metric] / 2**30,
                    r["tokens_s"],
                    marker="s" if r.get("frontier") else "o",
                    label=label(r),
                )
            ax.set(
                xlabel=metric + " GiB",
                ylabel="tokens/s",
                title=m + " | square indicates eligible Pareto frontier",
            )
            ax.legend(fontsize=8)
            finish("pareto_" + m, fig)
        if not cpu and mr:
            fig, ax = plt.subplots(figsize=(8, 4))
            for engine in (*ENGINES, "prior"):
                line = sorted(
                    (
                        r
                        for r in mr
                        if r["engine"] == engine and r["prompt"] == 256 and r["output"] == 128
                    ),
                    key=lambda r: r["batch"],
                )
                if line:
                    ax.plot(
                        [r["batch"] for r in line],
                        [r["tokens_s"] for r in line],
                        "o-",
                        label=engine,
                    )
            ax.set(
                xlabel="batch size",
                ylabel="aggregate tokens/s",
                title=m + " | all timed rows, including unqualified runs",
            )
            ax.legend()
            finish("batch_scaling_" + m, fig)
    save(path / "availability.json", ledger)


def export(out, stage):
    result, mem = aggregate(out)
    save(out / "benchmark_results.json", result)
    csv_table(out / "benchmark_results.csv", result["rows"])
    csv_table(out / "memory_results.csv", mem)
    csv_table(out / "ablations.csv", result["ablations"])
    if not result["experiment"]["cpu"]:
        uuid = data(out / "environment.json")["gpu"]["uuid"]
        csv_table(
            out / "gpu_audit.csv",
            [
                dict(
                    model=w["model"],
                    stage=w["stage"],
                    engine=w["engine"],
                    block=w["block"],
                    status=w["status"],
                    uuid=w.get("generation_device", {}).get("uuid"),
                    device=w.get("engine_info", {}).get("device"),
                    precision=w.get("engine_info", {}).get("precision"),
                    weight_bytes=w.get("engine_info", {}).get("weight_bytes"),
                    verified=verified_inference(w, uuid),
                    generation_kernels=w.get("profile", {}).get("events", {}).get("kernel"),
                )
                for w in result["workers"]
                if w["stage"] not in ("download", "compile")
            ],
        )
    errors = result["errors"]
    save(out / "validation.json", dict(complete=not errors, issues=errors))
    if stage == "plot":
        plot_results(out, result)
    if stage == "report":
        lines = [
            "# Inference experiment",
            "",
            "Revision " + result["experiment"]["commit"],
            "",
            f"{len(errors)} validation issues. See validation.json and the individual worker records.",
            "An asterisk in a figure marks results that do not qualify for an equivalent-quality comparison. A square marks a Pareto point.",
            "Device peaks report live Torch allocations and allocator reserves separately. A pool reservation can dominate serving-engine memory.",
            "The one-token call is a TTFT proxy. Step probes include host readback. A CPU probe cannot establish a GPU result.",
            "Confidence intervals resample timed calls within this experiment. They exclude machine-to-machine variance.",
            "",
            "|Model|Engine|B|In|Out|tok/s|ms|Quality and memory qualified|",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for r in result["rows"]:
            rate = f"{r['tokens_s']:.2f}" if r.get("tokens_s") else "unavailable"
            latency = f"{r['latency_ms']:.2f}" if r.get("latency_ms") else "unavailable"
            lines.append(
                f"|{r['model']}|{r['engine']}|{r['batch']}|{r['prompt']}|{r['output']}|{rate}|{latency}|{r['qualified']}|"
            )
        lines += ["", "## Open issues", "", *["- " + err.replace("\n", " ") for err in errors]]
        (out / "SUMMARY.md").write_text("\n".join(lines) + "\n", encoding="utf8")
        shutil.make_archive(str(out) + "-results", "zip", root_dir=out)
    print(
        f"{len(result['rows'])} planned comparisons, {sum(bool(r.get('tokens_s')) for r in result['rows'])} measured, {len(errors)} issues"
    )
    return result
