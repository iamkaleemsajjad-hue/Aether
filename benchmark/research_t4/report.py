"""Audit raw results without silently removing unfavorable or incomplete cases."""

from __future__ import annotations

import csv
import itertools
import math
import random
import shutil
import statistics
from uuid import uuid4

from .recovery import (
    ablation_traces_match,
    memory_counters_present,
    trace_digest,
    validate_sample,
    validate_timing_cell,
)
from .protocol import (
    ENGINES, MATRIX, MODELS, SEED, ablation_engines, data, digest, rotary_executed,
    save, verified_inference,
)


def quantile(values, q):
    a = sorted(values)
    p = (len(a) - 1) * q
    return a[int(p)] + (p - int(p)) * (a[math.ceil(p)] - a[int(p)])


def interval(values):
    rng = random.Random(SEED)
    medians = [statistics.median(rng.choices(values, k=len(values))) for _ in range(1000)]
    return [quantile(medians, q) for q in (0.025, 0.975)]


def csv_table(path, rows, *, empty_columns=("model", "engine", "batch", "prompt", "output")):
    """Replace stale exports even if the new attempt produced no measurements."""
    columns = list(dict.fromkeys(k for r in rows for k in r)) or empty_columns
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def pareto(rows, metric):
    eligible = [r for r in rows if r["qualified"] and r.get(metric) and r["engine"] != "prior"]
    for r in eligible:
        r["frontier"] = not any(
            (s[metric] <= r[metric] and s["tokens_s"] >= r["tokens_s"])
            and (s[metric] < r[metric] or s["tokens_s"] > r["tokens_s"])
            for s in eligible
        )


def valid_memory(worker, cell, reference, *, cpu, version):
    """Require the same request, a complete measurement and plausible peaks."""
    if worker.get("status") != "ok" or not cell or not reference:
        return False
    mem = cell.get("memory", {})
    if not all(type(mem.get(k)) is int and mem[k] > 0 for k in ("peak_rss", "tree_rss_upper")):
        return False
    if cell.get("probe", {}).get("ids") != reference:
        return False
    try:
        validate_sample(cell["probe"], len(reference), len(reference[0]))
    except (ValueError, KeyError, TypeError, IndexError):
        return False
    if cpu:
        return True
    if worker.get("incomplete_allocator"):
        return False
    if version < 2:
        after = mem.get("after", {})
        peak, reserved = after.get("peak_allocated"), after.get("peak_reserved")
        return all(type(x) is int and x > 0 for x in [peak, reserved]) and reserved >= peak
    warm = cell.get("warmups", [])
    if len(warm) != 3 or not memory_counters_present(cell):
        return False
    for sample in [*warm, cell.get("cold_shape", {})]:
        if sample.get("ids") != reference:
            return False
        try:
            validate_sample(sample, len(reference), len(reference[0]))
        except (ValueError, KeyError, TypeError, IndexError):
            return False
    return True


def aggregate(out):
    cfg = data(out / "experiment.json")
    cpu = cfg["cpu"]
    env = data(out / "environment.json")
    version = cfg.get("protocol_version", 1)
    captures = {}
    errors = []
    try:
        checks = data(out / "correctness_results.json")
        if not isinstance(checks, dict) or any(not isinstance(v, dict) for v in checks.values()):
            raise ValueError("malformed numerical report")
    except (FileNotFoundError, ValueError):
        checks = {}
        errors.append("missing or unreadable numerical report")
    records = []
    jobs = {}
    for path in sorted((out / "records").glob("*.json")):
        try:
            item = data(path)
            if (
                not isinstance(item, dict)
                or not {"model", "stage", "engine", "block", "commit", "cpu", "status"}
                <= item.keys()
            ):
                raise ValueError("partial worker")
            records.append(item)
        except (ValueError, UnicodeDecodeError):
            errors.append(f"incomplete record {path.name}")
    env_ok = cfg["commit"] == env.get("commit") and (
        (version < 2 and "environment_digest" not in cfg)
        or cfg.get("environment_digest") == digest(out / "environment.json")
    )
    if not env_ok:
        errors.append("experiment environment does not match")
    for j in records:
        key = (j["model"], j["stage"], j["engine"], j["block"])
        if key in jobs:
            raise ValueError(f"duplicate worker {key}")
        jobs[key] = j
        if version >= 2 and j["stage"] == "quality" and j["status"] == "ok":
            actual = trace_digest(out / "traces" / j["model"] / j["engine"])
            if j.get("trace_digest") == actual and actual:
                captures[j["model"], j["engine"]] = actual
            else:
                errors.append(f"{key}: trace content changed")
        if version >= 2 and j["stage"] == "kernel" and j["status"] == "ok":
            root = out / "kernel_profiles" / f"{j['model']}-{j['engine']}"
            if not j.get("profile_digest") or j.get("profile_digest") != trace_digest(root):
                errors.append(f"{key}: profile content changed")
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
        source_path = out / "sources" / (model + ".json")
        expected_source = digest(source_path) if source_path.is_file() else None
        compiler = lookup(model, "compile", "aether")
        compiled = compiler.get("compilation", {})
        compile_ok = bool(
            compiler.get("status") == "ok"
            and expected_source
            and compiler.get("source_digest") == expected_source
            and (
                version < 2
                or (
                    compiler.get("artifact_digest")
                    and compiler.get("environment_digest") == cfg.get("environment_digest")
                    and compiler.get("revision") == MODELS[model][1]
                )
            )
            and compiled.get("admission", {}).get("status") == "passed"
            and compiled.get("storage") == (["FP32"] if cpu else ["FP16"])
            and compiled.get("target") == ("cpu_avx2" if cpu else "cuda_sm70")
            and compiled.get("manifest")
        )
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
                expected = ablation_engines(model, version)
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
                    timing_status="INCOMPLETE",
                    gpu_status="NOT MEASURED" if cpu else "INCOMPLETE",
                    token_status="NOT MEASURED",
                    numerical_status="NOT MEASURED",
                    memory_status="NOT MEASURED",
                    provenance_status="INCOMPLETE",
                    compilation_status=(
                        "PASS"
                        if compile_ok
                        else "FAIL"
                        if compiler.get("status") == "failed"
                        else "INCOMPLETE"
                    )
                    if eng in {"aether", "prior"}
                    else "NOT MEASURED",
                    qualified=False,
                )
                rows.append(row)
                group.append(row)
                try:
                    workers = [lookup(model, "time", eng, i) for i in range(blocks)]
                    quality = checks.get(f"{model}/{eng}/{p}", {})
                    if all(w.get("status") == "unsupported" for w in workers):
                        row.update(
                            status="unsupported",
                            timing_status="UNSUPPORTED",
                            numerical_status="UNSUPPORTED",
                            gpu_status="UNSUPPORTED",
                            memory_status="UNSUPPORTED",
                            token_status="UNSUPPORTED",
                        )
                        continue
                    oracle_quality = checks.get(f"{model}/transformers/{p}", {})
                    if version >= 2 and quality:
                        oracle_hash = captures.get((model, "transformers"))
                        if (
                            not oracle_hash
                            or oracle_quality.get("trace_digests", {}).get("transformers")
                            != oracle_hash
                            or not all(
                                captures.get((model, name))
                                and quality.get("trace_digests", {}).get(name)
                                == captures[model, name]
                                for name in {eng, "transformers"}
                            )
                        ):
                            quality = {"error": "stale or incomplete logit capture"}
                    if quality:
                        row["teacher_max_kl"] = (
                            quality.get("reports", {}).get("teacher", {}).get("max_kl")
                        )
                        row["numerical_status"] = (
                            "INCOMPLETE"
                            if "error" in quality
                            else "PASS"
                            if quality.get("numerical_passed", quality.get("passed"))
                            else "FAIL"
                        )
                    if any(w.get("status") == "failed" for w in workers):
                        row["timing_status"] = "FAIL"
                    refs = [lookup(model, "time", "transformers", i) for i in range(blocks)]
                    qworkers = [lookup(model, "quality", name) for name in {eng, "transformers"}]
                    mw = lookup(model, "time" if cpu else "memory", eng)
                    oracle_memory = lookup(model, "time" if cpu else "memory", "transformers")
                    if mw:
                        row["memory_status"] = (
                            "FAIL" if mw.get("status") == "failed" else "INCOMPLETE"
                        )
                    evidence = workers + refs + qworkers
                    if all(evidence):
                        row["provenance_status"] = (
                            "PASS"
                            if env_ok
                            and expected_source
                            and all(
                                w.get("source_digest") == expected_source
                                and w.get("revision") == MODELS[model][1]
                                and w.get("environment_digest") == cfg.get("environment_digest")
                                for w in evidence
                            )
                            else "FAIL"
                        )
                    if not cpu:
                        uuid = env["gpu"]["uuid"]
                        row["gpu_uuid"] = uuid
                        for phase, cohort in (
                            ("timing", workers + refs),
                            ("quality", qworkers),
                            ("memory", [mw, lookup(model, "memory", "transformers")]),
                        ):
                            row[f"{phase}_gpu"] = all(
                                verified_inference(w, uuid)
                                and not w.get("engine_info", {}).get("fallback")
                                for w in cohort
                            )
                        row["verified_gpu"] = row["timing_gpu"]
                        row["gpu_status"] = (
                            "PASS"
                            if row["timing_gpu"]
                            else "FAIL"
                            if all(workers + refs)
                            else "INCOMPLETE"
                        )
                    cells = [find_cell(w, b, p, n) for w in workers]
                    if not all(cells):
                        raise ValueError("timing absent or failed")
                    ref = lookup(model, "time", "transformers")
                    refcell = find_cell(ref, b, p, n)
                    reference = refcell["samples"][0]["ids"] if refcell else None
                    mc = find_cell(mw, b, p, n)
                    refcells = [find_cell(w, b, p, n) for w in refs]
                    stable = bool(reference and all(refcells))
                    if stable:
                        for rc in refcells:
                            try:
                                validate_timing_cell(rc, b, n, cpu=cpu)
                            except (ValueError, KeyError, TypeError, IndexError):
                                stable = False
                                row["reference_issue"] = "invalid timing evidence"
                                break
                            stable = (
                                stable
                                and all(
                                    sample["ids"] == reference
                                    for sample in [*rc["samples"], rc["cold_shape"], *rc["warmups"]]
                                )
                                and all(
                                    sample["ids"] == [ids[:1] for ids in reference]
                                    for sample in rc["one_token"]
                                )
                            )
                    row["stable_reference"] = stable
                    for c in cells:
                        validate_timing_cell(c, b, n, cpu=cpu)
                    samples = [s for c in cells for s in c["samples"]]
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
                    row["token_status"] = (
                        "INCOMPLETE"
                        if not reference or row.get("reference_issue")
                        else "PASS"
                        if same and stable
                        else "FAIL"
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
                    one = statistics.median(x["ms"] for c in cells for x in c["one_token"])
                    steps = [x for c in cells for x in c.get("cached_step_with_host_logits_ms", [])]
                    pre = [
                        c["prefill_with_host_logits_ms"]
                        for c in cells
                        if "prefill_with_host_logits_ms" in c
                    ]
                    row.update(
                        status="measured",
                        timing_status="PASS"
                        if all(w.get("status") == "ok" for w in workers)
                        else row["timing_status"],
                        mean_ms=statistics.mean(ms),
                        std_ms=statistics.stdev(ms),
                        block_medians_ms=[
                            statistics.median(s["ms"] for s in c["samples"]) for c in cells
                        ],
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
                    paired = row["provenance_status"] == "PASS" and all(
                        w.get("status") == "ok"
                        and w.get("source_digest") == expected_source
                        and w.get("environment_digest") == cfg.get("environment_digest")
                        and not w.get("engine_info", {}).get("fallback")
                        for w in evidence + [mw, oracle_memory]
                    )
                    if eng == "inductor":

                        def compiled_forward(w):
                            graphs = w.get("compilation_graphs", {})
                            return bool(
                                graphs.get("graphs")
                                and graphs.get("calls")
                                and graphs.get("breaks") == 0
                            )

                        if not all(map(compiled_forward, workers)):
                            row["timing_status"] = "FAIL"
                        paired = paired and all(
                            map(compiled_forward, workers + [mw, lookup(model, "quality", eng)])
                        )
                    if not cpu:
                        paired = (
                            paired
                            and row["timing_gpu"]
                            and row["quality_gpu"]
                            and row["memory_gpu"]
                        )
                    if eng in {"aether", "prior"}:
                        paired = paired and all(
                            w.get("artifact_digest")
                            and w.get("artifact_digest") == workers[0]["artifact_digest"]
                            for w in workers + [mw, lookup(model, "quality", eng)]
                        )
                        paired = paired and compile_ok
                        if compiler.get("artifact_digest"):
                            paired = (
                                paired
                                and workers[0].get("artifact_digest") == compiler["artifact_digest"]
                            )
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
                                    f"{kind}_cold_peak": mc.get("cold_memory", {})
                                    .get("after", {})
                                    .get("peak_" + kind),
                                    f"{kind}_after": mem["after"].get(kind),
                                    f"{kind}_before": mem["before"].get(kind),
                                    f"{kind}_peak": mem["after"].get("peak_" + kind),
                                    f"{kind}_delta": mem.get("incremental_" + kind),
                                    f"{kind}_prefill": phase.get("prefill", {}).get("peak_" + kind),
                                    f"{kind}_decode": phase.get("decode", {}).get("peak_" + kind),
                                }
                            )
                        fields["inactive_split_after"] = mem["after"].get("inactive_split")
                        fields["allocation_retries_after"] = mem["after"].get("allocation_retries")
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
                    if mw.get("status") == "ok" and (cpu or row["memory_gpu"]):
                        if valid_memory(mw, mc, reference, cpu=cpu, version=version):
                            row["memory_status"] = "PASS"
                        elif mc.get("probe", {}).get("ids") not in (None, reference):
                            row["memory_status"] = "FAIL"
                    paired = paired and valid_memory(
                        oracle_memory,
                        find_cell(oracle_memory, b, p, n),
                        reference,
                        cpu=cpu,
                        version=version,
                    )
                    row["qualified"] = bool(
                        same
                        and stable
                        and row["memory_status"] == "PASS"
                        and row["timing_status"] == "PASS"
                        and row["numerical_status"] == "PASS"
                        and paired
                        and quality.get("passed")
                        and oracle_quality.get("passed")
                        and mc["probe"]["ids"] == reference
                        and peak
                        and not info.get("fallback")
                    )
                    if not row["qualified"]:
                        errors.append(f"{model}/{eng}/{b}/{p}/{n}: unqualified")
                except (ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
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
        if (
            version >= 2
            and w["status"] == "ok"
            and (
                not captures.get((w["model"], "transformers"))
                or not ablation_traces_match(w, out)
                or not baseline
                or not ablation_traces_match(baseline, out)
            )
        ):
            errors.append(f"{w['model']}/{w['engine']}: missing or stale ablation evidence")
            continue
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
            if k == "fused_rotary" and not rotary_executed(c):
                errors.append(f"{w['model']}/{k} b{key[0]} missing verified kernel calls")
                continue
            active = not (
                (k == "split_qkv" and not info["qkv"])
                or (k in {"split_gate", "extra_product"} and not info["gates"])
                or (k == "grouped_decode" and not c.get("grouped_calls"))
                or (k == "deferred_readback" and not w["engine_info"].get("deferred_readback"))
            )
            ablations.append(
                dict(
                    model=w["model"],
                    variant=k,
                    batch=key[0],
                    median_ms=median,
                    active=active,
                    grouped_calls=c.get("grouped_calls"),
                    rotary_calls=c.get("rotary_calls"),
                    rotary_layouts_checked=c.get("rotary_layouts_checked"),
                    numerical_probe=w.get("ablation_quality", {}).get("passed"),
                    peak_allocated=c.get("memory", {}).get("after", {}).get("peak_allocated"),
                    peak_reserved=c.get("memory", {}).get("after", {}).get("peak_reserved"),
                    memory_ids_equal=c["probe"]["ids"] == ids if "probe" in c else None,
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
        names, vals = zip(*entries, strict=True)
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
    # Reuse the validated rows. Reading the source file here would both
    # bypass the trace check and crash on an interrupted quality stage.
    checks = {
        f"{r['model']}/{r['engine']}/{r['prompt']}": r["teacher_max_kl"]
        for r in result["rows"]
        if r.get("teacher_max_kl") is not None
    }
    bars(
        "numerical_equivalence",
        checks.items(),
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
        "change in latency (%) relative to the Aether control",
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
    # A retry can invalidate an entire panel. Preserve the old plot outside
    # the active figures so it cannot be mistaken for current evidence.
    previous = out / "attempts" / "figures" / uuid4().hex
    for model in result["experiment"]["models"]:
        for prefix in ("pareto_", "batch_scaling_"):
            ledger.setdefault(prefix + model, "no applicable measurements")
    for key, status in ledger.items():
        old = path / (key + ".png")
        if status != "measured" and old.is_file():
            previous.mkdir(parents=True, exist_ok=True)
            old.rename(previous / old.name)
    save(path / "availability.json", ledger)


def export(out, stage):
    result, mem = aggregate(out)
    save(out / "benchmark_results.json", result)
    csv_table(out / "benchmark_results.csv", result["rows"])
    csv_table(out / "memory_results.csv", mem)
    csv_table(
        out / "ablations.csv", result["ablations"], empty_columns=("model", "variant", "batch")
    )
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
            empty_columns=("model", "stage", "engine", "block", "status"),
        )
    errors = result["errors"]
    save(
        out / "validation.json",
        dict(
            complete=not errors and all(r["qualified"] for r in result["rows"]),
            issues=errors,
            qualified=sum(r["qualified"] for r in result["rows"]),
            planned=len(result["rows"]),
        ),
    )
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
