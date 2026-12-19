"""Assemble unedited worker records and derive the W research tables.

Run from repository root. See README.md for exact input directories.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import statistics as st
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUNS = {
    "base": "50478152689",
    "paired": "50479854924",
    "compiled": "50480191418",
    "workspace": "50480578821",
    "static": "50485543198",
    "confirm": "50486200119",
    "control": "50490786867",
}
MODELS = ("smol", "qwen", "neo")
BASE = "e96aaa3b97f7f2bfb15dec604b626bc615bcbbf8"


def read(path):
    return json.loads(path.read_bytes())


def write(path, obj):
    path.parent.mkdir(exist_ok=True, parents=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf8",
        newline="\n",
    )


def table(path, rows):
    columns = dict.fromkeys(k for row in rows for k in row)
    with path.open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def collect(src, out, runs):
    raw = out / "evidence"
    allrows = []
    samples = []
    profiles = {}
    env = {}
    quality = {}
    comp = {}
    issues = {}
    for tag in runs:
        number = RUNS[tag]
        for model in MODELS:
            d = (
                src
                / tag
                / (
                    (
                        "compiled"
                        if tag in ("static", "control")
                        else "workspace"
                        if tag == "workspace"
                        else "paired"
                        if tag in ("base", "paired", "confirm")
                        else tag
                    )
                    + "-"
                    + model
                )
            )
            key = number + "/" + model
            dest = raw / key
            summary = read(d / "summary.json")
            host = read(d / "host.json")
            env[key] = host
            quality[key] = summary["quality"]
            comp[key] = read(d / "records" / f"{model}-compile-aether-0.json")
            issues[key] = summary["issues"]
            for path in sorted(d.rglob("*")):
                if not path.is_file() or path.suffix not in {".json", ".log", ".txt"}:
                    continue
                target = dest / path.relative_to(d)
                if src.resolve() == out.resolve() or target.resolve() == path.resolve():
                    raise ValueError("collect into a separate output tree")
                target.parent.mkdir(exist_ok=True, parents=True)
                shutil.copyfile(path, target)
                if path.suffix in {".log", ".txt"}:
                    logs = out / "benchmark_logs" / key / path.relative_to(d)
                    logs.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(path, logs)
            for variant in read(d / "order.json"):
                entry = read(d / (variant + ".json"))
                if entry.get("model") != model:
                    raise ValueError("worker identity mismatch")
                for cell in entry.get("cells", []):
                    p, n = cell["prompt"], cell["output"]
                    ident = dict(
                        study=tag,
                        run=number,
                        model=model,
                        engine=variant,
                        prompt=p,
                        output=n,
                        revision=entry.get("revision"),
                        checkpoint=entry.get("checkpoint"),
                        precision=entry.get("precision"),
                        artifact=entry.get("artifact"),
                        batch=1,
                    )
                    row = next(
                        (
                            r
                            for r in summary["rows"]
                            if r["engine"] == variant and r["prompt"] == p and r["output"] == n
                        ),
                        {},
                    )
                    vals = [r["ms"] for r in cell["samples"]]
                    for i, sample in enumerate(cell["samples"]):
                        samples.append(dict(**ident, trial=i, **sample))
                    mem = cell.get("memory", {})
                    allrows.append(
                        {
                            **ident,
                            **row,
                            "status": entry.get("status"),
                            "cell": cell.get("status"),
                            "sample_count": len(vals),
                            "cold_ms": cell.get("cold", {}).get("ms"),
                            "warm_min_ms": min(vals, default=None),
                            "warm_max_ms": max(vals, default=None),
                            "mad_ms": st.median(abs(v - st.median(vals)) for v in vals)
                            if vals
                            else None,
                            "loading_rss": entry.get("loading", {}).get("peak_rss"),
                            "load_s": entry.get("loading", {}).get("seconds"),
                            "pre_request_rss": mem.get("before", {}).get("rss"),
                            "post_request_rss": mem.get("after", {}).get("rss"),
                            "traced_peak": cell.get("traced_peak"),
                            "tok_per_gib": row["tok_s"] * 2**30 / row["peak_rss"]
                            if row and row["peak_rss"]
                            else None,
                        }
                    )
                    if "profile" in cell:
                        profiles[f"{key}/{variant}/{p}/{n}"] = cell["profile"]
    write(out / "environment.json", env)
    write(out / "compilation_results.json", comp)
    write(out / "correctness_results.json", quality)
    write(out / "kernel_profiles" / "cpu_inclusive.json", profiles)
    write(out / "benchmark_results.json", dict(rows=allrows, samples=samples, issues=issues))
    table(out / "benchmark_results.csv", allrows)
    table(
        out / "memory_results.csv",
        [
            {
                k: v
                for k, v in r.items()
                if k
                in {
                    "study",
                    "run",
                    "model",
                    "engine",
                    "prompt",
                    "output",
                    "status",
                    "traced_peak",
                    "tok_per_gib",
                }
                or "rss" in k
            }
            for r in allrows
        ],
    )
    return allrows


def costs(r):
    cost = r.get("cpu", {}).get("timing") or r.get("encode_cost") or r.get("first_token_cost") or {}
    score = r.get("cpu", {}).get("prefill") or r.get("encoder") or r.get("decoder") or {}
    result = dict(
        stage=r["stage"],
        ms=cost.get("median_ms"),
        traced_bytes=cost.get("python_traced_peak"),
        max_abs=score.get("max_abs"),
        executor=r.get("executor"),
        portable_max_abs=r.get("torch_cpu", {})
        .get("prefill", r.get("portable", {}))
        .get("max_abs"),
    )
    return result


def matrix(src, out):
    phases = {}
    for key in ("before", "after", "qualified", "final"):
        data = read(src / (key + ".json"))
        for rec in data["families"].values():
            if "error" in rec:
                rec["error"] = re.sub(
                    r"(?i)[A-Z]:.*?\\tmp[a-z0-9_]+\\src:", "<temporary source>:", rec["error"]
                )
        if key == "before":
            # The harness was added one commit after the unmodified src tree.
            data["runtime_revision"] = BASE
        else:
            data["runtime_revision"] = data["revision"]
        phases[key] = data
        write(out / "fixtures" / (key + ".json"), data)
    for variant in ("control-a", "revised", "control-b"):
        filename = variant + "-olmoe.json"
        if (src / filename).is_file():
            diagnostic = read(src / filename)
            diagnostic["runtime_revision"] = (
                BASE if variant != "revised" else diagnostic["revision"]
            )
            write(out / "fixtures" / filename, diagnostic)
    rows = []
    families = phases["final"]["families"]
    if any(set(x["families"]) != set(families) for x in phases.values()):
        raise ValueError("registry changed across runs")
    for key, v in families.items():
        r = v["registry"]
        c = v.get("contract", {})
        spec = v.get("source", {})
        a = phases["before"]["families"][key]
        prev, cur = costs(a), costs(v)
        cpu = v.get("cpu", {})
        torch = v.get("torch_cpu", {})
        if r["level"] == "parity_verified":
            if not (cpu.get("passed") and torch.get("passed")):
                raise ValueError(f"decoder regression: {key}")
        failed = v["stage"] != "executed"
        enc = r["kind"] in ("encoder", "encoder_decoder")
        recurrent = r["kind"] == "ssm_hybrid"
        if failed:
            bottleneck = "unavailable"
            dispatch = "refused" if v["stage"] == "refused_by_registry" else "binding failure"
        elif enc:
            dispatch = "unscaled T5 + shared bias" if key == "t5" else "ordered QKV, declared GELU"
            bottleneck = "full-prefix decode" if key == "t5" else "bidirectional score matrix"
        elif recurrent:
            dispatch = "diagnostic state transitions"
            bottleneck = "state updates, known accuracy risk"
        else:
            dispatch = "terminal elision for disposable cache"
            if key == "gpt_neo":
                dispatch += ", cubic products"
            bottleneck = (
                "routed expert selection"
                if c.get("is_moe")
                else "dense projections, vocabulary, KV"
            )
        heads = c.get("num_attention_heads", spec.get("heads"))
        kv_heads = c.get("num_kv_heads", spec.get("kv_heads"))
        effective = (
            ("MHA" if heads == kv_heads else "MQA" if kv_heads == 1 else "GQA")
            if heads and kv_heads
            else spec.get("attention")
        )
        row = dict(
            family=key,
            grade=r["level"],
            kind=r["kind"],
            name=r["name"],
            aliases=" | ".join(r["detection_keys"]),
            listed_variants=" | ".join(r["representative_models"]),
            source_class=" | ".join(spec.get("source_class", [])),
            same_weights=(
                a.get("source_hashes", {}).get("model.safetensors")
                == v["source_hashes"].get("model.safetensors")
            )
            if v.get("source_hashes")
            else None,
            layers=c.get("layers", spec.get("layers")),
            attention=(
                None
                if recurrent
                else "bidirectional self + causal self + cross"
                if key == "t5"
                else "bidirectional MHA"
                if enc and not failed
                else effective
            ),
            declared_attention=c.get("attention_type"),
            heads=heads,
            kv_heads=kv_heads,
            head_dim=c.get("head_dim", spec.get("head_dim")),
            activation=spec.get("activation") or c.get("ffn_type"),
            norm=c.get("norm_type"),
            position=(
                "relative buckets"
                if key == "t5"
                else "learned, padding adjusted"
                if key == "roberta"
                else "learned absolute"
                if enc and not failed
                else c.get("position_type")
            ),
            cache=(
                None
                if failed
                else "state"
                if recurrent
                else "full sequence"
                if enc
                else "layer x position x KV head x width"
            ),
            weights=(None if failed else "indexed FP32 AEG"),
            vocabulary_projection=(
                None
                if failed
                else "token representations"
                if enc and key != "t5"
                else "decoder output"
                if enc
                else "last row in greedy path"
            ),
            portable_executor=torch.get("executor")
            or (
                ("TorchSeq2SeqAEGEngine" if key == "t5" else "TorchEncoderAEGEngine")
                if "portable" in v
                else None
            ),
            schedule=c.get("attention_layers"),
            placement=c.get("norm_placement") if not enc else ("post" if key != "t5" else "pre"),
            trained_evidence={"llama": "SmolLM2", "qwen3": "Qwen3", "gpt_neo": "GPT-Neo"}.get(key),
            vocab=c.get("vocab_size", spec.get("vocab")),
            tied=c.get("tie_word_embeddings", spec.get("tied")),
            precision="FP32" if not failed else None,
            measured_target="cpu_avx2" if not failed else None,
            accelerator="unmeasured",
            dispatch=dispatch,
            predicted_cost=bottleneck,
            compiler_s=v.get("compile_s"),
            aeg_bytes=v.get("aeg_bytes"),
            load_s=v.get("load_s"),
            cpu_probe=cpu.get("passed"),
            torch_cpu_probe=torch.get("passed"),
            numerics=r["numerics"],
            limitations=r.get("note"),
            reason=v.get("error", "")[:226],
        )
        for name, metric in (("before", prev), ("after", cur)):
            row.update({name + "_" + k: value for k, value in metric.items()})
        rows.append(row)
    table(out / "architecture_matrix.csv", rows)
    table(
        out / "hardware_matrix.csv",
        [
            dict(
                target=k,
                description=v["description"],
                measurement="CPU executor and Torch CPU fixtures"
                if v["measured"]
                else "none in this study",
            )
            for k, v in phases["final"]["hardware"].items()
        ],
    )
    write(
        out / "architecture_matrix.json",
        dict(rows=rows, targets=phases["final"]["hardware"], families=families),
    )
    table(
        out / "variants.csv",
        [
            dict(
                family=k, variant=x, grade=v["registry"]["level"], evidence="registry example only"
            )
            for k, v in families.items()
            for x in v["registry"]["representative_models"]
        ],
    )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT)
    parser.add_argument("--runs", nargs="+", choices=RUNS, default=list(RUNS))
    args = parser.parse_args()
    print("families", len(matrix(args.src, args.out)))
    print("measurements", len(collect(args.src, args.out, args.runs)))
    manifest = {
        str(p.relative_to(args.out)).replace(chr(92), "/"): hashlib.sha256(
            p.read_bytes()
        ).hexdigest()
        for p in sorted(args.out.rglob("*"))
        if p.is_file()
        and p.suffix in {".json", ".csv", ".txt", ".log"}
        and p.name != "checksums.json"
    }
    write(args.out / "checksums.json", manifest)
