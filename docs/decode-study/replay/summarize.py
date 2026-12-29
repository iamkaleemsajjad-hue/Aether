"""Export CPU study tables without weights, machine paths or arithmetic on failed jobs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics as stats
from pathlib import Path

CASES = {"p14-b": "Pythia-14M", "tiny-b": "Tiny-LLM", "final70": "Pythia-70M"}
OLD = ("control", "isolated", "cooldown")
FINAL = ("final/revision", "final/burst", "final/paced")


def read(path):
    """Load one measurement without changing the original."""
    return json.loads(path.read_bytes())


def write(out, name, rows):
    """Refuse to replace a published table."""
    with (out / name).open("x", newline="", encoding="utf8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def sensitivity(left, right):
    """Resample adjacent AB/BA rounds as units. This measures within-run spread only."""
    if len(left) != len(right) or not left or len(left) % 2:
        raise ValueError("incomplete pairs")
    rng = random.Random(3628)
    starts = range(0, len(left), 2)
    ratios = []
    for _ in range(5000):
        picks = rng.choices(starts, k=len(starts))
        indices = [j for i in picks for j in (i, i + 1)]
        ratios.append(
            stats.median(right[i] for i in indices) / stats.median(left[i] for i in indices)
        )
    ratios.sort()
    return {
        "pairs": len(left),
        "lower_latency_pairs": sum(a < b for a, b in zip(left, right, strict=True)),
        "median_throughput_change_pct": round(
            100 * (stats.median(right) / stats.median(left) - 1), 2
        ),
        "resample_p025_pct": round(100 * (ratios[124] - 1), 2),
        "resample_p975_pct": round(100 * (ratios[4874] - 1), 2),
    }


def resident(root, out, schedules=OLD + FINAL):
    """Keep the protocols separate, including the four warmup rounds."""
    summary, samples, quality, provenance, pairs = [], [], [], [], []
    for schedule in schedules:
        for key, model in CASES.items():
            folder = root / schedule / key
            run, job = read(folder / "results.json"), read(folder / "job.json")
            if run["status"] != "passed":
                raise ValueError(f"unqualified comparison in {folder}")
            names = job["order"]
            count = len(job["labels"])
            history = run["samples"]
            if len(history) != 2 * (job["rounds"] + 4):
                raise ValueError("missing observations")
            provenance.append(
                {
                    "schedule": schedule,
                    "model": model,
                    "base": job["git"],
                    "runtime": job["runtime_sha256"],
                    "runner": job["runner_sha256"],
                    "benchmark": job["benchmark_sha256"],
                    "checkpoint": Path(job["source"]).name,
                    "source": job["binding"]["source"],
                    "manifest": job["binding"]["manifest"],
                    "llama_cpp": job["llama"]["revision"],
                    "gguf": job["llama"]["gguf_sha256"],
                    "bridge": job["llama"]["bridge_sha256"],
                    "reference": job["reference_sha256"],
                    "seed": job["replay_seed"],
                    "cores": job["affinity"],
                    "threads": job["threads"],
                    "prompt": job["prompt"],
                    "labels": job["labels"],
                }
            )
            for j, obs in enumerate(history):
                samples.append(
                    {
                        "schedule": schedule,
                        "model": model,
                        "order": j,
                        "iteration": obs["iteration"],
                        "arm": obs["engine"],
                        "ms": obs["ms"],
                        "ids": obs["ids"],
                    }
                )
            measurements = []
            for arm in names:
                gate = read(folder / arm / "quality.json")
                if not gate["passed"] or not gate["ids_equal"] or not gate["full_logits_available"]:
                    raise ValueError(f"missing numerical evidence for {folder}/{arm}")
                for kind, result in gate["reports"].items():
                    quality.append(
                        {
                            "schedule": schedule,
                            "model": model,
                            "arm": arm,
                            "test": kind,
                            "passed": result["passed"],
                            "max_abs": result["max_abs"],
                            "mae": result["mae"],
                            "max_kl": result["max_kl"],
                            "min_cosine": result["min_cosine"],
                            "relative_ppl_change": result["relative_ppl_change"],
                            "top1": result["top1_agreement"],
                        }
                    )
                times = []
                for i in range(job["rounds"]):
                    pair = [s for s in history if s["iteration"] == i]
                    if sorted(x["engine"] for x in pair) != sorted(names):
                        raise ValueError("incomplete pair")
                    obs = next(s for s in pair if s["engine"] == arm)
                    if obs["ids"] != gate["reference_ids"] or len(obs["ids"]) != count:
                        raise ValueError("timed and qualified outputs differ")
                    times.append(obs["ms"])
                tps = 1000 * count / stats.median(times)
                measurements.append(times)
                if not math.isclose(tps, run["median_tps"][arm]):
                    raise ValueError("median mismatch")
                summary.append(
                    {
                        "schedule": schedule,
                        "model": model,
                        "arm": arm,
                        "gap_ms": job.get("settle_ms", 0),
                        "n": len(times),
                        "median_tps": round(tps, 3),
                        "median_ms": round(stats.median(times), 4),
                        "mean_ms": round(stats.mean(times), 4),
                        "sd_ms": round(stats.stdev(times), 4),
                        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1],
                        "exact_arrays_vs_before": sum(run["bitwise_replay"].values())
                        if "bitwise_replay" in run and arm == names[0]
                        else "",
                    }
                )
            pairs.append(
                {
                    "schedule": schedule,
                    "model": model,
                    "candidate": names[0],
                    "control": names[1],
                    **sensitivity(*measurements),
                }
            )
    write(out, "paired-spread.csv", pairs)
    write(out, "requests.csv", samples)
    write(out, "performance.csv", summary)
    write(out, "numerical.csv", quality)
    write(out, "provenance.csv", provenance)


def blocks(root, out, prefix, directory):
    """Export both fresh-process experiments including anomalous blocks."""
    summary, requests, bindings, quality, partial = [], [], [], [], []
    for key, model in CASES.items():
        folder = root / directory / key
        repeat = folder.with_name(folder.name + "-repeat")
        if repeat.exists():
            if (folder / "results.json").exists():
                raise ValueError("cannot discard a completed block")
            for receipt in sorted(folder.glob("*/*/record.json")):
                record = read(receipt)
                partial.append(
                    {
                        "model": model,
                        "block": receipt.parent.parent.name,
                        "arm": receipt.parent.name,
                        "worker_status": record["status"],
                        "comparison": "incomplete",
                        "unqualified_median_tps": record.get("median_tps"),
                    }
                )
            folder = repeat
        for block, records in enumerate(read(folder / "results.json")):
            job = read(folder / str(block) / "job.json")
            bindings.append(
                {
                    "model": model,
                    "block": block,
                    "order": job["order"],
                    "threads": job["threads"],
                    "before": job["executor_trees"]["before"],
                    "after": job["executor_trees"]["after"],
                    "original_job": job["original_job"],
                    "source": job["binding"]["source"],
                    "aeg": job["binding"]["manifest"],
                    "gguf": job["llama"]["gguf_sha256"],
                    "seed": job["replay_seed"],
                    "prompt": job["prompt"],
                    "labels": job["labels"],
                }
            )
            for label, row in records.items():
                packed = row.get("backend", {}).get("packed", {})
                times = [r["ms"] for r in row.get("calls", []) if r["tag"] == "timed"]
                passed = row["status"] == "passed"
                if passed:
                    gate = read(folder / str(block) / label / "quality.json")
                    if not (gate["passed"] and gate["ids_equal"] and gate["full_logits_available"]):
                        raise ValueError("unqualified worker")
                    if len(times) != job["rounds"] or any(
                        r["ids"] != gate["reference_ids"]
                        for r in row["calls"]
                        if r["tag"] == "timed"
                    ):
                        raise ValueError("invalid measured outputs")
                    for kind, report in gate["reports"].items():
                        quality.append(
                            {
                                "model": model,
                                "block": block,
                                "arm": label,
                                "test": kind,
                                **{
                                    k: report[k]
                                    for k in (
                                        "passed",
                                        "max_abs",
                                        "max_kl",
                                        "min_cosine",
                                        "relative_ppl_change",
                                        "top1_agreement",
                                    )
                                },
                            }
                        )
                summary.append(
                    {
                        "model": model,
                        "block": block,
                        "arm": label,
                        "status": row["status"],
                        "median_tps": row.get("median_tps") if passed else "",
                        "mean_ms": stats.mean(times) if passed else "",
                        "sd_ms": stats.stdev(times) if passed else "",
                        "p95_ms": sorted(times)[math.ceil(0.95 * len(times)) - 1] if passed else "",
                        "load_s": row.get("load_seconds"),
                        "one_token_ms": row.get("one_ms"),
                        "step_decode_tps": row.get("step_profile", {})
                        .get("decode_tps", {})
                        .get("median")
                        if passed
                        else "",
                        "loaded_rss": row.get("loaded", {}).get("rss"),
                        "peak_at_load": row.get("loaded", {}).get("peak_rss"),
                        "after_timing_rss": row.get("after_timing", {}).get("rss"),
                        "peak_through_timing": row.get("after_timing", {}).get("peak_rss"),
                        "private_commit_after_timing": row.get("after_timing", {}).get(
                            "private_commit"
                        ),
                        "stored_weight_bytes_saved": packed.get("weight_bytes_saved"),
                        "additional_prefill_workspace_bytes": packed.get("prefill_workspace_bytes"),
                        "bias_matrices": packed.get("biased_matrices"),
                        "exact_arrays_vs_before": sum(row["bitwise_replay"].values())
                        if "bitwise_replay" in row
                        else "",
                    }
                )
                for sample in row.get("calls", []):
                    requests.append({"model": model, "block": block, "arm": label, **sample})
    write(out, prefix + "-blocks.csv", summary)
    write(out, prefix + "-requests.csv", requests)
    write(out, prefix + "-bindings.csv", bindings)
    write(out, prefix + "-numerical.csv", quality)
    if partial:
        write(out, prefix + "-interrupted.csv", partial)


def validation(root, out):
    """Report synthetic portability separately from trained correctness."""
    families, stress = [], []
    replay = read(root / "families-final.json")
    for key, row in replay["families"].items():
        batch = row.get("batches", [])
        families.append(
            {
                "family": key,
                "status": row["status"],
                "executor": row.get("executor"),
                "device": row.get("output_device"),
                "artifact": row.get("artifact_sha256"),
                "ids_equal": row.get("ids_equal"),
                "batch_ids": sum(len(ids) for b in batch for ids in b["ids"]),
                "all_batches_equal": all(b["ids_equal"] for b in batch) if batch else "",
                "observable_max_abs": row.get("observable", {}).get("max_abs"),
                "prefill_max_abs": row.get("prefill", {}).get("max_abs"),
                "cached_max_abs": row.get("cached", {}).get("max_abs"),
            }
        )
    for key, model in CASES.items():
        for name in ("manual", "native", "native_packed", "torch_cpu", "torch_packed"):
            rec = read(root / "final" / f"stress-{key}" / name / "record.json")
            if rec["runtime"] != replay["runtime_sha256"]:
                raise ValueError("different runtime on replay and stress")
            for case, row in rec["workloads"].items():
                test = row.get("distribution", {})
                stress.append(
                    {
                        "model": model,
                        "arm": name,
                        "case": case,
                        "status": row["status"],
                        "matched_ids": row.get("match_count"),
                        "ids": row.get("ids"),
                        "bitwise_vs_ordinary": row.get("exact_to_ordinary"),
                        "rss": row.get("memory", {}).get("rss"),
                        "peak_rss_through_case": row.get("memory", {}).get("peak_rss"),
                        "max_abs": test.get("max_abs"),
                        "max_kl": test.get("max_kl"),
                        "min_cosine": test.get("min_cosine"),
                        "relative_ppl_change": test.get("relative_ppl_change"),
                    }
                )
    write(out, "families.csv", families)
    write(out, "stress.csv", stress)


def main():
    """Collect evidence from the three named local jobs in this study."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument(
        "--long-pairs",
        action="store_true",
        help="export the 128-input repeat with a pause between requests",
    )
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    if args.long_pairs:
        resident(args.study, args.out, ("final/long-revision", "final/long-paced"))
        return
    resident(args.study, args.out)
    blocks(args.study, args.out, "early", "paired")
    blocks(args.study, args.out, "long", "final/long")
    validation(args.study, args.out)
    write(args.out, "head-dispatch.csv", read(args.study / "p14_ablation.json"))
    (args.out / "seq2seq.json").write_bytes((args.study / "seq2seq.json").read_bytes())


if __name__ == "__main__":
    main()
