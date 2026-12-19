"""Preserve hosted worker files and generate the cross-model tables from the second run."""

import argparse
import json
import shutil
from pathlib import Path

from benchmark.research_t4.protocol import data, save
from benchmark.research_t4.report import aggregate, csv_table


def collect(source, out, run):
    """Combine separate per-model jobs from the same hosted revision."""
    out.mkdir(parents=True, exist_ok=False)
    rows, memory, workers, compilation, errors = [], [], [], [], []
    checks, env = {}, {}
    for model in ("smol", "qwen", "neo"):
        original = source / ("cpu-" + model)
        dest = out / "raw" / model
        shutil.copytree(
            original, dest, ignore=shutil.ignore_patterns("kernel_profiles", "benchmark_logs")
        )
        for key in ("kernel_profiles", "benchmark_logs"):
            if (original / key).exists():
                shutil.copytree(original / key, out / key, dirs_exist_ok=True)
        result, mem = aggregate(dest)
        rows.extend(result["rows"])
        memory.extend(mem)
        workers.extend(result["workers"])
        errors.extend(result["errors"])
        checks.update(data(dest / "correctness_results.json"))
        env[model] = data(dest / "environment.json")
        compilation.extend(data(dest / "compilation_results.json"))
    assert len({v["commit"] for v in env.values()}) == 1
    save(
        out / "benchmark_results.json",
        dict(
            run=run,
            scope="CPU, one independently allocated runner per checkpoint",
            rows=rows,
            workers=workers,
            errors=errors,
        ),
    )
    save(out / "environment.json", env)
    save(out / "compilation_results.json", compilation)
    save(out / "correctness_results.json", checks)
    save(out / "validation.json", dict(issues=errors))
    csv_table(out / "benchmark_results.csv", rows)
    csv_table(out / "memory_results.csv", memory)
    print(json.dumps({"observed": sum("tokens_s" in r for r in rows), "issues": len(errors)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("run", type=int)
    args = parser.parse_args()
    collect(args.input, args.output, args.run)
