"""Schedule independent engine processes. Every planned attempt leaves a record."""

from __future__ import annotations

import argparse
import os
import random
import subprocess
import sys
import traceback
from pathlib import Path

from .protocol import BASE, ENGINES, MODELS, ROOT, SEED, data, environment, revision, save

STAGES = ("download", "compile", "quality", "warmup", "time", "memory", "kernel", "ablation")


def launch(work, out, model, stage, engine, block, cpu):
    name = f"{model}-{stage}-{engine}-{block}"
    result = out / "records" / (name + ".json")
    if result.exists():
        raise FileExistsError(f"Start a fresh experiment: {result}")
    config = out / "jobs" / (name + ".json")
    job = dict(
        work=str(work),
        out=str(out),
        model=model,
        stage=stage,
        engine=engine,
        block=block,
        cpu=cpu,
        record=str(result),
        commit=revision(),
    )
    save(config, job)
    log = out / "benchmark_logs" / (name + ".txt")
    log.parent.mkdir(exist_ok=True, parents=True)
    reference = engine == "prior"
    src = work / "before" / "src" if reference else ROOT / "src"
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join((str(src), str(ROOT))),
        PYTHONNOUSERSITE="1",
        OMP_NUM_THREADS="2",
        MKL_NUM_THREADS="2",
        OPENBLAS_NUM_THREADS="2",
        TOKENIZERS_PARALLELISM="false",
        AETHER_TORCH_DTYPE="float32" if cpu else "float16",
        AETHER_EXPECTED_SRC=str(src),
        AETHER_CACHE_DIR=str(work / "cache" / name),
        TORCHINDUCTOR_CACHE_DIR=str(work / "inductor" / name),
        TORCHINDUCTOR_COMPILE_THREADS="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="0" if stage == "download" else "1",
        TRANSFORMERS_OFFLINE="0" if stage == "download" else "1",
    )
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    exe = os.environ.get("VLLM_PYTHON") if engine == "vllm" else sys.executable
    print(name, flush=True)
    save(result, dict(**job, status="launching"))
    with log.open("w", encoding="utf8") as stream:
        try:
            ret = subprocess.run(
                [exe, "-m", "benchmark.research_t4.worker", str(config)],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
                check=False,
            )
            code = ret.returncode
        except Exception:
            traceback.print_exc(file=stream)
            code = -1
    rec = data(result)
    if code or rec["status"] != "ok":
        print(f"FAILED {name} (see {log})", flush=True)
        rec.update(status="failed", exit_code=code)
        save(result, rec)
    return rec


def execute(stage, work, out, cpu=False, models=None):
    work, out = work.resolve(), out.resolve()
    models = models or list(MODELS)
    if stage == "download":
        out.mkdir(parents=True, exist_ok=False)
        work.mkdir(parents=True, exist_ok=False)
        env = environment(cpu)
        save(out / "environment.json", env)
        save(
            out / "experiment.json",
            dict(commit=revision(), base=BASE, cpu=cpu, models=models, seed=SEED),
        )
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(work / "before"), BASE],
            cwd=ROOT,
            check=True,
        )
    cfg = data(out / "experiment.json")
    if cfg["commit"] != revision() or cfg["cpu"] != cpu or cfg["models"] != models:
        raise ValueError("run identity changed")
    if not cpu and data(out / "environment.json")["gpu"]["uuid"] != os.environ.get(
        "T4_UUID", os.environ.get("CUDA_VISIBLE_DEVICES")
    ):
        raise ValueError("physical device changed")
    if subprocess.check_output(
        ["git", "diff", "HEAD", "--", "src", "benchmark/research_t4"], cwd=ROOT
    ):
        raise ValueError("uncommitted experiment source")
    engines = [*ENGINES[:3], "prior"] if cpu else list(ENGINES) + ["prior"]
    if stage in ("download", "compile"):
        engines = ["aether"]
    if stage == "ablation":
        engines = ["aether", "split_qkv", "split_gate", "full_projection", "extra_product"]
    for block in range(2 if stage == "time" and not cpu else 1):
        for index, model in enumerate(models):
            order = engines.copy()
            random.Random(SEED + index).shuffle(order)
            if block:
                order.reverse()
            for engine in order:
                launch(work, out, model, stage, engine, block, cpu)
    if stage == "quality":
        from .equivalence import compare

        checks = {}
        for model in models:
            for engine in engines:
                for size in [32] if cpu else [32, 256, 1024]:
                    base = out / "traces" / model
                    key = f"{model}/{engine}/{size}"
                    try:
                        checks[key] = compare(
                            base / "transformers" / str(size), base / engine / str(size)
                        )
                    except Exception:
                        checks[key] = dict(passed=False, error=traceback.format_exc())
        save(out / "correctness_results.json", checks)
    if stage == "compile":
        save(
            out / "compilation_results.json",
            [data(path) for path in sorted((out / "records").glob("*-compile-*.json"))],
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stage", choices=(*STAGES, "validate", "plot", "report", "cpu"))
    p.add_argument("--work", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", choices=MODELS)
    args = p.parse_args()
    if args.stage == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for stage in ("download", "compile", "quality", "time", "kernel"):
            execute(stage, args.work, args.out, True, [args.model] if args.model else None)
    elif args.stage in STAGES:
        execute(args.stage, args.work, args.out)
    else:
        from .report import export

        export(args.out, args.stage)


if __name__ == "__main__":
    main()
