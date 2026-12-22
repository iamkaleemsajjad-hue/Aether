"""Schedule independent engine processes. Every planned attempt leaves a record."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import traceback
from pathlib import Path

from .protocol import (
    BASE,
    ENGINES,
    MODELS,
    ROOT,
    SEED,
    data,
    digest,
    revision,
    save,
    verified_inference,
)

from .recovery import experiment_lock, inputs, prepare

STAGES = ("download", "compile", "quality", "warmup", "time", "memory", "kernel", "ablation")


def launch(work, out, model, stage, engine, block, cpu, *, resume=False, retry_failed=False):
    name = f"{model}-{stage}-{engine}-{block}"
    result = out / "records" / (name + ".json")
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
    job.update(inputs(job))
    cached = prepare(job, resume=resume, retry_failed=retry_failed)
    if cached is not None:
        print(f"Retained {name} ({cached['status']})", flush=True)
        return cached
    cache_name = name + "-" + job["attempt"] if "attempt" in job else name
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
        AETHER_ATTEMPT=job.get("attempt", ""),
        AETHER_CACHE_DIR=str(work / "cache" / cache_name),
        TORCHINDUCTOR_CACHE_DIR=str(work / "inductor" / cache_name),
        TORCHINDUCTOR_COMPILE_THREADS="1",
        VLLM_ENABLE_V1_MULTIPROCESSING="0",
        VLLM_WORKER_MULTIPROC_METHOD="spawn",
        HF_HUB_OFFLINE="0" if stage == "download" else "1",
        TRANSFORMERS_OFFLINE="0" if stage == "download" else "1",
    )
    if cpu:
        env["CUDA_VISIBLE_DEVICES"] = ""
    exe = os.environ.get("VLLM_PYTHON") if engine == "vllm" else sys.executable
    location = "CPU" if cpu else f"cuda:0 ({env['T4_UUID']})"
    if stage in ("download", "compile"):
        location = "host download" if stage == "download" else "host compiler + CPU admission"
    print(f"{name} | {location}", flush=True)
    save(result, dict(**job, status="launching"))
    with log.open("w", encoding="utf8") as stream:
        try:
            with subprocess.Popen(
                [exe, "-m", "benchmark.research_t4.worker", str(config)],
                cwd=ROOT,
                env=env,
                stdout=stream,
                stderr=subprocess.STDOUT,
            ) as process:
                while True:
                    try:
                        code = process.wait(timeout=30)
                        break
                    except subprocess.TimeoutExpired:
                        if not cpu and stage in ("quality", "warmup"):
                            progress(name, env["T4_UUID"])
        except Exception:
            traceback.print_exc(file=stream)
            code = -1
    rec = data(result)
    if code or rec["status"] != "ok":
        rec.update(
            status=rec["status"] if rec["status"] in ("unsupported", "interrupted") else "failed",
            exit_code=code,
        )
        print(f"{rec['status'].upper()} {name} (see {log})", flush=True)
        save(result, rec)
    elif "generation_device" in rec:
        info, proof = rec["engine_info"], rec["generation_device"]
        print(
            f"  Verified {info['model']} on {proof['uuid']} | prefill + decode "
            f"logits on cuda:0 | {info['weight_bytes'] / 2**20:.1f} MiB weights",
            flush=True,
        )
    return rec


def progress(name, uuid):
    """Out-of-band observations only. Never poll nvidia-smi in timing workers."""
    try:
        sample = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                uuid,
                "--query-gpu=memory.used,utilization.gpu",
                "--format=csv,noheader",
            ],
            text=True,
            timeout=5,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (OSError, subprocess.SubprocessError):
        sample = "telemetry unavailable"
    print(f"  {name} | {uuid} | device memory and sampled utilization: {sample}", flush=True)


def inspect_environment(cpu):
    """Leave no CUDA context in the scheduler during measurements or retries."""
    command = (
        "from benchmark.research_t4.protocol import environment; import json; "
        f"print(json.dumps(environment({cpu!r})))"
    )
    lines = subprocess.check_output([sys.executable, "-c", command], cwd=ROOT, text=True)
    env = json.loads(lines.splitlines()[-1])
    env["execution_flags"] = {
        name: os.environ.get(name)
        for name in (
            "CUDA_VISIBLE_DEVICES",
            "CUDA_DEVICE_ORDER",
            "CUBLAS_WORKSPACE_CONFIG",
            "NVIDIA_TF32_OVERRIDE",
            "PYTORCH_CUDA_ALLOC_CONF",
            "PYTORCH_ALLOC_CONF",
            "AETHER_DECODE_CALIBRATION",
            "VLLM_ATTENTION_BACKEND",
            "VLLM_USE_V1",
        )
    }
    if not cpu:
        python = os.environ.get("VLLM_PYTHON")
        env["vllm_python"] = python
        if python and Path(python).is_file():
            env["vllm_packages"] = subprocess.check_output(
                [python, "-m", "pip", "freeze"], text=True
            ).splitlines()
    return env


def execute(stage, work, out, cpu=False, models=None, *, resume=False, retry_failed=False):
    if stage == "download":
        out.mkdir(parents=True, exist_ok=False)
    if (retry_failed and not resume) or (resume and stage in ("download", "compile")):
        raise ValueError("recovery requires --resume on an inference stage")
    with experiment_lock(out):
        _execute(stage, work, out, cpu, models, resume, retry_failed)


def _execute(stage, work, out, cpu, models, resume, retry_failed):
    work, out = work.resolve(), out.resolve()
    models = models or list(MODELS)
    if stage == "download":
        work.mkdir(parents=True, exist_ok=False)
        env = inspect_environment(cpu)
        save(out / "environment.json", env)
        save(
            out / "experiment.json",
            dict(
                commit=revision(),
                base=BASE,
                cpu=cpu,
                models=models,
                seed=SEED,
                protocol_version=2,
                work=str(work),
                out=str(out),
                environment_digest=digest(out / "environment.json"),
            ),
        )
        subprocess.run(
            ["git", "worktree", "add", "--detach", str(work / "before"), BASE],
            cwd=ROOT,
            check=True,
        )
    cfg = data(out / "experiment.json")
    if (
        cfg.get("protocol_version") != 2
        or cfg.get("work") != str(work)
        or cfg.get("out") != str(out)
        or cfg.get("base") != BASE
        or cfg.get("seed") != SEED
        or cfg.get("environment_digest") != digest(out / "environment.json")
    ):
        raise ValueError("unrecognized or changed experiment. Start a new experiment")
    if cfg["commit"] != revision() or cfg["cpu"] != cpu or cfg["models"] != models:
        raise ValueError("run identity changed")
    if not cpu:
        expected = data(out / "environment.json")["gpu"]["uuid"]
        if expected != os.environ.get("T4_UUID", os.environ.get("CUDA_VISIBLE_DEVICES")):
            raise ValueError("physical device changed")
        os.environ["T4_UUID"] = expected
    if subprocess.check_output(
        [
            "git",
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "src",
            "benchmark/research_t4",
            "benchmark/prompts.py",
        ],
        cwd=ROOT,
    ):
        raise ValueError("uncommitted experiment source")
    if stage != "download":
        if data(out / "environment.json") != inspect_environment(cpu):
            raise ValueError("cannot continue with a different environment")
        prior = work / "before"
        head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=prior, text=True)
        if head.strip() != BASE or subprocess.check_output(
            ["git", "status", "--porcelain", "--untracked-files=all", "--", "src"], cwd=prior
        ):
            raise ValueError("prior executor changed")
    engines = [*ENGINES[:3], "prior"] if cpu else list(ENGINES) + ["prior"]
    if stage in ("download", "compile"):
        engines = ["aether"]
    if stage == "ablation":
        engines = [
            "aether",
            "split_qkv",
            "split_gate",
            "full_projection",
            "extra_product",
            "deferred_readback",
            "grouped_decode",
        ]
    for block in range(2 if stage == "time" and not cpu else 1):
        for index, model in enumerate(models):
            order = engines.copy()
            random.Random(SEED + index).shuffle(order)
            if block:
                order.reverse()
            for engine in order:
                launch(
                    work,
                    out,
                    model,
                    stage,
                    engine,
                    block,
                    cpu,
                    resume=resume,
                    retry_failed=retry_failed,
                )
    if stage == "quality":
        from .equivalence import compare

        checks = {}
        for model in models:
            for engine in engines:
                for size in [32] if cpu else [32, 256, 1024]:
                    base = out / "traces" / model
                    key = f"{model}/{engine}/{size}"
                    try:
                        check = compare(
                            base / "transformers" / str(size), base / engine / str(size)
                        )
                        check["trace_digests"] = {
                            name: data(out / "records" / f"{model}-quality-{name}-0.json")[
                                "trace_digest"
                            ]
                            for name in {engine, "transformers"}
                        }
                        if not cpu:
                            check["verified_gpu"] = all(
                                w.get("status") == "ok" and verified_inference(w, expected)
                                for w in (
                                    data(out / "records" / f"{model}-quality-{eng}-0.json")
                                    for eng in {engine, "transformers"}
                                )
                            )
                            check["numerical_passed"] = check["passed"]
                            check["passed"] = check["passed"] and check["verified_gpu"]
                        checks[key] = check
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
    p.add_argument(
        "--resume",
        action="store_true",
        help="retain terminal workers and repeat incomplete inference workers",
    )
    p.add_argument(
        "--retry-failed",
        action="store_true",
        help="also archive and retry failed or unsupported attempts",
    )
    args = p.parse_args()
    if args.retry_failed and not args.resume:
        p.error("--retry-failed requires --resume")
    if args.resume and args.stage not in STAGES[2:]:
        p.error("--resume is only valid for inference stages")
    if args.stage == "cpu":
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
        for stage in ("download", "compile", "quality", "time", "kernel"):
            execute(stage, args.work, args.out, True, [args.model] if args.model else None)
    elif args.stage in STAGES:
        execute(args.stage, args.work, args.out, resume=args.resume, retry_failed=args.retry_failed)
    else:
        from .report import export

        with experiment_lock(args.out):
            export(args.out, args.stage)


if __name__ == "__main__":
    main()
