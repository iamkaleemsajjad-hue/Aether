"""Fresh correctness-only replay for longer histories and batches. No timing ranking."""

import sys, os, traceback, subprocess, json
from pathlib import Path

import numpy as np

from benchmark.research_t4.protocol import data, digest, save
from benchmark.research_t4.equivalence import metrics, summarize
from benchmark.trained_cpu import _adapter, _memory
from tools.verify_paired_continuations import _binding


def workloads(job):
    config = data(Path(job["source"]) / "config.json")
    limit = config["max_position_embeddings"]
    ids = job["prompt"]
    assert len(ids) == 32 and limit >= 1024
    for n in (256, 512, min(limit - 16, 1024)):
        yield "prefix-" + str(n), [(ids * ((n + 31) // 32))[:n]], 16
    for b in [2, 4, 8, 16]:
        yield "batch-" + str(b), [ids[i:] + ids[:i] for i in range(b)], 8


def run(job, name, out):
    _binding(job)
    rec = dict(
        engine=name,
        runtime=job["runtime_sha256"],
        binding=job["binding"],
        status="incomplete",
        workloads={},
    )
    save(out / "record.json", rec)
    engine = Batched(job, rec) if name in ("torch_cpu", "torch_packed") else _adapter(job, rec)
    for case, prompts, count in workloads(job):
        row = rec["workloads"][case] = dict(status="incomplete", prompt=prompts, count=count)
        save(out / "record.json", rec)
        if len(prompts) > 1 and name.startswith("native"):
            row["status"] = "unsupported"
            row["reason"] = "Native benchmark exposes single-stream generation only"
            continue
        try:
            if name == "manual":
                import torch

                with torch.inference_mode():
                    x = torch.tensor(prompts, dtype=torch.long)
                    cache = None
                    result = []
                    logits = []
                    for step in range(count):
                        o = engine.forward(x, cache, 0 if step == 0 else len(prompts[0]) + step - 1)
                        cache = o.past_key_values
                        y = o.logits[:, -1].float().contiguous()
                        assert torch.isfinite(y).all()
                        if len(prompts) == 1:
                            logits.append(y[0].numpy().copy())
                        x = y.argmax(-1, keepdim=True)
                        result.append(x)
                        del o
                    ids = torch.cat(result, dim=1).tolist()
                    if logits:
                        np.save(out / (case + ".npy"), np.stack(logits))
                reference = ids
            else:
                source = out.parent / "manual"
                source_row = data(source / "record.json")["workloads"][case]
                assert (
                    source_row["prompt"] == prompts
                    and source_row["count"] == count
                    and source_row["status"] == "passed"
                )
                reference = source_row["ids"]
                if len(prompts) == 1:
                    ids = engine.generate(prompts[0], count, 1)
                    cache = None
                    target = np.load(source / (case + ".npy"), allow_pickle=False)
                    obs = []
                    for i in range(count):
                        y, cache = engine.step(
                            prompts[0] if not i else [reference[0][i - 1]], cache
                        )
                        assert y.dtype == np.float32 and y.shape == target[i].shape
                        obs.append(y.copy())
                    np.save(out / (case + ".npy"), np.stack(obs))
                    report = summarize(
                        [
                            metrics(a, b, token)
                            for a, b, token in zip(target, obs, reference[0], strict=True)
                        ]
                    )
                    row["distribution"] = report
                    if name.endswith("_packed"):
                        base = out.parent / ("native" if name.startswith("native") else "torch_cpu")
                        row["exact_to_ordinary"] = digest(base / (case + ".npy")) == digest(
                            out / (case + ".npy")
                        )
                else:
                    # generate_batch needs distinct prompts, not the trained_cpu wrapper's repeated row.
                    ids = engine.generate_batch(
                        prompts,
                        max_tokens=count,
                        temperature=0.0,
                        top_k=0,
                        top_p=1.0,
                        eos_token_id=None,
                    )
            row["ids"] = ids
            row["match_count"] = sum(
                a == b
                for x, y in zip(reference, ids, strict=True)
                for a, b in zip(x, y, strict=True)
            )
            row["first_mismatch"] = next(
                (
                    [i, j]
                    for i, (a, b) in enumerate(zip(reference, ids))
                    for j, (x, y) in enumerate(zip(a, b))
                    if x != y
                ),
                None,
            )
            row["status"] = (
                "passed"
                if (
                    ids == reference
                    and len(ids) == len(prompts)
                    and all(len(l) == count for l in ids)
                    and row.get("distribution", {}).get("passed", True)
                    and row.get("exact_to_ordinary", True)
                )
                else "failed"
            )
            row["memory"] = _memory()
        except Exception:
            row["status"] = "failed"
            row["error"] = traceback.format_exc()
        save(out / "record.json", rec)
        print(name, case, row["status"], row.get("match_count"), flush=True)
    if name.endswith("_packed"):
        rec["packed"] = engine.packed_report()
        assert rec["packed"]["gemv_calls"]
    _binding(job)
    rec["status"] = (
        "passed"
        if all(row["status"] in ("passed", "unsupported") for row in rec["workloads"].values())
        else "failed"
    )
    save(out / "record.json", rec)
    return rec["status"] == "passed"


class Batched:
    def __init__(self, job, rec):
        import torch
        from tools.paired_storage import load

        torch.set_num_threads(job["threads"])
        torch.set_num_interop_threads(1)
        torch.manual_seed(job["seed"])
        self.impl = load(Path(job["artifact"]), True, rec["engine"] == "torch_packed")
        rec["backend"] = {
            "executor": type(self.impl).__name__,
            "device": str(self.impl.device),
            "dtype": str(self.impl.compute_dtype),
        }
        assert self.impl.device.type == "cpu" and self.impl.compute_dtype == torch.float32

    def generate(self, prompt, count, batch):
        return self.generate_batch(
            [prompt] * batch,
            max_tokens=count,
            temperature=0.0,
            top_k=0,
            top_p=1.0,
            eos_token_id=None,
        )

    def packed_report(self):
        return self.impl._packed_decode.report()

    def step(self, ids, cache):
        scores, state = self.impl.forward_step(np.asarray(ids, dtype=np.int64), cache)
        return np.asarray(scores).reshape(-1).copy(), state

    def generate_batch(self, *args, **kwargs):
        return self.impl.generate_batch(*args, **kwargs)


def study(root, key):
    job = data(root / key / "job.json")
    out = root / ("stress-" + key)
    out.mkdir(exist_ok=False)
    save(out / "job.json", job)
    ok = True
    for engine in ("manual", "native", "native_packed", "torch_cpu", "torch_packed"):
        target = out / engine
        target.mkdir()
        env = dict(
            os.environ,
            AETHER_CACHE_DIR=str(target.resolve() / "cache"),
            AETHER_TORCH_DTYPE="float32",
        )
        with (target / "worker.log").open("x", encoding="utf8") as log:
            rc = subprocess.call(
                [sys.executable, "-B", __file__, key, engine],
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        print(key, engine, rc, flush=True)
        save(target / "exit.json", dict(code=rc))
        ok = ok and rc == 0
    return ok


if __name__ == "__main__":
    root = Path(__file__).resolve().parent
    key = sys.argv[1]
    if len(sys.argv) == 3:
        name = sys.argv[2]
        out = root / ("stress-" + key)
        raise SystemExit(0 if run(data(out / "job.json"), name, out / name) else 1)
    raise SystemExit(0 if study(root, key) else 1)
