"""Execute small FP32 architecture probes. Registry grades and observations are separate."""

from __future__ import annotations

import argparse
import gc
import hashlib
import platform
import shutil
import statistics
import tempfile
import time
import traceback
import tracemalloc
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .research_t4.equivalence import metrics, summarize
from .research_t4.protocol import data, digest, revision, save

IDS = [7, 42, 100, 3, 88, 12, 250, 61, 101, 43, 13, 212, 81, 59, 41, 173]
BATCH_CASES = (
    ([8], 8),
    ([96], 32),
    ([96, 7], 8),
    ([32] * 4, 16),
    (list(range(8, 72, 8)), 4),
    (list(range(2, 34, 2)), 4),
)


def fixture(key, path):
    import torch
    import transformers as tf
    from tokenizers import Tokenizer, models

    from scripts.validate_family_parity import build_tiny

    torch.manual_seed(0)
    specs = {
        "bert": "Bert",
        "roberta": "Roberta",
        "deberta": "Deberta",
        "albert": "Albert",
        "electra": "Electra",
        "t5": "T5",
    }
    if key not in specs:
        build_tiny(key, path)
        return
    cfg = dict(
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=128,
        max_position_embeddings=128,
        embedding_size=64,
        vocab_size=256,
    )
    if key == "t5":
        cfg = dict(
            vocab_size=256,
            num_layers=2,
            num_decoder_layers=2,
            d_model=64,
            d_ff=128,
            d_kv=16,
            num_heads=4,
            decoder_start_token_id=0,
            pad_token_id=0,
        )
    factory = tf.AutoModelForSeq2SeqLM if key == "t5" else tf.AutoModel
    model = factory.from_config(getattr(tf, specs[key] + "Config")(**cfg))
    model.save_pretrained(path, safe_serialization=True)
    Tokenizer(models.BPE(vocab={chr(i): i for i in range(256)}, merges=[])).save(
        str(path / "tokenizer.json")
    )


def describe(cfg):
    heads = cfg.get(
        "num_attention_heads", cfg.get("num_heads", cfg.get("n_head", cfg.get("n_heads")))
    )
    groups = cfg.get("num_key_value_heads", cfg.get("num_kv_heads", heads))
    if cfg.get("multi_query") and not cfg.get("new_decoder_architecture"):
        groups = 1
    return dict(
        source_class=cfg.get("architectures"),
        model_type=cfg.get("model_type"),
        layers=cfg.get(
            "num_hidden_layers", cfg.get("num_layers", cfg.get("n_layer", cfg.get("n_layers")))
        ),
        attention=None
        if not heads or not groups
        else ("MHA" if heads == groups else "MQA" if groups == 1 else "GQA"),
        heads=heads,
        kv_heads=groups,
        head_dim=cfg.get("head_dim"),
        local=cfg.get("attention_layers", cfg.get("sliding_window")),
        activation=cfg.get(
            "hidden_act", cfg.get("activation_function", cfg.get("feed_forward_proj"))
        ),
        tied=cfg.get("tie_word_embeddings"),
        vocab=cfg.get("vocab_size"),
    )


def timing(fn):
    fn()
    times = []
    for _ in range(9):
        t = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns() - t) / 1e6)
    tracemalloc.start()
    try:
        fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return dict(samples_ms=times, median_ms=statistics.median(times), python_traced_peak=peak)


def compare_array(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or not a.size or not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"shape or numerical failure {a.shape} versus {b.shape}")
    return dict(
        max_abs=float(abs(a - b).max()),
        mae=float(abs(a - b).mean()),
        relative_l2=float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)),
        argmax_equal=bool(np.array_equal(a.argmax(-1), b.argmax(-1))),
        digest=hashlib.sha256(b.astype(np.float32).tobytes()).hexdigest(),
    )


def check_decoder_batch(hf, engine, lengths, count):
    """Compare each padded row to independent, unpadded source inference."""
    import torch

    prompts = [(IDS * (1 + n // len(IDS)))[:n] for n in lengths]
    observed, _ = engine.forward_batch(prompts)
    actual_ids = engine.generate_batch(prompts, max_tokens=count, temperature=0.0)
    if (
        len(actual_ids) != len(prompts)
        or any(len(ids) != count for ids in actual_ids)
        or tuple(observed.shape[:2]) != (len(prompts), max(lengths))
    ):
        raise ValueError("incomplete generation batch")
    rows = []
    for index, prompt in enumerate(prompts):
        token = torch.tensor([prompt])
        state = hf(token, use_cache=True)
        ref = state.logits[0].float().cpu().numpy()
        candidate = observed[index, -len(prompt) :].float().cpu().numpy()
        if ref.shape != candidate.shape or ref.shape[0] != len(prompt):
            raise ValueError("incomplete prefill or mismatched vocabulary")
        labels = [*prompt[1:], int(ref[-1].argmax())]
        scores = summarize(
            [metrics(a, b, label) for a, b, label in zip(ref, candidate, labels, strict=True)]
        )
        scores.pop("positions")
        expected = []
        for step in range(count):
            if step:
                state = hf(token, past_key_values=state.past_key_values, use_cache=True)
            token = state.logits[:, -1].argmax(-1, keepdim=True)
            expected.append(int(token.item()))
        equal = actual_ids[index] == expected
        rows.append(
            dict(
                prompt=prompt,
                source_ids=expected,
                generated_ids=actual_ids[index],
                ids_equal=equal,
                prefill=scores,
                passed=bool(
                    equal
                    and scores["passed"]
                    and np.array_equal(ref.argmax(-1), candidate.argmax(-1))
                ),
            )
        )
    return dict(lengths=lengths, output=count, rows=rows, passed=all(row["passed"] for row in rows))


def fixture_status(record, check_batches):
    """Grade only the named CPU probes. Do not upgrade a registry entry."""
    if record["stage"] == "refused_by_registry" and record["registry"]["level"] == "unsupported":
        return "UNSUPPORTED"
    if record.get("error_type"):
        return "FAIL"
    if record["stage"] != "executed" or not record.get("integrity_after_replay"):
        return "INCOMPLETE"
    if not record.get("cpu_compatible"):
        return "FAIL"
    kind = record["registry"]["kind"]
    if kind in ("encoder", "encoder_decoder"):
        pairs = [record.get("encoder" if kind == "encoder" else "decoder"), record.get("portable")]
        if any(not r or "max_abs" not in r or "argmax_equal" not in r for r in pairs):
            return "INCOMPLETE"
        return "PASS" if all(r["argmax_equal"] and r["max_abs"] <= 1e-5 for r in pairs) else "FAIL"
    if kind not in ("decoder", "ssm_hybrid") or len(record.get("source_ids", [])) != 8:
        return "INCOMPLETE"
    checks = []
    for backend in ("cpu", "torch_cpu"):
        result = record.get(backend, {})
        if len(result.get("ids", [])) != 8:
            return "INCOMPLETE"
        checks.extend(
            [
                result.get("passed"),
                result.get("metrics", {}).get("passed"),
                result.get("cache_metrics", {}).get("passed"),
                result["ids"] == record["source_ids"],
            ]
        )
    if check_batches and kind == "decoder":
        batches = record.get("batches", [])
        if len(batches) != len(BATCH_CASES):
            return "INCOMPLETE"
        for case, (lengths, count) in zip(batches, BATCH_CASES, strict=True):
            if (
                case.get("lengths") != lengths
                or case.get("output") != count
                or len(case.get("rows", [])) != len(lengths)
            ):
                return "INCOMPLETE"
            checks.append(case.get("passed"))
            for row, length in zip(case["rows"], lengths, strict=True):
                if (
                    len(row.get("prompt", [])) != length
                    or len(row.get("generated_ids", [])) != count
                    or len(row.get("source_ids", [])) != count
                ):
                    return "INCOMPLETE"
                checks.extend(
                    [
                        row.get("passed"),
                        row.get("prefill", {}).get("passed"),
                        row["generated_ids"] == row["source_ids"],
                    ]
                )
    if None in checks:
        return "INCOMPLETE"
    return "PASS" if all(checks) else "FAIL"


def decoder_adapter(cpu):
    """Select by the actual AEG loader result, including stateful decoders."""
    from aether.runtime.torch_engine import TorchAEGEngine, TorchHybridAEGEngine
    from aether.runtime.torch_state_engine import (
        TorchMambaAEGEngine,
        TorchMamba2AEGEngine,
        TorchRWKVAEGEngine,
    )

    return {
        "CPUExecutionEngine": TorchAEGEngine,
        "MambaExecutionEngine": TorchMambaAEGEngine,
        "Mamba2ExecutionEngine": TorchMamba2AEGEngine,
        "RWKVExecutionEngine": TorchRWKVAEGEngine,
        "HybridExecutionEngine": TorchHybridAEGEngine,
    }[type(cpu).__name__]


def probe(key, record, folder, *, target="cpu_avx2", check_batches=False):
    import torch
    import transformers as tf
    from aether import Compiler, CompilerConfig
    from aether.runtime.aeg_loader import load_engine_from_path, _architecture_dict
    from aether.runtime.torch_engine import TorchAEGEngine
    from aether.runtime.torch_transformer_engine import TorchEncoderAEGEngine, TorchSeq2SeqAEGEngine

    src, aeg = folder / "src", folder / "out.aeg"
    record["stage"] = "fixture"
    fixture(key, src)
    config = data(src / "config.json")
    record["source"] = describe(config)
    record["source_hashes"] = {p.name: digest(p) for p in src.iterdir() if p.is_file()}
    record["stage"] = "compile"
    t = time.perf_counter()
    candidate = Compiler(
        CompilerConfig(
            targets=[target],
            precision="FP32",
            quality_mode="diagnostic",
            cache_dir=str(folder / "cache"),
        )
    ).compile(str(src), output_path=aeg)
    record["compile_s"] = time.perf_counter() - t
    candidate.verify_integrity()
    from .paired_runtime import tree_id

    record["artifact_sha256"] = tree_id(aeg)
    record["targets"] = dict(candidate.manifest.kernels.variant_status)
    record["portable_backends"] = list(candidate.manifest.kernels.portable_backends)
    record["cpu_compatible"] = candidate.supports_runtime_target("cpu_generic")
    if not record["cpu_compatible"]:
        raise ValueError("artifact does not declare CPU compatibility")
    arch = _architecture_dict(candidate)
    record["contract"] = {
        k: v for k, v in arch.items() if isinstance(v, (int, str, float, bool, type(None), list))
    }
    record["aeg_bytes"] = sum(p.stat().st_size for p in aeg.rglob("*") if p.is_file())
    record["stage"] = "load"
    t = time.perf_counter()
    cpu = load_engine_from_path(aeg, allow_uncertified=True)
    record.update(load_s=time.perf_counter() - t, executor=type(cpu).__name__)
    record["stage"] = "source"
    is_encoder = bool(arch.get("is_encoder")) and not bool(arch.get("is_encoder_decoder"))
    factory = (
        tf.AutoModel
        if is_encoder
        else (tf.AutoModelForSeq2SeqLM if key == "t5" else tf.AutoModelForCausalLM)
    )
    kwargs = {}
    if key == "jamba":
        # Use the source's own CPU reference path. The default requires
        # optional CUDA extensions even when the module runs on CPU.
        kwargs["use_mamba_kernels"] = False
        record["reference_options"] = kwargs
    hf = factory.from_pretrained(
        src, torch_dtype=torch.float32, local_files_only=True, **kwargs
    ).eval()
    ids = np.array(IDS, dtype=np.int64)
    tokens = torch.tensor([IDS])
    record["stage"] = "inference"
    with torch.inference_mode():
        if is_encoder:
            ref = hf(tokens).last_hidden_state[0].numpy()

            def encode():
                return np.asarray(cpu.encode(ids)).reshape(len(ids), -1)

            record["encoder"] = compare_array(ref, encode())
            portable = TorchEncoderAEGEngine(cpu, "cpu")
            record["portable"] = compare_array(ref, portable.encode(ids)[0])
            record["encode_cost"] = timing(encode)
        elif key == "t5":
            ref = hf(tokens, decoder_input_ids=torch.tensor([[0]])).logits[0].numpy()

            def decode():
                return cpu.decode(np.array([0]), cpu.encode(ids))

            record["decoder"] = compare_array(ref, decode())
            portable = TorchSeq2SeqAEGEngine(cpu, "cpu")
            record["portable"] = compare_array(ref, portable.forward(ids)[0])
            record["first_token_cost"] = timing(decode)
        else:
            ref = hf(tokens, use_cache=False).logits[0].numpy()
            expected = []
            for _ in range(8):
                next_id = int(hf(tokens, use_cache=False).logits[0, -1].argmax())
                expected.append(next_id)
                tokens = torch.cat([tokens, torch.tensor([[next_id]])], dim=1)
            record["source_ids"] = expected
            portable_type = decoder_adapter(cpu)
            for backend in ("cpu", "torch_cpu"):
                engine = cpu if backend == "cpu" else portable_type(cpu, "cpu")

                def run(engine=engine):
                    return list(map(int, engine.generate(ids, max_tokens=8, temperature=0.0)))

                result = record[backend] = dict(executor=type(engine).__name__)
                logits, _ = engine.forward(ids)
                result["prefill"] = compare_array(ref, logits)
                cache = None
                steps = []
                for tid in ids:
                    score, cache = engine.forward(np.array([tid]), cache)
                    steps.append(np.asarray(score)[-1].copy())
                cached = np.stack(steps)
                result["cache"] = compare_array(logits, cached)
                result["ids"] = run()
                result["timing"] = timing(run)
                # Include the last prompt position. Its label is the first
                # raw source token, also used for the cached replay.
                labels = [*IDS[1:], expected[0]]
                for name, output in (("metrics", logits), ("cache_metrics", cached)):
                    scores = summarize(
                        [
                            metrics(a, b, label)
                            for a, b, label in zip(ref, output, labels, strict=True)
                        ]
                    )
                    scores.pop("positions")
                    result[name] = scores
                result["passed"] = bool(
                    result["ids"] == expected
                    and result["metrics"]["passed"]
                    and result["cache_metrics"]["passed"]
                    and result["cache"]["argmax_equal"]
                    and result["prefill"]["argmax_equal"]
                    and result["cache"]["max_abs"] < 0.002
                )
                if check_batches and backend == "torch_cpu" and portable_type is TorchAEGEngine:
                    record["stage"] = "batch_replay"
                    record["batches"] = batches = []
                    for lengths, count in BATCH_CASES:
                        batches.append(check_decoder_batch(hf, engine, lengths, count))
    if tree_id(aeg) != record["artifact_sha256"]:
        raise RuntimeError("artifact changed during inference")
    record["integrity_after_replay"] = True
    record["stage"] = "executed"
    return ref


def export_fixture(folder, destination, record, reference):
    """Keep the exact AEG and independent HF output, without the source checkpoint."""
    from .paired_runtime import tree_id

    destination.mkdir()
    aeg = shutil.copytree(folder / "out.aeg", destination / "model.aeg")
    if tree_id(aeg) != record["artifact_sha256"]:
        raise ValueError("exported artifact does not match the evaluated tree")
    path = destination / "reference.npy"
    np.save(path, reference, allow_pickle=False)
    record["reference_sha256"] = digest(path)


def main():
    import aether
    import torch
    import transformers
    from aether.core.constants import SUPPORTED_TARGETS
    from aether.core.model_families import MODEL_FAMILIES
    from aether.backends.hardware_detector import detect_cpu
    from .paired_runtime import tree_id

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="+")
    parser.add_argument(
        "--bundle",
        type=Path,
        help="Export a new directory of tested artifacts for offline benchmark.portable_replay",
    )
    parser.add_argument(
        "--target",
        choices=sorted(SUPPORTED_TARGETS),
        default="cpu_avx2",
        help="Compile for this target, then replay the same file on CPU",
    )
    parser.add_argument(
        "--check-batches",
        action="store_true",
        help="Compare uniform and ragged decoder batches to individual HF requests",
    )
    parser.add_argument(
        "--require-passing",
        action="store_true",
        help="Retain all results, then exit nonzero on a failed or incomplete executable fixture",
    )
    args = parser.parse_args()
    unknown = set(args.only or ()) - {f.key for f in MODEL_FAMILIES}
    if unknown:
        parser.error(f"unknown families: {sorted(unknown)}")
    if args.out.exists():
        raise FileExistsError(args.out)
    if args.bundle:
        if (
            args.bundle.resolve() == args.out.resolve()
            or args.bundle.resolve() in args.out.resolve().parents
        ):
            parser.error("keep the output matrix outside the bundle")
        args.bundle.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(1)
    cpu_target = detect_cpu().target_id
    matrix = dict(
        revision=revision(),
        source_sha256=tree_id(Path(aether.__file__).parent, "*.py"),
        script_sha256=digest(Path(__file__)),
        os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        transformers=transformers.__version__,
        device="CPU",
        precision="FP32",
        target=args.target,
        check_batches=args.check_batches,
        scope="Seed 0, randomly initialized HF fixtures, diagnostic compilation only. No product certification.",
        ids=IDS,
        threads=1,
        host_cpu=cpu_target,
        hardware={k: dict(description=v, measured=False) for k, v in SUPPORTED_TARGETS.items()},
        families={},
    )
    for f in MODEL_FAMILIES:
        if args.only and f.key not in args.only:
            continue
        rec = matrix["families"][f.key] = dict(registry=asdict(f), stage="refused_by_registry")
        if f.level.value != "unsupported":
            try:
                with tempfile.TemporaryDirectory() as d:
                    ref = probe(
                        f.key, rec, Path(d), target=args.target, check_batches=args.check_batches
                    )
                    if args.bundle and fixture_status(rec, args.check_batches) == "PASS":
                        export_fixture(Path(d), args.bundle / f.key, rec, ref)
            except Exception as exc:
                rec.update(error=str(exc), error_type=type(exc).__name__)
                traceback.print_exc()
        rec["fixture_status"] = fixture_status(rec, args.check_batches)
        if rec["stage"] == "executed" and cpu_target in matrix["hardware"]:
            matrix["hardware"][cpu_target]["measured"] = True
        print(
            f.key, rec["stage"], rec["fixture_status"], str(rec.get("error", ""))[:120], flush=True
        )
        save(args.out, matrix)
        gc.collect()
    if args.bundle:
        # Only a completed inventory gets an index. Failed and unsupported
        # families remain visible even when there is no executable artifact.
        save(args.bundle / "index.json", matrix)
        print("Replay index SHA-256", digest(args.bundle / "index.json"))
    if args.require_passing and any(
        rec["fixture_status"] in {"FAIL", "INCOMPLETE"} for rec in matrix["families"].values()
    ):
        raise SystemExit("One or more executable fixtures did not pass. See the saved matrix.")


if __name__ == "__main__":
    main()
