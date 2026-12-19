"""Execute small FP32 architecture probes. Registry grades and observations are separate."""

from __future__ import annotations

import argparse
import gc
import hashlib
import platform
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
    if a.shape != b.shape or not np.isfinite(b).all():
        raise ValueError(f"shape or numerical failure {a.shape} versus {b.shape}")
    return dict(
        max_abs=float(abs(a - b).max()),
        mae=float(abs(a - b).mean()),
        relative_l2=float(np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)),
        argmax_equal=bool(np.array_equal(a.argmax(-1), b.argmax(-1))),
        digest=hashlib.sha256(b.astype(np.float32).tobytes()).hexdigest(),
    )


def probe(key, record, folder):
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
            targets=["cpu_avx2"],
            precision="FP32",
            quality_mode="diagnostic",
            cache_dir=str(folder / "cache"),
        )
    ).compile(str(src), output_path=aeg)
    record["compile_s"] = time.perf_counter() - t
    candidate.verify_integrity()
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
    is_encoder = record["registry"]["level"] == "runs" and key != "t5"
    factory = (
        tf.AutoModel
        if is_encoder
        else (tf.AutoModelForSeq2SeqLM if key == "t5" else tf.AutoModelForCausalLM)
    )
    hf = factory.from_pretrained(src, torch_dtype=torch.float32, local_files_only=True).eval()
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
            ref = hf(tokens).logits[0].numpy()
            expected = []
            for _ in range(8):
                next_id = int(hf(tokens, use_cache=False).logits[0, -1].argmax())
                expected.append(next_id)
                tokens = torch.cat([tokens, torch.tensor([[next_id]])], dim=1)
            record["source_ids"] = expected
            for backend in ("cpu", "torch_cpu"):
                if backend == "torch_cpu" and type(cpu).__name__ != "CPUExecutionEngine":
                    continue
                engine = cpu if backend == "cpu" else TorchAEGEngine(cpu, "cpu")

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
                result["cache"] = compare_array(logits, np.stack(steps))
                result["ids"] = run()
                result["timing"] = timing(run)
                summary = summarize(
                    [
                        metrics(a, b, int(label))
                        for a, b, label in zip(ref[:-1], logits[:-1], ids[1:], strict=True)
                    ]
                )
                summary.pop("positions")
                result["metrics"] = summary
                result["passed"] = bool(
                    result["ids"] == expected
                    and summary["passed"]
                    and result["cache"]["argmax_equal"]
                    and result["prefill"]["argmax_equal"]
                    and result["cache"]["max_abs"] < 0.002
                )
    record["stage"] = "executed"


def main():
    import torch
    import transformers
    from aether.core.constants import SUPPORTED_TARGETS
    from aether.core.model_families import MODEL_FAMILIES

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--only", nargs="+")
    args = parser.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    torch.set_num_threads(1)
    matrix = dict(
        revision=revision(),
        script_sha256=digest(Path(__file__)),
        os=platform.platform(),
        python=platform.python_version(),
        torch=torch.__version__,
        numpy=np.__version__,
        transformers=transformers.__version__,
        device="CPU",
        precision="FP32",
        target="cpu_avx2",
        scope="Seed 0, randomly initialized HF fixtures, diagnostic compilation only. No product certification.",
        ids=IDS,
        threads=1,
        hardware={
            k: dict(description=v, measured=k == "cpu_avx2") for k, v in SUPPORTED_TARGETS.items()
        },
        families={},
    )
    for f in MODEL_FAMILIES:
        if args.only and f.key not in args.only:
            continue
        rec = matrix["families"][f.key] = dict(registry=asdict(f), stage="refused_by_registry")
        if f.level.value != "unsupported":
            try:
                with tempfile.TemporaryDirectory() as d:
                    probe(f.key, rec, Path(d))
            except Exception as exc:
                rec.update(error=str(exc), error_type=type(exc).__name__)
                traceback.print_exc()
        print(f.key, rec["stage"], str(rec.get("error", ""))[:120], flush=True)
        save(args.out, matrix)
        gc.collect()


if __name__ == "__main__":
    main()
