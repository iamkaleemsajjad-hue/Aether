"""Isolated original-source/HF and AEG numerical measurements.

The parent runs these workers serially. No reference weights survive into
compiler ingestion. Fixed-label alignment follows Transformers v4.57.3
``ForCausalLMLoss``: position t predicts token t+1. KL, greedy agreement and
PPL are evaluated by QualityValidator, which documents the mathematical oracle.
"""

from __future__ import annotations

import importlib.metadata
import json
import os
import sys
import traceback
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aether.core.hash_utils import compute_file_hash
from aether.core.quality_gate import canonical_hash

if TYPE_CHECKING:
    from collections.abc import Callable

DEFAULT_PROBES = (
    ("sentence", "The quick brown fox", " jumps over the lazy dog."),
    ("code", "def add(a, b):\n", "    return a + b\n"),
    ("reasoning", "There are three apples and two oranges.", " There are five fruits in total."),
)


def write_json(path: Path, value: object) -> None:
    """Write strict deterministic evidence, never NaN or fallback strings."""
    path.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")


def tokenize_samples(
    records: list[dict[str, Any]], tokenizer: Any, vocab: int, context: int | None, greedy: int
) -> list[dict[str, Any]]:
    """Resolve a bounded, fixed probe set into explicit prefix and label IDs."""
    if not isinstance(records, list) or not 1 <= len(records) <= 128:
        raise ValueError("numerical quality requires 1-128 fixed probe records")
    samples = []
    names: set[str] = set()
    total_positions = 0
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("quality probe record must be an object")
        name = record.get("id")
        if not isinstance(name, str) or not name or name in names:
            raise ValueError("quality probe IDs must be unique nonempty strings")
        names.add(name)
        text = {key: record.get(key) for key in ("prompt", "continuation")}
        if all(isinstance(value, str) and value for value in text.values()):
            if "prompt_ids" in record or "continuation_ids" in record:
                raise ValueError("a quality probe cannot mix text and explicit token IDs")
            ids = {
                key + "_ids": tokenizer.encode(value, add_special_tokens=False)
                for key, value in text.items()
            }
        elif any(value is not None for value in text.values()):
            raise ValueError("quality probes require both nonempty text fields")
        else:
            ids = {key: record.get(key) for key in ("prompt_ids", "continuation_ids")}
        for value in ids.values():
            if (
                not isinstance(value, list)
                or not value
                or any(type(token) is not int or not 0 <= token < vocab for token in value)
            ):
                raise ValueError("quality probes require nonempty in-vocabulary integer token IDs")
        prefix, labels = ids["prompt_ids"], ids["continuation_ids"]
        positions = max(len(prefix) + len(labels), len(prefix) + greedy)
        # Recurrent, ALiBi and relative-bias models may have no position
        # table. Bound the work without declaring a model context length.
        if context is None and positions > 4096:
            raise ValueError(
                "ALiBi, relative-bias and recurrent reference probes are bounded to 4096 tokens"
            )
        if context is not None and positions > context:
            raise ValueError("fixed quality probe exceeds the source context; refusing truncation")
        total_positions += len(labels)
        if total_positions > 4096:
            raise ValueError("quality probe set exceeds 4096 fixed-label positions")
        samples.append({"id": name, **ids, "greedy_tokens": greedy, **text})
    return samples


def _validate_neo_buffers(model: Any, entries: list[tuple[Path, str]]) -> set[str]:
    """Verify legacy nonpersistent GPT-Neo masks against the loaded source model."""
    if not entries:
        return set()
    import numpy as np
    from safetensors import safe_open

    if getattr(model.config, "model_type", None) != "gpt_neo":
        raise ValueError("GPT-Neo mask outside a GPT-Neo checkpoint")
    buffers = dict(model.named_buffers())
    verified = set()
    for shard, name in entries:
        expected = buffers.get(name)
        if expected is None or name in verified:
            raise ValueError(f"missing or repeated HF attention buffer: {name}")
        with safe_open(shard, framework="numpy") as handle:
            value = handle.get_tensor(name)
            if not np.array_equal(value, expected.detach().cpu().numpy()):
                raise ValueError(f"HF attention buffer differs from source: {name}")
        verified.add(name)
    return verified


def _checked_ssd_greedy(model: Any, prefix: list[int], count: int, vocab: int) -> list[int] | None:
    """Check cached HF Mamba-2 proposals against a complete uncached causal pass.

    HF 4.57.3 torch_forward pads each uncached pass to the SSD chunk size.
    Repeating that work for every prefix is especially costly on a CPU.
    Only use this schedule inside one chunk. Revert to separate prefixes on
    disagreement, close decisions, or models without the required cache API.
    The teacher-forced quality measurements always use the original forward.
    """
    import inspect

    import torch

    length = len(prefix) + count - 1
    if (
        count < 3
        or length > getattr(model.config, "chunk_size", 0)
        or length * vocab * 4 > 64 * 1024**2
        or vocab < 2
        or not {"cache_params", "cache_position"}
        <= set(inspect.signature(model.forward).parameters)
    ):
        return None
    generated: list[int] = []
    cached = torch.empty((count, vocab), dtype=torch.float32)
    cache = None
    for step in range(count):
        if step == 0:
            result = model(torch.tensor([prefix]), use_cache=True)
        else:
            result = model(
                torch.tensor([[generated[-1]]]),
                use_cache=True,
                cache_params=cache,
                cache_position=torch.tensor([len(prefix) + step - 1]),
            )
        cache = getattr(result, "cache_params", None)
        if cache is None:
            return None
        row = result.logits[0, -1]
        if row.shape != (vocab,) or not torch.isfinite(row).all():
            raise ValueError("invalid cached HF Mamba-2 logits")
        cached[step].copy_(row)
        generated.append(int(row.argmax()))
        del result, row
    del cache
    history = torch.tensor([prefix + generated[:-1]])
    replay = model(history, use_cache=False).logits[0, len(prefix) - 1 :]
    if replay.shape != cached.shape or not torch.isfinite(replay).all():
        raise ValueError("invalid uncached HF Mamba-2 replay")
    if replay.argmax(dim=1).tolist() != generated:
        return None
    # Require the margin to dominate the measured cache error at every
    # position. This is a fallback trigger, never an admission tolerance.
    for actual, expected in zip(cached, replay):
        top = expected.topk(2).values
        error = float((expected - actual).abs().max())
        if float(top[0] - top[1]) <= max(1e-4, 8 * error):
            return None
    return generated


def _hf(job: dict[str, Any], work: Path) -> dict[str, Any]:
    import numpy as np
    import torch
    from transformers import AutoConfig, AutoTokenizer

    from aether.evaluation.admission_sources import inspect_source, select_oracle

    torch.set_num_threads(1)
    source = job["source"]
    config = AutoConfig.from_pretrained(source, local_files_only=True, trust_remote_code=False)
    if getattr(config, "quantization_config", None) is not None:
        raise ValueError("a pre-quantized source is not the original FP32 quality oracle")
    names, verified, legacy_masks = inspect_source(source, config)
    task, factory = select_oracle(config, names)
    options = {"use_mamba_kernels": False} if config.model_type == "jamba" else {}
    loaded: object = factory.from_pretrained(
        source,
        local_files_only=True,
        trust_remote_code=False,
        use_safetensors=True,
        torch_dtype=torch.float32,
        attn_implementation="eager",
        output_loading_info=True,
        **options,
    )
    if not isinstance(loaded, tuple) or len(loaded) != 2:
        raise ValueError("HF loader did not return model and loading evidence")
    model, loading = loaded
    verified.update(_validate_neo_buffers(model, legacy_masks))
    if verified and isinstance(loading, dict) and isinstance(loading.get("unexpected_keys"), list):
        loading = dict(loading)
        loading["unexpected_keys"] = [
            key for key in loading["unexpected_keys"] if key not in verified
        ]
    if not isinstance(loading, dict) or any(
        loading.get(key)
        for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")
    ):
        raise ValueError(f"original HF checkpoint did not load completely: {loading}")
    model.eval()
    if any(parameter.dtype != torch.float32 for parameter in model.parameters()):
        raise ValueError("HF reference did not materialize all parameters as FP32")
    # AutoTokenizer's dynamic factory has no typed signature in Transformers
    # 4.57.3. Keep that third-party API boundary explicit without suppressions.
    tokenizer_factory: Callable[..., Any] = AutoTokenizer.from_pretrained
    tokenizer = tokenizer_factory(source, local_files_only=True, trust_remote_code=False)
    config = model.config
    raw_context = getattr(config, "max_position_embeddings", None)
    if raw_context is None and config.model_type == "mpt":
        raw_context = config.max_seq_len
    context = int(raw_context or 0) if raw_context is not None else None
    if context is None and config.model_type not in {"mamba", "mamba2", "bloom", "t5"}:
        raise ValueError("HF quality reference requires an explicit source context bound")
    if context is not None and context <= 0:
        raise ValueError("HF quality reference requires an explicit source context bound")
    vocab = int(config.vocab_size)
    greedy = 0 if task == "encoder" else job["greedy_tokens"]
    samples = tokenize_samples(job["probes"], tokenizer, vocab, context, greedy)
    result: dict[str, Any] = {"samples": samples, "tokens": {}, "arrays": {}}
    checked_replays = []
    has_pooler = False
    with torch.inference_mode():
        for index, sample in enumerate(samples):
            prefix, labels = sample["prompt_ids"], sample["continuation_ids"]
            if task == "encoder":
                ids = torch.tensor([prefix + labels], dtype=torch.long)
                backbone = model.base_model(ids, return_dict=True)
                rows = backbone.last_hidden_state[0].float().numpy()
                if rows.shape != (ids.shape[1], config.hidden_size) or not np.isfinite(rows).all():
                    raise ValueError("HF reference produced invalid encoder hidden states")
                pooler = getattr(backbone, "pooler_output", None)
                if pooler is not None:
                    pooled = pooler.float().numpy()
                    if pooled.shape != (1, config.hidden_size) or not np.isfinite(pooled).all():
                        raise ValueError("HF reference produced an invalid pooled representation")
                    rows = np.concatenate((rows, pooled))
                    has_pooler = True
                del backbone, pooler
            else:

                def forward(history: list[int]) -> Any:
                    if task == "seq2seq":
                        return model(
                            torch.tensor([prefix]),
                            decoder_input_ids=torch.tensor([history]),
                            use_cache=False,
                        ).logits[0]
                    return model(torch.tensor([history]), use_cache=False).logits[0]

                start = [config.decoder_start_token_id] if task == "seq2seq" else prefix
                # Keep just the labeled rows alive across autoregressive calls.
                # A slice alone pins every prompt position of the vocabulary.
                rows = forward(start + labels[:-1])[len(start) - 1 :].float().numpy().copy()
                if rows.shape != (len(labels), vocab) or not np.isfinite(rows).all():
                    raise ValueError("HF reference produced invalid fixed-label logits")
                tokens = None
                if config.model_type == "mamba2":
                    tokens = _checked_ssd_greedy(model, start, sample["greedy_tokens"], vocab)
                if tokens is None:
                    generated = list(start)
                    for _ in range(sample["greedy_tokens"]):
                        logits = forward(generated)[-1]
                        if logits.shape != (vocab,) or not torch.isfinite(logits).all():
                            raise ValueError("HF reference produced invalid greedy logits")
                        generated.append(int(logits.argmax()))
                        del logits
                    tokens = generated[len(start) :]
                else:
                    checked_replays.append(sample["id"])
                result["tokens"][sample["id"]] = tokens
            path = work / f"reference-{index}.npy"
            np.save(path, rows, allow_pickle=False)
            result["arrays"][sample["id"]] = compute_file_hash(path)
            del rows
    result["reference"] = {
        "kind": "huggingface",
        "dtype": "float32",
        "task": task,
        "model_class": type(model).__name__,
        "verified_buffers": sorted(verified),
        "method": (
            "original source; FP32 backbone; all hidden states and trained pooler where present"
            if task == "encoder"
            else "original source; FP32 cached greedy with uncached causal replay or full-prefix fallback; fixed-label NLL"
            if checked_replays
            else "original source; FP32 forward; full-prefix greedy; fixed-label NLL"
        ),
        "checked_causal_replays": checked_replays,
        "versions": {key: importlib.metadata.version(key) for key in ("torch", "transformers")},
        "evidence_sha256": canonical_hash(result),
    }
    if task == "encoder":
        result["reference"]["pooler"] = has_pooler
    return result


def _hidden_errors(source: Any, candidate: Any) -> dict[str, Any]:
    """Compare the entire sequence, including low-magnitude components."""
    import numpy as np

    from aether.core.quality_gate import HIDDEN_ATOL, HIDDEN_RTOL

    if source.ndim != 2 or source.shape != candidate.shape or source.dtype != candidate.dtype:
        raise ValueError("hidden state precision or shape mismatch")
    ref, observed = source.astype(np.float64), candidate.astype(np.float64)
    if not np.isfinite(ref).all() or not np.isfinite(observed).all():
        raise ValueError("nonfinite encoder state")
    delta = np.abs(ref - observed)
    norm = np.linalg.norm(ref, axis=1) * np.linalg.norm(observed, axis=1)
    cosine = np.divide(
        (ref * observed).sum(axis=1),
        norm,
        out=(ref == observed).all(axis=1).astype(np.float64),
        where=norm > 0,
    )
    return {
        "positions": source.shape[0],
        "width": source.shape[1],
        "max_abs": float(delta.max()),
        "mae": float(delta.mean()),
        "max_scaled": float((delta / (HIDDEN_ATOL + HIDDEN_RTOL * np.abs(ref))).max()),
        "min_cosine": float(np.clip(cosine.min(), -1, 1)),
    }


def _greedy(engine: Any, task: str, prefix: list[int], count: int, vocab: int) -> list[int]:
    import numpy as np

    if task == "seq2seq":
        result = engine.generate(np.asarray(prefix), max_tokens=count, temperature=0.0)
        if len(result) != count or not all(0 <= token < vocab for token in result):
            raise ValueError("candidate produced invalid seq2seq tokens")
        return list(map(int, result))
    generated = []
    pending, cache = prefix, None
    for _ in range(count):
        if hasattr(engine, "forward_step"):
            logits, cache = engine.forward_step(pending, cache)
        else:
            rows, cache = engine.forward(np.asarray(pending, dtype=np.int64), cache)
            logits = rows[-1]
        values = np.asarray(logits)
        if values.shape != (vocab,) or not np.isfinite(values).all():
            raise ValueError("candidate produced invalid greedy logits")
        pending = [int(values.argmax())]
        generated.extend(pending)
    return generated


def _candidate(job: dict[str, Any], work: Path) -> dict[str, Any]:
    from dataclasses import asdict

    import numpy as np

    from aether.core.aeg_format import AEGPackage
    from aether.core.quality_gate import NumericalQualityError, artifact_binding
    from aether.evaluation.quality_validator import QualityValidator, _log_probs
    from aether.runtime.aeg_loader import load_engine_from_package

    package = AEGPackage(job["artifact"]).load()
    binding = artifact_binding(package)
    if binding != job["artifact_binding"]:
        raise NumericalQualityError(
            "numerical quality worker candidate binding disagrees with parent"
        )
    # Candidate execution is deliberately diagnostic until its own evidence is
    # complete. This flag never authorizes a public deployment or a rejection.
    engine: Any = load_engine_from_package(package, allow_uncertified=True)
    if job["executor"] == "torch_cpu":
        import torch

        from aether.runtime.cpu_engine import CPUExecutionEngine
        from aether.runtime.encoder_engine import EncoderExecutionEngine
        from aether.runtime.hybrid_engine import HybridExecutionEngine
        from aether.runtime.mamba2_engine import Mamba2ExecutionEngine
        from aether.runtime.mamba_engine import MambaExecutionEngine
        from aether.runtime.rwkv_engine import RWKVExecutionEngine
        from aether.runtime.seq2seq_engine import Seq2SeqExecutionEngine
        from aether.runtime.torch_engine import TorchAEGEngine, TorchHybridAEGEngine
        from aether.runtime.torch_state_engine import (
            TorchMamba2AEGEngine,
            TorchMambaAEGEngine,
            TorchRWKVAEGEngine,
        )
        from aether.runtime.torch_transformer_engine import (
            TorchEncoderAEGEngine,
            TorchSeq2SeqAEGEngine,
        )

        torch.set_num_threads(1)
        adapters: dict[type, Any] = {
            CPUExecutionEngine: TorchAEGEngine,
            MambaExecutionEngine: TorchMambaAEGEngine,
            Mamba2ExecutionEngine: TorchMamba2AEGEngine,
            EncoderExecutionEngine: TorchEncoderAEGEngine,
            Seq2SeqExecutionEngine: TorchSeq2SeqAEGEngine,
            RWKVExecutionEngine: TorchRWKVAEGEngine,
            HybridExecutionEngine: TorchHybridAEGEngine,
        }
        if type(engine) not in adapters:
            raise ValueError("HF admission requires a matching portable Torch executor")
        engine = adapters[type(engine)](engine, "cpu")
    elif job["executor"] != "cpu":
        raise ValueError("unknown quality executor")
    reference = json.loads((work / "hf-result.json").read_text(encoding="utf-8"))
    validator = QualityValidator(max_perplexity_delta=job["max_perplexity_delta"])
    measurements = {}
    from aether.backends.native_cpu_backend import PackagedTokenizer

    tokenizer = PackagedTokenizer(package.root / "tokenizer" / "tokenizer.json")
    for index, sample in enumerate(reference["samples"]):
        prefix, labels = sample["prompt_ids"], sample["continuation_ids"]
        if sample["prompt"] is not None:
            for key in ("prompt", "continuation"):
                encoded = tokenizer(sample[key], add_special_tokens=False)["input_ids"][0].tolist()
                if encoded != sample[key + "_ids"]:
                    raise ValueError(
                        "AEG tokenizer disagrees with the original reference tokenizer"
                    )
        path = work / f"reference-{index}.npy"
        if compute_file_hash(path) != reference["arrays"][sample["id"]]:
            raise ValueError("reference logit evidence changed before comparison")
        original = np.load(path, allow_pickle=False)
        task = reference["reference"]["task"]
        if task == "encoder":
            inputs = prefix + labels
            hidden = np.asarray(engine.encode(inputs))
            if hidden.shape != (1, len(inputs), original.shape[1]) or not np.isfinite(hidden).all():
                raise ValueError("candidate produced invalid encoder hidden states")
            has_pooler = reference["reference"]["pooler"]
            if original.shape[0] != len(inputs) + int(has_pooler):
                raise ValueError("invalid reference encoder row count")
            evidence = {"hidden_states": _hidden_errors(original[: len(inputs)], hidden[0])}
            if has_pooler:
                evidence["pooled"] = _hidden_errors(
                    original[-1:], np.asarray(engine.pooled(inputs))
                )
            measurements[sample["id"]] = evidence
            continue
        if task == "seq2seq":
            decoder = [0] + labels[:-1]
            if job["executor"] == "torch_cpu":
                with torch.inference_mode():
                    encoded = engine._encode(torch.tensor(prefix))
                    actual = engine._decode(torch.tensor(decoder), encoded).float().cpu().numpy()
            else:
                actual = engine.decode(np.asarray(decoder), engine.encode(np.asarray(prefix)))
        elif task == "causal":
            rows, _ = engine.forward(np.asarray(prefix + labels[:-1], dtype=np.int64))
            actual = np.asarray(rows)[len(prefix) - 1 :].copy()
            del rows, _
        else:
            raise ValueError("unknown HF reference task")
        if actual.shape != original.shape or not np.isfinite(actual).all():
            raise ValueError("candidate fixed-label logits disagree in shape or are nonfinite")
        generated = _greedy(engine, task, prefix, sample["greedy_tokens"], original.shape[-1])
        positions = np.arange(len(labels))
        original_nll = -_log_probs(original.astype(np.float64))[positions, labels]
        actual_nll = -_log_probs(actual.astype(np.float64))[positions, labels]
        measurements[sample["id"]] = {
            "logits": asdict(validator.validate_logits(original, actual)),
            "tokens": asdict(
                validator.validate_greedy_agreement(reference["tokens"][sample["id"]], generated)
            ),
            "perplexity": asdict(validator.validate_perplexity(original_nll, actual_nll)),
        }
    package.verify_integrity()
    if artifact_binding(package) != binding:
        raise NumericalQualityError(
            "numerical quality worker candidate binding changed during execution"
        )
    return {"measurements": measurements, "artifact": binding}


def main() -> int:
    """Publish identity before framework imports, then one concrete worker result."""
    import psutil

    work = Path(sys.argv[1])
    name = sys.argv[2]
    process = psutil.Process()
    identity = {"pid": os.getpid(), "create_time": process.create_time()}
    write_json(work / "identity.json", identity)
    # Wait until the parent has proved this PID belongs to its child tree. This
    # also handles the Windows venv launcher, whose PID is not the Python worker.
    import time

    deadline = time.monotonic() + 30
    while not (work / "ack.json").is_file():
        if time.monotonic() >= deadline:
            raise TimeoutError("quality parent did not acknowledge owned worker identity")
        time.sleep(0.01)
    job = json.loads((work / "job.json").read_text(encoding="utf-8"))
    try:
        result = _hf(job, work) if name == "hf" else _candidate(job, work)
        result.update(status="ok", identity=identity)
        write_json(work / f"{name}-result.json", result)
    except Exception as exc:
        traceback.print_exc()
        write_json(
            work / f"{name}-result.json",
            {"status": "failed", "reason": f"{type(exc).__name__}: {exc}", "identity": identity},
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
