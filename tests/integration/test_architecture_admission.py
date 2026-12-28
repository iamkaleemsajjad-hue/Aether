"""Mandatory admission with real HF implementations and small, local checkpoints.

Run the worker bodies in process to isolate the model contract. Subprocess
ownership, RAM guards and timeout handling have independent regression tests.
"""

from __future__ import annotations

import json
import sys

import pytest

from aether import Compiler, CompilerConfig
from aether.core.quality_gate import NumericalQualityError, read_gate, validate_report
from aether.runtime.aeg_loader import load_engine_from_path

pytestmark = pytest.mark.integration


def checkpoint(path, family):
    """Build the original HF task class and any historical index buffers."""
    torch = pytest.importorskip("torch")
    hf = pytest.importorskip("transformers")
    tensors = pytest.importorskip("safetensors.torch")
    from tokenizers import Tokenizer, models

    options = {
        "hidden_size": 32,
        "intermediate_size": 48,
        "num_attention_heads": 4,
        "num_hidden_layers": 2,
        "max_position_embeddings": 64,
        "vocab_size": 128,
    }
    if family == "T5":
        options = {
            "vocab_size": 128,
            "d_model": 32,
            "d_ff": 48,
            "d_kv": 8,
            "num_heads": 4,
            "num_layers": 2,
            "decoder_start_token_id": 0,
            "feed_forward_proj": "gated-gelu",
            "tie_word_embeddings": False,
        }
    elif family == "Bloom":
        options = {"vocab_size": 128, "hidden_size": 32, "n_head": 4, "n_layer": 2}
    elif family in {"Albert", "Electra"}:
        options["embedding_size"] = 12
    elif family == "DebertaV2":
        options.update(relative_attention=False, type_vocab_size=0)
    config = getattr(hf, family + "Config")(**options)
    model_class = {
        "Bert": hf.BertForPreTraining,
        "Roberta": hf.RobertaForMaskedLM,
        "Albert": hf.AlbertForMaskedLM,
        "Electra": hf.ElectraForPreTraining,
        "DebertaV2": hf.DebertaV2Model,
        "T5": hf.T5ForConditionalGeneration,
        "GPTNeoX": hf.GPTNeoXForCausalLM,
        "Bloom": hf.BloomForCausalLM,
    }[family]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(32)
        model_class(config).eval().save_pretrained(path, safe_serialization=True)
    tokenizer = Tokenizer(models.BPE(vocab={chr(i): i for i in range(128)}, merges=[]))
    hf.PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(path)
    if family in {"Roberta", "GPTNeoX"}:
        file = path / "model.safetensors"
        state = tensors.load_file(file)
        if family == "Roberta":
            state["roberta.embeddings.position_ids"] = torch.arange(64)[None]
        else:
            for i in range(2):
                state[f"gpt_neox.layers.{i}.attention.bias"] = torch.ones(
                    1, 1, 64, 64, dtype=torch.uint8
                ).tril()
        tensors.save_file(state, str(path / "with-buffer.tmp"), metadata={"format": "pt"})
        del state
        (path / "with-buffer.tmp").replace(file)


@pytest.mark.parametrize(
    "family,task",
    [
        ("GPTNeoX", "causal"),
        ("Bloom", "causal"),
        ("Bert", "encoder"),
        ("Roberta", "encoder"),
        ("Albert", "encoder"),
        ("Electra", "encoder"),
        ("DebertaV2", "encoder"),
        ("T5", "seq2seq"),
    ],
)
def test_required_admission_and_strict_reload(tmp_path, monkeypatch, family, task):
    """Validate both backends and reject incomplete or altered evidence."""
    from aether.compiler import numerical_admission
    from aether.core.weight_store import WeightStore
    from aether.evaluation.admission_worker import _candidate, _hf, write_json

    checkpoint(tmp_path / "source", family)
    monkeypatch.setenv("AETHER_TORCH_DTYPE", "float32")
    if sys.platform == "win32":
        import shutil
        from pathlib import Path

        from aether.kernels.native_cpu import NativeCPUKernels

        # A real worker exits before publication. In this in-process test,
        # loading the staged DLL can keep its directory locked across rename.
        # Run the same verified bytes outside the staging tree.
        original_load = NativeCPUKernels.load_library

        def load_copy(kernels, library_path, expected_sha256=None, build_identity=None):
            copy = tmp_path / Path(library_path).name
            if not copy.exists():
                shutil.copyfile(library_path, copy)
            return original_load(kernels, copy, expected_sha256, build_identity)

        monkeypatch.setattr(NativeCPUKernels, "load_library", load_copy)
    calls, writes = [], []
    original_save = WeightStore.save

    def save(store, weights):
        writes.append(len(weights))
        return original_save(store, weights)

    def worker(work, name, job, config, reserve):
        calls.append(name)
        if name == "hf":
            result = _hf(job, work)
            write_json(work / "hf-result.json", result)
            return result
        return _candidate(job, work)

    monkeypatch.setattr(WeightStore, "save", save)
    monkeypatch.setattr(numerical_admission, "run_worker", worker)
    probes = tmp_path / "probes.jsonl"
    probes.write_text(
        json.dumps({"id": "p", "prompt_ids": [8, 9, 11], "continuation_ids": [12, 13]})
    )
    config = CompilerConfig(
        targets=["cpu_generic"],
        precision="FP32",
        skip_download=True,
        cache_dir=str(tmp_path / "cache"),
        quality_dataset=str(probes),
        quality_greedy_tokens=4,
    )
    package = Compiler(config).compile(str(tmp_path / "source"), output_path=tmp_path / "model.aeg")
    assert calls == ["hf", "cpu", "torch_cpu"]
    assert len(writes) == 1
    assert package._weights is None
    report = read_gate(package)
    assert report["reference"]["task"] == task
    assert set(report["measurements"]) == {"cpu", "torch_cpu"}
    assert len(package.weights) == writes[0]
    assert load_engine_from_path(package.root, prepare_native_kernels=False) is not None
    for measurements in report["measurements"].values():
        if task == "encoder":
            assert measurements["p"]["hidden_states"]["positions"] == 5
            assert report["samples"][0]["greedy_tokens"] == 0
            if family == "Bert":
                assert measurements["p"]["pooled"]["positions"] == 1
            else:
                assert "pooled" not in measurements["p"]
        else:
            assert measurements["p"]["tokens"]["matched_tokens"] == 4
    if task == "encoder":
        del report["measurements"]["cpu"]["p"]["hidden_states"]["max_abs"]
        with pytest.raises(NumericalQualityError, match="hidden-state"):
            validate_report(package, report)
    report["reference"]["task"] = "encoder" if task != "encoder" else "causal"
    with pytest.raises(NumericalQualityError, match="reference task"):
        validate_report(package, report)

    if family in {"Bert", "GPTNeoX"}:
        from aether.core.aeg_format import AEGIntegrityError
        from aether.core.weight_store import WEIGHT_BLOB_FILENAME, WEIGHT_INDEX_FILENAME

        # An intervening metadata save must never re-sign different weights.
        filename = WEIGHT_BLOB_FILENAME if family == "Bert" else WEIGHT_INDEX_FILENAME
        package._release_serialized_weights()
        payload = package.root / "weights" / "quantized" / filename
        with payload.open("ab") as stream:
            stream.write(b" ")
        with pytest.raises(AEGIntegrityError, match="serialized weights changed"):
            package.save()
