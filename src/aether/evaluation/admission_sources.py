"""Select an original, local HF oracle without treating task heads as decoders."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from pathlib import Path

_ENCODERS = {"bert", "roberta", "albert", "deberta", "deberta-v2", "electra"}
_NEOX = re.compile(r"gpt_neox\.layers\.(0|[1-9]\d*)\.attention\.(bias|masked_bias)")
_POSITION = re.compile(r"(?:(bert|roberta|albert|deberta|electra)\.)?embeddings\.position_ids")


def _known_buffer(config: Any, name: str, handle: Any) -> bool:
    """Validate historical, nonpersistent tensors from their defining equations.

    Transformers 4.57 no longer registers GPT-NeoX's triangular mask. Verify
    the original bytes in small row blocks without allocating a second mask.
    """
    import numpy as np

    family = config.model_type
    neo = _NEOX.fullmatch(name)
    position = _POSITION.fullmatch(name)
    if not neo and not position:
        return False
    data = handle.get_slice(name)
    dtype, shape = data.get_dtype(), data.get_shape()
    size = getattr(config, "max_position_embeddings", None)
    if type(size) is not int or size <= 0:
        raise ValueError(f"missing position table bound for {name}")
    if neo:
        if family != "gpt_neox" or int(neo[1]) >= config.num_hidden_layers:
            raise ValueError(f"unexpected GPT-NeoX attention buffer: {name}")
        if neo[2] == "masked_bias":
            # The original -1e9 scalar overflows to -inf when the legacy
            # checkpoint is saved in FP16 (including Pythia-70M). This is
            # never an exception for parameters or for arbitrary infinities.
            sentinel = {"F32": -1e9, "F16": -np.inf}
            if (
                dtype not in sentinel
                or shape != []
                or handle.get_tensor(name).item() != sentinel[dtype]
            ):
                raise ValueError(f"invalid GPT-NeoX mask sentinel: {name}")
        else:
            if dtype not in {"BOOL", "U8"} or shape != [1, 1, size, size]:
                raise ValueError(f"invalid GPT-NeoX causal mask layout: {name}")
            columns = np.arange(size)
            for start in range(0, size, 64):
                stop = min(start + 64, size)
                if not np.array_equal(
                    data[0, 0, start:stop, :], columns <= columns[start:stop, None]
                ):
                    raise ValueError(f"GPT-NeoX causal mask differs from source: {name}")
    elif position and (
        family not in _ENCODERS
        or position[1] not in (None, family.removesuffix("-v2"))
        or dtype != "I64"
        or shape != [1, size]
        or not np.array_equal(handle.get_tensor(name), np.arange(size)[None, :])
    ):
        raise ValueError(f"invalid encoder position buffer: {name}")
    return True


def inspect_source(source: Path, config: Any) -> tuple[set[str], set[str], list[tuple[Path, str]]]:
    """Check all storage dtypes before HF can silently cast trainable weights."""
    from pathlib import Path

    from safetensors import safe_open

    from aether.compiler.stage1_ingestion.safetensors_loader import SafeTensorsLoader

    names: set[str] = set()
    verified: set[str] = set()
    legacy = []
    for shard in SafeTensorsLoader(source).discover_files():
        with safe_open(shard, framework="numpy") as handle:
            for name in sorted(handle.keys()):
                if name in names:
                    raise ValueError(f"repeated HF checkpoint tensor: {name}")
                names.add(name)
                dtype = handle.get_slice(name).get_dtype()
                if _known_buffer(config, name, handle):
                    verified.add(name)
                elif (
                    re.fullmatch(r"transformer\.h\.\d+\.attn\.attention\.bias", name)
                    and dtype in {"BOOL", "U8"}
                ) or (
                    re.fullmatch(r"transformer\.h\.\d+\.attn\.attention\.masked_bias", name)
                    and dtype == "F32"
                ):
                    legacy.append((Path(shard), name))
                elif dtype not in {"F32", "F16", "BF16"}:
                    raise ValueError(
                        f"HF quality reference requires floating source weights: {name}"
                    )
    return names, verified, legacy


def select_oracle(config: Any, names: set[str]) -> tuple[str, Any]:
    """Load the complete checkpoint, then evaluate the exported backbone.

    Select by the tensors actually present. For example, some BERT checkpoints
    declare BertForMaskedLM yet contain both pretraining heads. Never discard
    unexpected keys or accept a randomly initialized task head.
    """
    import transformers as hf

    family = config.model_type
    if family in {"deberta", "deberta-v2"} and config.relative_attention:
        raise ValueError("relative attention is outside the compiled DeBERTa encoder contract")
    if family == "t5":
        if config.decoder_start_token_id != 0:
            raise ValueError("the compiled T5 decoder requires decoder_start_token_id=0")
        return "seq2seq", hf.AutoModelForSeq2SeqLM
    if family in _ENCODERS:
        if getattr(config, "is_decoder", False) or getattr(config, "add_cross_attention", False):
            raise ValueError("decoder or cross-attention weights cannot certify a bare encoder")
        if any(
            name.startswith(
                ("cls.seq_relationship.", "sop_classifier.", "discriminator_predictions.")
            )
            for name in names
        ):
            return "encoder", hf.AutoModelForPreTraining
        if any(
            name.startswith(
                ("cls.predictions.", "lm_head.", "predictions.", "generator_predictions.")
            )
            for name in names
        ):
            return "encoder", hf.AutoModelForMaskedLM
        return "encoder", hf.AutoModel
    return "causal", hf.AutoModelForCausalLM
