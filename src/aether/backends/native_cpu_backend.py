"""Framework-free execution backend for packaged AEG artifacts.

The native CPU engine is part of Aether's core runtime contract. It must not
be hidden behind the optional PyTorch backend: a user who installs the base
package and receives a compiled AEG must be able to load that artifact without
importing PyTorch or Transformers.

This module owns its compiled-AEG request handling and never imports the
optional PyTorch backend. The forward pass is always performed by
``CPUExecutionEngine``.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

import numpy as np

from aether.backends.base import Backend, BackendInfo, GenerationRequest, GenerationResult
from aether.backends import batched_generation, prompt_format
from aether.backends.compiled_handle import CompiledAEGHandle
from aether.core.constants import AETHER_VERSION
from aether.core.exceptions import BackendError
from aether.core.hash_utils import compute_file_hash
from aether.runtime.aeg_loader import load_engine_from_path, package_is_runnable
from aether.runtime.session_contract import (
    session_execution_contract,
    shared_cache_contract,
    validate_task_weights,
)
from aether.utils.logging import get_logger


logger = get_logger(__name__)


def _stop_ids(tokenizer: Any) -> Any:
    """Every stop id the checkpoint declares, falling back to the canonical one.

    ``eos_token_ids`` is the merged set from ``generation_config.json`` and the
    tokenizer; a tokenizer predating it still exposes ``eos_token_id``. Passing the
    full set is what lets an instruction-tuned model stop on its turn delimiter
    rather than running to ``max_tokens``.
    """
    ids = getattr(tokenizer, "eos_token_ids", None)
    if ids:
        return tuple(ids)
    return getattr(tokenizer, "eos_token_id", None)


class PackagedTokenizer:
    """Adapter around a serialized Hugging Face ``tokenizer.json``."""

    def __init__(self, tokenizer_path: Path) -> None:
        try:
            from tokenizers import Tokenizer
        except ImportError as exc:  # pragma: no cover - packaging error path
            raise BackendError(
                "The AEG tokenizer requires the 'tokenizers' package; install "
                "aether-runtime with its base dependencies.",
                backend_name="aether_cpu",
            ) from exc
        if not tokenizer_path.is_file():
            raise BackendError(
                f"AEG tokenizer file is missing: {tokenizer_path}",
                backend_name="aether_cpu",
            )
        try:
            self._tokenizer = Tokenizer.from_file(str(tokenizer_path))
            # A serialized fast tokenizer can retain the previous caller's
            # batch settings. __call__ owns padding/truncation per request,
            # just as the original HF tokenizer does.
            self._tokenizer.no_padding()
            self._tokenizer.no_truncation()
        except Exception as exc:  # noqa: BLE001 - normalize untrusted artifact errors
            raise BackendError(
                f"Unable to load packaged tokenizer {tokenizer_path}: {exc}",
                backend_name="aether_cpu",
            ) from exc
        config = self._read_json(tokenizer_path.with_name("tokenizer_config.json"))
        special = self._read_json(tokenizer_path.with_name("special_tokens_map.json"))
        config = self._restore_added_tokens(config, special)
        self.eos_token_id = self._special_id(config.get("eos_token"), special.get("eos_token"))
        self.pad_token_id = self._special_id(config.get("pad_token"), special.get("pad_token"))
        self.bos_token_id = self._special_id(config.get("bos_token"), special.get("bos_token"))
        self.chat_template = config.get("chat_template")
        self.eos_token_ids = self._stop_token_ids(tokenizer_path, config, special)
        self.bos_token = self._special_text(config.get("bos_token"), special.get("bos_token"))
        self.eos_token = self._special_text(config.get("eos_token"), special.get("eos_token"))
        self.pad_token = self._special_text(config.get("pad_token"), special.get("pad_token"))
        self.unk_token = self._special_text(config.get("unk_token"), special.get("unk_token"))

    def _restore_added_tokens(
        self, config: dict[str, Any], special: dict[str, Any],
    ) -> dict[str, Any]:
        """Restore the source's token matching and special-token semantics.

        Follow Transformers 4.57.3's PreTrainedTokenizerBase._from_pretrained
        and PreTrainedTokenizerFast.__init__: declared AddedTokens precede
        missing canonical markers. A serialized token ID cannot be renumbered.
        https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/tokenization_utils_fast.py
        """
        from tokenizers import AddedToken

        roles = (
            "bos_token", "eos_token", "unk_token", "sep_token", "pad_token",
            "cls_token", "mask_token", "additional_special_tokens",
        )
        effective = dict(config)
        decoder = config.get("added_tokens_decoder", {})
        def token(value: Any, *, is_special: bool | None = None) -> AddedToken:
            if isinstance(value, str):
                return AddedToken(value, special=bool(is_special))
            if not isinstance(value, dict) or not isinstance(value.get("content"), str):
                raise ValueError("declared token must have string content")
            options = {key: value[key] for key in (
                "single_word", "lstrip", "rstrip", "normalized", "special",
            ) if key in value}
            if is_special is not None:
                options["special"] = is_special
            return AddedToken(value["content"], **options)

        try:
            if "added_tokens_decoder" not in config:
                for role in roles:
                    if role not in special:
                        continue
                    if role == "additional_special_tokens":
                        configured = config.get(role) or []
                        if not isinstance(configured, list):
                            raise ValueError("additional_special_tokens must be a list")
                        combined = list(configured)
                        values = special[role] or []
                        if not isinstance(values, list):
                            raise ValueError("additional_special_tokens must be a list")
                        combined.extend(value for value in values if value not in combined)
                        effective[role] = combined
                    else:
                        effective[role] = special[role]
            if not isinstance(decoder, dict):
                raise ValueError("added_tokens_decoder must be an object")
            declared = [(int(index), token(descriptor)) for index, descriptor in
                        sorted(decoder.items(), key=lambda item: int(item[0]))]
            if declared:
                self._tokenizer.add_tokens([added for _, added in declared])
            for index, added in declared:
                if self._tokenizer.token_to_id(added.content) != index:
                    raise ValueError(f"declared token {added.content!r} does not match ID {index}")
            registered = {
                added.content for added in self._tokenizer.get_added_tokens_decoder().values()
            }
            pending = []
            for role in roles:
                value = effective.get(role)
                if value is None:
                    continue
                values = value if role == "additional_special_tokens" else [value]
                if not isinstance(values, list):
                    raise ValueError("additional_special_tokens must be a list")
                for value in values:
                    added = token(value, is_special=True)
                    if added.content not in registered:
                        pending.append(added)
                        registered.add(added.content)
            if pending:
                self._tokenizer.add_tokens(pending)
        except (TypeError, ValueError) as exc:
            raise BackendError(
                f"Invalid packaged AddedToken declarations: {exc}", backend_name="aether_cpu",
            ) from exc
        return effective

    @staticmethod
    def _special_text(*values: Any) -> str | None:
        """The *string* form of a special token, however the config spells it.

        ``tokenizer_config.json`` stores a special token either as a bare string or as
        an ``AddedToken`` object.  Chat templates reference these by name — Llama's
        opens with ``{{ bos_token }}`` — so the string is needed, not just the id.
        """
        for value in values:
            if isinstance(value, str) and value:
                return value
            if isinstance(value, dict):
                content = value.get("content")
                if isinstance(content, str) and content:
                    return content
        return None

    def apply_chat_template(
        self,
        messages: "list[dict[str, Any]]",
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        chat_template: str | None = None,
        **extra: Any,
    ) -> str:
        """Render a chat template over ``messages``.

        The template is the checkpoint's own by default — it is copied out of
        ``tokenizer_config.json`` at compile time — and ``chat_template`` overrides it
        for a checkpoint that packages none.  Before this existed the artifact carried
        the template as data with nothing able to render it, so every instruction-tuned
        model in every family received an untemplated prompt and continued it instead of
        answering.

        Rendered with Jinja2 under the same options Transformers uses, and given the
        same globals real templates depend on (``raise_exception`` for validation
        branches, ``strftime_now`` for date-aware system prompts, ``tojson`` for tool
        schemas), so a template that works in Transformers works here byte for byte.
        One renderer therefore serves Qwen's ChatML, Llama's header format, Gemma's turn
        markers, Mistral's ``[INST]`` and any format a future checkpoint ships.

        Raises:
            BackendError: When no template is available, or when Jinja2 is absent. The
                caller then falls back to a neutral role-delimited transcript rather
                than silently sending an unmarked prompt.
        """
        template = chat_template or self.chat_template
        if not template:
            raise BackendError(
                "this artifact packages no chat template",
                backend_name="aether_cpu",
            )
        if tokenize:
            raise BackendError(
                "PackagedTokenizer.apply_chat_template renders text only; tokenize "
                "the result with the tokenizer itself",
                backend_name="aether_cpu",
            )
        try:
            from jinja2.sandbox import ImmutableSandboxedEnvironment
        except ImportError as exc:
            raise BackendError(
                "rendering a packaged chat template requires Jinja2. Install it "
                "(pip install jinja2) so instruction-tuned artifacts receive the "
                "prompt format they were trained on.",
                backend_name="aether_cpu",
            ) from exc

        def raise_exception(message: str) -> None:
            raise BackendError(
                f"chat template rejected these messages: {message}",
                backend_name="aether_cpu",
            )

        def strftime_now(fmt: str) -> str:
            import datetime

            return datetime.datetime.now().strftime(fmt)

        # Sandboxed because the template is data from an untrusted artifact, and
        # immutable so a template cannot mutate the caller's message list. Undefined
        # names stay *falsy rather than fatal*, which is what Transformers does and
        # what real templates require: nearly every one opens with a
        # ``{%- if tools %}`` branch that is meant to be skipped when no tools were
        # passed, and a strict environment would turn that into a render failure.
        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True
        )
        environment.globals["raise_exception"] = raise_exception
        environment.globals["strftime_now"] = strftime_now
        environment.filters.setdefault("tojson", json.dumps)
        try:
            compiled = environment.from_string(template)
            return compiled.render(
                messages=messages,
                add_generation_prompt=add_generation_prompt,
                bos_token=self.bos_token or "",
                eos_token=self.eos_token or "",
                pad_token=self.pad_token or "",
                unk_token=self.unk_token or "",
                **extra,
            )
        except BackendError:
            raise
        except Exception as exc:  # noqa: BLE001 - a template is untrusted artifact data
            raise BackendError(
                f"packaged chat template failed to render: {exc}",
                backend_name="aether_cpu",
            ) from exc

    def _stop_token_ids(
        self, tokenizer_path: Path, config: dict[str, Any], special: dict[str, Any]
    ) -> tuple[int, ...]:
        """Every token id that should end generation, not just the canonical one.

        Instruction-tuned models routinely stop on a turn delimiter that is *not*
        the tokenizer's ``eos_token``.  Phi-3.5-mini is the clear case: its
        ``tokenizer_config.eos_token`` is ``<|endoftext|>``, but a chat turn ends
        with ``<|end|>``, and its ``generation_config.eos_token_id`` lists both.
        Honouring only the tokenizer's single id means never stopping — generation
        runs to ``max_tokens`` and the tail degenerates, which looks like a model
        quality problem and is not one.

        Sources are merged, in order of authority:

        1. ``generation_config.json`` — where the checkpoint states its real stop
           ids, as a scalar or a list.
        2. the tokenizer's own ``eos_token``.
        3. ``special_tokens_map.json``'s ``eos_token``.

        Duplicates are dropped and order is preserved so the first entry stays the
        canonical id for callers that want a single value.
        """
        collected: list[int] = []

        def add(value: Any) -> None:
            if isinstance(value, bool) or not isinstance(value, int):
                return
            if value >= 0 and value not in collected:
                collected.append(int(value))

        generation = self._read_json(tokenizer_path.with_name("generation_config.json"))
        declared = generation.get("eos_token_id")
        if isinstance(declared, (list, tuple)):
            for item in declared:
                add(item)
        else:
            add(declared)
        add(self.eos_token_id)
        add(self._special_id(special.get("eos_token"), config.get("eos_token")))
        return tuple(collected)

    @staticmethod
    def _read_json(path: Path) -> dict[str, Any]:
        if not path.is_file():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return {}
        return value if isinstance(value, dict) else {}

    def _special_id(self, *values: Any) -> int | None:
        for value in values:
            token = value
            if isinstance(value, dict):
                token = value.get("content") or value.get("token")
            if not isinstance(token, str):
                continue
            token_id = self._tokenizer.token_to_id(token)
            if token_id is not None:
                return int(token_id)
        return None

    def __len__(self) -> int:
        """Return the serialized tokenizer vocabulary size.

        ``len(tokenizer)`` is the common Hugging Face/tokenizers contract and
        is also the identity input used by the grammar compiler's tokenizer
        fingerprint.  Keeping this on the adapter ensures a grammar compiled
        before process restart is verified against the exact packaged
        vocabulary rather than being accepted on vocabulary size alone.
        """
        return int(self._tokenizer.get_vocab_size())

    def get_vocab_size(self, *, with_added_tokens: bool = True) -> int:
        """Expose the tokenizers vocabulary-size API used by runtime passes."""
        return int(self._tokenizer.get_vocab_size(with_added_tokens=with_added_tokens))

    def __call__(
        self,
        text: str | list[str],
        *,
        return_tensors: str = "np",
        padding: bool = False,
        truncation: bool = False,
        max_length: int | None = None,
        add_special_tokens: bool = True,
        **_: Any,
    ) -> dict[str, np.ndarray]:
        """Encode text, honouring ``add_special_tokens``.

        The flag is load-bearing rather than cosmetic: a rendered chat template already
        contains the checkpoint's opening token, so adding another produces a doubled
        BOS.  That shifts every position by one relative to training and its only
        symptom is a worse answer, so the caller has to be able to turn it off.
        """
        if return_tensors not in {"np", "numpy"}:
            raise ValueError("PackagedTokenizer supports return_tensors='np' only")
        texts = text if isinstance(text, list) else [text]
        encodings = [
            self._tokenizer.encode(value, add_special_tokens=bool(add_special_tokens))
            for value in texts
        ]
        ids = [encoding.ids for encoding in encodings]
        if truncation and max_length is not None:
            ids = [row[:max_length] for row in ids]
        lengths = [len(row) for row in ids]
        if padding or len(ids) > 1:
            width = max((len(row) for row in ids), default=0)
            if self.pad_token_id is None:
                raise ValueError("batched packaged-tokenizer input requires a pad token")
            ids = [row + [self.pad_token_id] * (width - len(row)) for row in ids]
        if not ids:
            ids = [[]]
            lengths = [0]
        return {
            "input_ids": np.asarray(ids, dtype=np.int64),
            "attention_mask": np.asarray(
                # A tokenizer may use EOS for padding. Only positions added
                # by this request are padding, even if EOS occurs in text.
                [[1] * size + [0] * (len(row) - size) for size, row in zip(lengths, ids)],
                dtype=np.int64,
            ),
        }

    def decode(
        self,
        ids: Any,
        *,
        skip_special_tokens: bool = True,
        clean_up_tokenization_spaces: bool = True,
    ) -> str:
        values = np.asarray(ids, dtype=np.int64).reshape(-1).tolist()
        try:
            return self._tokenizer.decode(
                [int(value) for value in values],
                skip_special_tokens=skip_special_tokens,
                clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            )
        except TypeError:
            # ``tokenizers.Tokenizer.decode`` versions before 0.20 do not
            # expose the Transformers-only cleanup keyword.
            return self._tokenizer.decode(
                [int(value) for value in values],
                skip_special_tokens=skip_special_tokens,
            )


class NativeCPUBackend(Backend):
    """Aether-native CPU backend for self-contained AEG execution."""

    model_formats = frozenset({"aeg"})

    def __init__(self) -> None:
        Backend.__init__(
            self,
            BackendInfo(
                name="aether_cpu",
                version=AETHER_VERSION,
                supported_targets=[
                    "cpu_generic", "cpu_avx2", "cpu_avx512", "cpu_neon",
                    "cpu_avx512_ternary", "cpu_neon_ternary",
                ],
                capabilities=[
                    "generate", "chat", "stream", "kv_cache",
                    "grammar_constraints", "structured_output",
                    "packaged_aeg", "framework_free",
                ],
            ),
        )
        self._models: dict[str, CompiledAEGHandle] = {}
        self._tokenizers: dict[str, PackagedTokenizer] = {}
        self._device = "cpu"
        self._allow_remote_code = False
        # Per-model ContinuousBatcher instances (created lazily on first use)
        self._batchers: dict[str, Any] = {}

    def is_available(self) -> bool:
        """The backend is available whenever the base NumPy runtime is usable."""
        return True

    def load_model(
        self, model_id: str, aeg_path: str | None = None,
        *, allow_uncertified: bool = False, **_: Any,
    ) -> Any:
        """Load and authenticate a self-contained AEG package."""
        if model_id in self._models:
            from aether.backends.artifact_validation import validate_cached_evaluation

            validate_cached_evaluation(
                self._models[model_id], allow_uncertified=allow_uncertified, backend_name=self.name,
            )
            return self._models[model_id]
        if aeg_path is None:
            raise BackendError(
                "aether_cpu executes compiled .aeg artifacts only; compile the "
                "source model first or select an installed frontend backend",
                backend_name=self.name,
            )
        root = Path(aeg_path).resolve()
        try:
            from aether.core.aeg_format import AEGPackage
            from aether.adapters.lora import load_compiled_lora_adapters

            package = AEGPackage(root).load()
            from aether.backends.artifact_validation import validate_aeg_evaluation, verify_aeg_integrity

            verify_aeg_integrity(package, backend_name=self.name)
            numerical_quality_admitted = validate_aeg_evaluation(
                package, backend_name=self.name, allow_uncertified=allow_uncertified,
            )
            if not package_is_runnable(package):
                raise BackendError(f"AEG artifact {root} is not executable", backend_name=self.name)
            engine = load_engine_from_path(root, allow_uncertified=allow_uncertified)
            tokenizer = PackagedTokenizer(root / "tokenizer" / "tokenizer.json")
            manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
            metadata_path = root / "graph" / "metadata.json"
            metadata = json.loads(metadata_path.read_text(encoding="utf-8")) if metadata_path.is_file() else {}
            precision_path = root / "weights" / "quantized" / "precision_map.json"
            precision_map = json.loads(precision_path.read_text(encoding="utf-8")) if precision_path.is_file() else {}
            handle = CompiledAEGHandle(
                model_id=model_id,
                aeg_path=root,
                manifest=manifest,
                metadata=metadata,
                precision_map=precision_map,
                engine=engine,
                tokenizer=tokenizer,
                lora_adapters=load_compiled_lora_adapters(root),
                numerical_quality_admitted=numerical_quality_admitted,
            )
        except BackendError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed at artifact boundary
            raise BackendError(
                f"AEG artifact {root} failed native CPU integrity/load validation: {exc}",
                backend_name=self.name,
            ) from exc
        self._models[model_id] = handle
        self._tokenizers[model_id] = tokenizer
        return handle

    def unload_model(self, model_id: str) -> None:
        """Release cached execution state before an artifact is removed/rebuilt."""
        self._batchers.pop(model_id, None)
        self._tokenizers.pop(model_id, None)
        self._models.pop(model_id, None)

    def get_capabilities(self) -> list[str]:
        """Return capabilities of the framework-free packaged-AEG path."""
        return self.info.capabilities

    #: Request key that turns a bare ``prompt`` into a templated chat turn.
    CHAT_TEMPLATE_KEY = prompt_format.CHAT_TEMPLATE_KEY

    def _request_text(self, request: GenerationRequest, tokenizer: Any | None = None) -> str:
        """Render a request using only the packaged tokenizer contract.

        Shared with the PyTorch backend through
        :mod:`aether.backends.prompt_format`. These were separate implementations that
        drifted: one applied the checkpoint's chat template and the other did not, so
        the same artifact answered differently depending on which executor loaded it.
        """
        return prompt_format.render_prompt(request, tokenizer)

    def _encode_prompt(
        self, text: str, request: GenerationRequest, tokenizer: Any
    ) -> Any:
        """Tokenize prompt text without duplicating the checkpoint's opening token."""
        return prompt_format.encode_prompt(text, request, tokenizer)

    def _augment_stops(self, request: GenerationRequest, tokenizer: Any) -> None:
        """Give the fallback prompt format its own turn boundary as a stop sequence."""
        prompt_format.augment_stops(request, tokenizer)

    @staticmethod
    def _stop_text(tokenizer: Any, token_ids: list[int], stops: list[str] | None) -> tuple[str, int, bool]:
        text = tokenizer.decode(token_ids, skip_special_tokens=True)
        if not stops:
            return text, len(token_ids), False
        cutoff = min((text.find(stop) for stop in stops if stop and stop in text), default=-1)
        if cutoff < 0:
            return text, len(token_ids), False
        count = len(token_ids)
        for index in range(1, len(token_ids) + 1):
            prefix = tokenizer.decode(token_ids[:index], skip_special_tokens=True)
            if any(stop and stop in prefix for stop in stops):
                count = index
                break
        return text[:cutoff], count, True

    def supports_batched_generation(self, model_id: str, batch_size: int = 2) -> bool:
        """Whether ``model_id`` can be served as a real batch of this width.

        A probe: it loads nothing and promotes nothing, so it is safe to call before
        deciding whether to assemble a batch.
        """
        return batched_generation.can_batch(self._models.get(model_id), batch_size)

    def generate_batch(self, requests: list[GenerationRequest]) -> list[GenerationResult]:
        """Serve several requests in one batched forward pass.

        This backend's own kernels are sequence-major, which is the faster shape for
        a single sequence and the reason they stay that way. A batch is served by
        promoting the same authenticated weights onto the portable tensor executor,
        which carries a batch axis; the shared helper does that once per loaded
        model and refuses outright if it cannot, rather than looping over the
        requests and calling the result a batch.
        """
        if not requests:
            return []
        if len(requests) == 1:
            return [self.generate(requests[0])]

        model_ids = {request.model_id for request in requests}
        if len(model_ids) != 1:
            raise BackendError(
                "every request in a batch must name the same model; got "
                f"{sorted(model_ids)}",
                backend_name=self.name,
            )
        model_id = next(iter(model_ids))
        if model_id not in self._models:
            self.load_model(model_id, aeg_path=requests[0].extra.get("aeg_path"))
        return batched_generation.generate_batch(
            self._models[model_id],
            requests,
            backend_name=self.name,
            request_text=self._request_text,
            truncate_stop_text=lambda tokenizer, ids, stops: self._stop_text(
                tokenizer, list(ids), stops
            ),
            default_device="cpu",
        )

    def release_session_cache(self, model_id: str, session_id: str) -> None:
        """Release request-local KV state without importing PyTorch."""
        model = self._models.get(model_id)
        if isinstance(model, CompiledAEGHandle):
            model.clear_session_cache(session_id)

    def _engine_for_lora(
        self, handle: CompiledAEGHandle, engine: Any, adapter_id: Any,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Select a verified compiled LoRA adapter without a model framework."""
        if adapter_id is None:
            return engine, None
        if not isinstance(adapter_id, str) or not adapter_id:
            raise BackendError("adapter_id must be a non-empty string", backend_name=self.name)
        if adapter_id not in handle.lora_adapters:
            raise BackendError(
                f"compiled LoRA adapter {adapter_id!r} cannot be applied: adapter is absent",
                backend_name=self.name,
            )
        try:
            selected = engine.with_lora_adapter(handle.lora_adapters, adapter_id)
        except Exception as exc:  # noqa: BLE001 - normalize artifact mismatch
            raise BackendError(
                f"compiled LoRA adapter {adapter_id!r} cannot be applied: {exc}",
                backend_name=self.name,
            ) from exc
        return selected, {"adapter_id": adapter_id, "targets": len(handle.lora_adapters[adapter_id])}

    def _engine_for_task_weights(
        self, handle: CompiledAEGHandle, task_weights: Any,
    ) -> tuple[Any, dict[str, Any] | None]:
        """Load authenticated task-vector payloads into a request-local engine."""
        metadata = handle.metadata.get("task_vectors", {})
        vectors = metadata.get("vectors", []) if isinstance(metadata, dict) else []
        available = (
            {str(item.get("name")) for item in vectors if isinstance(item, dict)}
            if isinstance(vectors, list) else set()
        )
        try:
            task_weights = validate_task_weights(task_weights, available=available)
        except ValueError as exc:
            raise BackendError(str(exc), backend_name=self.name) from exc
        if not task_weights:
            return handle.engine, None
        if not isinstance(vectors, list) or not vectors:
            raise BackendError("the AEG does not contain executable task-vector payloads", backend_name=self.name)
        artifacts = handle.manifest.get("artifacts", {})
        deltas: dict[str, np.ndarray] = {}
        applied: list[str] = []
        tensor_count = 0
        for vector in vectors:
            if not isinstance(vector, dict):
                raise BackendError("malformed task-vector descriptor", backend_name=self.name)
            name = str(vector.get("name", ""))
            coefficient = task_weights.get(name, 0.0)
            if coefficient == 0:
                continue
            relative = vector.get("path")
            if not isinstance(relative, str) or Path(relative).is_absolute() or ".." in Path(relative).parts:
                raise BackendError(f"unsafe task-vector path for {name!r}", backend_name=self.name)
            path = (handle.aeg_path / relative).resolve()
            if artifacts.get(relative) is None or not path.is_file() or compute_file_hash(path) != artifacts[relative]:
                raise BackendError(f"task-vector payload failed AEG integrity validation: {relative}", backend_name=self.name)
            try:
                archive = np.load(path, allow_pickle=False)
            except Exception as exc:  # noqa: BLE001
                raise BackendError(f"unable to read task-vector payload {relative}", backend_name=self.name) from exc
            with archive:
                for descriptor in vector.get("tensors", []):
                    tensor_name = descriptor.get("name")
                    key = descriptor.get("key")
                    shape = tuple(int(value) for value in descriptor.get("shape", []))
                    if not isinstance(tensor_name, str) or not isinstance(key, str) or not shape or key not in archive:
                        raise BackendError(f"malformed task-vector tensor descriptor in {name!r}", backend_name=self.name)
                    array = np.asarray(archive[key], dtype=np.float32)
                    if int(np.prod(shape)) != array.size:
                        raise BackendError(f"task-vector tensor shape mismatch for {tensor_name!r}", backend_name=self.name)
                    try:
                        with np.errstate(over="raise", invalid="raise"):
                            contribution = np.ascontiguousarray(array.reshape(shape), dtype=np.float32) * np.float32(coefficient)
                            combined = deltas.get(tensor_name, 0.0) + contribution
                    except FloatingPointError as exc:
                        raise BackendError(f"task-vector arithmetic overflow for {tensor_name!r}", backend_name=self.name) from exc
                    if not np.all(np.isfinite(combined)):
                        raise BackendError(f"task-vector payload is not finite for {tensor_name!r}", backend_name=self.name)
                    deltas[tensor_name] = combined
                    tensor_count += 1
            applied.append(name)
        if not applied:
            raise BackendError("task_weights selected no non-zero task-vector payload", backend_name=self.name)
        try:
            return handle.engine.with_task_deltas(deltas), {"vectors": applied, "tensor_count": tensor_count}
        except Exception as exc:  # noqa: BLE001
            raise BackendError(f"task-vector deltas do not match the compiled model: {exc}", backend_name=self.name) from exc

    def _begin_ttt(
        self, handle: CompiledAEGHandle, prompt_ids: np.ndarray, request: GenerationRequest, engine: Any,
    ) -> tuple[Any, str, list[dict[str, Any]], float] | None:
        """Adapt persisted R5 slots using the portable engine's embeddings."""
        ttt_engine = request.extra.get("ttt_engine")
        if ttt_engine is not None and request.extra.get("spec_draft_engine") is not None:
            raise BackendError(
                "legacy speculative draft execution does not support active TTT fast-weight slots",
                backend_name=self.name,
            )
        if ttt_engine is None or not hasattr(engine.weights, "embedding"):
            return None
        request_id = str(request.extra.get("ttt_request_id") or uuid.uuid4().hex)
        ttt_engine.begin_request(request_id)
        try:
            hidden = engine.weights.embedding[np.asarray(prompt_ids, dtype=np.int64)].astype(np.float32).tolist()
            loss = float(ttt_engine.adapt(request_id, hidden))
            slots = []
            for layer_index in range(engine.weights.num_layers):
                slot = ttt_engine.get_fast_weights(request_id, layer_index)
                if slot is None:
                    raise BackendError(f"R5 TTT slot {layer_index} was not available after adaptation", backend_name=self.name)
                slots.append(slot)
            return ttt_engine, request_id, slots, loss
        except BaseException:
            ttt_engine.end_request(request_id)
            raise

    @staticmethod
    def _end_ttt(state: tuple[Any, str, list[dict[str, Any]], float] | None) -> None:
        if state is not None:
            state[0].end_request(state[1])

    def _get_or_create_batcher(
        self,
        model_id: str,
        handle: "CompiledAEGHandle",
        eos_token_ids: "list[int] | None" = None,
        max_batch_size: int = 8,
        max_seq_len: int = 2048,
    ) -> "Any":
        """Return a :class:`~aether.runtime.continuous_batcher.ContinuousBatcher`
        for *model_id*, creating it lazily on first call."""
        from aether.runtime.continuous_batcher import BatcherConfig, ContinuousBatcher

        if model_id in self._batchers:
            return self._batchers[model_id]
        config = BatcherConfig(
            max_decode_seqs=max_batch_size,
            eos_token_ids=list(eos_token_ids or []),
        )
        batcher = ContinuousBatcher(engine=handle.engine, config=config)
        self._batchers[model_id] = batcher
        return batcher

    def get_batcher(self, model_id: str) -> "Any | None":
        """Return the active ContinuousBatcher for *model_id*, or ``None``."""
        return self._batchers.get(model_id)

    def generate(self, request: GenerationRequest) -> GenerationResult:
        """Generate from an executable AEG without importing a model framework."""
        if request.model_id not in self._models:
            self.load_model(request.model_id, aeg_path=request.extra.get("aeg_path"))
        handle = self._models[request.model_id]
        if handle.engine is None or handle.tokenizer is None:
            raise BackendError("loaded AEG has no native tokenizer-backed engine", backend_name=self.name)
        import time

        # ── ContinuousBatcher path ────────────────────────────────────────────
        # When ``use_continuous_batching=True`` is set in request.extra, route
        # through ContinuousBatcher.generate_sync() so multiple concurrent
        # requests share one decode loop rather than serialising on the GIL.
        adapted_request = any(
            request.extra.get(key) is not None
            for key in ("task_weights", "adapter_id", "adapter_name", "ttt_engine")
        )
        if request.extra.get("use_continuous_batching") and not adapted_request:
            try:
                text = self._request_text(request, handle.tokenizer)
                encoded = handle.tokenizer(text, return_tensors="np")
                prompt_ids_list: list[int] = encoded["input_ids"][0].tolist()
                eos_ids = _stop_ids(handle.tokenizer)
                eos_list = [eos_ids] if isinstance(eos_ids, int) else list(eos_ids or [])
                batcher = self._get_or_create_batcher(
                    request.model_id, handle,
                    eos_token_ids=eos_list,
                    max_batch_size=int(request.extra.get("batch_max_size", 8)),
                    max_seq_len=int(request.extra.get("batch_max_seq_len", 2048)),
                )
                _start = time.perf_counter()
                generated_ids = batcher.generate_sync(
                    token_ids=prompt_ids_list,
                    max_new_tokens=request.max_tokens,
                    temperature=request.temperature,
                    stop_token_ids=eos_list,
                )
                _elapsed = time.perf_counter() - _start
                _text = handle.tokenizer.decode(generated_ids, skip_special_tokens=True)
                _ct = len(generated_ids)
                return GenerationResult(
                    text=_text,
                    prompt_tokens=len(prompt_ids_list),
                    completion_tokens=_ct,
                    finish_reason="stop" if _ct < request.max_tokens else "length",
                    backend_name=self.name,
                    metrics={
                        "ttft_ms": _elapsed * 1000.0,
                        "throughput_tps": _ct / max(_elapsed, 1e-9),
                        "device": self._device,
                        "framework_free": True,
                        "scheduler": "continuous_batching",
                    },
                )
            except Exception as _cb_exc:  # noqa: BLE001
                logger.warning(
                    "ContinuousBatcher path failed (%s); falling back to standard generate",
                    _cb_exc,
                )

        text = self._request_text(request, handle.tokenizer)
        encoded = self._encode_prompt(text, request, handle.tokenizer)
        self._augment_stops(request, handle.tokenizer)
        prompt_ids = np.asarray(encoded["input_ids"][0], dtype=np.int64)
        engine = handle.engine
        engine, task_metrics = self._engine_for_task_weights(handle, request.extra.get("task_weights"))
        adapter_id = request.extra.get("adapter_id", request.extra.get("adapter_name"))
        engine, adapter_metrics = self._engine_for_lora(handle, engine, adapter_id)
        selected_engine = engine
        session_id = request.extra.get("aether_kv_session_id")
        execution_contract = None
        if isinstance(session_id, str) or request.extra.get("multi_agent_kv_coordinator") is not None:
            execution_contract = session_execution_contract(
                handle, adapter_id=adapter_id,
                task_weights=request.extra.get("task_weights"), engine=selected_engine,
            )
        ttt_state = self._begin_ttt(handle, prompt_ids, request, engine)
        ttt_slots = ttt_state[2] if ttt_state is not None else None
        try:
            if ttt_state is not None and isinstance(session_id, str):
                handle.clear_session_cache(session_id)
            features = request.extra.get("_execution_features")
            if features is not None:
                engine = features.wrap_engine(request.model_id, handle, engine, request)

            cache_session_id = None if ttt_state is not None else session_id
            cached = handle.get_session_cache(cache_session_id, contract=execution_contract) if isinstance(cache_session_id, str) else None
            cache = None
            suffix = prompt_ids
            reused_tokens = 0
            multi_agent_reused_tokens = 0
            coordinator = request.extra.get("multi_agent_kv_coordinator")
            prefix_text = request.extra.get("multi_agent_prefix")
            prefix_hash = request.extra.get("multi_agent_prefix_hash")
            if (
                ttt_state is None and coordinator is not None and isinstance(prefix_text, str)
                and prefix_text and isinstance(prefix_hash, str) and prefix_hash
            ):
                if coordinator.hash_prefix(prefix_text) != prefix_hash:
                    raise BackendError("R2 multi-agent prefix hash does not match its text", backend_name=self.name)
                prefix_ids = np.asarray(handle.tokenizer(prefix_text, return_tensors="np")["input_ids"][0], dtype=np.int64)
                if prompt_ids.size < prefix_ids.size or not np.array_equal(prompt_ids[:prefix_ids.size], prefix_ids):
                    raise BackendError("R2 multi-agent prefix is not an exact token prefix of the request", backend_name=self.name)
                shared_execution_contract = shared_cache_contract(execution_contract, engine=selected_engine)
                shared_cache, shared_length = coordinator.get_shared_kv(prefix_hash, execution_contract=shared_execution_contract)
                if shared_cache is None:
                    _, shared_cache = engine.generate_with_cache(prefix_ids, max_tokens=0, cache=None)
                    coordinator.update_shared_kv(prefix_hash, shared_cache, seq_len=int(prefix_ids.size), execution_contract=shared_execution_contract)
                    shared_length = int(prefix_ids.size)
                else:
                    multi_agent_reused_tokens = int(shared_length)
                if int(shared_length) != int(prefix_ids.size):
                    raise BackendError("R2 shared KV length does not match the tokenized prefix", backend_name=self.name)
                cache = handle.cache_for_engine(shared_cache.clone(), engine)
                suffix = prompt_ids[prefix_ids.size:]
            if cached is not None and cache is None:
                cached_ids, cached_cache = cached
                cached_ids = np.asarray(cached_ids, dtype=np.int64)
                if prompt_ids.size >= cached_ids.size and np.array_equal(
                    prompt_ids[: cached_ids.size], cached_ids
                ):
                    cache = handle.cache_for_engine(cached_cache, engine)
                    suffix = prompt_ids[cached_ids.size :]
                    reused_tokens = int(cached_ids.size)
                else:
                    handle.clear_session_cache(cache_session_id)

            start = time.perf_counter()
            spec_draft_engine = request.extra.get("spec_draft_engine")
            spec_gamma = int(request.extra.get("spec_gamma", 4))
            try:
                # ── Speculative decoding path ─────────────────────────────────────
                if spec_draft_engine is not None:
                    from aether.runtime.speculative_engine import SpeculativeGenerationAdapter

                    engine = SpeculativeGenerationAdapter(engine, spec_draft_engine, gamma=spec_gamma)
                    generated, updated_cache = engine.generate_with_cache(
                        suffix, max_tokens=request.max_tokens, temperature=request.temperature,
                        top_k=request.top_k, top_p=request.top_p,
                        eos_token_id=_stop_ids(handle.tokenizer), grammar_session=request.extra.get("grammar_session"),
                        cache=cache, cached_prefix_ids=prompt_ids[:cache.length] if cache is not None else None,
                    )
                # ── Standard single-request path ──────────────────────────────────
                elif hasattr(engine, "generate_with_cache"):
                    generated, updated_cache = engine.generate_with_cache(
                        suffix,
                        max_tokens=request.max_tokens,
                        temperature=request.temperature,
                        top_k=request.top_k,
                        top_p=request.top_p,
                        eos_token_id=_stop_ids(handle.tokenizer),
                        grammar_session=request.extra.get("grammar_session"),
                        cache=cache,
                        ttt_slots=ttt_slots,
                        adapter_id=str(adapter_id) if adapter_id is not None else None,
                        peagle_engine=request.extra.get("peagle_engine"),
                        **({"cached_prefix_ids": prompt_ids[:cache.length]} if cache is not None
                           and request.extra.get("_explicit_draft_engine") is not None else {}),
                    )
                else:
                    generated = engine.generate(
                        prompt_ids,
                        max_tokens=request.max_tokens,
                        temperature=request.temperature,
                        top_k=request.top_k,
                        top_p=request.top_p,
                        eos_token_id=_stop_ids(handle.tokenizer),
                        ttt_slots=ttt_slots,
                        peagle_engine=request.extra.get("peagle_engine"),
                    )
                    updated_cache = None
            except TypeError:
                # Specialised engines can expose a narrower generation signature.
                # Retry only after removing optional orchestration hooks; never
                # fabricate output or silently switch to another backend.
                if ttt_slots is not None or not any(value is not None for value in (
                    request.extra.get("ttt_slots"), request.extra.get("peagle_engine"),
                )):
                    raise
                generated, updated_cache = engine.generate_with_cache(
                    suffix,
                    max_tokens=request.max_tokens,
                    temperature=request.temperature,
                    top_k=request.top_k,
                    top_p=request.top_p,
                    eos_token_id=_stop_ids(handle.tokenizer),
                    grammar_session=request.extra.get("grammar_session"),
                    cache=cache,
                )
        finally:
            self._end_ttt(ttt_state)
        if isinstance(cache_session_id, str):
            full_ids = np.concatenate([prompt_ids, np.asarray(generated, dtype=np.int64)])
            handle.save_session_cache(cache_session_id, full_ids, updated_cache, contract=execution_contract, target_engine=selected_engine)
        elapsed = time.perf_counter() - start
        generated_text = handle.tokenizer.decode(generated, skip_special_tokens=True)
        completion_tokens = len(generated)
        if request.stop:
            generated_text, completion_tokens, stopped = self._stop_text(
                handle.tokenizer, generated, request.stop
            )
        else:
            stopped = False
        return GenerationResult(
            text=generated_text,
            prompt_tokens=int(prompt_ids.size),
            completion_tokens=completion_tokens,
            finish_reason="stop" if stopped or completion_tokens < request.max_tokens else "length",
            backend_name=self.name,
            metrics={
                "ttft_ms": elapsed * 1000.0,
                "throughput_tps": len(generated) / max(elapsed, 1e-9),
                "device": self._device,
                "framework_free": True,
                "kv_reuse": reused_tokens > 0,
                "kv_reused_tokens": reused_tokens,
                "multi_agent_kv_reuse": multi_agent_reused_tokens > 0,
                "multi_agent_kv_reused_tokens": multi_agent_reused_tokens,
                **({"disaggregated": engine.generation_stats()} if features is not None
                   and hasattr(engine, "generation_stats") else {}),
                **({"ttt_adaptation_loss": ttt_state[3]} if ttt_state is not None else {}),
                **({"task_reweighting": task_metrics} if task_metrics is not None else {}),
                **({"lora_adapter": adapter_metrics} if adapter_metrics is not None else {}),
                **(
                    {"speculative": stats}
                    if callable(getattr(engine, "speculative_stats", None))
                    and (stats := engine.speculative_stats()).get("draft_tokens", 0) > 0
                    else {}
                ),
            },
        )

    def generate_stream(self, request: GenerationRequest) -> Any:
        """Stream generated chunks from the compiled AEG path."""
        if request.model_id not in self._models:
            self.load_model(request.model_id, aeg_path=request.extra.get("aeg_path"))
        handle = self._models[request.model_id]
        if handle.engine is None or handle.tokenizer is None:
            raise BackendError("loaded AEG has no native tokenizer-backed engine", backend_name=self.name)
        text = self._request_text(request, handle.tokenizer)
        encoded = self._encode_prompt(text, request, handle.tokenizer)
        self._augment_stops(request, handle.tokenizer)
        prompt_ids = np.asarray(encoded["input_ids"][0], dtype=np.int64)
        engine, _task_metrics = self._engine_for_task_weights(handle, request.extra.get("task_weights"))
        adapter_id = request.extra.get("adapter_id", request.extra.get("adapter_name"))
        engine, _adapter_metrics = self._engine_for_lora(handle, engine, adapter_id)
        selected_engine = engine
        session_id = request.extra.get("aether_kv_session_id")
        execution_contract = None
        if isinstance(session_id, str):
            execution_contract = session_execution_contract(
                handle, adapter_id=adapter_id,
                task_weights=request.extra.get("task_weights"), engine=selected_engine,
            )
        ttt_state = self._begin_ttt(handle, prompt_ids, request, engine)
        ttt_slots = ttt_state[2] if ttt_state is not None else None
        iterator = None
        try:
            if ttt_state is not None and isinstance(session_id, str):
                handle.clear_session_cache(session_id)
            features = request.extra.get("_execution_features")
            if features is not None:
                engine = features.wrap_engine(request.model_id, handle, engine, request)
            cache_session_id = None if ttt_state is not None else session_id
            cached = handle.get_session_cache(cache_session_id, contract=execution_contract) if isinstance(cache_session_id, str) else None
            cache = None
            suffix = prompt_ids
            if cached is not None:
                cached_ids, cached_cache = cached
                cached_ids = np.asarray(cached_ids, dtype=np.int64)
                if prompt_ids.size >= cached_ids.size and np.array_equal(
                    prompt_ids[: cached_ids.size], cached_ids
                ):
                    cache = handle.cache_for_engine(cached_cache, engine)
                    suffix = prompt_ids[cached_ids.size :]
                else:
                    handle.clear_session_cache(cache_session_id)

            token_ids: list[int] = []
            previous = ""
            updated_cache: list[Any] = [None]

            def remember(value: Any) -> None:
                updated_cache[0] = value

            iterator = engine.generate_iter(
                suffix,
                max_tokens=request.max_tokens,
                temperature=request.temperature,
                top_k=request.top_k,
                top_p=request.top_p,
                eos_token_id=_stop_ids(handle.tokenizer),
                grammar_session=request.extra.get("grammar_session"),
                cache=cache,
                cache_callback=remember,
                ttt_slots=ttt_slots,
                adapter_id=str(adapter_id) if adapter_id is not None else None,
                peagle_engine=request.extra.get("peagle_engine"),
                **({"cached_prefix_ids": prompt_ids[:cache.length]} if cache is not None
                   and request.extra.get("_explicit_draft_engine") is not None else {}),
            )
            for token_id in iterator:
                token_ids.append(int(token_id))
                decoded = handle.tokenizer.decode(
                    token_ids,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=False,
                )
                delta = decoded[len(previous):] if decoded.startswith(previous) else decoded
                previous = decoded
                if delta:
                    yield delta
        finally:
            try:
                close = getattr(iterator, "close", None)
                if callable(close):
                    close()
            finally:
                self._end_ttt(ttt_state)
        if isinstance(cache_session_id, str) and updated_cache[0] is not None:
            full_ids = np.concatenate([prompt_ids, np.asarray(token_ids, dtype=np.int64)])
            handle.save_session_cache(cache_session_id, full_ids, updated_cache[0], contract=execution_contract, target_engine=selected_engine)
