"""ID-only interfaces. All generated rows are retained. No detokenization in timings."""

from __future__ import annotations

import inspect
import os
from functools import wraps
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from .protocol import SEED, check_device


def _logit_record(tensor):
    """Inspect the producer's tensor before any host conversion or sampling."""
    if not isinstance(tensor, torch.Tensor) or tensor.device != torch.device("cuda:0"):
        raise RuntimeError(f"Expected CUDA logits, got {getattr(tensor, 'device', None)}")
    if tensor.ndim < 2 or tensor.shape[-1] < 2 or not tensor.is_floating_point():
        raise RuntimeError("Expected a nonempty vocabulary projection")
    return dict(
        device=str(tensor.device),
        dtype=str(tensor.dtype),
        shape=list(tensor.shape),
        allocated=torch.cuda.memory_allocated(0),
    )


def _install_vllm_probe(model):
    # apply_model runs inside the actual executor, which can be another process.
    original = model.compute_logits
    model._audit_original = original
    model._audit_rows = []

    def observe(*args, **kwargs):
        logits = original(*args, **kwargs)
        if logits is not None:
            model._audit_rows.append(_logit_record(logits))
        return logits

    model.compute_logits = observe


def _remove_vllm_probe(model):
    model.compute_logits = model._audit_original
    rows = model._audit_rows
    del model._audit_original, model._audit_rows
    torch.cuda.synchronize(0)
    return dict(uuid=check_device()["uuid"], pid=os.getpid(), logits=rows)


def audit_generation(impl, prompt):
    """Observe one actual prefill and decode after measurements, outside timers."""
    if isinstance(impl, Optimized):
        impl.llm.apply_model(_install_vllm_probe)
        try:
            tokens = impl.generate(prompt, 2, 1)
        finally:
            (evidence,) = impl.llm.apply_model(_remove_vllm_probe)
    else:
        rows = []
        aeg = isinstance(impl, Aether)
        target, method = (impl.engine, "_forward_device") if aeg else (impl.model, "forward")
        original = getattr(target, method)

        @wraps(original)
        def observe(*args, **kwargs):
            result = original(*args, **kwargs)
            rows.append(_logit_record(result[0] if aeg else result.logits))
            return result

        with patch.object(target, method, observe):
            tokens = impl.generate(prompt, 2, 1)
        torch.cuda.synchronize(0)
        evidence = dict(uuid=check_device()["uuid"], pid=os.getpid(), logits=rows)
    if len(tokens) != 1 or len(tokens[0]) != 2 or len(evidence["logits"]) != 2:
        raise RuntimeError("Missing prefill or decode evidence on the selected GPU")
    return dict(**evidence, ids=tokens[0])


def dynamic_cache_reason(config):
    """Identify source models incompatible with the full-capacity mask protocol."""
    model_type = getattr(config, "model_type", None)
    if model_type == "gpt_neo" and "local" in config.attention_layers:
        # Local mask query rows in Transformers 4.57 depend on key.shape[-2].
        # The full static capacity can select different IDs even in eager mode.
        return "GPT-Neo local attention"
    if model_type == "mpt":
        # MPT builds the causal mask from past_length + input_length. Its
        # ALiBi path cannot broadcast a capacity-wide mask over this prefix.
        return "MPT prefix attention"
    return None


class HF:
    def __init__(self, path, device, manual=False, *, variant=None, static_capacity=None):
        from transformers import AutoModelForCausalLM, GenerationConfig

        self.device = device
        self.variant = variant or ("manual" if manual else "transformers")
        self.manual = self.variant != "transformers"
        self.compiled = self.variant == "inductor"
        self.static_capacity = static_capacity
        self.generation_cache = None
        if static_capacity is not None and (not self.compiled or static_capacity < 1):
            raise ValueError("static capacity requires an explicit Inductor workload")
        options = {"attn_implementation": "eager"} if self.variant == "reference" else {}
        self.model = (
            AutoModelForCausalLM.from_pretrained(
                str(path),
                local_files_only=True,
                torch_dtype=torch.float32 if device == "cpu" else torch.float16,
                trust_remote_code=False,
                use_safetensors=True,
                **options,
            )
            .eval()
            .to(device)
        )
        model_config = self.model.config
        reason = dynamic_cache_reason(model_config)
        if static_capacity is not None and reason:
            raise ValueError(f"{reason} requires a dynamic KV cache in this benchmark")
        parameters = inspect.signature(self.model.forward).parameters
        self.keep = {"logits_to_keep": 1} if "logits_to_keep" in parameters else {}
        # BLOOM derives ALiBi from the mask. Sending position_ids through
        # **deprecated_arguments triggers a warning inside fullgraph capture.
        self.explicit_positions = "position_ids" in parameters
        self.config = GenerationConfig(
            do_sample=False,
            num_beams=1,
            use_cache=True,
            pad_token_id=0,
            eos_token_id=None,
            forced_eos_token_id=None,
            temperature=1.0,
            top_k=50,
            top_p=1.0,
        )
        # Transformers can import the model EOS when a generation config omits it.
        # The test is fixed work, with no logits processors suppressing an EOS ID.
        self.model.generation_config = self.config
        if self.compiled:
            # One isolated process per engine. Guard exhaustion must fail the attempt
            # rather than mix eager fallback samples into the compiled measurement.
            import torch._dynamo.config as config

            config.suppress_errors = False
            config.fail_on_recompile_limit_hit = True
            config.recompile_limit = 32
            self.options = dict(
                backend="inductor", dynamic=static_capacity is None, fullgraph=True, mode="default"
            )
            compiled = torch.compile(self.model.forward, **self.options)
            if static_capacity is None:
                self.model.forward = compiled
            else:
                # Fixed CPU workload only. Let eager prefill initialize the
                # static layers before tracing a single decode graph.
                self.compiled_decode = compiled

    def compilation(self):
        from torch._dynamo.utils import counters

        return dict(
            **self.options,
            scope="decode" if self.static_capacity else "forward",
            static_capacity=self.static_capacity,
            recompile_limit=32,
            graphs=int(counters["stats"]["unique_graphs"]),
            breaks=sum(counters["graph_break"].values()),
            calls=int(counters["stats"]["calls_captured"]),
        )

    def metadata(self):
        params = list(self.model.parameters())
        dtypes = sorted({str(p.dtype) for p in params})
        if len(dtypes) != 1 or any(p.device != torch.device(self.device) for p in params):
            raise ValueError("mixed HF parameter placement or precision")
        if self.variant == "reference" and self.model.config._attn_implementation != "eager":
            raise RuntimeError("reference requested eager attention but got a different backend")
        return dict(
            generation=self.variant,
            cache=f"static {self.static_capacity}, reset to empty per request"
            if self.static_capacity
            else "model default, fresh per request",
            precision=dtypes[0].split(".")[-1],
            device=self.device,
            model=type(self.model).__name__,
            resolved_attention=self.model.config._attn_implementation,
            last_only=bool(self.keep),
            explicit_positions=self.explicit_positions,
            weight_bytes=sum(p.numel() * p.element_size() for p in params),
        )

    def forward(self, x, cache, past):
        b, n = x.shape
        call = self.model
        extra = {}
        width = past + n
        if self.static_capacity:
            from transformers import StaticCache

            if width > self.static_capacity:
                raise ValueError("sequence exceeds the compiled control's KV capacity")
            if cache is None:
                cache = StaticCache(config=self.model.config, max_cache_len=self.static_capacity)
            elif past:
                call = self.compiled_decode
            width = self.static_capacity
            extra["cache_position"] = torch.arange(past, past + n, device=self.device)
        if self.explicit_positions:
            extra["position_ids"] = torch.arange(past, past + n, device=self.device).expand(b, -1)
        return call(
            input_ids=x,
            past_key_values=cache,
            use_cache=True,
            attention_mask=torch.ones(b, width, device=self.device, dtype=torch.long),
            **extra,
            **self.keep,
        )

    @torch.inference_mode()
    def step(self, ids, cache=None):
        kv, past = cache if cache is not None else (None, 0)
        out = self.forward(torch.tensor([ids], device=self.device), kv, past)
        return out.logits[0, -1].float().cpu().numpy().copy(), (
            out.past_key_values,
            past + len(ids),
        )

    @torch.inference_mode()
    def generate(self, prompt, count, batch=1):
        x = torch.tensor([prompt] * batch, dtype=torch.long, device=self.device)
        if not self.manual:
            out = self.model.generate(
                input_ids=x,
                attention_mask=torch.ones_like(x),
                generation_config=self.config,
                max_new_tokens=count,
            )
            return out[:, len(prompt) :].tolist()
        cache = None
        if self.static_capacity:
            from transformers import StaticCache

            # StaticLayer marks tensor addresses as fixed. Allocating a different
            # cache per request invalidates Dynamo guards even at the same shape.
            # This pool belongs to serial generation only. Independent step()
            # histories (cached and fresh prefix checks) never alias it.
            if self.generation_cache is None or self.generation_batch != batch:
                self.generation_cache = StaticCache(
                    config=self.model.config, max_cache_len=self.static_capacity
                )
                self.generation_batch = batch
            else:
                self.generation_cache.reset()
            cache = self.generation_cache
        past = 0
        tokens = []
        for _ in range(count):
            out = self.forward(x, cache, past)
            past += x.size(1)
            cache = out.past_key_values
            x = out.logits[:, -1].argmax(-1, keepdim=True)
            tokens.append(x)
            del out
        return torch.cat(tokens, dim=1).tolist()


class Aether:
    def __init__(self, path, device, ablation=None):
        from aether.runtime.aeg_loader import load_engine_from_path
        from aether.runtime.torch_engine import TorchAEGEngine

        self.device = device
        host = load_engine_from_path(path, prepare_native_kernels=device == "cpu")
        if device == "cpu":
            self.engine = host
            return
        os.environ["AETHER_TORCH_DTYPE"] = "float16"

        class Variant(TorchAEGEngine):
            def _fusible(self, layer, names, in_features):
                if (ablation == "split_qkv" and names[0] == "q_proj") or (
                    ablation == "split_gate" and names[0] == "gate_proj"
                ):
                    return None
                return super()._fusible(layer, names, in_features)

            def _project_logits(self, hidden, *, batched, mode):
                if mode == "last" and ablation == "full_projection":
                    return super()._project_logits(hidden, batched=batched, mode="all")[..., -1:, :]
                return super()._project_logits(hidden, batched=batched, mode=mode)

            def _activation(self, gate, up):
                if ablation == "extra_product" and up is not None:
                    return (
                        self._gelu(gate) if self.ffn_is_gelu else torch.nn.functional.silu(gate)
                    ) * up
                return super()._activation(gate, up)

        # Use the very same dense executor as normal portable single-device generation.
        if ablation == "fused_rotary":
            from .rotary import RotaryExperiment

            class RotaryVariant(RotaryExperiment, TorchAEGEngine):
                pass

            self.engine = RotaryVariant(host, device)
        elif ablation == "grouped_decode":
            from .grouped_attention import GroupedDecodeExperiment

            class GroupedVariant(GroupedDecodeExperiment, TorchAEGEngine):
                pass

            self.engine = GroupedVariant(host, device)
        else:
            self.engine = (Variant if ablation else TorchAEGEngine)(host, device)
        if ablation == "deferred_readback":
            self.engine._defer_greedy_readback = True
        self.engine.release_host_weights()

    def metadata(self):
        e = self.engine
        if self.device == "cpu":
            return dict(
                precision="float32",
                device="cpu",
                model=type(e).__name__,
                kernels=type(e.kernels).__name__,
            )
        tensors = [e.embedding, e.lm_head, e.final_norm]

        def visit(value):
            if isinstance(value, torch.Tensor):
                tensors.append(value)
            elif isinstance(value, dict):
                for v in value.values():
                    visit(v)
            elif isinstance(value, (tuple, list)):
                for v in value:
                    visit(v)

        visit(e.layers)
        for name in (
            "position_embedding",
            "embedding_norm",
            "embedding_norm_bias",
            "final_norm_bias",
        ):
            visit(getattr(e, name, None))
        if any(t.device != torch.device(self.device) for t in tensors):
            raise ValueError("Off-device AEG tensor")
        return dict(
            precision=str(e.compute_dtype).split(".")[-1],
            device=str(e.device),
            model=type(e).__name__,
            deferred_readback=getattr(e, "_defer_greedy_readback", False),
            parameter_types=sorted({str(t.dtype) for t in tensors}),
            qkv=sum(layer.get("qkv_weight") is not None for layer in e.layers),
            gates=sum(layer.get("gate_up_weight") is not None for layer in e.layers),
            weight_bytes=sum(
                {
                    t.untyped_storage().data_ptr(): t.untyped_storage().nbytes() for t in tensors
                }.values()
            ),
        )

    def step(self, ids, cache=None):
        out, cache = self.engine.forward_step(np.array(ids, dtype=np.int64), cache)
        return np.asarray(out).reshape(-1).copy(), cache

    def generate(self, prompt, count, batch=1):
        if self.device == "cpu":
            if batch != 1:
                raise ValueError("CPU diagnostic is batch one")
            return [
                list(
                    map(
                        int,
                        self.engine.generate_iter(
                            np.asarray(prompt), max_tokens=count, temperature=0.0, eos_token_id=None
                        ),
                    )
                )
            ]
        return self.engine.generate_batch(
            [prompt] * batch,
            max_tokens=count,
            temperature=0.0,
            top_p=1.0,
            top_k=0,
            eos_token_id=None,
        )


class Optimized:
    def __init__(self, path: Path, device):
        import json

        from vllm import LLM

        self.vocab_size = int(json.loads((path / "config.json").read_text())["vocab_size"])
        self.llm = LLM(
            model=str(path),
            tokenizer=str(path),
            trust_remote_code=False,
            tensor_parallel_size=1,
            dtype="float16",
            max_model_len=1536,
            max_num_seqs=16,
            max_num_batched_tokens=8192,
            gpu_memory_utilization=0.40,
            enable_prefix_caching=False,
            seed=SEED,
            disable_log_stats=True,
            generation_config="vllm",
            max_logprobs=self.vocab_size,
        )
        self.device = device

    def metadata(self):
        import vllm

        def inspect_model(model):
            params = list(model.parameters())
            return dict(
                model=type(model).__module__ + "." + type(model).__name__,
                dtypes=sorted({str(p.dtype) for p in params}),
                devices=sorted({str(p.device) for p in params}),
                pid=os.getpid(),
                weight_bytes=sum(p.numel() * p.element_size() for p in params),
            )

        info = self.llm.apply_model(inspect_model)[0]
        if info["devices"] != ["cuda:0"] or info["dtypes"] != ["torch.float16"]:
            raise ValueError(f"vLLM placement or precision mismatch {info}")
        return dict(
            **info,
            precision="float16",
            device="cuda:0",
            version=vllm.__version__,
            in_process=info["pid"] == os.getpid(),
            prefix_cache=False,
            pool_fraction=0.40,
            fallback="transformers" in info["model"].lower(),
        )

    def request(self, prompt, count, batch, **kwargs):
        from vllm import SamplingParams

        config = SamplingParams(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            seed=SEED,
            max_tokens=count,
            ignore_eos=True,
            detokenize=False,
            **kwargs,
        )
        return self.llm.generate(
            [{"prompt_token_ids": prompt.copy()} for _ in range(batch)], config, use_tqdm=False
        )

    def generate(self, prompt, count, batch=1):
        return [list(row.outputs[0].token_ids) for row in self.request(prompt, count, batch)]

    def log_probs(self, ids):
        """One distribution at a time prevents a prompt x vocab Python dictionary."""
        row = self.request(ids, 1, 1, logprobs=self.vocab_size)[0].outputs[0].logprobs[0]
        if set(row) != set(range(self.vocab_size)):
            raise ValueError("truncated distribution")
        return np.array([row[i].logprob for i in range(len(row))], dtype=np.float64)

    def trace_logits(self, prompt, count):
        """Capture real logits before the sampler, only in a disposable quality worker."""

        def install(model):
            original = model.compute_logits
            model._study_original = original
            model._study_rows = []

            def observe(*args, **kwargs):
                raw = original(*args, **kwargs)
                if raw is not None:
                    model._study_rows.append(
                        raw.detach().reshape(-1, raw.shape[-1])[-1].float().cpu().clone()
                    )
                return raw

            model.compute_logits = observe
            return True

        def remove(model):
            model.compute_logits = model._study_original
            rows = model._study_rows
            del model._study_original, model._study_rows
            return [x.numpy() for x in rows]

        self.llm.apply_model(install)
        try:
            ids = self.generate(prompt, count)[0]
        finally:
            rows = self.llm.apply_model(remove)[0]
        if len(rows) != count or any(len(row) != self.vocab_size for row in rows):
            raise ValueError("vLLM did not expose one raw vocabulary row per ID")
        if ids != [int(x.argmax()) for x in rows]:
            raise ValueError("captured vLLM rows disagree with the sampler")
        return ids, rows
