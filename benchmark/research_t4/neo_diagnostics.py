"""Isolate GPT-Neo operator errors at fixed token histories, one real block at a time.

This is a same-input diagnostic. It does not run a complete AEG or time inference.
Run independently from timing workers. All reference tensors come from the
pinned checkpoint and Hugging Face's eager block implementation.
"""

from __future__ import annotations

import argparse
import hashlib
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors import safe_open

from .protocol import MODELS, check_device, data, digest, save


def difference(reference, candidate):
    """Compare complete tensors without silently broadcasting or downcasting."""
    if reference.shape != candidate.shape or reference.dtype != candidate.dtype:
        raise ValueError("shape or precision mismatch")
    error = (reference.float() - candidate.float()).abs()
    if not torch.isfinite(error).all():
        raise ValueError("nonfinite operator output")
    return {
        "max_abs": error.max().item(),
        "mae": error.mean().item(),
        "changed": int(torch.count_nonzero(error)),
        "elements": error.numel(),
        "last_max_abs": error[0, -1].max().item(),
    }


def history(evidence, prompt, position):
    """Reconstruct a reference prefix from original token IDs."""
    src = data(evidence / "sources/neo.json")
    if (src["repo"], src["revision"], src["architecture"]) != MODELS["neo"]:
        raise ValueError("unexpected GPT-Neo checkpoint")
    ids = src["prompts"][str(prompt)]["ids"]
    if position:
        if prompt != 256 or not 0 < position < 512:
            raise ValueError("timed history requires the 256/512 workload")
        worker = data(evidence / "records/neo-time-transformers-0.json")
        (cell,) = [
            c for c in worker["cells"] if (c["batch"], c["prompt"], c["output"]) == (1, 256, 512)
        ]
        continuation = cell["samples"][0]["ids"][0]
        if any(s["ids"][0] != continuation for s in cell["samples"]):
            raise ValueError("unstable source history")
        ids = ids + continuation[:position]
    return src, ids


def _attention_pair(engine, attn, query, key, value, positions, window):
    """Compare full or last-row attention on identical tensors, including unscaled QK."""
    length = query.shape[1]
    result, _ = attn._attn(query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2))
    ref = result.transpose(1, 2).contiguous().flatten(2)
    op = engine._attention(query, key, value, positions[:, -length:], positions, window, 1.0)
    return ref, op.flatten(2)


class _Prefix:
    """One layer of eager prefix state. Each branch appends its own final token."""

    def __init__(self):
        self.past = None

    def update(self, key, value, layer, options):
        if self.past is None:
            self.past = (key, value)
            return self.past
        if key.shape[-2] != 1:
            raise ValueError("decode must append a single key")
        return tuple(
            torch.cat((a, b), dim=-2) for a, b in zip(self.past, (key, value), strict=True)
        )


def _decode_block(block, engine, prefix, states, positions, window):
    """Run the source block with one operator changed at a time on the last token."""
    cache = _Prefix()
    prefix = block(prefix, layer_past=cache)[0]
    source_input = states["source"]
    calls = {"attention": 0, "gelu": 0}

    def attention(q, k, v, mask, heads):
        if mask is not None or heads is not None or k.shape[-2] != positions.shape[1]:
            raise ValueError("expected a contiguous unpadded prefix")
        calls["attention"] += 1
        result = engine._attention(
            q.transpose(1, 2),
            k.transpose(1, 2),
            v.transpose(1, 2),
            positions[:, -1:],
            positions,
            window,
            1.0,
        )
        return result.transpose(1, 2), None

    def activation(gate):
        calls["gelu"] += 1
        return engine._activation(gate, None)

    for name, token in states.items():
        with ExitStack() as stack:
            if name in ("attention", "both"):
                stack.enter_context(patch.object(block.attn.attention, "_attn", attention))
            if name in ("gelu", "both"):
                stack.enter_context(patch.object(block.mlp.act, "forward", activation))
            states[name] = block(token, layer_past=cache)[0]
    if calls != {"attention": 2, "gelu": 2}:
        raise RuntimeError("the requested interventions did not execute")
    if not torch.equal(states["source"], block(source_input, layer_past=cache)[0]):
        raise RuntimeError("source step changed after restoring the operators")
    return prefix


def _decode_logits(config, states, load, tensors):
    """Score the complete vocabulary once for each independently propagated state."""
    from .equivalence import metrics

    norm = load("ln_f.weight"), load("ln_f.bias")
    if "lm_head.weight" in tensors.keys():
        sample = states["source"]
        head = tensors.get_tensor("lm_head.weight").to(device=sample.device, dtype=sample.dtype)
    elif config.tie_word_embeddings:
        head = load("wte.weight")
    else:
        raise ValueError("missing untied output projection")
    scores = {}
    for name, token in states.items():
        hidden = torch.nn.functional.layer_norm(
            token, (config.hidden_size,), *norm, config.layer_norm_epsilon
        )
        scores[name] = torch.nn.functional.linear(hidden, head)[0, 0].float().cpu().numpy()
    ref = scores["source"]
    # The label is the source argmax for sensitivity analysis, not a corpus label.
    return {
        name: dict(
            **metrics(ref, x, int(ref.argmax())),
            logits_sha256=hashlib.sha256(x.tobytes()).hexdigest(),
            top_logit=float(x.max()),
            source_token_logit=float(x[ref.argmax()]),
        )
        for name, x in scores.items()
    }


@torch.inference_mode()
def inspect_blocks(checkpoint, ids, device, dtype, layers=None, *, isolate_decode=False):
    """Load one eager block at a time and isolate the first operator differences."""
    from transformers import GPTNeoConfig
    from transformers.models.gpt_neo.modeling_gpt_neo import GPTNeoBlock

    from aether.runtime.torch_engine import TorchAEGEngine

    config = GPTNeoConfig.from_json_file(str(checkpoint / "config.json"))
    config._attn_implementation = "eager"
    if config.activation_function != "gelu_new" or len(ids) > config.max_position_embeddings:
        raise ValueError("expected GPT-Neo gelu_new and an in-range prefix")
    count = config.num_layers if layers is None else layers
    if not 0 < count <= config.num_layers:
        raise ValueError("invalid layer count")
    if isolate_decode and (len(ids) < 2 or count != config.num_layers):
        raise ValueError("decode isolation requires a prefix and the entire stack")
    # Only bind the operators under test. Never create a second full model
    # or replace the reference hidden state with an approximate candidate.
    engine = object.__new__(TorchAEGEngine)
    engine.torch = torch
    engine.is_alibi = engine.ffn_is_relu = engine.ffn_is_relu2 = False
    engine.is_layernorm = engine.gelu_approximate = True
    engine.attn_logit_softcap = None
    engine.norm_eps = config.layer_norm_epsilon
    engine.num_heads = engine.num_kv_heads = config.num_heads
    engine.compute_dtype = dtype
    positions = torch.arange(len(ids), device=device)[None]
    rows = []
    with safe_open(checkpoint / "model.safetensors", framework="pt", device="cpu") as tensors:
        prefix = "transformer."

        def load(key):
            return tensors.get_tensor(prefix + key).to(device=device, dtype=dtype)

        words = tensors.get_tensor(prefix + "wte.weight")[ids].to(device=device, dtype=dtype)
        hidden = (words + load("wpe.weight")[: len(ids)])[None]
        if isolate_decode:
            states = {name: hidden[:, -1:] for name in ("source", "attention", "gelu", "both")}
            hidden = hidden[:, :-1]
        for layer in range(count):
            block = GPTNeoBlock(config, layer_id=layer).eval()
            state = {key: load(f"h.{layer}.{key}") for key in block.state_dict()}
            block.load_state_dict(state, strict=True, assign=True)
            block.to(device=device, dtype=dtype)
            window = config.window_size if config.attention_layers[layer] == "local" else None
            if isolate_decode:
                hidden = _decode_block(block, engine, hidden, states, positions, window)
                rows.append(
                    dict(
                        layer=layer,
                        attention=config.attention_layers[layer],
                        errors={k: difference(states["source"], v) for k, v in states.items()},
                    )
                )
                del block, state
                continue
            attn = block.attn.attention
            heads = config.num_heads
            width = config.hidden_size
            q, k, v = attn.q_proj, attn.k_proj, attn.v_proj
            normed = block.ln_1(hidden)
            norm = engine._norm(hidden, block.ln_1.weight, block.ln_1.bias)
            packed = engine._matmul(normed, torch.cat([m.weight for m in (q, k, v)]))
            separate = [m(normed) for m in (q, k, v)]
            query, key, value = [x.view(1, len(ids), heads, width // heads) for x in separate]

            context, observed = _attention_pair(engine, attn, query, key, value, positions, window)
            after = hidden + attn.out_proj(context)
            gate = block.mlp.c_fc(block.ln_2(after))
            activation = block.mlp.act(gate)
            candidate = engine._activation(gate, None)
            output = after + block.mlp.c_proj(activation)
            # The decomposed eager reference must match the whole HF block.
            expected, _ = block(hidden)
            if not torch.equal(output, expected):
                raise ValueError(f"eager decomposition mismatch at layer {layer}")
            del _
            errors = {
                "layer_norm": difference(normed, norm),
                "packed_qkv": difference(torch.cat(separate, dim=-1), packed),
                "attention": difference(context, observed),
                "last_query": difference(
                    *_attention_pair(engine, attn, query[:, -1:], key, value, positions, window)
                ),
                "gelu_new": difference(activation, candidate),
            }
            rows.append(
                {"layer": layer, "attention": config.attention_layers[layer], "errors": errors}
            )
            hidden = expected
            del block, state, attn, q, k, v
        if isolate_decode:
            return {"rows": rows, "next_token": _decode_logits(config, states, load, tensors)}
    return rows


def main():
    """Run a content-verified single-device diagnostic."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--checkpoint", type=Path, required=True)
    p.add_argument("--evidence", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--prompt", type=int, default=256, choices=[32, 256, 1024])
    p.add_argument("--position", type=int, default=0)
    p.add_argument("--layers", type=int)
    p.add_argument(
        "--isolate-decode",
        action="store_true",
        help="propagate four final-token paths sharing a frozen eager prefix",
    )
    p.add_argument("--device", choices=["cpu", "cuda:0"], default="cpu")
    p.add_argument("--dtype", choices=["float16", "float32"], default="float32")
    args = p.parse_args()
    if args.out.exists() or args.out.resolve().is_relative_to(args.evidence.resolve()):
        p.error("choose a new output outside the evidence tree")
    torch.set_num_threads(2)
    src, ids = history(args.evidence, args.prompt, args.position)
    for name in ("config.json", "model.safetensors"):
        if digest(args.checkpoint / name) != src["files"][name]:
            raise ValueError(f"content mismatch for {name}")
    hardware = check_device() if args.device != "cpu" else {"device": "cpu"}
    observations = inspect_blocks(
        args.checkpoint,
        ids,
        args.device,
        getattr(torch, args.dtype),
        args.layers,
        isolate_decode=args.isolate_decode,
    )
    import transformers

    import aether.runtime.torch_engine as runtime

    result = {
        "source": src["revision"],
        "weights": src["files"]["model.safetensors"],
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "executor_sha256": digest(Path(runtime.__file__)),
        "diagnostic_sha256": digest(Path(__file__)),
        "dtype": args.dtype,
        "hardware": hardware,
        "prompt": args.prompt,
        "position": args.position,
        "ids": ids,
        "history_sha256": hashlib.sha256(str(ids).encode()).hexdigest(),
        "mode": "isolated_decode" if args.isolate_decode else "fixed_inputs",
        **(observations if args.isolate_decode else {"rows": observations}),
    }
    save(args.out, result)
    rows = result["rows"]
    for name in rows[0]["errors"]:
        diffs = [r["errors"][name]["max_abs"] for r in rows]
        print(
            name,
            "first changed layer",
            next((i for i, x in enumerate(diffs) if x), None),
            "largest absolute error",
            max(diffs),
        )


if __name__ == "__main__":
    main()
