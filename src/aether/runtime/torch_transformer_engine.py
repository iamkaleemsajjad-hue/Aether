"""Portable PyTorch executors for encoder and encoder-decoder AEGs.

These implementations mirror the model-generic NumPy reference engines.  They
keep authenticated AEG tensors on the selected PyTorch device and intentionally
avoid importing a model family's Transformers class.
"""

from __future__ import annotations

from typing import Any, Iterator

import numpy as np

from aether.runtime.sampling import _mask_device_logits
from aether.runtime.seq2seq_engine import _cross_projection_slots
from aether.runtime.stopping import stop_token_set
from aether.runtime.torch_engine import _greedy_token_ids, _resolve_device


class TorchEncoderAEGEngine:
    """Device-resident BERT-style bidirectional encoder."""

    def __init__(self, source_engine: Any, device: str, devices: list[str] | None = None) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("PyTorch is required for portable encoder execution") from exc
        self.torch = torch
        self.device = _resolve_device(torch, device)
        self.devices = [_resolve_device(torch, value) for value in (devices or [device])]
        self.source_engine = source_engine
        self.weights = source_engine.weights
        self.num_heads = int(source_engine.num_heads)
        self.head_dim = int(source_engine.head_dim)
        self.layer_devices = [self.devices[index % len(self.devices)] for index in range(len(self.weights.layers))]
        self.embedding = self._tensor(self.weights.embedding)
        self.position_embedding = self._tensor(self.weights.position_embedding)
        self.token_type_embedding = self._optional(self.weights.token_type_embedding)
        self.embedding_projection = self._optional(self.weights.embedding_projection)
        self.embedding_projection_bias = self._optional(self.weights.embedding_projection_bias)
        self.embedding_norm = self._tensor(self.weights.embedding_norm)
        self.embedding_norm_bias = self._optional(self.weights.embedding_norm_bias)
        self.pooler = self._optional(self.weights.pooler)
        self.pooler_bias = self._optional(self.weights.pooler_bias)
        self.layers: list[dict[str, Any | None]] = []
        # ALBERT can revisit one physical block many times. Only replicate
        # when an explicit device placement actually crosses devices.
        shared = {}
        for index, layer in enumerate(self.weights.layers):
            layer_device = self.layer_devices[index]
            key = (id(layer), layer_device)
            if key in shared:
                self.layers.append(shared[key])
                continue
            self.layers.append({
                name: self._tensor(getattr(layer, name), layer_device)
                for name in (
                    "q_proj", "k_proj", "v_proj", "o_proj", "attention_norm",
                    "intermediate_proj", "output_proj", "output_norm",
                )
            } | {
                f"{name}_bias": self._optional(getattr(layer, f"{name.removesuffix('_proj')}_bias", None), layer_device)
                for name in (
                    "q_proj", "k_proj", "v_proj", "o_proj", "intermediate_proj",
                    "output_proj", "attention_norm", "output_norm",
                )
            })
            shared[key] = self.layers[-1]

    def _tensor(self, value: Any, device: Any | None = None) -> Any:
        return self.torch.as_tensor(np.asarray(value, dtype=np.float32), device=device or self.device)

    def _optional(self, value: Any | None, device: Any | None = None) -> Any | None:
        return None if value is None else self._tensor(value, device)

    def _linear(self, value: Any, weight: Any, bias: Any | None = None) -> Any:
        return self.torch.nn.functional.linear(value, weight, bias)

    def _norm(self, value: Any, weight: Any, bias: Any | None = None) -> Any:
        mean = value.mean(dim=-1, keepdim=True)
        centered = value - mean
        variance = centered.pow(2).mean(dim=-1, keepdim=True)
        result = centered / self.torch.sqrt(variance + float(self.weights.norm_eps)) * weight
        return result if bias is None else result + bias

    def encode(
        self, input_ids: Any, attention_mask: Any | None = None,
        token_type_ids: Any | None = None,
    ) -> np.ndarray:
        hidden = self._encode_device(input_ids, attention_mask, token_type_ids)
        return hidden.float().cpu().numpy()

    def _encode_device(self, input_ids: Any, attention_mask: Any, token_type_ids: Any) -> Any:
        """Validate host metadata once. Keep hidden states on device through pooling."""
        torch = self.torch
        host = np.asarray(input_ids, dtype=np.int64)
        if host.ndim == 1:
            host = host[None, :]
        if host.ndim != 2 or not host.size:
            raise ValueError("input_ids must be a non-empty [batch, sequence] array")
        if host.min() < 0 or host.max() >= self.embedding.shape[0]:
            raise ValueError("input_ids contain a token outside the AEG vocabulary")
        batch, sequence = host.shape
        if sequence > self.position_embedding.shape[0]:
            raise ValueError("sequence length exceeds the compiled position embedding table")
        mask = None
        if attention_mask is not None:
            mask = np.asarray(attention_mask, dtype=bool)
            if mask.shape != host.shape:
                raise ValueError("attention_mask shape must match input_ids")
        types = None
        if token_type_ids is not None:
            types = np.asarray(token_type_ids, dtype=np.int64)
            if types.shape != host.shape:
                raise ValueError("token_type_ids shape must match input_ids")
            type_count = 1 if self.token_type_embedding is None else self.token_type_embedding.shape[0]
            if types.min() < 0 or types.max() >= type_count:
                raise ValueError("token_type_ids contain an invalid segment id")
        elif self.token_type_embedding is not None and not self.token_type_embedding.shape[0]:
            raise ValueError("token_type_ids contain an invalid segment id")

        pad = self.weights.position_padding_idx
        if pad is None:
            positions = self.position_embedding[:sequence].unsqueeze(0)
        else:
            nonpad = host != pad
            indices = nonpad.cumsum(axis=1) * nonpad + pad
            if indices.max() >= self.position_embedding.shape[0]:
                raise ValueError("encoder position exceeds the compiled position table")
            positions = self.position_embedding[torch.as_tensor(indices, device=self.device)]
        ids = torch.as_tensor(host.reshape(-1), device=self.device)
        hidden = self.embedding.index_select(0, ids).reshape(batch, sequence, -1)
        if self.token_type_embedding is not None and types is None:
            hidden += self.token_type_embedding[0]
        elif self.token_type_embedding is not None:
            index_ids = torch.as_tensor(types.reshape(-1), device=self.device)
            hidden += self.token_type_embedding.index_select(0, index_ids).reshape(batch, sequence, -1)
        hidden += positions
        del positions
        live = None if mask is None else torch.as_tensor(mask, device=self.device)
        blocked = None if live is None else ~live[:, None, None, :]
        with torch.no_grad():
            hidden = self._norm(hidden, self.embedding_norm, self.embedding_norm_bias)
            if self.embedding_projection is not None:
                hidden = self._linear(hidden, self.embedding_projection, self.embedding_projection_bias)
            for index, layer in enumerate(self.layers):
                hidden = hidden.to(self.layer_devices[index])
                q = self._linear(hidden, layer["q_proj"], layer["q_proj_bias"]).reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
                k = self._linear(hidden, layer["k_proj"], layer["k_proj_bias"]).reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
                v = self._linear(hidden, layer["v_proj"], layer["v_proj_bias"]).reshape(batch, sequence, self.num_heads, self.head_dim).transpose(1, 2)
                if self.weights.scale_operand == "query":
                    q.div_(np.sqrt(self.head_dim))
                elif self.weights.scale_operand == "key":
                    k.div_(np.sqrt(self.head_dim))
                scores = torch.matmul(q, k.transpose(-1, -2))
                if self.weights.scale_operand == "scores":
                    scores.div_(np.sqrt(self.head_dim))
                if blocked is not None:
                    scores.masked_fill_(blocked.to(hidden.device), torch.finfo(scores.dtype).min)
                # CPU softmax can replace the dead, non-aliased score matrix.
                # Keep accelerator dispatch independent of CPU out= support.
                if scores.device.type == "cpu":
                    torch.softmax(scores, dim=-1, out=scores)
                else:
                    scores = torch.softmax(scores, dim=-1)
                attended = torch.matmul(scores, v).transpose(1, 2).reshape(batch, sequence, -1)
                del scores, q, k, v
                attention = self._linear(attended, layer["o_proj"], layer["o_proj_bias"])
                hidden = self._norm(hidden + attention, layer["attention_norm"], layer["attention_norm_bias"])
                intermediate = self._linear(hidden, layer["intermediate_proj"], layer["intermediate_proj_bias"])
                intermediate = torch.nn.functional.gelu(
                    intermediate, approximate="tanh" if self.weights.gelu_approximate else "none"
                )
                output = self._linear(intermediate, layer["output_proj"], layer["output_proj_bias"])
                hidden = self._norm(hidden + output, layer["output_norm"], layer["output_norm_bias"])
        hidden = hidden.to(self.device)
        if live is not None:
            hidden = hidden * live[:, :, None]
        return hidden

    def pooled(self, input_ids: Any, attention_mask: Any | None = None, token_type_ids: Any | None = None) -> np.ndarray:
        if self.pooler is None:
            raise ValueError("This encoder has no trained pooler. Use encode() for token representations.")
        value = self._encode_device(input_ids, attention_mask, token_type_ids)[:, 0, :]
        with self.torch.no_grad():
            pooled = self.torch.tanh(self._linear(value, self.pooler, self.pooler_bias))
        return pooled.float().cpu().numpy()

    def embed(self, input_ids: Any, attention_mask: Any | None = None, token_type_ids: Any | None = None) -> list[list[float]]:
        return self.pooled(input_ids, attention_mask, token_type_ids).tolist()


class TorchSeq2SeqAEGEngine:
    """Device-resident T5-style encoder-decoder executor."""

    def __init__(self, source_engine: Any, device: str, devices: list[str] | None = None) -> None:
        try:
            import torch
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("PyTorch is required for portable seq2seq execution") from exc
        self.torch = torch
        self.device = _resolve_device(torch, device)
        self.devices = [_resolve_device(torch, value) for value in (devices or [device])]
        self.source_engine = source_engine
        self.embedding = self._tensor(source_engine.embedding)
        self.encoder_final_norm = self._tensor(source_engine.encoder_final_norm)
        self.final_norm = self._tensor(source_engine.final_norm)
        self.lm_head = self._tensor(source_engine.lm_head)
        self.num_heads = int(source_engine.num_heads)
        self.head_dim = int(source_engine.head_dim)
        self.norm_eps = float(source_engine.norm_eps)
        self.ffn_type = str(source_engine.ffn_type).lower()
        self.tie_word_embeddings = bool(source_engine.tie_word_embeddings)
        self.relative_attention_num_buckets = int(source_engine.relative_attention_num_buckets)
        self.relative_attention_max_distance = int(source_engine.relative_attention_max_distance)
        all_layers = list(source_engine.encoder_layers) + list(source_engine.decoder_layers)
        self.layer_devices = [self.devices[index % len(self.devices)] for index in range(len(all_layers))]
        self.encoder_layers = [self._convert_layer(layer, self.layer_devices[index]) for index, layer in enumerate(source_engine.encoder_layers)]
        decoder_offset = len(self.encoder_layers)
        self.decoder_layers = [self._convert_layer(layer, self.layer_devices[decoder_offset + index]) for index, layer in enumerate(source_engine.decoder_layers)]

    def _tensor(self, value: Any, device: Any | None = None) -> Any:
        return self.torch.as_tensor(np.asarray(value, dtype=np.float32), device=device or self.device)

    def _optional(self, value: Any | None, device: Any | None = None) -> Any | None:
        return None if value is None else self._tensor(value, device)

    def _convert_layer(self, layer: Any, device: Any) -> dict[str, Any | None]:
        result = {name: self._tensor(getattr(layer, name), device) for name in layer.__dataclass_fields__ if getattr(layer, name) is not None}
        for name in ("relative_bias", "ffn_in_0", "ffn_in_1"):
            result[name] = self._optional(getattr(layer, name, None), device)
        return result

    def _norm(self, x: Any, weight: Any) -> Any:
        return x * self.torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.norm_eps) * weight

    def _linear(self, x: Any, weight: Any) -> Any:
        return self.torch.nn.functional.linear(x, weight)

    def _relative_bucket(self, relative: Any, bidirectional: bool) -> Any:
        buckets = self.relative_attention_num_buckets
        if buckets <= 0:
            return self.torch.zeros_like(relative, dtype=self.torch.long)
        result = self.torch.zeros_like(relative, dtype=self.torch.long)
        half = buckets // 2 if bidirectional else buckets
        if bidirectional:
            result = (relative > 0).to(self.torch.long) * half
            relative = relative.abs()
        else:
            relative = -self.torch.minimum(relative, self.torch.zeros_like(relative))
        max_exact = max(1, half // 2)
        is_small = relative < max_exact
        large = max_exact + (
            self.torch.log(self.torch.maximum(relative, self.torch.tensor(max_exact, device=relative.device, dtype=relative.dtype)) / max_exact)
            / np.log(self.relative_attention_max_distance / max_exact) * max(1, half - max_exact)
        ).to(self.torch.long)
        return result + self.torch.where(is_small, relative, self.torch.minimum(large, torch_full_like(self.torch, half - 1, relative)))

    def _relative_bias(self, length: int, table: Any | None, bidirectional: bool) -> Any | None:
        """Bucket each signed displacement once per stack and execution device."""
        if table is None or table.ndim != 2:
            return None
        offsets = self.torch.arange(1 - length, length, device=table.device)
        return table[self._relative_bucket(offsets, bidirectional)]

    @staticmethod
    def _expand_bias(bands: Any, length: int) -> Any:
        # Torch has no negative-stride views. Only the flipped bias is dense,
        # and it dies after the add. Never retain a quadratic cache.
        return bands.unfold(0, length, 1).flip(0).permute(1, 0, 2)

    def _attention(
        self, q: Any, k: Any, v: Any, *, bands: Any | None = None,
        causal_positions: Any | None = None,
    ) -> Any:
        torch = self.torch
        qh = q.reshape(q.shape[0], self.num_heads, self.head_dim).transpose(0, 1)
        kh = k.reshape(k.shape[0], self.num_heads, self.head_dim).transpose(0, 1)
        vh = v.reshape(v.shape[0], self.num_heads, self.head_dim).transpose(0, 1)
        scores = torch.matmul(qh, kh.transpose(-1, -2))
        if causal_positions is not None:
            scores.masked_fill_(causal_positions[None, :] > causal_positions[:, None], -torch.inf)
        if bands is not None:
            scores.add_(self._expand_bias(bands, q.shape[0]))
        context = torch.matmul(torch.softmax(scores, dim=-1), vh)
        return context.transpose(0, 1).reshape(q.shape[0], -1)

    def _activation(self, x: Any) -> Any:
        if self.ffn_type in {"gelu", "gatedgelu", "geglu"}:
            return 0.5 * x * (1.0 + self.torch.tanh(np.sqrt(2.0 / np.pi) * (x + 0.044715 * x.pow(3))))
        if self.ffn_type in {"relu", "relu2"}:
            value = self.torch.relu(x)
            return value * value if self.ffn_type == "relu2" else value
        return x

    def _ffn(self, x: Any, layer: dict[str, Any | None]) -> Any:
        if layer.get("ffn_in_0") is not None and layer.get("ffn_in_1") is not None:
            value = self._activation(self._linear(x, layer["ffn_in_0"])) * self._linear(x, layer["ffn_in_1"])
        else:
            value = self._activation(self._linear(x, layer["ffn_in"]))
        return self._linear(value, layer["ffn_out"])

    def _encode(self, ids: Any) -> Any:
        hidden = self.embedding.index_select(0, ids)
        bands = {}
        for index, layer in enumerate(self.encoder_layers):
            hidden = hidden.to(self.layer_devices[index])
            if hidden.device not in bands:
                table = self.encoder_layers[0].get("relative_bias")
                bands[hidden.device] = self._relative_bias(
                    ids.numel(), None if table is None else table.to(hidden.device), True,
                )
            normed = self._norm(hidden, layer["norm1"])
            context = self._attention(
                self._linear(normed, layer["q"]), self._linear(normed, layer["k"]),
                self._linear(normed, layer["v"]), bands=bands[hidden.device],
            )
            hidden = hidden + self._linear(context, layer["o"])
            hidden = hidden + self._ffn(self._norm(hidden, layer["norm2"]), layer)
        return self._norm(hidden.to(self.device), self.encoder_final_norm)

    def _decode(
        self, ids: Any, encoder_hidden: Any,
        cross_cache: list[tuple[Any, Any] | None] | None = None,
    ) -> Any:
        hidden = self.embedding.index_select(0, ids)
        positions, bands = {}, {}
        decoder_offset = len(self.encoder_layers)
        for index, layer in enumerate(self.decoder_layers):
            hidden = hidden.to(self.layer_devices[decoder_offset + index])
            if hidden.device not in bands:
                positions[hidden.device] = self.torch.arange(ids.numel(), device=hidden.device)
                table = self.decoder_layers[0].get("relative_bias")
                bands[hidden.device] = self._relative_bias(
                    ids.numel(), None if table is None else table.to(hidden.device), False,
                )
            encoder_hidden = encoder_hidden.to(hidden.device)
            normed = self._norm(hidden, layer["self_norm"])
            context = self._attention(
                self._linear(normed, layer["self_q"]), self._linear(normed, layer["self_k"]),
                self._linear(normed, layer["self_v"]), bands=bands[hidden.device],
                causal_positions=positions[hidden.device],
            )
            hidden = hidden + self._linear(context, layer["self_o"])
            normed = self._norm(hidden, layer["cross_norm"])
            query = self._linear(normed, layer["cross_q"])
            pair = cross_cache[index] if cross_cache and index < len(cross_cache) else None
            if pair is None:
                pair = (
                    self._linear(encoder_hidden, layer["cross_k"]),
                    self._linear(encoder_hidden, layer["cross_v"]),
                )
                if cross_cache and index < len(cross_cache):
                    cross_cache[index] = pair
            cross = self._attention(query, *pair)
            del query, pair
            hidden = hidden + self._linear(cross, layer["cross_o"])
            hidden = hidden + self._ffn(self._norm(hidden, layer["ffn_norm"]), layer)
        hidden = self._norm(hidden.to(self.device), self.final_norm)
        if self.tie_word_embeddings:
            hidden = hidden * (self.embedding.shape[1] ** -0.5)
        return self._linear(hidden, self.lm_head)

    def forward(self, token_ids: Any, **_: Any) -> tuple[np.ndarray, None]:
        host = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        if not host.size or host.min() < 0 or host.max() >= self.embedding.shape[0]:
            raise ValueError("encoder input IDs are empty or outside the compiled vocabulary")
        ids = self.torch.as_tensor(host, device=self.device)
        with self.torch.no_grad():
            logits = self._decode(self.torch.zeros(1, dtype=self.torch.long, device=self.device), self._encode(ids))
        return logits.float().cpu().numpy(), None

    def generate(self, prompt_ids: Any, max_tokens: int = 16, temperature: float = 0.0, top_k: int = 0, top_p: float = 1.0, eos_token_id: int | None = None, grammar_session: Any | None = None, **_: Any) -> list[int]:
        # Normalized once per request: a checkpoint may declare several stop
        # ids (an instruct model's turn delimiter is often not its eos_token),
        # and every engine must agree on what stopping means.
        stops = stop_token_set(eos_token_id)
        if max_tokens < 1:
            raise ValueError("max_tokens must be positive")
        host = np.asarray(prompt_ids, dtype=np.int64).reshape(-1)
        if not host.size:
            raise ValueError("generation requires prompt ids")
        if host.min() < 0 or host.max() >= self.embedding.shape[0]:
            raise ValueError("encoder input IDs are outside the compiled vocabulary")
        prompt = self.torch.as_tensor(host, device=self.device)
        with self.torch.no_grad():
            encoded = self._encode(prompt)
            decoder_ids = [0]
            generated: list[int] = []
            # The tensor list belongs to this call, not the engine. Keep
            # accelerator, autocast and externally overridden paths unchanged.
            slots = 0
            if (
                self.device.type == "cpu"
                and all(device.type == "cpu" for device in self.devices)
                and encoded.dtype == self.torch.float32
                and not self.torch.is_autocast_enabled("cpu")
                and getattr(self._decode, "__func__", None) is TorchSeq2SeqAEGEngine._decode
            ):
                slots = _cross_projection_slots(
                    encoded.shape[0], self.num_heads, self.head_dim,
                    len(self.decoder_layers), max_tokens,
                )
            cross_cache: list[tuple[Any, Any] | None] = [None] * slots
            for _ in range(int(max_tokens)):
                prefix = self.torch.as_tensor(decoder_ids, dtype=self.torch.long, device=self.device)
                if cross_cache:
                    logits = self._decode(prefix, encoded, cross_cache)[-1]
                else:
                    logits = self._decode(prefix, encoded)[-1]
                if grammar_session is not None:
                    logits = _mask_device_logits(
                        logits, grammar_session, self.torch, -self.torch.finfo(logits.dtype).max
                    )
                if temperature <= 0:
                    token = int(_greedy_token_ids(self.torch, logits).item())
                else:
                    probs = self.torch.softmax(logits / float(temperature), dim=-1)
                    token = int(self.torch.multinomial(probs, 1).item())
                    del probs
                del logits  # Do not keep the full previous prefix alive during the next step.
                if grammar_session is not None and grammar_session.advance(token) < 0:
                    raise ValueError("the portable seq2seq executor produced a token rejected by the grammar FSM")
                generated.append(token)
                decoder_ids.append(token)
                if grammar_session is not None and getattr(grammar_session, "is_accepting", lambda: False)():
                    break
                if token in stops:
                    break
            return generated

    def generate_iter(self, prompt_ids: Any, max_tokens: int = 16, **kwargs: Any) -> Iterator[int]:
        yield from self.generate(prompt_ids, max_tokens=max_tokens, **kwargs)

    def generate_with_cache(self, prompt_ids: Any, max_tokens: int = 16, **kwargs: Any) -> tuple[list[int], None]:
        return self.generate(prompt_ids, max_tokens=max_tokens, **kwargs), None


def torch_full_like(torch: Any, value: int, reference: Any) -> Any:
    """Create a scalar-shaped tensor with the same dtype/device as reference."""
    return torch.full_like(reference, value)
