# Model-family validation matrix

A registry label and a successful fixture answer different questions. The fixture exercises the actual Hugging Face class with small generated weights, a fixed probe, FP32 admission, integrity and a CPU reload. It cannot certify arbitrary checkpoints, hardware or variants. In particular, passing a small probe never upgrades a known-incorrect registry entry. The runner invoked the actual workers in one Python process, so the separate-process launch and RAM limits were not tested here.

| Family | Class | Registry | Fixture task | CPU compile, both executors and reload | Scope and cautions |
|---|---|---|---|---|---|
| llama | decoder | parity_verified | causal | ok | GQA · SwiGLU · RMSNorm · RoPE — the baseline block |
| qwen2 | decoder | parity_verified | causal | ok | GQA · SwiGLU; a declared sliding window applies only where the per-layer schedule enables it |
| qwen3 | decoder | parity_verified | causal | ok | per-head Q/K normalization · checkpoint-declared head_dim decoupled from hidden_size / heads |
| qwen3_moe | decoder | parity_verified | causal | ok | routed experts without top-k renormalization (norm_topk_prob: false) |
| mistral | decoder | parity_verified | causal | ok | GQA · SwiGLU |
| mixtral | decoder | parity_verified | causal | ok | top-2 of 8 routed experts with top-k renormalization |
| gemma2 | decoder | parity_verified | causal | ok | ×√H embedding scale · (1+w) norms · sandwich norm · query_pre_attn_scalar attention scale · attention and final logit soft-caps · GeGLU |
| gemma3 | decoder | parity_verified | causal | ok | all of Gemma 2 plus a separate rotary base for sliding-window layers |
| gpt2 | decoder | parity_verified | causal | ok | MHA · Conv1D weight layout · GELU-tanh · learned absolute positions · LayerNorm |
| gpt_neo | decoder | parity_verified | causal | ok | unscaled attention (no 1/√d) · local/global layer schedule expanded from the grouped attention_types form |
| gpt_neox | decoder | parity_verified | causal | ok | 25% partial rotary · per-head-interleaved fused QKV · parallel residual · exact-erf GELU |
| gptj | decoder | parity_verified | causal | ok | interleaved (rotate-every-two) rotary · partial rotary · parallel residual |
| phi3 | decoder | parity_verified | causal | ok | fused QKV in one contiguous projection · SwiGLU · LongRoPE factor tables keyed on the pretrained context length |
| falcon | decoder | parity_verified | causal | ok | per-KV-group interleaved fused QKV · parallel residual · single or dual block norms · legacy multi_query with one KV head |
| bloom | decoder | parity_verified | causal | ok | ALiBi positions · per-head-interleaved fused QKV · embedding LayerNorm · tanh GELU with no declared activation |
| mpt | decoder | parity_verified | causal | ok | ALiBi · d_model / n_heads / n_layers config spellings · nested attn_config · optional QKV clipping · exact GELU · LayerNorm |
| starcoder2 | decoder | parity_verified | causal | ok | GQA · GELU-tanh · layer_types sliding-window schedule |
| cohere | decoder | parity_verified | causal | ok | interleaved rotary · logit_scale · parallel residual · one block norm |
| olmo2 | decoder | parity_verified | causal | ok | post-norm block (norms on sublayer outputs) · full-projection Q/K norm |
| olmoe | decoder | parity_verified | causal | ok | pre-norm · full-projection Q/K norm · experts without top-k renormalization |
| stablelm | decoder | parity_verified | causal | ok | 25% partial rotary |
| granite | decoder | parity_verified | causal | ok | explicit embedding / residual / attention / logit multipliers (logits_scaling expressed as one logit multiplier) |
| exaone4 | decoder | parity_verified | causal | ok | post-norm · per-head Q/K norm · NoPE global layers (rotary applied only on sliding-window layers) |
| smollm3 | decoder | parity_verified | causal | ok | interleaved NoPE layers among RoPE layers via the no_rope_layers enable flags |
| glm4 | decoder | parity_verified | causal | ok | interleaved rotary · 50% partial rotary · GLM-spelled sandwich norm |
| nemotron | decoder | parity_verified | causal | ok | LayerNorm1P ((1+w) LayerNorm) · squared-ReLU FFN · 50% partial rotary |
| bert | encoder | runs | encoder | ok | bidirectional self-attention · learned absolute positions · LayerNorm · GELU FFN · no KV cache round-trip tested; not per-logit gated against Transformers |
| roberta | encoder | runs | encoder | ok | BERT block with a position offset of 2 and byte-level BPE round-trip tested; not per-logit gated against Transformers |
| deberta | encoder | runs | encoder | ok | absolute positions with content-only attention and LayerNorm Only full-width absolute attention is executable. Relative attention, convolution and talking heads are unsupported, including common v3 checkpoints. |
| electra | encoder | runs | encoder | ok | BERT block with a separate embedding size and projection CPU hidden state comparisons on small equal-width and projected embeddings. |
| albert | encoder | runs | encoder | ok | cross-layer weight sharing · factorized embedding projection CPU hidden state and pooler comparisons on small shared-group fixtures. |
| t5 | encoder_decoder | runs | seq2seq | ok | cross-attention · relative-attention position buckets · gated or plain ReLU FFN · RMSNorm without bias round-trip tested; not per-logit gated against Transformers |
| mamba | ssm_hybrid | known_incorrect | causal | ok | selective scan with input-dependent Δ, B, C · depthwise causal conv · no attention historical cosine ≈ 0.97. Small CPU fixtures pass after scan fixes. Trained checkpoints still require qualification. |
| mamba2 | ssm_hybrid | known_incorrect | causal | ok | state-space duality with n_heads × headdim channel geometry and n_groups shared B/C historical cosine ≈ 0.21. Small CPU fixtures pass after SSD fixes. Trained checkpoints still require qualification. |
| rwkv | ssm_hybrid | known_incorrect | causal | ok | time-mix / channel-mix recurrence with per-channel decay small RWKV-4 scalar recurrence fixtures pass on CPU. RWKV-7 matrix-state checkpoints are unsupported. |
| jamba | ssm_hybrid | known_incorrect | causal | ok | per-layer attention/SSM schedule from layers_block_type or attn_layer_period · MoE FFN on a subset of layers small Jamba fixtures use the source CPU scan. Other hybrids and trained checkpoints require separate qualification. |
| deepseek_mla | decoder | unsupported | – | unsupported | multi-head latent attention with k_rope fused into kv_a_proj · shared experts alongside routed · sigmoid group-limited routing the MLA engine does not yet reconstruct the fused projection contract; compile fails on kv_a_proj |
| minimax | decoder | unsupported | – | unsupported | lightning attention alternating linear and softmax layers a distinct architecture class with no engine |
| vlm | multimodal | unsupported | – | unsupported | ViT or native-resolution vision encoder · projector · interleaved image/text token stream detected and ingested, but there is no verified execution contract for the vision tower |
| whisper | multimodal | unsupported | – | unsupported | Conv1D audio front-end · encoder-decoder cross-attention · log-Mel feature extraction detected and ingested, but there is no verified execution contract for the audio front-end |

## What the 36 fixtures established

The [72 executor observations](tables/fixture-metrics.csv) come from the underlying admission reports. Thirty causal models and T5 produced eight greedy IDs each. Native matched 248 of 248 reference decisions and Torch CPU matched 248 of 248 on the same prompts. The largest observed absolute logit errors across these probes were 2.8611e-6 and 2.7419e-6 respectively, both on Mamba2. Five encoder fixtures instead compared all twelve hidden-state positions. The maximum absolute differences across these five were 7.1526e-7 and 9.5368e-7. No generated-ID score is assigned to an encoder.

These are one configuration per family, a compiler admission sample and a successful CPU load. They do not test every family on every batch size, prove response quality for trained recurrent checkpoints or assign a performance ranking.

See [the machine-readable matrix](tables/family-matrix.csv), [per-family measurements](tables/admission.json) and [trained checkpoint coverage](Aether-Model-Family-Compatibility-Audit.md).
