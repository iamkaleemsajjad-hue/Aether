# Model coverage and compatibility

The [40-entry registry audit](Aether-Model-Family-Validation-Matrix.md) records the family, task, declared status and measured fixture result. [Machine-readable details](tables/family-matrix.csv) include aliases, example models, restrictions and the reference class. Alias strings are detection hints. They are not additional validated models.

## Trained checkpoints in this round

| Checkpoint and immutable source | Architecture and evidence | Limits |
|---|---|---|
| [Pythia-70M](https://huggingface.co/EleutherAI/pythia-70m/tree/a39f36b100fe8a5377810d56c3f4789b9c53ac42) | GPT-NeoX. Reused the previously admitted local FP32 artifact. Six layers, width 512. F32 GGUF validation covered 76 learned tensors and 70,426,624 elements. | The earlier compile is distinct from these timings. The external KVLM architecture list excludes GPT-NeoX. |
| [Pythia-14M](https://huggingface.co/EleutherAI/pythia-14m/tree/cf967c0a9a04383db6f7b1108d86b2962634b4ac) | GPT-NeoX. Fresh FP32 compilation and admission took 22.12 s. Six layers, width 128. Verified 76 GGUF tensors and 14,067,712 elements. | Same family as 70M, a different projection shape. A faster isolated projection did not ensure faster request latency. |
| [Tiny-LLM](https://huggingface.co/arnir0/Tiny-LLM/tree/b784a70a5e6908c9148820a245d60a3347279868) | Llama-style GQA. One layer, width 192, two query heads and one KV head. Fresh FP32 compilation and admission took 48.72 s. Inversely permuted Q/K and checked [all 12 tensors](tables/tiny-weights.json), 12,988,992 elements. | Early attempts hit the RAM preflight or lacked tokenizer.model. The successful run included the original tokenizer asset and intact admission checks. The Vulkan experiment required an external loader adjustment. |
| [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/c9745ed1d9f207416be6d2e6f8de32d1f16199bf) | BERT-family encoder. Checked a previously admitted AEG against the original eager model at 128, 256 and 512 positions. [Hidden and pooled errors](tables/mini-long.json) were at most 2.862e-6 and 1.342e-7. | Replayed token histories. No sentence-embedding pipeline or text-generation ranking. |

Both new model compilations used the working snapshot from before the host-storage lifetime change recorded in the [admission receipts](tables/trained-admission.json). The later executor changes affect private load-time representation. They do not rewrite the artifacts. A final CPU replay validates each package and its source binding again.

## How to interpret the other families

* The 26 decoder families labeled parity_verified exercised small causal tasks. Attention patterns range from full or partial RoPE to learned positions and ALiBi. Check per-head Q/K normalization, tied and untied embeddings, sliding schedules, residual topology and activation against the exact checkpoint before selecting any specialized lowering.
* The five encoder families and T5 retain the runs label. Encoder outputs require hidden-state and optional pooler comparisons. T5 requires the original source sequence, decoder prefix and cross-attention state. Neither path belongs in a decoder-only token-rate ranking.
* Mamba, Mamba2, RWKV and Jamba retain known_incorrect. Their small probes passed, which does not resolve long state evolution, checkpoint-specific operations or mixed attention/recurrent behavior. They are ineligible for the new dense lookup experiment.
* DeepSeek MLA, MiniMax, generic VLM and Whisper remain unsupported entries. A dense decoder, generic causal loader or Torch fallback cannot certify these tasks.

## Trained batch and context follow-up

The [additional replay](Aether-Extended-Numerical-Replay.md#additional-trained-stress-tests) used all three decoder checkpoints on 256, 512 and up to 1,024 prefix tokens. It also used distinct equal-length prompts in Torch batches of 2, 4, 8 and 16. All tested greedy IDs matched. Native batch generation was outside this interface. No batch speed or real-corpus quality result follows.

## Regression boundaries

The registry exercise used one tiny configuration per executable family, a short fixed probe, FP32 CPU admission and reload. It covered 36 fixtures, not 36 trained checkpoints. No new GPU, large-batch, long-context, quantized or full-corpus qualification attaches to those fixtures. Historical real-model runs, including SmolLM2, GPT-Neo and Qwen, are separate evidence. There is no new rate for those three in the current comparison.
