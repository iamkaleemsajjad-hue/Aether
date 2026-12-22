# CPU fixture results by family

These are synthetic FP32 measurements on one AVX2 host. The labels come from
the registry. Each row represents a single seeded fixture. For example, the
T5 row covers T5 only. None of the model sizes or trained variants in the
registry names inherit a performance claim from these results.

Each table shows the median warm request time before and after in milliseconds.
The ratio is the median of 24 individually paired before/after ratios. It can
differ from the quotient of the two time columns. The last column counts
lower-latency pairs and describes the direction of the two 12-pair runs.
Faster and slower require the two run medians to agree in direction. Mixed
means they disagreed. There is no pass threshold based on elapsed time.

The timing workload uses 16 input IDs and eight generated IDs, or a single
encoder forward on the 16 input IDs. Both versions used the same artifact.
See the [protocol and limitations](../Aether-Runtime-Portability.md) and the
[measurements and per-run quartiles](runtime-family-regression.csv).

## Native and NumPy CPU

| Registry family | Reference check | Before → after (ms) | Paired ratio | Lower latency and direction |
| --- | --- | ---: | ---: | --- |
| Llama 3.x | Decoder logits and IDs | 51.21 → 49.18 | 1.084× | 16/24, faster |
| Qwen 2 / 2.5 | Decoder logits and IDs | 78.84 → 48.44 | 1.331× | 18/24, faster |
| Qwen 3 | Decoder logits and IDs | 99.66 → 60.80 | 1.344× | 17/24, faster |
| Qwen 3 MoE | Decoder logits and IDs | 40.29 → 28.84 | 1.315× | 23/24, faster |
| Mistral | Decoder logits and IDs | 32.18 → 38.03 | 1.224× | 19/24, faster |
| Mixtral | Decoder logits and IDs | 38.67 → 28.78 | 1.325× | 20/24, faster |
| Gemma 2 | Decoder logits and IDs | 42.67 → 31.01 | 1.551× | 21/24, faster |
| Gemma 3 (text) | Decoder logits and IDs | 36.68 → 31.93 | 1.347× | 19/24, faster |
| GPT-2 | Decoder logits and IDs | 27.52 → 25.22 | 0.905× | 10/24, mixed |
| GPT-Neo | Decoder logits and IDs | 31.61 → 31.34 | 0.974× | 9/24, slower |
| GPT-NeoX | Decoder logits and IDs | 42.57 → 39.13 | 0.986× | 12/24, mixed |
| GPT-J | Decoder logits and IDs | 27.04 → 20.19 | 1.081× | 15/24, faster |
| Phi-3 / Phi-4 | Decoder logits and IDs | 25.84 → 23.32 | 1.332× | 16/24, faster |
| Falcon | Decoder logits and IDs | 29.34 → 30.85 | 1.126× | 15/24, faster |
| BLOOM | Decoder logits and IDs | 35.00 → 32.08 | 1.027× | 14/24, mixed |
| MPT | Decoder logits and IDs | 17.24 → 15.92 | 1.051× | 16/24, faster |
| StarCoder2 | Decoder logits and IDs | 34.94 → 31.98 | 1.177× | 16/24, faster |
| Cohere / Command-R | Decoder logits and IDs | 33.52 → 34.97 | 0.991× | 12/24, mixed |
| OLMo 2 | Decoder logits and IDs | 38.56 → 21.79 | 1.273× | 17/24, faster |
| OLMoE | Decoder logits and IDs | 96.30 → 70.32 | 1.227× | 17/24, faster |
| StableLM | Decoder logits and IDs | 28.18 → 26.03 | 1.096× | 15/24, faster |
| Granite | Decoder logits and IDs | 47.44 → 27.65 | 1.634× | 22/24, faster |
| EXAONE 4 | Decoder logits and IDs | 61.14 → 46.24 | 1.248× | 16/24, faster |
| SmolLM 3 | Decoder logits and IDs | 31.62 → 21.58 | 1.287× | 16/24, faster |
| GLM-4 | Decoder logits and IDs | 22.76 → 20.75 | 1.177× | 16/24, faster |
| Nemotron | Decoder logits and IDs | 54.81 → 48.25 | 1.184× | 18/24, faster |
| BERT | Encoder hidden states | 2.21 → 1.69 | 1.063× | 21/24, faster |
| RoBERTa | Encoder hidden states | 2.35 → 1.86 | 1.117× | 18/24, faster |
| DeBERTa | Weight binding failed | — | — | — |
| ELECTRA | Encoder hidden states | 2.67 → 2.66 | 1.062× | 17/24, faster |
| ALBERT | Weight binding failed | — | — | — |
| T5 / mT5 / FLAN-T5 / BART | First decoder logits | 22.70 → 22.64 | 1.079× | 18/24, mixed |
| Mamba | Short NumPy probe¹ | 49.37 → 47.04 | 1.152× | 16/24, faster |
| Mamba-2 / SSD | Short NumPy probe¹ | 57.14 → 45.58 | 1.232× | 18/24, faster |
| RWKV-7 | Weight binding failed | — | — | — |
| Jamba / hybrid SSM | Weight binding failed | — | — | — |
| DeepSeek V3 / R1 (MLA) | Registry refusal | — | — | — |
| MiniMax | Registry refusal | — | — | — |
| Vision-language | Registry refusal | — | — | — |
| Whisper / audio | Registry refusal | — | — | — |

## Torch CPU

| Registry family | Reference check | Before → after (ms) | Paired ratio | Lower latency and direction |
| --- | --- | ---: | ---: | --- |
| Llama 3.x | Decoder logits and IDs | 50.92 → 48.91 | 1.156× | 15/24, faster |
| Qwen 2 / 2.5 | Decoder logits and IDs | 63.55 → 67.48 | 0.929× | 9/24, slower |
| Qwen 3 | Decoder logits and IDs | 40.99 → 36.76 | 1.083× | 15/24, mixed |
| Qwen 3 MoE | Decoder logits and IDs | 66.53 → 48.15 | 1.276× | 20/24, faster |
| Mistral | Decoder logits and IDs | 26.22 → 21.43 | 1.159× | 20/24, faster |
| Mixtral | Decoder logits and IDs | 36.21 → 29.74 | 1.246× | 21/24, faster |
| Gemma 2 | Decoder logits and IDs | 50.01 → 50.16 | 1.050× | 14/24, mixed |
| Gemma 3 (text) | Decoder logits and IDs | 37.42 → 30.27 | 1.100× | 14/24, faster |
| GPT-2 | Decoder logits and IDs | 18.17 → 16.71 | 1.059× | 14/24, faster |
| GPT-Neo | Decoder logits and IDs | 30.10 → 29.52 | 1.043× | 12/24, mixed |
| GPT-NeoX | Decoder logits and IDs | 26.76 → 24.00 | 1.161× | 15/24, faster |
| GPT-J | Decoder logits and IDs | 19.38 → 15.73 | 1.080× | 15/24, faster |
| Phi-3 / Phi-4 | Decoder logits and IDs | 30.43 → 23.59 | 1.225× | 19/24, faster |
| Falcon | Decoder logits and IDs | 41.85 → 37.67 | 1.125× | 16/24, mixed |
| BLOOM | Decoder logits and IDs | 18.60 → 16.72 | 1.173× | 19/24, faster |
| MPT | Decoder logits and IDs | 24.21 → 19.37 | 1.169× | 15/24, mixed |
| StarCoder2 | Decoder logits and IDs | 19.03 → 19.42 | 1.056× | 14/24, mixed |
| Cohere / Command-R | Decoder logits and IDs | 37.12 → 33.05 | 1.298× | 19/24, faster |
| OLMo 2 | Decoder logits and IDs | 51.25 → 54.79 | 1.050× | 14/24, faster |
| OLMoE | Decoder logits and IDs | 76.29 → 61.64 | 1.295× | 19/24, faster |
| StableLM | Decoder logits and IDs | 23.48 → 21.03 | 1.084× | 15/24, faster |
| Granite | Decoder logits and IDs | 60.11 → 46.67 | 1.132× | 18/24, faster |
| EXAONE 4 | Decoder logits and IDs | 44.54 → 39.99 | 1.019× | 14/24, faster |
| SmolLM 3 | Decoder logits and IDs | 26.91 → 20.69 | 1.189× | 21/24, faster |
| GLM-4 | Decoder logits and IDs | 46.26 → 50.61 | 1.032× | 14/24, mixed |
| Nemotron | Decoder logits and IDs | 16.10 → 15.47 | 1.156× | 17/24, faster |
| BERT | Encoder hidden states | 1.86 → 1.59 | 1.113× | 17/24, faster |
| RoBERTa | Encoder hidden states | 2.84 → 2.32 | 1.123× | 22/24, faster |
| DeBERTa | Weight binding failed | — | — | — |
| ELECTRA | Encoder hidden states | 4.96 → 4.35 | 1.097× | 16/24, faster |
| ALBERT | Weight binding failed | — | — | — |
| T5 / mT5 / FLAN-T5 / BART | First decoder logits | 35.85 → 27.71 | 1.127× | 21/24, faster |
| Mamba | Greedy IDs only¹ | 92.07 → 71.49 | 1.221× | 22/24, faster |
| Mamba-2 / SSD | Greedy IDs only¹ | 96.93 → 89.83 | 1.082× | 18/24, faster |
| RWKV-7 | Weight binding failed | — | — | — |
| Jamba / hybrid SSM | Weight binding failed | — | — | — |
| DeepSeek V3 / R1 (MLA) | Registry refusal | — | — | — |
| MiniMax | Registry refusal | — | — | — |
| Vision-language | Registry refusal | — | — | — |
| Whisper / audio | Registry refusal | — | — | — |

¹ The Mamba families retain their historical warnings. These short fixtures cannot resolve trained-checkpoint accuracy.
