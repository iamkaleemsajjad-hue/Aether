# Extended token and logit replay

The longer paired timing trials originally compared two Aether layouts. The independent replay reloaded the admitted AEG and original local Hugging Face source in separate workers. For each of three trained models, it repeated the recorded prompt four times, generated 16 greedy IDs and captured all vocabulary logits for every step. Teacher-forced rows use the original eight continuation labels twice. Fresh-prefix rows rebuild those same histories without the cache. No replay time enters a performance ranking.

The free-running rows from each freshly loaded ordinary executor match **both** saved FP32 hash sequences for that executor. Each of the six trajectories also matches the corresponding 16 original PyTorch token IDs, including the local step-by-step argmax. These are 48 distinct token decisions across three prompts, each checked on both Aether executors. Only free-running logits have independent historical hashes for the packed arms on this longer input. The longer teacher and fresh-prefix comparisons below use ordinary Aether.

| Trained checkpoint | Executor | IDs | Matched both stored hashes at every step | Free max abs | Teacher max abs | Teacher max KL | Teacher PPL change | Cache vs fresh max abs |
|---|---|---|---|---|---|---|---|---|
| Pythia-14M | native | 16/16 | yes | 0.00250053 | 0.00404596 | 1.6778e-08 | +0.00032% | 0.00466394 |
| Pythia-14M | torch_cpu | 16/16 | yes | 0.00193214 | 0.00269222 | 1.93e-08 | -0.00265% | 0.00283432 |
| Tiny-LLM | native | 16/16 | yes | 2.28882e-05 | 1.33514e-05 | 2.7932e-12 | -0.00003% | 1.23978e-05 |
| Tiny-LLM | torch_cpu | 16/16 | yes | 7.62939e-06 | 8.58307e-06 | 9.1444e-13 | +0.00001% | 1.52588e-05 |
| Pythia-70M | native | 16/16 | yes | 0.0163574 | 0.00842285 | 4.2744e-07 | +0.00597% | 0.00695801 |
| Pythia-70M | torch_cpu | 16/16 | yes | 0.0201416 | 0.00415039 | 9.6489e-08 | -0.00723% | 0.00891113 |

The [extended records](tables/extended-verification.json) include source and candidate cache comparisons, FP32 digests, token IDs, relative errors and distribution metrics. The full archive includes all raw .npy rows, per-position reports and separate worker logs. The [verifier](../../tools/verify_paired_continuations.py) requires the same source, AEG, runtime and benchmark binding. A mismatch or failed worker disqualifies the comparison.

## Scope of equivalence

The existing [numeric comparison](../../benchmark/research_t4/equivalence.py) requires equal free-running token IDs, finite scores, top-1 agreement at every compared history, KL at most 0.01, absolute relative perplexity drift at most 1%, minimum cosine of 0.999 and mean absolute error at most 0.1. It checks both source and candidate caches. Maximum absolute error is reported separately. The repeated labels yield a numerical probe, not held-out perplexity. The PyTorch score differences rule out a claim of universal bitwise equivalence. Neither a 128-token repeated prompt nor 16 output tokens establishes long-context quality.

## Sensitivity to start order

A ratio is ordinary request latency divided by packed latency for the same pair. Values above one favor packing. Each row has five ordinary-first and five packed-first trials in shuffled order within one worker. The [resampling tool](../../tools/paired_uncertainty.py) resamples whole pairs with replacement separately within each order, retains five observations per order, and reports the nearest-rank 2.5th and 97.5th percentiles of 10,000 median ratios with seed 913. There is no outlier deletion. The [CSV](tables/paired-sensitivity.csv) also records the extrema after dropping any single pair.

| Model | Executor | Input / generated | Wins of 10 | Ordinary first | Packed first | Paired median | Resampling interval |
|---|---|---|---|---|---|---|---|
| Pythia-14M | native | 32 / 8 | 9 | 1.161 | 1.362 | 1.314 | 1.176?1.440 |
| Pythia-14M | native | 128 / 16 | 9 | 1.384 | 1.161 | 1.184 | 1.168?1.577 |
| Pythia-14M | torch_cpu | 32 / 8 | 4 | 1.130 | 0.982 | 0.982 | 0.801?1.211 |
| Pythia-14M | torch_cpu | 128 / 16 | 9 | 1.223 | 1.079 | 1.132 | 1.093?1.214 |
| Tiny-LLM | native | 32 / 8 | 10 | 1.532 | 1.456 | 1.494 | 1.344?1.799 |
| Tiny-LLM | native | 128 / 16 | 10 | 1.548 | 1.491 | 1.520 | 1.397?1.637 |
| Tiny-LLM | torch_cpu | 32 / 8 | 7 | 1.169 | 1.220 | 1.181 | 0.965?1.310 |
| Tiny-LLM | torch_cpu | 128 / 16 | 10 | 1.429 | 1.253 | 1.269 | 1.183?1.350 |
| Pythia-70M | native | 32 / 8 | 9 | 1.168 | 1.113 | 1.144 | 1.079?1.230 |
| Pythia-70M | native | 128 / 16 | 10 | 1.110 | 1.182 | 1.143 | 1.104?1.269 |
| Pythia-70M | torch_cpu | 32 / 8 | 7 | 1.057 | 1.088 | 1.061 | 0.989?1.130 |
| Pythia-70M | torch_cpu | 128 / 16 | 7 | 1.132 | 1.105 | 1.118 | 0.983?1.214 |

Every Native interval was above one. For Torch, only the longer Pythia-14M and Tiny-LLM intervals were entirely above one. Pythia-14M short requests reversed direction by start order. Same-process trials are susceptible to shared cache, thermal drift and timing dependence. These intervals describe sensitivity within the observed workers. They do not establish population-level confidence or justify a default across CPUs. No interval is inferred between isolated competitors from these pair measurements. See [Native](Aether-Native-Performance-Report.md), [Torch](Aether-Torch-Performance-Report.md) and [full comparison](Aether-Competitive-Benchmark-Report.md).

## Additional trained stress tests

After the initial comparison, 15 new workers checked the three original FP32 checkpoints across seven workloads per checkpoint. A fresh reference used the Hugging Face model in eager PyTorch. Native and Torch ran through their respective Aether implementations with the measured AEG. Each process used a fresh local cache. This check is separate from all timing and memory rankings.

| Model | Prefix sizes | Greedy IDs per Native layout | Greedy IDs per Torch layout, including batches | Worst prefix logit absolute error vs PyTorch | Worst prefix KL |
|---|---|---|---|---|---|
| Pythia-14M | 256, 512, 1,024 | 48/48 | 288/288 | 0.002924 | 7.014e-9 |
| Tiny-LLM | 256, 512, 1,008 | 48/48 | 288/288 | 0.00015831 | 6.074e-10 |
| Pythia-70M | 256, 512, 1,024 | 48/48 | 288/288 | 0.0157471 | 1.897e-7 |

Each prefix used repeated original input IDs and 16 generated tokens. Tiny-LLM stops at its 1,024-token budget. The saved vocabulary vectors follow the original source greedy history at every step. The replay recalculated the numerical metrics from the arrays. All 18 packed-versus-ordinary array pairs matched byte for byte on the three models, three prefix lengths and two executors. Each array contains 16 rows. The worst observed cosine across the prefix comparisons exceeded 0.99999999. The candidate API also generated its own greedy continuation independently.

Batches of 2, 4, 8 and 16 used distinct cyclic shifts of 32 prompt IDs and eight generated tokens per row. Each Torch layout therefore checked 720 batch decisions in addition to the 144 single-stream decisions. These batch tests compare IDs only. All 24 Native batch rows are explicitly unsupported by the benchmark interface. No serial emulation or batch speed claim is included. The two layouts share the same prompts and should not be counted as independent examples. These inputs stress shape handling and cache evolution. They do not measure retrieval or natural-language quality at arbitrary context lengths.

The [105-row audit](tables/stress-validation.csv) includes the 21 reference rows, 60 passing Aether workload rows and 24 unsupported Native rows. The archive includes all original records, exits, 45 FP32 array files and a reconstruction script. Follow the [reproduction instructions](Reproduction.md) to repeat it.
