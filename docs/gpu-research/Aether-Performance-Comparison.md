# Performance comparison and experimental limits

The December run predates every working-tree change in this directory. It is useful for diagnosing trade-offs. **No row has a complete paired GPU memory measurement.** Every rate below is descriptive. The local before/after experiment at the end uses CPU fixtures and a different workload.

## Controls and statistics

One physical T4, FP16 model and cache paths where supported, frozen input IDs, repeated equal-length rows, greedy generation and fixed output lengths. Transformers `generate` is the output oracle. Manual uses cached forward steps with the default attention implementation. Reference forces eager attention. Inductor compiles the forward with dynamic shapes, full graph and default mode. vLLM is 0.10.2 in its own environment. Prior is an older Aether executor on the same artifact. Native framework policies differ, including cache management, forward fusion and the frequency of host readback. The measurements cover the exposed generation call including the production of host IDs. They exclude tokenization, network serving, model loading and AEG compilation.

Each measured combination has two fresh workers with ten timed calls each. The seeded second block reverses engine order. The first request per shape, three subsequent warmups and one-token probes are distinct from timed samples. A different shape may already have warmed that process. The reported rate is the median of `1,000 × batch × generated IDs per row / milliseconds`. No outliers were removed. Percentiles use interpolation. P99 is withheld for 20 samples. The 95% bootstrap intervals resample individual calls 1,000 times and ignore within-worker dependence. They are descriptive and cannot substitute for many independent process pairs. See [all 189 rows](tables/historical-timings.csv).

### Batch 1, 256 input IDs, 128 generated IDs

|Model|Aether|Manual|Transformers|Eager|Inductor|vLLM|Prior|
|---|---:|---:|---:|---:|---:|---:|---:|
|SmolLM2|37.69|30.07|30.26|28.72|80.09|53.52|38.45|
|Qwen3|33.04|25.83|25.64|25.03|77.03|34.03¹|32.64|
|GPT-Neo|116.20|49.71|47.52|49.69|101.00²|Unsupported|114.06|

Rates are aggregate output tokens per second. ¹ Qwen3/vLLM differed from the oracle in four timed requests here. ² GPT-Neo/Inductor failed the cached-versus-fresh probe at this length. The other entries pass this specific shape's token and short-probe tests. This does not carry over to other shapes.

|Aether model|Median / p95 ms|Mean ± sample SD ms|Block medians ms|Rate interval|One-token ms|Estimated subsequent ms/token|
|---|---:|---:|---:|---:|---:|---:|
|SmolLM2|3,395.84 / 3,580.18|3,423.93 ± 102.89|3,445.43 / 3,353.89|37.12–38.03|33.92|26.47|
|Qwen3|3,874.35 / 4,008.49|3,890.45 ± 80.24|3,823.47 / 3,954.71|32.40–33.45|39.91|30.19|
|GPT-Neo|1,101.58 / 1,182.15|1,115.73 ± 42.80|1,077.83 / 1,159.00|111.98–118.24|15.74|8.55|

Inductor's corresponding one-token calls were 12.33, 20.06 and 15.39 ms. They were shorter on all three. A separate one-token request is a TTFT proxy. Subtract that proxy from the median full request and divide by 127 to estimate time per subsequent token. Neither measure supplies a distribution of streamed inter-token intervals. Standalone prefill and step probes also copy logits to the host.

### Scaling under the same 256/128 workload

|Model and executor|B1|B2|B4|B8|B16|
|---|---:|---:|---:|---:|---:|
|SmolLM2 Aether|37.7|72.0|145.2|288.0|566.1|
|SmolLM2 Inductor|80.1|158.9|316.7|636.7|1,245.9|
|Qwen3 Aether|33.0|64.1|125.4|220.9|265.5|
|Qwen3 Inductor|77.0|153.0|300.6|466.4|573.3|
|GPT-Neo Aether|116.2|223.3|434.7|848.6|1,495.0|
|GPT-Neo Inductor, failed numerical probe|101.0|185.0|374.9|706.2|903.4|

Batch throughput counts all users. Qwen3's B16 Aether rate corresponds to about 16.6 tokens/s per row, roughly half of B1. Its larger projections, KV traffic and math attention are investigation targets. There is no B16 hardware-counter capture to isolate saturation. Equal replicated prompts do not simulate a continuous serving queue.

|Aether B1|32/128|1,024/128|256/32|256/512|
|---|---:|---:|---:|---:|
|SmolLM2|37.9|37.0|35.8|38.0|
|Qwen3|33.0|31.4|32.6|33.0|
|GPT-Neo|118.2|114.7¹|113.6|117.1²|

¹ Failed distribution check. ² Failed generated IDs in both processes. Aether exceeded the manual and Transformers rates on 27/27 rows. It exceeded Inductor on GPT-Neo's nine shapes and on none of the 18 SmolLM2/Qwen3 shapes. Against vLLM it was faster on one SmolLM2 and five Qwen3 rows before correctness filters. The GPT-Neo comparison is unavailable. Against the previous executor its default-shape rates changed by **−1.97%, +1.23%, +1.87%**. Prior was faster on all nine SmolLM2 shapes. Changes this small warrant additional paired blocks.

## Ablations from the original T4 run

Values are changes in median request latency, in percent, at B1 / B8. Positive means the intervention was slower. Ten timed calls per cell, one worker per intervention. Raw IDs agreed with the intervention control in the 300 timed requests. The original ablations did not measure full distribution equivalence or paired memory.

|Intervention|SmolLM2|Qwen3|GPT-Neo|
|---|---:|---:|---:|
|Split QKV|+7.6 / +6.1|+4.9 / +0.8|+5.6 / +6.4|
|Split gate and up|+2.1 / +2.3|−0.5 / −0.2|Inactive|
|Project every position|≈0 / +1.9|−2.6 / +0.5|−6.0 / +2.0|
|Separate product|+2.3 / +0.7|−2.4 / −0.3|Inactive|

QKV packing is the most consistent favorable intervention. The inactive separate-product variant on GPT-Neo still appeared 6.1% faster at B1. This is a negative control for process variation. It rules out treating every small timing difference as an optimization. Retain packing pending prospective reversal tests. There is insufficient support for universal gate fusion or latency claims about last-row projection. Avoided tensor elements are independently countable.

## CPU intervention, measured locally

A [reproducible fixture](../../benchmark/projection_study.py) uses a seeded three-layer decoder, width 64, four query heads, vocabulary 16,384, FP32, batch one, input 128 and eight greedy outputs. Windows x86-64, Torch 2.9.1+cpu, two Torch threads. Twelve processes tested both orders with fresh caches. Two runs per implementation per shape, with seven warm and seven one-token requests in each. The baseline uses the archived source. The candidate is the development version of strategy 2 before final barrier and persisted-choice guards. See [raw trials and hashes](tables/cpu-calibration-trials.csv).

|KV heads and order|Cold ms, old → new|Additional peak working set MiB, old → new|Warm median ms, old → new|One-token ms, old → new|
|---|---:|---:|---:|---:|
|1, baseline first|1,359.6 → 280.2|45.04 → 0|38.69 → 34.62|8.85 → 9.77|
|1, candidate first|531.8 → 413.1|45.02 → 0|16.50 → 65.42|4.11 → 15.36|
|2, baseline first|1,185.8 → 181.4|45.23 → 0|43.87 → 21.93|11.16 → 5.10|
|2, candidate first|533.4 → 156.5|45.08 → 0|14.60 → 15.64|3.28 → 4.40|
|4, baseline first|614.0 → 86.6|45.18 → 0|22.76 → 17.96|5.65 → 4.26|
|4, candidate first|532.2 → 214.1|45.17 → 0|14.25 → 16.68|4.78 → 3.84|

The process high-water mark is sampled immediately before and after first generation. Zero means the previous maximum was not exceeded. All paired prefill digests and ID sequences match. Cold calls shortened in six pairs. Reversing order reversed the apparent warm benefit in all three fixtures, with a serious slow MQA trial. Treat sustained performance as unresolved. This experiment cannot establish trained-model quality, a comparable deployment saving or the size of a GPU improvement.

### Verification after the last runtime edit

An independent set of 12 fresh processes repeated that fixture on the final runtime files. The [verification table](tables/cpu-calibration-verification.csv) includes per-file SHA-256 fingerprints, sample arrays, token IDs and the digest of each original private record. Each pair below is shown in baseline → candidate order even when the execution order was reversed. Rows retain their chronological pair order.

|KV heads / first implementation run|First request ms|Extra peak MiB|Warm median ms|One-token median ms|
|---|---:|---:|---:|---:|
|1 / old|849.77 → 133.86|45.03 → 0|40.08 → 19.34|7.55 → 5.46|
|2 / old|752.35 → 124.89|44.72 → 0|13.78 → 21.16|3.56 → 4.97|
|4 / old|563.32 → 100.58|44.91 → 0|21.36 → 17.25|5.21 → 4.46|
|4 / new|850.26 → 73.93|44.94 → 0|15.78 → 14.38|4.26 → 3.14|
|2 / new|553.17 → 67.03|44.92 → 0|13.85 → 13.73|3.58 → 3.01|
|1 / new|495.55 → 58.44|44.86 → 0|13.63 → 11.90|3.29 → 3.19|

All six pairs matched on eight generated IDs and the digest of the last prefill logit row. The median first request across the six processes per implementation fell from **657.83 to 87.25 ms**. The median increase above the previous process high-water mark fell from **44.91 MiB to zero**. No live-memory or steady-state saving of that size follows from these observations. The second pair regressed at both warm and one-token latency. While five warm medians decreased, the median of the six process medians went from 14.81 to 15.82 ms. The order effects in the earlier trials, short samples and only two process pairs per geometry preclude a general warm speed claim.

For a new pair, launch `python -B benchmark/projection_study.py --kv-heads 1 --out NEW.json` in two separate processes with `PYTHONPATH` pointing first to `build/t4-forensics/source/src` then to `src`. Repeat for KV heads 2 and 4, always using a unique output path. Reverse the order and inspect both distributions. Keep system load fixed and test long contexts before considering promotion.

A compilation break-even requires an observed positive latency saving at equivalent quality and the full startup-cost difference. The original experiment supplies no fully qualified paired memory row. No Pareto frontier, break-even count or best overall engine is asserted.
