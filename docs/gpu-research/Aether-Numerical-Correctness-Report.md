# Numerical qualification and GPT-Neo divergence

## Scope and decision

The oracle is the pinned source checkpoint under Transformers `generate` in FP16, with paired forward calls on the same token histories. SmolLM2 and Qwen3 declare BF16 in their source configuration, GPT-Neo declares FP32. FP16 parity against this oracle cannot establish parity against the original checkpoint's native precision or downstream task quality.

The exported experiment planned 63 engine/model/prompt probes. We replayed the 60 that have arrays, including failed ones. **56 passed, four failed and three were unsupported.** The measured Aether revision passed eight of nine. All nine Aether probes matched the 16 greedy IDs. A different, longer test found divergent IDs. None of the gates was relaxed.

## Contract

`benchmark/research_t4/equivalence.py` captures actual generated IDs, paired teacher forcing, free-running rows up to divergence and cached-versus-full prefixes. For the vLLM hook, the cache history is the generated continuation. The usual cache comparison uses the teacher history. When raw distributions are unavailable, the candidate cannot satisfy the full logit gate. No decoded text is tokenized to approximate IDs.

For each finite, equal-sized pair compute log-softmax in float64 after subtracting the maximum. Use KL from source to candidate, maximum absolute error, MAE, relative L2 and maximum component-relative error with denominator floor 1e−6. Compare the reference top-two margin against twice the row maximum error. A smaller margin signals possible argmax sensitivity. Compute perplexity as the exponential of mean negative log likelihood of the fixed continuation. This is a 16-position diagnostic, not a population estimate.

The research gate requires identical sequence IDs and, on every compared component, top-1 agreement 1, maximum KL ≤ 0.01, minimum cosine ≥ 0.999, mean absolute error ≤ 0.1 and absolute relative perplexity change ≤ 1%. The magnitude test is symmetric. Negative drift is also a failure beyond the bound. These inherited thresholds limit distribution drift while requiring exact greedy decisions. They have no claim to universal statistical calibration. The package's host admission is a separate prerequisite.

|Checkpoint and input IDs|Teacher max absolute|MAE|Maximum KL|Min cosine|Relative PPL change|Full probe|
|---|---:|---:|---:|---:|---:|---|
|SmolLM2 32|0.08984|0.01226|0.000074|0.999987|+0.103%|Pass|
|SmolLM2 256|0.08789|0.01479|0.000058|0.999982|+0.498%|Pass|
|SmolLM2 1,024|0.05859|0.01209|0.000031|0.999981|+0.074%|Pass|
|Qwen3 32|0.03516|0.00575|0.000038|0.999989|−0.197%|Pass|
|Qwen3 256|0.07813|0.00597|0.000449|0.999989|+0.452%|Pass|
|Qwen3 1,024|0.05273|0.00547|0.000053|0.999988|−0.123%|Pass|
|GPT-Neo 32|0.14063|0.01800|0.000175|0.999998|+0.078%|Pass|
|GPT-Neo 256|0.18750|0.02215|0.000462|0.999999|+0.645%|Pass|
|GPT-Neo 1,024|0.15625|0.01994|0.000217|0.999999|**−1.359%**|Fail|

The [component table](tables/historical-quality.csv) retains failures outside the teacher branch. Prior GPT-Neo has the same 1,024 drift. Inductor failed at 256 with cached versus fresh top-1 agreement 15/16 and at 1,024 with −1.306% teacher PPL drift. Its generated IDs still agreed in those short probes. The unsupported GPT-Neo/vLLM route has no distribution evidence.

## Full continuation evidence

The timing calls carry original IDs. Across 180 measured workload rows, 169 agree and 11 have differences. Aether matched **520 of 540 timed calls**. Of 27 Aether workload rows, 26 have exact generation histories, and 25 also pass the applicable short numerical probe. All 20 GPT-Neo 256/512 Aether requests differed. Positions below are zero-based within the continuation.

|GPT-Neo, batch 1, 256/512|First difference, block 0|First difference, block 1|Interpretation|
|---|---:|---:|---|
|Transformers, manual and eager|None|None|Stable source controls on this input|
|Aether|130, source 13 versus 284|323, source 1,430 versus 4,088|Ten repeated calls within each block agree with one another|
|Prior|323|323|Persistent deviation independent of the W-only changes|
|Inductor|143|143|Compiled execution also changes long generation|
|vLLM|Unsupported|Unsupported|No substituted backend|

Qwen3/vLLM diverged in 34 timed calls across six shapes, first at token 59. The forced eager reference diverged in 40 calls across two shapes at 59 or 205. The name `reference` is an adapter label. The fixed oracle remains Transformers. A matching 16-token probe would not detect these differences.

### Tactic correlation

In the two GPT-Neo worker logs the `prefill|m256|w2097152` decision changes from reference to transposed. Prior used the transposed formulation in both blocks. The historical key was a bucket of weight magnitude, and the packed QKV geometry maps into this bucket. The head decision also varies, but `_project_logits` calls `_linear` directly. A different log entry alone cannot prove a changed head matmul. Fixed seeds do not fix a timing race among alternative tactics. The association of tactic and divergence warrants a controlled replay, not a causal verdict.

## Newly executed checkpoint experiments

The [layer harness](../../benchmark/research_t4/neo_diagnostics.py) validates the model revision, configuration and SafeTensors hash. It reconstructs the exact input from the archived prompt and the first 130 or 323 oracle IDs. It reads a block at a time from the real GPT-Neo checkpoint. It checks its eager decomposition against the full Hugging Face block using exact equality. The *source* block supplies the next layer's input. The isolated comparisons share each operation's inputs, avoiding contamination by previous errors. The single-query check supplies the entire K/V prefix. It does not test mutation of the production cache.

|CPU history|Blocks compared|Layer 0 FP16 attention values changed|Max attention error over tested blocks|Max last-query error|Max GELU error|
|---|---:|---:|---:|---:|---:|
|32, FP32|24|Different precision|1.67e−6|7.15e−7|2.38e−7|
|256 + 130, FP16|24|97,857 / 395,264|0.00390625|0.001953125|0.001953125|
|256 + 323, FP16|2|142,105 / 592,896|0.00390625|0.0009765625|0.001953125|
|1,024, FP16|2|235,368 / 1,048,576|0.00390625|0.00390625|0.001953125|

The two-block probes cover the initial global/local pair. LayerNorm and packed QKV were exactly equal in the FP16 operator runs. The first observed FP16 difference was **attention at layer 0**. In FP32 packed projection already differed at layer 0 and reached 5.72e−6 across the stack. The [260 per-operator observations](tables/cpu-gpt-neo-operators.csv) include the source history digest, runtime-file digest, element counts and errors. These experiments used Windows CPU, Torch 2.9.1+cpu and Transformers 4.57.3. The host has no local T4. The historical device's first divergent operation remains unknown.

[Hugging Face GPT-Neo](https://github.com/huggingface/transformers/blob/v4.57.3/src/transformers/models/gpt_neo/modeling_gpt_neo.py#L183) upcasts Q and K for the unscaled score product and casts probabilities before the V product. Aether delegates eligible attention to SDPA with scale 1, narrowing the local prefix for one query. Tiling, accumulation, intermediate rounding and the tanh implementation of GELU can change individual elements. The CPU results show two places where that happens. They do not establish a bad mask, a stochastic kernel, loss of model quality or a cache corruption. The comparisons involve learned positions and alternating attention. Neo has no RoPE rotation to tune.

### Does changing one operator flip the next token?

A second experiment used all 24 blocks and the trained weights at the three archived first-divergence positions. For position `p`, the history contains 256 prompt IDs and exactly `p` source-generated IDs. The two timing blocks and all 20 source samples agreed on each history. The source performs a **single full prefill of all but the final input ID**. At each layer we keep the resulting eager K/V prefix fixed. Four final-token paths propagate their own hidden states through the stack and each appends its own key and value. They run the original block, replace only attention with Aether SDPA, replace only GELU with Aether's tanh formulation, or apply both replacements. All use the same source output projection and learned positions.

The harness checks the invocation count of both substitutions, restores the original operators and repeats the source step at each layer. The repeated source state had to match exactly. A separate two-layer global/local test checked the entire unmodified next-token logit array against the Transformers model using its real cache. [Raw branch and layer measurements](tables/cpu-gpt-neo-decode.csv) include prefix and logit hashes, per-layer differences, final distribution metrics and the measured source files. The only diagnostic code edit between precision runs specified strict pairing of the two cache tensors.

|Position|CPU dtype|T4 source ID|CPU ID, all four paths|CPU source top-two margin|Max logit error, attention only|GELU only|Both|
|---|---|---:|---:|---:|---:|---:|---:|
|130|FP16|13|13|0.03125|0.078125|0.078125|0.101563|
|143|FP16|13|13|0.015625|0.062500|0.078125|0.046875|
|323|FP16|1,430|4,088|0.020508|0.046875|0.078125|0.093750|
|130|FP32|13|13|0.074652|5.91e−5|4.77e−5|6.29e−5|
|143|FP32|13|13|0.001493|6.87e−5|6.10e−5|7.82e−5|
|323|FP32|1,430|4,088|0.031631|6.48e−5|5.72e−5|6.68e−5|

**Result.** All 18 intervention branches changed hidden values starting in layer 0. None changed the local next-token winner relative to its same-precision control. FP16 errors exceeded the source margin in every case, but a vocabulary-wide maximum need not affect either leading token. At position 323 both CPU source precisions chose the same ID as the second T4 Aether process, while the T4 Transformers process chose a different ID. This does not assign fault to either engine. The recorded T4 generated incrementally from the 256-token prefill. The local test rebuilds a longer prefix with different matrix shapes, a different device and a different Torch build. It isolates the last step and excludes accumulated changes in prior K/V entries, packing, AEG dispatch and timed tactics.

### Reproduction and next decision

Run outside timed workers with an unused output filename. Omit `--layers` for the full stack.

```powershell
python -B -m benchmark.research_t4.neo_diagnostics --checkpoint build/t4-forensics/checkpoints/neo --evidence build/t4-forensics/evidence --out build/t4-forensics/neo-recheck.json --dtype float16 --position 130
```

For the second history use `--position 323 --layers 2`. For the independent long probe use `--prompt 1024 --layers 2` with no position argument. On the selected T4, use `--device cuda:0` under the same UUID mask. Keep output names unique.

For the four-branch test append `--isolate-decode`, omit `--layers` and repeat positions 130, 143 and 323 in each dtype. The example below creates independent output files.

```powershell
foreach ($precision in "float16", "float32") {
    foreach ($pos in 130, 143, 323) {
        python -B -m benchmark.research_t4.neo_diagnostics --isolate-decode --checkpoint build/t4-forensics/checkpoints/neo --evidence build/t4-forensics/evidence --out "build/t4-forensics/recheck-$precision-$pos.json" --position $pos --dtype $precision
        if ($LASTEXITCODE) { throw "Decode isolation failed at $pos in $precision" }
    }
}
```

Next, use real AEG blocks and the same precision on that device. Freeze tactic selection, then vary only QKV packing, attention or GELU. Capture mask boundaries at 255/256/257, softmax, post-attention, post-MLP, cached K/V, last-row logits and top-two margin at 129/130, 142/143 and 322/323. Compare the two worker orders under identical deterministic settings. Report a cause only when reintroducing the operator reproduces the change. Repeated 512-token generation, longer held-out continuations, corpus perplexity and retrieval tasks are required before a quality claim.

**Policy.** Exact transforms should produce exact IDs and exact arrays when the operator order is unchanged. FP16 transformations must pass the complete gate and reproduce the deployment history. Explicit deterministic Torch execution suppresses Aether timing-based selection. `AETHER_DECODE_CALIBRATION=0` pins reference projection formulations and does not force all other operators into Hugging Face arithmetic. No approximate precision, eviction, speculative decoding or threshold adjustment was introduced.
