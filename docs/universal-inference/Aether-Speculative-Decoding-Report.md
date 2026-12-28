# Target-verified prompt lookup

## Algorithm and limits

runtime/prompt_lookup.py is an experimental request-local path for dense, append-only CPU KV state. Block size one is serial. Sizes two through sixteen explicitly enable lookup after two ordinary steps. It searches the latest 2,048 tokens by default for suffixes of 16, 8, 5 or 3 tokens. No model or auxiliary GPU buffer is required. The target chooses every output. The lookup only supplies possible future inputs.

For guesses g₁…gₖ and a cache just before the most recent token, a private fork processes that token followed by g₁…gₖ₋₁. Read the target row for the next decision and draw only once. Continue while the sampled prefix agrees. The first disagreement becomes the actual token. If verification ran past it, replay only the consumed inputs against the original cache. When the consumed count equals the number of input rows, the fork is already valid. Respect the output budget and EOS. Tests exercise rejection, seeded sampling, nonfinite scores, cache ownership and stopping.

Conditional on identical target logits, each stochastic draw uses the same conditional distribution as serial sampling. There is no independent drafter draw and no acceptance ratio correction. Different matrix shapes can change rounding, so this reasoning is not evidence of bitwise or distributional parity on every device. There is no automatic dispatch from ordinary generation. Existing draft-model decoding remains separate.

The controller records search, verification and replay costs, ordinary steps, proposals, checked guesses and accepted guesses. It stops after repeated misses or when measured block cost reaches the serial estimate for the number of committed decisions. It cannot recover overhead already paid. It does not predict long-run benefit from acceptance alone. Host-side timings are unsuitable for asynchronous device kernels without additional synchronization.

## Pythia-70M results

Two 32-token prompts, 16 outputs, ten randomized pairs after warmup, two CPU threads. The repetition control repeats four IDs eight times. The serial comparator uses the same step API, which includes host logits. It is separate from the optimized generate loop. Throughput uses all 16 outputs. Fork and returned-logit payloads are peak bytes within an observed block, excluding allocator overhead.

| Engine | Prompt | Serial tok·s⁻¹ | Lookup tok·s⁻¹ | Proposed | Accepted | Backoffs | Fork bytes | Logit bytes |
|---|---|---|---|---|---|---|---|---|
| native | text | 38.75 | 38.03 | 0 | 0 | 10 | 0 | 0 |
| native | repetition | 38.85 | 50.07 | 120 | 120 | 1 | 1335968 | 804864 |
| torch | text | 53.49 | 53.66 | 0 | 0 | 10 | 0 | 0 |
| torch | repetition | 47.67 | 80.18 | 120 | 120 | 0 | 1331712 | 804864 |

Every trial matched ordinary greedy generation on the same executor. No proposals means acceptance is undefined. The ordinary-text results give no basis for enabling lookup by default. Repeated text is an intentionally favorable workload. See [Native](tables/lookup-native.json) and [Torch](tables/lookup-torch.json). The separate draft verifier now slices the requested suffix before host widening and avoids redundant copies of read-only baseline snapshots. DFlash 2 and DSpine require compatible trained drafts and are still unverified.
