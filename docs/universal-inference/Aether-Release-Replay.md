# Unpacked executor replay across source snapshots

All three sources loaded the exact same previously admitted artifact per model. The replay checked each package and original source binding before and after each block. Each process checked the imported Aether module directory. A shared current harness and matched original Hugging Face logits were used. No archived compiler was used to rebuild or change the weights. A packaged native kernel inside an AEG can be shared by multiple loaders, so this is a runtime replay, not a measurement of historical compiler output.

* Release is the local v1.3.5 tag at 768c1a30598e841955b8a5b18bd0314232c53453.
* Prior is the local uncommitted snapshot before the current round, Python runtime digest 134c1a045ac16ea4bc1712dc12c35e7f20c601c255dd8358d483a36b2768a4f4.
* Current is W at e603f50c6379f77fa5e92605a9031f0ca104824b plus the private changes, Python runtime digest 1d522d6e3136208a1d3e8c8b7ba9334f89cec8c593eda5c60c19b43751c0878a.

## Generated tokens per second

| Model | Path | Release A | Prior A | Current A | Release B | Prior B | Current B |
|---|---|---|---|---|---|---|---|
| Pythia-14M | native | 59.75 | 53.82 | 76.88 | 64.80 | 121.69 | 106.12 |
| Pythia-14M | torch_cpu | 158.16 | 185.49 | 109.67 | 176.84 | 188.94 | 185.26 |
| Tiny-LLM | native | 289.84 | 221.92 | 294.55 | 271.31 | 267.26 | 298.60 |
| Tiny-LLM | torch_cpu | 280.59 | 270.80 | 223.12 | 256.26 | 273.75 | 230.11 |
| Pythia-70M | native | 25.06 | 28.30 | 30.12 | 30.81 | 36.19 | 26.85 |
| Pythia-70M | torch_cpu | 43.75 | 48.01 | 47.60 | 47.84 | 52.52 | 34.86 |

Each cell is 8,000 divided by the median of ten warmed request times in milliseconds. First calls, process memory, one-token requests, IDs, source digests and all observations are in [version-replay.csv](tables/version-replay.csv). The first block shuffles workers with seed 942 and the second reverses those orders. No trimming, ranking across models or interpolation. Each matched pair of workers is still sequential. Clock, thermal, background load and cache effects remain possible.

All 36 workers passed on the 32 plus eight shape. Every current-to-immediate-prior comparison matched the 24 saved FP32 arrays per worker. Against v1.3.5, Pythia-70M Torch retained greedy IDs but did not match the logit arrays. Its largest observed absolute difference between versions was 0.00390625. Tiny-LLM Torch also differed from the prerelease in the reverse block by at most 0.000011444091796875 with the same IDs. The prerelease logs selected different projection strategies between orders, which alone does not establish the origin of the difference. Each version separately passed the eager-reference tolerance gate. No broader claim of identical logits is justified.

Native was ahead of the release in both orders on Pythia-14M and Tiny-LLM. The 70M Native outcome flipped. Ordinary Torch lost on Tiny-LLM in both orders. The 14M and 70M Torch outcomes reversed. These data do not establish a universal improvement to the ordinary engine. The code change in ordinary Torch relative to the immediate prior concerns a speculative cache fork that these requests never invoke. Further investigation requires randomized independent blocks under fixed power controls. For the opt-in layout effect use [interleaved Native](Aether-Native-Performance-Report.md) and [interleaved Torch](Aether-Torch-Performance-Report.md) measurements.
