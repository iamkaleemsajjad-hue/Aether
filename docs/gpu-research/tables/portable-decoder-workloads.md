# CPU decoder workload matrix

Each cell shows **previous Aether → candidate Aether / manual PyTorch / Inductor**.
Values are median whole-request milliseconds on two CPU threads. Lower is better.
The suffix identifies the protocol that produced all times in the cell.
These are synthetic FP32 executions. For the three trained checkpoints, see the
[trained timing table](portable-trained.csv).

Each cell uses the first complete protocol with stable matching IDs, selected
before looking at speed. P denotes the [primary trial](portable-comparison.csv),
D a [dynamic retry](portable-dynamic-control.csv), and M a separate
[manual run](portable-manual-control.csv). A dash means no valid Inductor
result. Some primary workers stopped after a valid first shape. The three
linked tables retain every attempt and identify the runtime and artifact.
Compare engines within a cell. Distinct configurations can have different
compilation costs, which are excluded from these warm measurements.

| Family | Batch 1, 8 in, 8 out | Batch 1, 96 in, 32 out | Batch 4, 32 in, 16 out each |
| --- | --- | --- | --- |
| bloom | 15.81 → **15.65** / 30.33 / 17.33 P | 34.19 → **35.79** / 69.65 / 36.18 P | 27.45 → **26.90** / 49.97 / 26.47 P |
| cohere | 9.28 → **10.62** / 21.31 / 14.37 P | 40.01 → **39.09** / 87.36 / 45.42 P | 25.38 → **23.87** / 48.30 / 33.71 P |
| exaone4 | 16.95 → **18.06** / 66.58 / 22.29 P | 46.75 → **43.75** / 180.28 / — M | 28.04 → **26.21** / 92.93 / — M |
| falcon | 9.23 → **9.09** / 18.31 / 7.81 P | 36.88 → **39.40** / 74.96 / 26.77 P | 31.68 → **30.75** / 59.51 / 26.79 P |
| gemma2 | 17.88 → **17.99** / 48.44 / 15.71 P | 81.18 → **78.55** / 224.76 / — M | 48.57 → **47.90** / 111.72 / — M |
| gemma3 | 21.78 → **20.12** / 77.56 / 22.77 P | 58.79 → **53.57** / 212.76 / — M | 49.31 → **46.48** / 159.93 / — M |
| glm4 | 16.92 → **16.59** / 30.15 / 14.85 P | 55.03 → **59.99** / 106.53 / 45.32 P | 42.12 → **46.47** / 79.62 / 44.31 P |
| gpt2 | 9.32 → **9.20** / 18.23 / 13.72 P | 39.60 → **39.40** / 86.33 / 43.39 P | 42.61 → **32.16** / 61.46 / 43.00 P |
| gpt_neo | 8.07 → **6.84** / 17.70 / 8.66 P | 25.27 → **23.46** / 62.40 / 38.15 P | 24.48 → **22.73** / 49.47 / 30.14 P |
| gpt_neox | 20.06 → **18.55** / 31.00 / 21.75 P | 57.55 → **59.53** / 103.51 / 46.54 P | 43.01 → **40.57** / 64.24 / 37.20 P |
| gptj | 14.66 → **15.76** / 40.05 / 13.53 P | 48.75 → **47.24** / 132.04 / 41.45 P | 50.08 → **57.77** / 122.56 / 51.20 P |
| granite | 11.03 → **11.05** / 21.20 / 13.24 P | 45.23 → **43.75** / 82.00 / 45.07 P | 38.21 → **32.69** / 56.74 / 37.49 P |
| llama | 12.97 → **15.33** / 21.15 / 18.33 P | 34.86 → **30.76** / 60.05 / 30.90 P | 31.95 → **30.32** / 61.45 / 32.47 P |
| mistral | 12.96 → **12.40** / 19.74 / 15.39 P | 45.70 → **48.11** / 82.19 / — M | 27.75 → **27.56** / 44.58 / — M |
| mixtral | 18.92 → **20.20** / 36.97 / — M | 69.45 → **66.89** / 143.77 / — M | 50.83 → **48.57** / 76.63 / — M |
| mpt | 11.89 → **9.37** / 15.56 / 7.24 D | 46.59 → **44.59** / 71.44 / 41.38 D | 26.01 → **29.01** / 41.65 / 24.37 D |
| nemotron | 9.25 → **10.81** / 18.27 / 9.84 P | 44.14 → **36.20** / 80.79 / 31.50 P | 24.47 → **22.17** / 45.83 / 21.57 P |
| olmo2 | 13.10 → **13.69** / 20.74 / 13.23 P | 56.61 → **53.49** / 91.58 / 44.33 P | 36.62 → **31.72** / 54.94 / 23.63 P |
| olmoe | 21.17 → **19.00** / 46.55 / 15.94 D | 66.21 → **66.48** / 155.92 / 70.39 D | 47.80 → **46.87** / 80.89 / — M |
| phi3 | 14.50 → **15.85** / 28.94 / 16.00 P | 71.12 → **69.00** / 133.20 / 58.50 P | 42.24 → **33.67** / 63.63 / 35.08 P |
| qwen2 | 14.49 → **14.47** / 25.10 / 16.45 P | 60.29 → **53.37** / 96.29 / 46.91 P | 25.89 → **26.19** / 49.13 / 29.02 P |
| qwen3 | 19.88 → **14.82** / 30.67 / 20.74 P | 51.61 → **48.90** / 100.04 / 43.24 P | 33.49 → **31.97** / 57.46 / 39.01 P |
| qwen3_moe | 20.04 → **17.49** / 36.89 / — M | 71.89 → **62.78** / 136.42 / — M | 42.80 → **42.45** / 68.44 / — M |
| smollm3 | 13.62 → **12.48** / 23.51 / 15.30 P | 44.43 → **42.18** / 74.59 / 43.53 P | 27.67 → **25.96** / 47.99 / 29.12 P |
| stablelm | 10.64 → **9.36** / 18.36 / 11.18 P | 42.72 → **39.38** / 76.90 / 35.97 P | 32.37 → **26.86** / 52.10 / 27.85 P |
| starcoder2 | 9.04 → **9.89** / 18.09 / 15.53 P | 32.31 → **32.54** / 63.00 / 43.16 P | 27.86 → **28.99** / 47.45 / 40.20 P |

The [full registry replay](portable-replay.csv) covers encoders, T5,
recurrent and hybrid fixtures and registry refusals separately. For
those scopes this decoder timing protocol is inapplicable. See the
[report](../Aether-Portable-Execution.md) for experimental limits and reproducing these tests.
