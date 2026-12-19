# Aether Runtime Documentation

Aether compiles supported checkpoints into an Aether Execution Graph (AEG).
The artifact includes the graph, weights and execution contracts. A compatible
CPU host can run an admitted AEG without PyTorch or Transformers.

## Getting Started

```{toctree}
:maxdepth: 2
:hidden:

getting-started
architecture
aeg-format
optimizer-passes
runtime
api-reference
research
roadmap
ci-failure-verification
mission-numerical-admission
mission-native-q
```

- [Quick start guide](getting-started.md)
- [Architecture overview](architecture.md)
- [AEG format specification](aeg-format.md)
- [Compiler optimizer passes](optimizer-passes.md)
- [Runtime and serving](runtime.md)
- [API reference](api-reference.md)
- [Research foundation](research.md)
- [Roadmap](roadmap.md)
- [CI failure investigation and verification](ci-failure-verification.md)

## Compile and run

Install the reference stack for compilation. Ordinary compilation compares
the packaged model with its original Hugging Face checkpoint before publication.
See [numerical admission](mission-numerical-admission.md) for supported inputs
and [CPU projection validation](mission-native-q.md) for measured results.

```bash
python -m pip install "aether-runtime[transformers-frontend]"
aether compile HuggingFaceTB/SmolLM2-135M-Instruct --target cpu_avx2 --precision fp32 --output smollm2.aeg
aether inspect smollm2.aeg
aether run smollm2.aeg --prompt "Explain the AEG format." --max-tokens 64
```

Choose a compatible target from `aether hardware detect --json`. Planning
support alone does not provide an executable backend.

## Python SDK

```python
from aether import Runtime

with Runtime() as runtime:
    response = runtime.generate("smollm2.aeg", "Explain the AEG format.", max_tokens=64)
    print(response.text)
    print(response.metrics.to_dict())
```

## OpenAI-compatible server

```bash
python -m pip install "aether-runtime[server]"
aether serve smollm2.aeg --port 11434
```

## Community

- GitHub: [github.com/iamkaleemsajjad-hue/Aether](https://github.com/iamkaleemsajjad-hue/Aether)
- Docs: [project documentation](https://github.com/iamkaleemsajjad-hue/Aether/tree/main/docs)

## License

Aether Runtime is released under the Apache License 2.0.
