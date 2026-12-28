"""Export and time the same admitted decoder through ORT and OpenVINO CPU.

The graph is Aether's FP32 lowering. These controls measure provider execution
including the cache handoff, not a separately optimized vendor LLM pipeline.
Use only locally generated graphs. Hashes detect changes, not untrusted authors.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from types import SimpleNamespace

from .research_t4.protocol import data, digest, save

FILES = ("contract.json", "prefill.onnx", "decode.onnx", "weights.data")


def binding(directory: Path, manifest: str, capacity: int) -> dict:
    """Reject mixed, edited or out-of-context exports before loading a provider."""
    receipt = data(directory / "export.json")
    contract = data(directory / "contract.json")
    if (
        receipt["aeg_manifest"] != manifest
        or receipt["files"] != {name: digest(directory / name) for name in FILES}
        or contract["arithmetic_precision"] != "fp32"
        or contract["max_context"] < capacity
    ):
        raise ValueError("graph export does not match this FP32 AEG and workload")
    return {**receipt, "root": str(directory.resolve())}


def main() -> None:
    """Prepare the portable pair once, outside every timing worker."""
    import psutil

    from aether.runtime.onnx_export import export_aeg_to_onnx

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--context", type=int, required=True)
    args = parser.parse_args()
    manifest = args.artifact / "manifest.json"
    identity = digest(manifest)
    start = time.perf_counter()
    bundle = export_aeg_to_onnx(args.artifact, args.out, max_context=args.context)
    elapsed = time.perf_counter() - start
    memory = psutil.Process().memory_info()
    if digest(manifest) != identity:
        raise RuntimeError("AEG changed during graph export")
    save(
        bundle.root / "export.json",
        {
            "aeg_manifest": identity,
            "files": {name: digest(bundle.root / name) for name in FILES},
            "seconds": elapsed,
            "rss": memory.rss,
            "peak_rss": getattr(memory, "peak_wset", None),
        },
    )


class _OpenVINO:
    """Adapt named outputs, never assuming the backend preserves port order."""

    def __init__(self, core, path, threads):
        import onnx

        graph = onnx.load(str(path), load_external_data=False).graph
        self.names = [port.name for port in graph.output]
        self.compiled = core.compile_model(
            str(path),
            "CPU",
            {
                "INFERENCE_PRECISION_HINT": "f32",
                "INFERENCE_NUM_THREADS": threads,
                "NUM_STREAMS": "1",
            },
        )
        self.ports = [self.compiled.output(name) for name in self.names]
        self.request = self.compiled.create_infer_request()

    def get_outputs(self):
        return [SimpleNamespace(name=name) for name in self.names]

    def run(self, _, feeds):
        # Decode caches must remain valid after the next request.
        result = self.request.infer(feeds, share_inputs=True, share_outputs=False)
        return [result[port] for port in self.ports]


class GraphCPU:
    """Batch-one comparison against a single FP32 source and graph pair."""

    def __init__(self, job, provider):
        from aether.runtime.onnx_export import CONTRACT, ONNXAEGEngine, ONNXExport

        root = Path(job["graphs"]["root"])
        bundle = ONNXExport(root, data(root / "contract.json"))
        if bundle.metadata["format"] != CONTRACT:
            raise ValueError("unexpected ONNX interface")
        threads = job["threads"]
        if provider == "onnxruntime":
            import onnxruntime as ort

            options = ort.SessionOptions()
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
            options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

            def session(path):
                return ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])

            version = ort.__version__
        elif provider == "openvino":
            import openvino as ov

            core = ov.Core()

            def session(path):
                return _OpenVINO(core, path, threads)

            version = ov.__version__
        else:
            raise ValueError(provider)
        self.metadata = {
            "provider": provider,
            "version": version,
            "device": "CPU",
            "precision": "float32",
            "graph": bundle.metadata["weights_fingerprint"],
        }
        self.engine = ONNXAEGEngine(
            bundle, session(bundle.prefill_path), session(bundle.decode_path)
        )

    def generate(self, prompt, count, batch):
        """Collect one greedy sequence from a fresh cache."""
        if batch != 1:
            raise ValueError("export supports only batch one")
        return [self.engine.generate(prompt, max_tokens=count)]

    def step(self, ids, cache=None):
        """Return final raw logits plus the updated KV state."""
        return self.engine.forward_step(ids, cache)


if __name__ == "__main__":
    main()
