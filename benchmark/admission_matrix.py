"""Replay mandatory numerical admission without network access.

By default build the same seeded, synthetic fixtures as architecture_matrix.
Use --source FAMILY DIRECTORY to test local trained checkpoints instead.
Always run unmodified isolated workers, RAM checks and normal AEG publication.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

from aether.core.model_families import MODEL_FAMILIES

from .paired_runtime import tree_id
from .research_t4.protocol import digest


def _fixture(family: str, path: Path) -> None:
    import transformers

    from .architecture_matrix import fixture

    path.mkdir()
    fixture(family, path)
    # Serialize the local fast tokenizer with its original vocabulary, so
    # AutoTokenizer can reconstruct it for checkpoints without a named class.
    transformers.PreTrainedTokenizerFast(
        tokenizer_file=str(path / "tokenizer.json")
    ).save_pretrained(path)


def _test(source: Path, folder: Path, synthetic: bool) -> dict:
    from aether import Compiler, CompilerConfig
    from aether.core.quality_gate import read_gate
    from aether.runtime.aeg_loader import load_engine_from_path

    options = {}
    if synthetic:
        probes = folder / "probes.jsonl"
        probes.write_text(
            json.dumps(
                {
                    "id": "numeric",
                    "prompt_ids": [3, 4, 6, 8, 18, 14, 7, 8],
                    "continuation_ids": [9, 10, 13, 15],
                }
            )
            + "\n",
            encoding="utf-8",
        )
        options = {"quality_dataset": str(probes), "quality_greedy_tokens": 8}
    config = CompilerConfig(
        precision="FP32",
        targets=["cpu_generic"],
        skip_download=True,
        cache_dir=str(folder / "cache"),
        **options,
    )
    package = Compiler(config).compile(str(source), output_path=folder / "model.aeg")
    package.verify_integrity()
    gate = read_gate(package)
    engine = load_engine_from_path(package.root, prepare_native_kernels=False)
    return {
        "status": "passed",
        "architecture": package.manifest.architecture.family,
        "executor": type(engine).__name__,
        "gate": gate,
    }


def main() -> int:
    """Compile registered families serially, keeping each strict admission outcome."""
    families = {item.key: item for item in MODEL_FAMILIES}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--only", nargs="+", choices=sorted(families))
    group.add_argument("--source", nargs=2, action="append", metavar=("FAMILY", "DIRECTORY"))
    args = parser.parse_args()
    sources = {}
    for key, directory in args.source or []:
        if key not in families or key in sources or not Path(directory).is_dir():
            parser.error("need a distinct registered family and an existing local directory")
        sources[key] = Path(directory).resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=False)
    here = Path(__file__).resolve().parents[1]
    if not Path(sys.modules["aether"].__file__).resolve().is_relative_to(here / "src"):
        raise RuntimeError("Install Aether from this checkout before running the comparison")
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", AETHER_TORCH_DTYPE="float32")
    summary = {
        "synthetic": not sources,
        "git": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=here, text=True).strip(),
        "runtime_sha256": tree_id(here / "src" / "aether", "*.py"),
        "runner_sha256": digest(Path(__file__)),
        "host": platform.platform(),
        "python": platform.python_version(),
        "versions": {
            key: importlib.metadata.version(key) for key in ("numpy", "torch", "transformers")
        },
        "results": {},
    }
    for key in sources or dict.fromkeys(args.only or families):
        family = families[key]
        folder = output / key
        folder.mkdir()
        record = {"registry": family.level.value}
        started = time.monotonic()
        try:
            if not family.is_executable:
                record["status"] = "unsupported"
            else:
                if sources:
                    config = json.loads((sources[key] / "config.json").read_text(encoding="utf-8"))
                    record["model_type"] = config.get("model_type")
                    identifiers = {str(x).lower() for x in (family.key, *family.detection_keys)}
                    if str(record["model_type"]).lower() not in identifiers:
                        raise ValueError(f"source model_type does not match requested family {key}")
                else:
                    # Keep framework imports and fixture weights out of the
                    # measured compiler parent before its RAM preflight.
                    subprocess.run(
                        [
                            sys.executable,
                            "-c",
                            "from benchmark.admission_matrix import _fixture; "
                            "from pathlib import Path; import sys; "
                            "_fixture(sys.argv[1], Path(sys.argv[2]))",
                            key,
                            str(folder / "source"),
                        ],
                        cwd=here,
                        check=True,
                    )
                record.update(_test(sources.get(key, folder / "source"), folder, not sources))
        except Exception as exc:
            record.update(status="failed", reason=str(exc))
            (folder / "error.txt").write_text(traceback.format_exc(), encoding="utf-8")
        record["seconds"] = time.monotonic() - started
        summary["results"][key] = record
        temp = output / "summary.json.tmp"
        temp.write_text(json.dumps(summary, allow_nan=False, indent=2), encoding="utf-8")
        temp.replace(output / "summary.json")
        print(key, record["status"], round(record["seconds"], 2), flush=True)
    return int(any(row["status"] == "failed" for row in summary["results"].values()))


if __name__ == "__main__":
    raise SystemExit(main())
