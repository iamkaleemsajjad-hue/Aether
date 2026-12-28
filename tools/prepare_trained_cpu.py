"""Fetch only the pinned, hash-bound inputs for the trained CPU comparisons.

No remote model code is executed. The destination must be fresh. An offline
source is validated in place without writing to the model directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import urllib.request
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
TABLES = DOCS / "universal-inference/tables"
CASES = {
    "p14": ("EleutherAI/pythia-14m", "trained", "gpt_neox"),
    "tiny": ("arnir0/Tiny-LLM", "tiny-complete", "llama"),
    "p70": ("EleutherAI/pythia-70m", "strict-pythia", "gpt_neox"),
}
FILES = frozenset(
    (
        "config.json",
        "generation_config.json",
        "model.safetensors",
        "special_tokens_map.json",
        "tokenizer.json",
        "tokenizer.model",
        "tokenizer_config.json",
    )
)


def inputs(name: str) -> tuple[dict, dict]:
    """Bind the original tokenizer, source files, revision and token histories."""
    repo, case, family = CASES[name]
    gate = json.loads((TABLES / "trained-admission.json").read_bytes())[case]["results"][family][
        "gate"
    ]
    if name == "p70":
        job = json.loads((DOCS / "gpu-research/tables/pythia-admission-cpu.json").read_bytes())[
            "workload"
        ]
    else:
        job = json.loads((TABLES / f"{name}-workload.json").read_bytes())
    files = gate["source"]["files"]
    if (
        gate["status"] != "passed"
        or not re.fullmatch("[0-9a-f]{40}", job["revision"])
        or not {"config.json", "model.safetensors", "tokenizer.json"} <= files.keys() <= FILES
    ):
        raise ValueError("unexpected admission data")
    hashes = {key: meta["sha256"].removeprefix("sha256:") for key, meta in files.items()}
    if job.get("files", hashes) != hashes or job.get("repo", repo) != repo:
        raise ValueError("workload and source disagree")
    return {**job, "repo": repo, "files": hashes}, files


def check(stream, expected: dict, output=None):
    """Hash bounded chunks without materializing a checkpoint in memory."""
    h = hashlib.sha256()
    size = 0
    while chunk := stream.read(1 << 20):
        size += len(chunk)
        if size > expected["bytes"]:
            raise ValueError("source larger than pinned file")
        h.update(chunk)
        if output is not None:
            output.write(chunk)
    if size != expected["bytes"] or "sha256:" + h.hexdigest() != expected["sha256"]:
        raise ValueError("source size or SHA-256 mismatch")


def prepare(name: str, out: Path, source: Path | None = None):
    """Publish the job description only after all original files check out."""
    job, files = inputs(name)
    out.mkdir(parents=True, exist_ok=False)
    if source is None:
        (out / "source").mkdir()
    for filename, meta in files.items():
        if source is not None:
            with (source / filename).open("rb") as f:
                check(f, meta)
        else:
            url = f"https://huggingface.co/{job['repo']}/resolve/{job['revision']}/{filename}"
            path = out / "source" / filename
            part = path.with_suffix(path.suffix + ".part")
            with urllib.request.urlopen(url, timeout=120) as response, part.open("xb") as output:
                check(response, meta, output)
            part.rename(path)
    with (out / "workload.json").open("x", encoding="utf8") as handle:
        json.dump(job, handle, indent=2)
    print(name, job["revision"], len(files), "files verified", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=sorted(CASES))
    parser.add_argument("--source", type=Path, help="existing offline checkpoint")
    parser.add_argument("--out", type=Path, required=True)
    options = parser.parse_args()
    prepare(options.model, options.out, options.source)
