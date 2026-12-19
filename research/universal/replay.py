"""Recompute numerical gates from unmodified Actions vocabulary arrays."""

import argparse
import json
from pathlib import Path

from benchmark.research_t4.equivalence import compare
from benchmark.research_t4.protocol import data
from research.universal.collect import MODELS, RUNS, write


def replay(folder):
    results = {}
    for study, run_id in RUNS.items():
        if not (folder / study).exists():
            continue
        prefix = "compiled" if study in ("compiled", "static", "control") else "paired"
        for name in MODELS:
            root = folder / study / (prefix + "-" + name)
            if study == "workspace":
                root = folder / study / ("workspace-" + name)
                cells = [data(root / (tag + ".json"))["cells"] for tag in data(root / "order.json")]
                for a, b, c in zip(*cells, strict=True):
                    if not a["logit_digests"] == b["logit_digests"] == c["logit_digests"]:
                        raise ValueError("workspace logit digest mismatch")
                results[run_id + "/" + name] = {
                    "exact_steps": sum(len(x["logit_digests"]) for x in cells[0])
                }
                continue
            summary = data(root / "summary.json")
            checks = {}
            for label, original in summary["quality"].items():
                v, length = label.split("/")
                candidate = root / "traces" / v / length
                ref = root / "traces" / "transformers" / length
                trial = compare(ref, candidate)
                checks[label] = dict(
                    passed=trial["passed"],
                    same_ids=trial["ids_equal"],
                    stored_gate=original["passed"],
                    first_divergence=trial["first_divergence"],
                    distributions={
                        k: {field: val for field, val in vals.items() if field != "positions"}
                        for k, vals in trial["reports"].items()
                    },
                )
                if v == "candidate" and (root / "traces" / "before" / length).exists():
                    pair = compare(root / "traces" / "before" / length, candidate)
                    checks[label]["change_vs_original"] = {
                        k: dict(max_abs=val["max_abs"], max_kl=val["max_kl"], exact=val["exact"])
                        for k, val in pair["reports"].items()
                    }
                if trial["ids_equal"] != original["ids_equal"]:
                    raise ValueError("raw token evidence changed")
            results[run_id + "/" + name] = {"issues": summary["issues"], "checks": checks}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    result = replay(args.folder)
    write(args.out, result)
    failures = [
        (job, tag)
        for job, record in result.items()
        for tag, row in record.get("checks", {}).items()
        if not row["passed"]
    ]
    print(json.dumps(dict(jobs=len(result), failed_gates=failures)))
    if failures:
        raise SystemExit(1)
