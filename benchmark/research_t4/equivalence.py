"""Compare unmodified IDs and paired distributions on identical histories."""

from __future__ import annotations

import math

import numpy as np

from .protocol import data, save


def normalize(x):
    x = x.astype(np.float64, copy=False)
    z = x - np.max(x)
    return z - np.log(np.exp(z).sum())


def metrics(ref, cand, label, *, distribution_only=False):
    a, b = (np.asarray(x, dtype=np.float64) for x in (ref, cand))
    if a.ndim != 1 or a.shape != b.shape or len(a) < 2 or not np.isfinite([a, b]).all():
        raise ValueError("nonfinite or mismatched vocabulary")
    if not 0 <= label < len(a):
        raise ValueError("invalid continuation label")
    p, q = normalize(a), normalize(b)
    top = int(a.argmax())
    gap = float(a[top] - np.partition(a, -2)[-2])
    result = dict(
        kl=max(0.0, float(np.sum(np.exp(p) * (p - q)))),
        label=label,
        ref_nll=-float(p[label]),
        candidate_nll=-float(q[label]),
        ref_top=top,
        candidate_top=int(b.argmax()),
        margin=gap,
        log_probability_mae=float(abs(p - q).mean()),
    )
    if not distribution_only:
        e = abs(a - b)
        norm = np.linalg.norm(a) * np.linalg.norm(b)
        result.update(
            max_abs=float(e.max()),
            mae=float(e.mean()),
            relative_l2=float(np.linalg.norm(e) / max(np.linalg.norm(a), 1e-12)),
            max_relative=float((e / np.maximum(abs(a), 1e-6)).max()),
            cosine=float(a @ b / norm) if norm else float(np.array_equal(a, b)),
            sensitive=bool(2 * e.max() >= gap),
            bitwise_equal=bool(np.array_equal(a, b)),
        )
    return result


def summarize(rows):
    if not rows:
        raise ValueError("no paired positions")
    n = len(rows)
    ppl_a = math.exp(sum(r["ref_nll"] for r in rows) / n)
    ppl_b = math.exp(sum(r["candidate_nll"] for r in rows) / n)
    out = dict(
        positions=rows,
        max_kl=max(r["kl"] for r in rows),
        reference_ppl=ppl_a,
        candidate_ppl=ppl_b,
        ppl_delta=ppl_b - ppl_a,
        relative_ppl_change=ppl_b / ppl_a - 1,
        top1_agreement=sum(r["ref_top"] == r["candidate_top"] for r in rows) / n,
    )
    if "mae" in rows[0]:
        out.update(
            min_cosine=min(r["cosine"] for r in rows),
            mae=sum(r["mae"] for r in rows) / n,
            max_abs=max(r["max_abs"] for r in rows),
            max_relative=max(r["max_relative"] for r in rows),
            exact=all(r["bitwise_equal"] for r in rows),
        )
    out["passed"] = bool(
        out["max_kl"] <= 0.01
        and abs(out["relative_ppl_change"]) <= 0.01
        and out["top1_agreement"] == 1.0
        and out.get("min_cosine", 0) >= 0.999
        and out.get("mae", float("inf")) <= 0.1
    )
    return out


def capture(engine, prompt, labels, dest):
    """Save one row at a time to bound RAM. Never re-encode generated text."""
    dest.mkdir(parents=True, exist_ok=False)
    ids = engine.generate(prompt, len(labels), 1)[0]
    if len(ids) != len(labels):
        raise ValueError("short greedy sequence")
    raw = hasattr(engine, "step")
    save(dest / "ids.json", dict(prompt=prompt, labels=labels, ids=ids, raw=raw))
    if hasattr(engine, "trace_logits"):
        try:
            replay, free = engine.trace_logits(prompt, len(ids))
            if replay != ids:
                raise ValueError("instrumented decode differs from ordinary greedy IDs")
            for i, row in enumerate(free):
                np.save(dest / f"free{i}.npy", row)
                _, forced = engine.trace_logits(prompt + labels[:i], 1)
                _, fresh = engine.trace_logits(prompt + ids[:i], 1)
                np.save(dest / f"teacher{i}.npy", forced[0])
                np.save(dest / f"fresh{i}.npy", fresh[0])
            save(
                dest / "ids.json",
                dict(prompt=prompt, labels=labels, ids=ids, raw=True, cache_history="free"),
            )
            return
        except Exception as exc:
            save(dest / "hook_failure.json", {"error": repr(exc)})
    for tag, targets in [("teacher", labels), ("free", ids)]:
        cache = None
        for i in range(len(targets)):
            prefix = prompt + targets[:i]
            if raw:
                a, cache = engine.step(prompt if i == 0 else [targets[i - 1]], cache)
                if tag == "teacher":
                    fresh, _ = engine.step(prefix)
                    np.save(dest / f"fresh{i}.npy", fresh)
                    del fresh, _
            else:
                a = engine.log_probs(prefix)
            np.save(dest / f"{tag}{i}.npy", a)


def compare(ref, dest):
    a, b = [data(p / "ids.json") for p in (ref, dest)]
    if a["prompt"] != b["prompt"] or a["labels"] != b["labels"] or not a["raw"]:
        raise ValueError("unpaired traces")
    left, right = a["ids"], b["ids"]
    if len(left) != len(right) or len(left) != len(a["labels"]):
        raise ValueError("missing tokens")
    divergence = next((i for i, (x, y) in enumerate(zip(left, right)) if x != y), None)
    reports = {}

    def row(p, tag, i):
        return np.load(p / f"{tag}{i}.npy", allow_pickle=False)

    for tag, targets in [("teacher", a["labels"]), ("free", left)]:
        n = len(targets) if tag == "teacher" or divergence is None else divergence + 1
        reports[tag] = summarize(
            [
                metrics(
                    row(ref, tag, i), row(dest, tag, i), targets[i], distribution_only=not b["raw"]
                )
                for i in range(n)
            ]
        )
    if b["raw"]:
        for path, label, trace in [(ref, "source_cache", a), (dest, "candidate_cache", b)]:
            tag = trace.get("cache_history", "teacher")
            sequence = trace["ids"] if tag == "free" else trace["labels"]
            reports[label] = summarize(
                [
                    metrics(row(path, "fresh", i), row(path, tag, i), t)
                    for i, t in enumerate(sequence)
                ]
            )
    return dict(
        reference_ids=left,
        candidate_ids=right,
        ids_equal=left == right,
        greedy_agreement=sum(x == y for x, y in zip(left, right)) / len(left),
        first_divergence=divergence,
        full_logits_available=b["raw"],
        cache_history=b.get("cache_history", "teacher" if b["raw"] else None),
        capture_issue=data(dest / "hook_failure.json")
        if (dest / "hook_failure.json").exists()
        else None,
        passed=left == right and all(r["passed"] for r in reports.values()),
        reports=reports,
    )
