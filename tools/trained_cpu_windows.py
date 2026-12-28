"""Windows x64 experiment. Restrict only this launcher and its child processes."""

import contextlib
import ctypes as ct
import json
import struct
import subprocess
import sys
from pathlib import Path

import psutil


def topology():
    """Read physical core groups without assuming a CPU model or numbering."""
    if sys.platform != "win32" or ct.sizeof(ct.c_void_p) != 8:
        raise RuntimeError("This launcher requires 64-bit Windows")
    query = ct.windll.kernel32.GetLogicalProcessorInformationEx
    length = ct.c_ulong()
    query(0, None, ct.byref(length))
    buf = ct.create_string_buffer(length.value)
    if not query(0, buf, ct.byref(length)):
        raise ct.WinError()
    rows = []
    i = 0
    while i < length.value:
        kind, size, flags, efficiency = struct.unpack_from("<IIBB", buf, i)
        if kind or size != 48 or struct.unpack_from("<H", buf, i + 30)[0] != 1:
            raise ValueError("expected one Windows x64 CPU group")
        bits, group = struct.unpack_from("<QH", buf, i + 32)
        if group or not bits:
            raise ValueError("unsupported CPU topology")
        rows.append(
            {
                "efficiency_class": efficiency,
                "flags": flags,
                "logical": [x for x in range(64) if bits & (1 << x)],
            }
        )
        i += size
    return rows


def main():
    """Pin the benchmark parent and check affinity in all observed workers."""
    import argparse

    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--threads", type=int, default=2, choices=[2])
    args, _ = parser.parse_known_args()
    out = args.out
    log = out.with_suffix(".affinity.json")
    if out.exists() or log.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows = topology()
    best = max(row["efficiency_class"] for row in rows)
    allowed = set(psutil.Process().cpu_affinity())
    pair = [
        next(x for x in row["logical"] if x in allowed)
        for row in rows
        if row["efficiency_class"] == best and allowed.intersection(row["logical"])
    ][:2]
    if len(pair) != 2:
        raise ValueError("two physical cores required")
    me = psutil.Process()
    me.cpu_affinity(pair)
    if me.cpu_affinity() != pair:
        raise RuntimeError("process affinity failed")
    print("Fixed logical CPUs", pair, flush=True)
    proc = subprocess.Popen([sys.executable, "-m", "benchmark.trained_cpu", *sys.argv[1:]])
    samples = {}
    while proc.poll() is None:
        try:
            for child in psutil.Process(proc.pid).children():
                try:
                    args = child.cmdline()
                    if "_worker" not in args or "benchmark.trained_cpu" not in args:
                        continue
                    name = args[-1]
                    mask = child.cpu_affinity()
                    entry = samples.setdefault(name, {"probes": 0, "masks": []})
                    entry["probes"] += 1
                    if mask not in entry["masks"]:
                        entry["masks"].append(mask)
                except psutil.Error:
                    pass
        except psutil.Error:
            pass
        with contextlib.suppress(subprocess.TimeoutExpired):
            proc.wait(timeout=0.5)
    data = {
        "topology": rows,
        "logical_cpus": pair,
        "observations": samples,
        "exit": proc.returncode,
    }
    with log.open("x") as stream:
        json.dump(data, stream, indent=2)
    if proc.returncode:
        return proc.returncode
    names = json.loads((out / "job.json").read_bytes())["order"]
    if set(names) != set(samples) or not all(s["masks"] == [pair] for s in samples.values()):
        raise RuntimeError("unverified affinity")
    return 0


if __name__ == "__main__":
    sys.exit(main())
