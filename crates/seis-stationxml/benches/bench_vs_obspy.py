"""Time ``seis.read_inventory`` and ``seis.Inventory`` against ObsPy.

Usage::

    python crates/seis-stationxml/benches/bench_vs_obspy.py [--repeat 3]
        [--stations 334] [FILE ...]

Without files, a synthetic network is written to a temporary directory:
``--stations`` stations, each with two epochs of three channels whose
responses are two of ObsPy's bundled 100 Hz responses (GeoNet
``RESP.NZ.CRLZ.10.HHZ`` and ``RESP.XX.NR008..HHZ.130.1.100``, four and
eleven FIR stages), each channel with its own calibration (334 stations:
85 MB, 2004 channel epochs). Every measurement runs in a fresh process,
for ObsPy, seis on one thread (``RAYON_NUM_THREADS=1``) and seis on all
threads, and prints the best of ``--repeat`` wall-clock times (seconds)
as a Markdown table:

- ``read``: ``read_inventory(file)``;
- ``first removal``: reading and then ``remove_response`` of one minute
  of one channel (ObsPy's ``Trace``, or a ``seis.Patch``);
- ``select``: ``select(station="S00*")`` and its ``get_contents()`` (ObsPy)
  or ``channels`` (seis);
- ``100 get_response``: one lookup for each of 100 channels;
- ``pickle``: ``pickle.loads(pickle.dumps(inv))`` (and its size, MB);
- ``memory``: the growth of the peak resident set size while reading
  (MB; Linux and macOS).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import operator
import os
import pickle
import re
import subprocess
import sys
import tempfile
import time
import warnings
from pathlib import Path

import numpy as np
import obspy

# The network of `seis benchmark --program inventory`.
from seis.benchmark._programs.inventory import write_stationxml as make_inventory


def best(f, repeat: int) -> float:
    times = []
    for _ in range(repeat):
        t = time.perf_counter()
        f()
        times.append(time.perf_counter() - t)
    return min(times)


def peak_rss_mb() -> float:
    import resource

    status = Path("/proc/self/status")
    if status.exists():  # (Linux counts the parent's memory in ru_maxrss)
        (line,) = re.findall(r"VmHWM:\s*(\d+) kB", status.read_text())
        return int(line) / (1 << 10)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (1 << 20 if sys.platform == "darwin" else 1 << 10)


def worker(kind: str, path: str, repeat: int) -> dict:
    """The measurements of ``kind`` (``"obspy"`` or ``"seis"``)."""
    import seis

    warnings.simplefilter("ignore")
    if kind == "obspy":
        read, recorded = obspy.read_inventory, obspy.Trace.copy
        contents = obspy.Inventory.get_contents
    else:
        read, recorded = seis.read_inventory, seis.Patch.from_obspy
        contents = operator.attrgetter("channels")
    before = peak_rss_mb() if sys.platform != "win32" else float("nan")
    inv = read(path)
    after = peak_rss_mb() if sys.platform != "win32" else float("nan")
    out = {"memory": after - before}
    out["read"] = best(lambda: read(path), repeat)
    ids = []
    with warnings.catch_warnings():
        for c in obspy.read_inventory(path).get_contents()["channels"]:
            if c not in ids:
                ids.append(c)
    t = obspy.UTCDateTime(2021, 1, 1)

    def first_removal():
        tr = obspy.Trace(np.random.default_rng(0).standard_normal(6000))
        net, sta, loc, cha = ids[0].split(".")
        header = {"network": net, "station": sta, "location": loc, "channel": cha}
        tr.stats.update({**header, "sampling_rate": 100.0, "starttime": t})
        recorded(tr).remove_response(read(path), output="VEL", water_level=60)

    out["first removal"] = best(first_removal, repeat)
    fresh = read(path)
    out["select"] = best(lambda: contents(fresh.select(station="S00*")), repeat)
    some = ids[:: max(1, len(ids) // 100)][:100]

    def lookups():
        for i in some:
            with contextlib.suppress(Exception):
                fresh.get_response(i, t)

    out["100 get_response"] = best(lookups, repeat)
    out["pickle"] = best(lambda: pickle.loads(pickle.dumps(inv)), repeat)
    out["pickle MB"] = len(pickle.dumps(inv)) / 1e6
    return out


def run(kind: str, path: str, repeat: int, threads: str | None) -> dict:
    env = dict(os.environ)
    if threads:
        env["RAYON_NUM_THREADS"] = threads
    code = (
        f"import sys, json; sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from bench_vs_obspy import worker\n"
        f"print(json.dumps(worker({kind!r}, {path!r}, {repeat})))\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("files", nargs="*")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--stations", type=int, default=334)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        files = list(args.files)
        if not files:
            path = os.path.join(tmp, "synthetic.xml")
            make_inventory(args.stations, path)
            files = [path]
        for path in files:
            size = os.path.getsize(path) / 1e6
            print(f"\n{os.path.basename(path)} ({size:.3g} MB)\n")
            results = {
                "ObsPy": run("obspy", path, args.repeat, None),
                "seis, 1 thread": run("seis", path, args.repeat, "1"),
                "seis": run("seis", path, args.repeat, None),
            }
            names = list(results)
            print("| | " + " | ".join(names) + " | speedup |")
            print("|---|" + "---:|" * (len(names) + 1))
            for key in results["ObsPy"]:
                row = [results[n][key] for n in names]
                ratio = ""
                if key not in ("memory", "pickle MB") and row[-1] > 0:
                    r = row[0] / row[-1]
                    ratio = f"{r:.0f}x" if r >= 10 else f"{r:.1f}x"
                print(
                    f"| {key} | "
                    + " | ".join(f"{v:.3g}" for v in row)
                    + f" | {ratio} |"
                )


if __name__ == "__main__":
    main()
