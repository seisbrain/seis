"""Time reading and writing QuakeML with seis against ObsPy.

Usage::

    python -I crates/seis-quakeml/benches/bench_vs_obspy.py NAME FILE [FILE ...]
        [--repeat 3] [--skip-obspy-write]

Reads the files (each a QuakeML document) and writes them back, each
measurement in a fresh process so that its peak memory (``ru_maxrss``) is
its own: ObsPy's ``obspy.read_events``; ``seis.io.quakeml.read_quakeml``
(a frozen ObsPy catalog); ``seis.io.read_events`` (event tables, built
without ObsPy objects); and the writers (``Catalog.write`` and
``seis.io.quakeml.write_quakeml``, to memory, of catalogs read beforehand,
not timed). Prints a Markdown row per measurement: the best of ``--repeat``
wall-clock times for all the files (s) and the peak resident memory of the
process (GB).
"""

from __future__ import annotations

import argparse
import json
import resource
import subprocess
import sys
import time

CASES = ("obspy read", "seis catalog", "seis tables", "obspy write", "seis write")


def measure(case: str, files: list[str], repeat: int) -> dict:
    import io
    import warnings

    warnings.simplefilter("ignore")
    import obspy

    import seis.io as sio
    from seis.io import quakeml

    if case == "obspy read":
        run = lambda: [obspy.read_events(f, "QUAKEML") for f in files]  # noqa: E731
    elif case == "seis catalog":
        run = lambda: [quakeml.read_quakeml(f) for f in files]  # noqa: E731
    elif case == "seis tables":
        run = lambda: [sio.read_events(f, format="quakeml") for f in files]  # noqa: E731
    elif case == "obspy write":
        cats = [obspy.read_events(f, "QUAKEML") for f in files]

        def run():
            for c in cats:
                c.write(io.BytesIO(), "QUAKEML")

    else:
        cats = [quakeml.read_quakeml(f) for f in files]

        def run():
            for c in cats:
                quakeml.write_quakeml(c, io.BytesIO())

    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = run()
        times.append(time.perf_counter() - t0)
        del out
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # (KiB on Linux)
    return {"seconds": min(times), "peak_gb": peak / 1e9}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("files", nargs="+")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--skip-obspy-write", action="store_true")
    p.add_argument("--case", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.case:
        print(json.dumps(measure(a.case, a.files, a.repeat)))
        return
    for case in CASES:
        if case == "obspy write" and a.skip_obspy_write:
            continue
        repeat = 1 if case.startswith("obspy") else a.repeat
        cmd = [sys.executable, "-I", __file__, a.name, *a.files, "--case", case]
        out = subprocess.run(
            [*cmd, "--repeat", str(repeat)], check=True, capture_output=True, text=True
        )
        r = json.loads(out.stdout)
        print(f"| {a.name} | {case} | {r['seconds']:.2f} | {r['peak_gb']:.2f} |", flush=True)


if __name__ == "__main__":
    main()
