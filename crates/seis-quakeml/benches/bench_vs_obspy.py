"""Time reading and writing QuakeML with seis against ObsPy.

Usage::

    python -I crates/seis-quakeml/benches/bench_vs_obspy.py NAME FILE [FILE ...]
        [--repeat 3] [--cases CASE ...]

Reads the files (each a QuakeML document) and writes them back, each
measurement in a fresh process so that its peak memory (``ru_maxrss``) is
its own: ObsPy's ``obspy.read_events``; ``seis.io.quakeml.read_quakeml``
(a frozen ObsPy catalog); ``seis.io.read_events`` (event tables) and,
the route it replaces, ``obspy.read_events`` then ``seis.core.to_tables``;
and the writers (``Catalog.write`` and ``seis.io.quakeml.write_quakeml``,
to memory, of catalogs read beforehand, not timed). Every case runs once
untimed, then ``--repeat`` times. ``--cases`` picks measurements (default:
all). Prints a Markdown row per measurement: the best and the worst of the timed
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

CASES = (
    "obspy read",
    "obspy read + to_tables",
    "seis catalog",
    "seis tables",
    "obspy write",
    "seis write",
)


def measure(case: str, files: list[str], repeat: int) -> dict:
    import io
    import warnings

    warnings.simplefilter("ignore")
    import obspy

    import seis.io as sio
    from seis.io import quakeml

    if case == "obspy read":
        run = lambda: [obspy.read_events(f, "QUAKEML") for f in files]  # noqa: E731
    elif case == "obspy read + to_tables":
        from seis.core import to_tables

        run = lambda: [  # noqa: E731
            to_tables(obspy.read_events(f, "QUAKEML"), need_origin=False) for f in files
        ]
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

    run()  # (a warm-up run, not timed)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        out = run()
        times.append(time.perf_counter() - t0)
        del out
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024  # (KiB on Linux)
    return {"best": min(times), "worst": max(times), "peak_gb": peak / 1e9}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("name")
    p.add_argument("files", nargs="+")
    p.add_argument("--repeat", type=int, default=3)
    p.add_argument("--cases", nargs="+", choices=CASES, default=CASES)
    p.add_argument("--case", help=argparse.SUPPRESS)
    a = p.parse_args()
    if a.case:
        print(json.dumps(measure(a.case, a.files, a.repeat)))
        return
    for case in a.cases:
        repeat = a.repeat
        cmd = [sys.executable, "-I", __file__, a.name, *a.files, "--case", case]
        out = subprocess.run(
            [*cmd, "--repeat", str(repeat)], check=True, capture_output=True, text=True
        )
        r = json.loads(out.stdout)
        row = (
            f"| {a.name} | {case} | {r['best']:.2f} | {r['worst']:.2f} "
            f"| {r['peak_gb']:.2f} |"
        )
        print(row, flush=True)


if __name__ == "__main__":
    main()
