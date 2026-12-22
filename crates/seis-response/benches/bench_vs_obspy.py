"""Time ``seis.Spool.remove_response`` against ObsPy's ``Stream``.

Usage::

    python crates/seis-response/benches/bench_vs_obspy.py [--repeat 3]
        [--obspy-max-traces 100]

The inventory is built in memory from two of ObsPy's bundled 100 Hz
responses (GeoNet ``RESP.NZ.CRLZ.10.HHZ``, four FIR stages, and
``RESP.XX.NR008..HHZ.130.1.100``), one channel per trace with its own
calibration (the sensor gain and the sensitivity scaled by 0.95 to 1.05),
as a real network: every trace has a distinct response, and the datalogger
stages repeat. Traces are int32 noise at 100 Hz, ``output="VEL"`` and
``water_level=60``.

Prints the best of ``--repeat`` wall-clock times as a Markdown table: seis
(a new spool) on one thread and on all threads (``RAYON_NUM_THREADS``),
and ObsPy's ``remove_response`` on a fresh copy (not timed). ObsPy is timed
once, and only for workloads of at most ``--obspy-max-traces`` traces of an
hour (it takes about 1.7 s per hour-long trace).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import warnings

import numpy as np
import obspy

# The networks and streams of `seis benchmark --program inventory`.
from seis.benchmark._programs.inventory import response_inventory as make_inventory
from seis.benchmark._programs.inventory import response_stream as make_stream

WORKLOADS = {
    "1 x 1 h": (1, 360_000),
    "100 x 1 h": (100, 360_000),
    "1000 x 1 h": (1000, 360_000),
    "1000 x 1 min": (1000, 6_000),
}


def best(fn, repeat: int, setup=None) -> float:
    times = []
    for _ in range(repeat):
        arg = setup() if setup else None
        t0 = time.perf_counter()
        out = fn(arg)
        times.append(time.perf_counter() - t0)
        del out, arg
    return min(times)


KWARGS = {"output": "VEL", "water_level": 60.0}


def time_seis(repeat: int) -> dict:
    import seis

    out = {}
    for name, (n, npts) in WORKLOADS.items():
        inv = seis.Inventory.from_obspy(make_inventory(n))
        st = seis.spool(make_stream(n, npts))
        # (the steps of a spool wait until its samples are used)
        out[name] = best(
            lambda _, s=st, i=inv: s.remove_response(i, **KWARGS).load(), repeat
        )
    return out


def time_obspy(max_traces: int) -> dict:
    out = {}
    for name, (n, npts) in WORKLOADS.items():
        if npts > 6_000 and n > max_traces:
            continue
        inv, st = make_inventory(n), make_stream(n, npts)
        out[name] = best(lambda s, i=inv: s.remove_response(i, **KWARGS), 1, st.copy)
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--obspy-max-traces", type=int, default=100)
    parser.add_argument("--seis-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    if args.seis_only:
        json.dump(time_seis(args.repeat), sys.stdout)
        return
    runs = {}
    for label, threads in (("1 thread", "1"), ("all threads", str(os.cpu_count()))):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        proc = subprocess.run(
            [sys.executable, __file__, "--seis-only", "--repeat", str(args.repeat)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        runs[label] = json.loads(proc.stdout)
    ref = time_obspy(args.obspy_max_traces)
    print(f"ObsPy {obspy.__version__}, numpy {np.__version__}, {os.cpu_count()} CPUs")
    print()
    print("| workload | ObsPy | seis, 1 thread | seis, all threads | speedup |")
    print("|---|---:|---:|---:|---:|")
    for name in WORKLOADS:
        one, many = runs["1 thread"][name], runs["all threads"][name]
        obspy_time = f"{ref[name]:.3f}" if name in ref else "not run"
        speedup = f"{ref[name] / min(one, many):.0f}x" if name in ref else ""
        print(f"| {name} | {obspy_time} | {one:.3f} | {many:.3f} | {speedup} |")


if __name__ == "__main__":
    main()
