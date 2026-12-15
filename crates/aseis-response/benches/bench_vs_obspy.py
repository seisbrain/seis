"""Time ``Stream.remove_response`` of aseis against ObsPy.

Usage::

    python crates/aseis-response/benches/bench_vs_obspy.py [--repeat 3]
        [--obspy-max-traces 100]

The inventory is built in memory from two of ObsPy's bundled 100 Hz
responses (GeoNet ``RESP.NZ.CRLZ.10.HHZ``, four FIR stages, and
``RESP.XX.NR008..HHZ.130.1.100``), one channel per trace with its own
calibration (the sensor gain and the sensitivity scaled by 0.95 to 1.05),
as a real network: every trace has a distinct response, and the datalogger
stages repeat. Traces are int32 noise at 100 Hz, ``output="VEL"`` and
``water_level=60``.

Prints the best of ``--repeat`` wall-clock times as a Markdown table: aseis
(``inplace=False``) on one thread and on all threads (``RAYON_NUM_THREADS``),
and ObsPy's ``remove_response`` on a fresh copy (not timed). ObsPy is timed
once, and only for workloads of at most ``--obspy-max-traces`` traces of an
hour (it takes about 1.7 s per hour-long trace).
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import obspy
from obspy.core.inventory import Channel, Inventory, Network, Site, Station

WORKLOADS = {
    "1 x 1 h": (1, 360_000),
    "100 x 1 h": (100, 360_000),
    "1000 x 1 h": (1000, 360_000),
    "1000 x 1 min": (1000, 6_000),
}
T0 = obspy.UTCDateTime(2024, 1, 1)
TEMPLATES = (
    "signal/tests/data/RESP.NZ.CRLZ.10.HHZ",
    "io/xseed/tests/data/RESP.XX.NR008..HHZ.130.1.100",
)


def make_inventory(n: int) -> Inventory:
    base = Path(obspy.__file__).parent
    templates = [
        obspy.read_inventory(str(base / p))[0][0][0].response for p in TEMPLATES
    ]
    rng = np.random.default_rng(42)
    stations = []
    for i in range(n):
        r = copy.deepcopy(templates[i % 2])
        factor = rng.uniform(0.95, 1.05)
        r.response_stages[0].stage_gain *= factor
        r.instrument_sensitivity.value *= factor
        cha = Channel("HHZ", "00", 0.0, 0.0, 0.0, 0.0, sample_rate=100.0)
        cha.start_date, cha.response = obspy.UTCDateTime(2010, 1, 1), r
        sta = Station(f"S{i:04d}", 0.0, 0.0, 0.0, site=Site(name=f"site {i}"))
        sta.channels.append(cha)
        stations.append(sta)
    return Inventory([Network("XX", stations=stations)], source="aseis benchmark")


def make_stream(n: int, npts: int) -> obspy.Stream:
    rng = np.random.default_rng(0)
    return obspy.Stream(
        [
            obspy.Trace(
                (rng.standard_normal(npts) * 1000).astype(np.int32),
                header={
                    "network": "XX",
                    "station": f"S{i:04d}",
                    "location": "00",
                    "channel": "HHZ",
                    "sampling_rate": 100.0,
                    "starttime": T0,
                },
            )
            for i in range(n)
        ]
    )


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


def time_aseis(repeat: int) -> dict:
    from aseis.waveform import from_obspy

    out = {}
    for name, (n, npts) in WORKLOADS.items():
        inv, st = make_inventory(n), from_obspy(make_stream(n, npts))
        out[name] = best(lambda _, s=st, i=inv: s.remove_response(i, **KWARGS), repeat)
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
    parser.add_argument("--aseis-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    warnings.simplefilter("ignore")
    if args.aseis_only:
        json.dump(time_aseis(args.repeat), sys.stdout)
        return
    runs = {}
    for label, threads in (("1 thread", "1"), ("all threads", str(os.cpu_count()))):
        env = dict(os.environ, RAYON_NUM_THREADS=threads)
        proc = subprocess.run(
            [sys.executable, __file__, "--aseis-only", "--repeat", str(args.repeat)],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        runs[label] = json.loads(proc.stdout)
    ref = time_obspy(args.obspy_max_traces)
    print(f"ObsPy {obspy.__version__}, numpy {np.__version__}, {os.cpu_count()} CPUs")
    print()
    print("| workload | ObsPy | aseis, 1 thread | aseis, all threads | speedup |")
    print("|---|---:|---:|---:|---:|")
    for name in WORKLOADS:
        one, many = runs["1 thread"][name], runs["all threads"][name]
        obspy_time = f"{ref[name]:.3f}" if name in ref else "not run"
        speedup = f"{ref[name] / min(one, many):.0f}x" if name in ref else ""
        print(f"| {name} | {obspy_time} | {one:.3f} | {many:.3f} | {speedup} |")


if __name__ == "__main__":
    main()
