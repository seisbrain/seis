"""Time aseis.waveform against ObsPy.

Usage::

    python crates/aseis-waveform/benches/bench_vs_obspy.py [--repeat 3]

For each method, on one trace of 10^6 samples and on 500 traces of 10^5
samples (float64), prints the best of ``--repeat`` wall-clock times as a
Markdown table:

* ObsPy in place: the method on a fresh copy of the stream (the copy is
  not timed), as ObsPy works;
* ObsPy copy+op: ``st.copy().<method>(...)``, the copy timed too, which
  gives what aseis's default gives (a new stream, the input unchanged);
* aseis default (``inplace=False``) and aseis ``inplace=True`` (on a fresh
  copy, not timed), each on one thread and on all threads
  (``RAYON_NUM_THREADS``).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np
import obspy

SHAPES = {"1 x 1e6": (1, 1_000_000), "500 x 1e5": (500, 100_000)}


def make_stream(n_traces: int, npts: int) -> obspy.Stream:
    rng = np.random.default_rng(0)
    t0 = obspy.UTCDateTime(2024, 1, 1)
    return obspy.Stream(
        [
            obspy.Trace(
                np.cumsum(rng.standard_normal(npts)),
                header={
                    "station": f"S{i:03d}",
                    "sampling_rate": 100.0,
                    "starttime": t0,
                },
            )
            for i in range(n_traces)
        ]
    )


def pieces(st: obspy.Stream) -> obspy.Stream:
    """Each trace as three pieces: an equal-data overlap and a gap."""
    out = obspy.Stream()
    for tr in st:
        t, d = tr.stats.starttime, tr.stats.delta
        n = tr.stats.npts
        out += tr.slice(t, t + (n // 2) * d).copy()
        out += tr.slice(t + (n // 2 - 100) * d, t + (n - 1000) * d).copy()
        out += tr.slice(t + (n - 900) * d, t + n * d).copy()
    return out


def methods(st: obspy.Stream):
    t = st[0].stats.starttime
    end = st[0].stats.endtime
    return {
        "detrend linear": ("detrend", ("linear",), {}),
        "detrend demean": ("detrend", ("demean",), {}),
        "taper 5% hann": ("taper", (0.05,), {}),
        "filter bandpass zerophase": (
            "filter",
            ("bandpass",),
            {"freqmin": 1.0, "freqmax": 10.0, "corners": 4, "zerophase": True},
        ),
        "differentiate": ("differentiate", (), {}),
        "integrate": ("integrate", (), {}),
        "normalize": ("normalize", (), {}),
        "trim with padding": (
            "trim",
            (t + 1.234, end + 2.0),
            {"pad": True, "fill_value": 0.0},
        ),
        "merge (gaps, overlaps)": ("merge", (), {}),
    }


def best(func, repeat: int, setup=None) -> float:
    times = []
    for _ in range(repeat):
        arg = setup() if setup else None
        start = time.perf_counter()
        func(arg)
        times.append(time.perf_counter() - start)
    return min(times)


def time_aseis(repeat: int) -> dict:
    from aseis.waveform import from_obspy

    out = {}
    for shape, (n, npts) in SHAPES.items():
        base = make_stream(n, npts)
        st = from_obspy(base)
        merge_input = from_obspy(pieces(base))
        for name, (method, args, kwargs) in methods(base).items():
            source = merge_input if method == "merge" else st
            out[f"{shape}|{name}|default"] = best(
                lambda _, s=source, m=method, a=args, k=kwargs: getattr(s, m)(*a, **k),
                repeat,
            )
            out[f"{shape}|{name}|inplace"] = best(
                lambda s, m=method, a=args, k=kwargs: getattr(s, m)(
                    *a, inplace=True, **k
                ),
                repeat,
                setup=source.copy,
            )
    return out


def time_obspy(repeat: int) -> dict:
    out = {}
    for shape, (n, npts) in SHAPES.items():
        base = make_stream(n, npts)
        merge_input = pieces(base)
        for name, (method, args, kwargs) in methods(base).items():
            source = merge_input if method == "merge" else base
            out[f"{shape}|{name}|inplace"] = best(
                lambda s, m=method, a=args, k=kwargs: getattr(s, m)(*a, **k),
                repeat,
                setup=source.copy,
            )
            out[f"{shape}|{name}|copy"] = best(
                lambda _, s=source, m=method, a=args, k=kwargs: getattr(s.copy(), m)(
                    *a, **k
                ),
                repeat,
            )
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--aseis-only", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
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
    ref = time_obspy(args.repeat)
    print(f"ObsPy {obspy.__version__}, numpy {np.__version__}, {os.cpu_count()} CPUs")
    print()
    print(
        "| shape | method | ObsPy in place | ObsPy copy+op "
        "| aseis default, 1 thread | aseis default, all threads "
        "| aseis in place, 1 thread | aseis in place, all threads |"
    )
    print("|---|---|---:|---:|---:|---:|---:|---:|")
    for key in dict.fromkeys(k.rsplit("|", 1)[0] for k in ref):
        shape, name = key.split("|")
        times = [
            ref[f"{key}|inplace"],
            ref[f"{key}|copy"],
            runs["1 thread"][f"{key}|default"],
            runs["all threads"][f"{key}|default"],
            runs["1 thread"][f"{key}|inplace"],
            runs["all threads"][f"{key}|inplace"],
        ]
        print(f"| {shape} | {name} | " + " | ".join(f"{t:.4f}" for t in times) + " |")


if __name__ == "__main__":
    main()
