"""Waveform processing: `aseis.Stream` methods against ObsPy's on the same
streams (the methods and streams of
``crates/aseis-waveform/benches/bench_vs_obspy.py``). Both work in place
on a fresh copy made before each repetition (not timed): ObsPy's
methods change the stream, and aseis's do so with ``inplace=True``."""

from __future__ import annotations

import aseis.waveform as wf
from benchmarks.harness import Case, load_script

TITLE = "Waveform"
SHORT = "ObsPy"
ORIGINAL = "ObsPy 1.5.2 (NumPy, SciPy)"
NPTS = 100_000
METHODS = {
    "detrend": "detrend linear",
    "taper": "taper 5% hann",
    "filter": "filter bandpass zerophase",
    "integrate": "integrate",
    "trim": "trim with padding",
    "merge": "merge (gaps, overlaps)",
}
CASES = {
    case: Case("traces", (1, 10, 100, 500), quick=(1, 10), realistic=100, label=name)
    for case, name in METHODS.items()
}


def _bench():
    return load_script("crates/aseis-waveform/benches/bench_vs_obspy.py", "wf_bench")


def setup(case, size):
    bench = _bench()
    base = bench.make_stream(size, NPTS)
    method, args, kwargs = bench.methods(base)[METHODS[case]]
    if case == "merge":
        base = bench.pieces(base)
    return base, wf.from_obspy(base), method, args, kwargs


def prepare(case, inputs, impl):
    obspy_stream, aseis_stream, method, args, kwargs = inputs
    stream = aseis_stream if impl == "aseis" else obspy_stream
    return stream.copy(), method, args, kwargs


def run_aseis(case, inputs, threads):
    stream, method, args, kwargs = inputs
    getattr(stream, method)(*args, inplace=True, **kwargs)


def run_original(case, inputs, threads):
    stream, method, args, kwargs = inputs
    getattr(stream, method)(*args, **kwargs)
