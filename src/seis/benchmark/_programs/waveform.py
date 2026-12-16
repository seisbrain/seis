"""Waveform processing: `seis.Stream` methods against ObsPy's on the same
streams (random walks at 100 Hz). Both work in place on a fresh copy made
before each repetition (not timed): ObsPy's methods change the stream, and
seis's do so with ``inplace=True``. ``crates/seis-waveform/benches`` times
more methods with these generators."""

from __future__ import annotations

import numpy as np
import obspy

import seis.waveform as wf
from seis.benchmark._harness import Case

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


def make_stream(n_traces: int, npts: int) -> obspy.Stream:
    """``n_traces`` random walks of ``npts`` samples at 100 Hz."""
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


def methods(st: obspy.Stream) -> dict[str, tuple[str, tuple, dict]]:
    """Name to ``(method, args, kwargs)`` of the timed `Stream` methods."""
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


def setup(case, size):
    base = make_stream(size, NPTS)
    method, args, kwargs = methods(base)[METHODS[case]]
    if case == "merge":
        base = pieces(base)
    return base, wf.from_obspy(base), method, args, kwargs


def prepare(case, inputs, impl):
    obspy_stream, seis_stream, method, args, kwargs = inputs
    stream = seis_stream if impl == "seis" else obspy_stream
    return stream.copy(), method, args, kwargs


def run_seis(case, inputs, threads):
    stream, method, args, kwargs = inputs
    getattr(stream, method)(*args, inplace=True, **kwargs)


def run_original(case, inputs, threads):
    stream, method, args, kwargs = inputs
    getattr(stream, method)(*args, **kwargs)
