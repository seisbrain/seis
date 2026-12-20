"""Waveform processing: the methods of `seis.Spool` against ObsPy's of the
same steps, on the same random walks at 100 Hz. ObsPy's methods change the
stream in place, on a fresh copy made before each repetition (not timed);
seis's return a new spool and leave the input unchanged. Two steps do not do
the same at the edges: `seis.Spool.pass_filter()` also pads the ends before it
filters, and at a gap `seis.Spool.chunk()` keeps the pieces apart, where
ObsPy's ``merge()`` joins them with masked samples.
``crates/seis-waveform/benches`` times more of ObsPy's methods with these
generators."""

from __future__ import annotations

import numpy as np
import obspy

import seis
from seis.benchmark._harness import Case
from seis.benchmark._programs import _data

TITLE = "Waveform"
SHORT = "ObsPy"
ORIGINAL = "ObsPy 1.5.2 (NumPy, SciPy)"
NPTS = 100_000
METHODS = {
    "detrend": "detrend linear",
    "taper": "taper 5% hann",
    "filter": "filter bandpass zerophase",
    "integrate": "integrate",
    "merge": "merge (gaps, overlaps)",
}
#: The steps of `METHODS` on a spool, which may be computed when its samples are read.
STEPS = {
    "detrend": lambda spool: spool.detrend("time"),
    "taper": lambda spool: spool.taper(time=0.05),
    "filter": lambda spool: spool.pass_filter(time=(1.0, 10.0)),
    "integrate": lambda spool: spool.integrate("time"),
    "merge": lambda spool: spool.chunk(time=None),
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
    """Name to ``(method, args, kwargs)`` of the methods timed on ObsPy's stream."""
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
    return seis.spool(base), base, method, args, kwargs


def prepare(case, inputs, impl):
    spool, stream, *call = inputs
    return spool if impl == "seis" else (stream.copy(), *call)


def run_seis(case, inputs, threads):
    _data.read_samples(STEPS[case](inputs))


def run_original(case, inputs, threads):
    stream, method, args, kwargs = inputs
    getattr(stream, method)(*args, **kwargs)
