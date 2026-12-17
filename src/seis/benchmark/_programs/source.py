"""Source spectra and fits: `seis.source.spectra_arrays` and
`fit_spectra_arrays` against SourceSpec 1.8's functions for the same steps
(taper, spectrum, band cut, log smoothing and resampling, noise weight,
Brune fit with TNC), one record at a time, through
``seis.test.reference.source``: S windows of 501 samples at 100 Hz,
fitted from 0.6 to 30 Hz."""

from __future__ import annotations

import numpy as np

import seis.source as ssrc
import seis.test.reference.source as reference
from seis import examples
from seis.benchmark._harness import Case

TITLE = "Source spectra"
SHORT = "SourceSpec"
ORIGINAL = "SourceSpec 1.8 (Python)"
CASES = {
    "fit": Case("records", (10, 100, 1000), quick=(10,), realistic=100),
}
RATE = 100.0
N = 501
FMIN = 3 * RATE / N
FMAX = 30.0
SMOOTH = 0.2
#: Distance (m), density (kg/m^3), velocity (m/s), radiation and free
#: surface of the fit (seis), and the moment coefficient SourceSpec gets
#: from them, so that both fit the same magnitudes.
DISTANCE, RHO, V, RAD, FREE = 3e4, 2500.0, 3000.0, 0.62, 2.0
COEFF = 4 * np.pi * RHO * V**3 / (FREE * RAD)


def missing() -> str | None:
    if not reference.available():
        return "sourcespec is not installed (pip install sourcespec==1.8 six)"
    return None


def setup(case, size):
    """``size`` records: one S record of `seis.examples.make_source`
    with its signal and noise windows, each copy with its own noise."""
    d = examples.make_source(n_events=1, n_stations=8, mw=3.0, fc=5.0)
    spec = ssrc.spectra(d.catalog, d.stream)
    k = int(np.flatnonzero(~spec.combined.values & (spec.channel.values == "HHN"))[0])
    tr = d.stream.select(
        station=str(spec.station.values[k]), channel=str(spec.channel.values[k])
    )[0]
    start = np.datetime64(tr.stats.starttime.ns, "ns")
    step = np.timedelta64(10, "ms")
    first = round((spec.signal_start.values[k] - start) / step)
    noise = round((spec.noise_start.values[k] - start) / step)
    x = np.asarray(tr.data, dtype=np.float64)
    rng = np.random.default_rng(0)
    scale = np.std(x[noise : noise + N])
    records = x + 0.1 * scale * rng.standard_normal((size, len(x)))
    return records, first, noise


def run_seis(case, inputs, threads):
    records, first, noise = inputs
    n = len(records)
    t0, n0 = first / RATE, noise / RATE
    out = ssrc.spectra_arrays(
        records,
        np.full(n, RATE),
        np.arange(n),
        np.full(n, t0),
        np.full(n, t0 + (N - 1) / RATE),
        np.full(n, n0),
        np.full(n, n0 + (N - 1) / RATE),
        np.full(n, -1),
        freq_min=FMIN,
        freq_max=FMAX,
        smooth_width=SMOOTH,
    )
    one = np.ones(n)
    ssrc.fit_spectra_arrays(
        out["frequency"],
        out["signal"],
        out["noise"],
        out["weight"],
        one * DISTANCE,
        one * 8.0,
        one * RHO,
        one * V,
        one * V,
        one * RHO,
        one * V,
        one * RAD,
    )


def run_original(case, inputs, threads):
    records, first, noise = inputs
    reference.fit_records(
        records,
        first,
        noise,
        rate=RATE,
        n=N,
        fmin=FMIN,
        fmax=FMAX,
        smooth=SMOOTH,
        distance=DISTANCE,
        coeff=COEFF,
    )
