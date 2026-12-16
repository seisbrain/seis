"""Source spectra and fits: `seis.source.spectra_arrays` and
`fit_spectra_arrays` against SourceSpec 1.8's functions for the same steps
(taper, spectrum, band cut, log smoothing and resampling, noise weight,
Brune fit with TNC), one record at a time, as the differential tests
compare them (``tests/oracle_tests/test_source.py``): S windows of 501
samples at 100 Hz, fitted from 0.6 to 30 Hz."""

from __future__ import annotations

import importlib.util
from unittest import mock

import numpy as np
from obspy import Trace

import seis.source as asrc
from benchmarks.harness import Case
from seis import examples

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
    if importlib.util.find_spec("sourcespec") is None:
        return "sourcespec is not installed (pip install sourcespec==1.8 six)"
    return None


def _ssp():
    """SourceSpec's modules, imported with SciPy's ``cumulative_trapezoid``
    as ``cumtrapz`` (removed in SciPy 1.14) for the import only."""
    import scipy.integrate

    with mock.patch.object(
        scipy.integrate, "cumtrapz", scipy.integrate.cumulative_trapezoid, create=True
    ):
        from sourcespec import (
            ssp_build_spectra,
            ssp_data_types,
            ssp_inversion,
            ssp_util,
        )
        from sourcespec.spectrum import AttributeDict, Spectrum
    return (
        ssp_build_spectra,
        ssp_data_types,
        ssp_inversion,
        ssp_util,
        AttributeDict,
        Spectrum,
    )


def setup(case, size):
    """``size`` records: one S record of `seis.examples.make_source`
    with its signal and noise windows, each copy with its own noise."""
    d = examples.make_source(n_events=1, n_stations=8, mw=3.0, fc=5.0)
    spec = asrc.spectra(d.catalog, d.stream)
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
    out = asrc.spectra_arrays(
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
    asrc.fit_spectra_arrays(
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


def _spectrum(modules, x, first):
    build, _, _, util, _, spectrum_class = modules
    sig = x[first : first + N].copy()
    util.cosine_taper(sig, width=0.05)
    spec = spectrum_class(obspy_trace=Trace(sig, header={"delta": 1 / RATE}))
    spec = spec.slice(FMIN, FMAX)
    spec.data /= 2 * np.pi * spec.freq
    build._smooth_spectrum(spec, SMOOTH)
    return spec


def run_original(case, inputs, threads):
    records, first, noise = inputs
    modules = _ssp()
    build, data_types, inversion, util, attribute_dict, _ = modules
    config = attribute_dict(
        spectral_smooth_width_decades=SMOOTH,
        weighting="noise",
        inv_algorithm="TNC",
        invert_t_star_0=False,
        t_star_0=0.045,
        t_star_0_variability=0.1,
        Mw_0_variability=0.1,
        Mw_0_from_event_file=False,
        fc_min_max=None,
        t_star_min_max=(0.001, 0.25),
        Qo_min_max=None,
        wave_type="S",
    )
    for x in records:
        spec = _spectrum(modules, x, first)
        noise_spec = _spectrum(modules, x, noise)
        weight = build._build_weight_from_noise(config, spec, noise_spec)
        f = spec.freq_logspaced
        y = util.moment_to_mag(spec.data_logspaced * COEFF * DISTANCE)
        w = weight.data_logspaced
        idx0, idx1 = inversion._freq_ranges_for_Mw0_and_tstar0(config, w, f, "X")
        initial = data_types.InitialValues(np.nanmean(y[idx0:idx1]), f[idx1], 0.045)
        spec.stats.hypo_dist = DISTANCE / 1e3
        spec.stats.instrtype = "vel"
        spec.data_mag_logspaced = y
        bounds = data_types.Bounds(config, spec, initial)
        bounds.Mw_min = np.nanmin(y[idx0:idx1]) * 0.9
        bounds.Mw_max = np.nanmax(y[idx0:idx1]) * 1.1
        inversion._curve_fit(config, spec, w, 1 / np.sqrt(w), initial, bounds)
