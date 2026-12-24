"""
Differential tests against SourceSpec 1.8 (PyPI ``sourcespec``): the
spectra (taper, FFT, frequency integration, band cut, log smoothing,
log-spaced sampling), the noise weighting, the Brune model, the fit, the
radiated-energy pieces and the summary statistics. The ObsPy comparisons
(Wood-Anderson, ML) are in ``tests/source``.

The windows have an odd number of samples, where SourceSpec's FFT uses
every sample (it drops the last one of an even window but keeps the
frequencies of the full length: see PORTING.md), and ``freqmin`` is a
frequency of the spectrum, where both log grids start.

SourceSpec 1.8 on a current stack: run with
``pytest tests/oracle_tests/test_source.py --oracle`` after
``pip install sourcespec==1.8 six``. Two incompatibilities are
handled here, without changing the installed package. Its
``ssp_build_spectra`` imports ``scipy.integrate.cumtrapz``, which SciPy
1.14 removed: `ssp()` supplies ``cumulative_trapezoid`` under that name
for the import only (the functions compared never call it). Its
``ssp_setup.configure`` (the command line's set-up) exits on Matplotlib
3.9 or newer through ``_check_library_versions``: these tests never call
it, but build each configuration as an ``AttributeDict`` of the settings
compared, so the version check is never reached (a full SourceSpec run
skips it with ``mock.patch.object(ssp_setup, "_check_library_versions")``
around ``configure``).
"""

from __future__ import annotations

import numpy as np
import pytest
from obspy import Trace
from seis._seis import source as _src
from shared import requires_reference
from source_helpers import dataset

from seis import source

pytestmark = requires_reference("sourcespec")

RATE = 100.0
N = 501  # samples of each window (odd)
FMAX = 30.0


def ssp():
    """The SourceSpec modules compared, imported with SciPy's
    ``cumulative_trapezoid`` as ``cumtrapz`` (removed in SciPy 1.14) for
    the import only; SciPy is left as it was."""
    from unittest import mock

    import scipy.integrate

    with mock.patch.object(
        scipy.integrate,
        "cumtrapz",
        scipy.integrate.cumulative_trapezoid,
        create=True,
    ):
        from sourcespec import (
            ssp_build_spectra,
            ssp_data_types,
            ssp_inversion,
            ssp_radiated_energy,
            ssp_spectral_model,
            ssp_summary_statistics,
            ssp_util,
        )
        from sourcespec.spectrum import AttributeDict, Spectrum

    return {
        "ssp_build_spectra": ssp_build_spectra,
        "ssp_data_types": ssp_data_types,
        "ssp_inversion": ssp_inversion,
        "ssp_radiated_energy": ssp_radiated_energy,
        "ssp_spectral_model": ssp_spectral_model,
        "ssp_summary_statistics": ssp_summary_statistics,
        "ssp_util": ssp_util,
        "AttributeDict": AttributeDict,
        "Spectrum": Spectrum,
    }


def window_data(event: int = 0):
    """One synthetic S record of an event: its samples, and the
    first samples of the signal and noise windows of `seis.source.spectra`
    (noise ending 1 s before the P pick)."""
    d = dataset()
    spec = source.spectra(d.catalog, d.stream)
    spec = spec.select(combined=~spec.get_array("combined"))
    spec = spec.select(
        station="S003",
        event_id=d.truth.event_id[event],
        channel="HHN",
    )
    [pick], [signal_start], [noise_start] = (
        spec.get_array(name) for name in ("pick_time", "signal_start", "noise_start")
    )
    tr = next(
        t
        for t in d.stream.select(station="S003", channel="HHN")
        if t.stats.starttime.ns <= pick.astype(np.int64) <= t.stats.endtime.ns
    )
    start = np.datetime64(tr.stats.starttime.ns, "ns")
    first = round((signal_start - start) / np.timedelta64(10, "ms"))
    noise = round((noise_start - start) / np.timedelta64(10, "ms"))
    return np.ascontiguousarray(tr.data, dtype=np.float64), first, noise


def sourcespec_spectrum(x, first, smooth=0.2, n=N):
    s = ssp()
    sig = x[first : first + n].copy()
    s["ssp_util"].cosine_taper(sig, width=0.05)
    spec = s["Spectrum"](obspy_trace=Trace(sig, header={"delta": 1 / RATE}))
    spec = spec.slice(3 * RATE / n, FMAX)
    spec.data /= 2 * np.pi * spec.freq
    s["ssp_build_spectra"]._smooth_spectrum(spec, smooth)
    return spec


def ours(x, signal_first, noise_first, smooth=0.2, n=N):
    t0, n0 = signal_first / RATE, noise_first / RATE
    length = (n - 1) / RATE
    return _src.spectra(
        [x],
        np.array([RATE]),
        np.array([0]),
        *(np.array([at]) for at in (t0, t0 + length, n0, n0 + length)),
        np.array([-1]),
        freqmin=3 * RATE / n,
        freqmax=FMAX,
        spectral_smooth_width_decades=smooth,
    )


@pytest.mark.parametrize("smooth", [0.1, 0.2, 0.4])
def test_spectra_match_sourcespec(smooth):
    """Same grid, and the smoothed spectra to 1e-9 relative."""
    check_spectra(smooth, N)


@pytest.mark.parametrize("n", [315, 345, 365])
def test_band_edge_between_two_frequencies_matches_sourcespec(n):
    """Windows whose 30 Hz band edge lies halfway between two frequencies:
    the one kept as the nearest is the one rounding puts closer, which
    SourceSpec takes from numpy's frequencies, ``k * (1 / (n * dt))``."""
    k = FMAX * n / RATE
    assert k == int(k) + 0.5
    check_spectra(0.2, n)


def check_spectra(smooth, n):
    """Compare the spectra of windows of ``n`` samples with SourceSpec's."""
    x, sf, nf = window_data()
    out = ours(x, sf, nf, smooth, n)
    assert out["n_samples"][0] == n
    for first, name in [(sf, "signal"), (nf, "noise")]:
        spec = sourcespec_spectrum(x, first, smooth, n)
        f = out["frequency"]
        m = min(len(f), len(spec.freq_logspaced))
        np.testing.assert_allclose(f[:m], spec.freq_logspaced[:m], rtol=1e-12)
        mine = out[name][0, :m]
        ok = np.isfinite(mine)
        assert ok.sum() >= m - 1
        np.testing.assert_allclose(mine[ok], spec.data_logspaced[:m][ok], rtol=1e-9)


def test_noise_weight_matches_sourcespec():
    s = ssp()
    x, sf, nf = window_data()
    out = ours(x, sf, nf)
    spec = sourcespec_spectrum(x, sf)
    noise = sourcespec_spectrum(x, nf)
    config = s["AttributeDict"](spectral_smooth_width_decades=0.2)
    weight = s["ssp_build_spectra"]._build_weight_from_noise(config, spec, noise)
    mine = out["weight"][0]
    ok = np.isfinite(mine)
    np.testing.assert_allclose(
        mine[ok], weight.data_logspaced[: len(mine)][ok], rtol=1e-9, atol=1e-12
    )
    snr = np.mean(spec.data / noise.data)
    assert out["snr"][0] == pytest.approx(snr, rel=1e-9)


def test_brune_model_and_conversions_match_sourcespec():
    s = ssp()
    f = np.geomspace(0.1, 50, 30)
    for mw, fc, ts in [(2.0, 10.0, 0.01), (4.5, 0.8, 0.05)]:
        want = s["ssp_spectral_model"].spectral_model(f, mw, fc, ts)
        np.testing.assert_allclose(
            source.source_spectrum(f, mw, fc, ts), want, atol=1e-12
        )
    m0 = np.array([1e10, 3e14, 5e19])
    np.testing.assert_allclose(
        source.moment_magnitude(m0), s["ssp_util"].moment_to_mag(m0), atol=1e-12
    )
    np.testing.assert_allclose(
        source.seismic_moment(np.array([1.0, 5.0])),
        s["ssp_util"].mag_to_moment(np.array([1.0, 5.0])),
        rtol=1e-12,
    )


@pytest.mark.parametrize("event", [0, 1])
def test_fit_matches_sourcespec_tnc(event):
    """SourceSpec's TNC fit with its starting values and bounds, and ours,
    on SourceSpec's spectrum and weight: Mw within 0.001, fc within 0.5%
    and t* within 5e-4 s (different optimizers on the same misfit; ours
    reaches a misfit at least as small)."""
    s = ssp()
    x, sf, nf = window_data(event)
    spec = sourcespec_spectrum(x, sf)
    noise = sourcespec_spectrum(x, nf)
    config = s["AttributeDict"](
        spectral_smooth_width_decades=0.2,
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
    weight = s["ssp_build_spectra"]._build_weight_from_noise(config, spec, noise)
    coeff, r = 1e15, 3e4
    f = spec.freq_logspaced
    y = s["ssp_util"].moment_to_mag(spec.data_logspaced * coeff * r)
    w = weight.data_logspaced
    inv = s["ssp_inversion"]
    idx0, idx1 = inv._freq_ranges_for_Mw0_and_tstar0(config, w, f, "X")
    initial = s["ssp_data_types"].InitialValues(
        np.nanmean(y[idx0:idx1]), f[idx1], 0.045
    )
    spec.stats.hypo_dist = r / 1e3
    spec.stats.instrtype = "vel"
    spec.data_mag_logspaced = y
    bounds = s["ssp_data_types"].Bounds(config, spec, initial)
    bounds.Mw_min = np.nanmin(y[idx0:idx1]) * 0.9
    bounds.Mw_max = np.nanmax(y[idx0:idx1]) * 1.1
    want, want_err, _ = inv._curve_fit(config, spec, w, 1 / np.sqrt(w), initial, bounds)
    # Ours, on the same spectrum: the moment coefficient and distance give
    # the same magnitudes (density, velocities and radiation chosen so).
    rho, v, rad, free = 2500.0, 3000.0, 0.62, 2.0
    c = 4 * np.pi * rho * v**3 / (free * rad)
    scale = coeff / c
    one = np.ones(1)
    got = _src.fit_spectra(
        f,
        (spec.data_logspaced * scale)[None, :],
        (noise.data_logspaced * scale)[None, :],
        w[None, :],
        one * r,
        one * 8.0,
        one * rho,
        one * v,
        one * v,
        one * rho,
        one * v,
        radiation=rad,
    )
    assert got["status"][0] == 0
    # Our optimum fits at least as well.
    model = s["ssp_spectral_model"].spectral_model

    def misfit(p):
        return np.sqrt(np.sum(w * (y - model(f, *p)) ** 2) / len(f))

    mine = [got["mw"][0], got["fc"][0], got["t_star"][0]]
    assert misfit(mine) <= misfit(want) * (1 + 1e-6)
    assert got["mw"][0] == pytest.approx(want[0], abs=0.001)
    assert got["fc"][0] == pytest.approx(want[1], rel=0.005)
    assert got["t_star"][0] == pytest.approx(want[2], abs=5e-4)
    errs = [e[0] for e in want_err]
    assert got["mw_lower_uncertainty"][0] == pytest.approx(errs[0], rel=0.5)


def test_energy_pieces_match_sourcespec():
    s = ssp()
    er = s["ssp_radiated_energy"]
    # The finite-bandwidth correction and the coefficient.
    for fmax, fc in [(30.0, 5.0), (10.0, 20.0)]:
        r = er._finite_bandwidth_correction(None, fc, fmax)
        x = fmax / fc
        assert r == pytest.approx(2 / np.pi * (np.arctan(x) - x / (1 + x**2)))
    assert er._radiated_energy_coefficient(2500, 3000, 2, 0.62, 0.62) == (
        pytest.approx(8 * np.pi * 2500 * 3000 / 4)
    )


@pytest.mark.parametrize("phase", ["P", "S"])
def test_energy_matches_sourcespec(phase):
    """The radiated energy of a fit against SourceSpec's assembly
    (`radiated_energy_and_apparent_stress`): its coefficient for a receiver
    medium, with the average radiation pattern, the P/S energy ratio, noise
    subtraction and the finite-bandwidth correction.
    The integral is the trapezoid on the common grid (PORTING difference
    11), evaluated here with SourceSpec's integrand. The weights are 1, so seis
    too takes the whole band, SourceSpec's default."""
    er = ssp()["ssp_radiated_energy"]
    f = np.geomspace(0.5, 20.0, 60)
    u = 1e-6 / (1 + (f / 6.0) ** 2) * np.exp(-np.pi * f * 0.02)
    un = 0.05 * u * (f / 10.0) ** 0.5
    r, rho, v = 2e4, 2400.0, 4500.0
    medium = (r, 4.0, 2600.0, 6000.0, 3500.0, rho, v)
    got = _src.fit_spectra(
        f,
        u[None, :],
        un[None, :],
        np.ones((1, len(f))),
        *[np.array([x]) for x in medium],
        phase=phase,
    )
    assert got["status"][0] == 0
    t_star, fc = got["t_star"][0], got["fc"][0]

    def integral(x):
        data = 2 * np.pi * f * r * x * np.exp(np.pi * t_star * f)
        return np.trapezoid(data**2, f)

    average = 0.52 if phase == "P" else 0.62
    coeff = er._radiated_energy_coefficient(rho, v, 2.0, average, average)
    coeff *= 1 + 15.6 if phase == "P" else 1 + 1 / 15.6
    want = coeff * (integral(u) - integral(un))
    want /= er._finite_bandwidth_correction(None, fc, f[-1])
    assert got["energy"][0] == pytest.approx(want, rel=1e-9)


def test_summary_statistics_match_sourcespec():
    s = ssp()
    stats = s["ssp_summary_statistics"]
    rng = np.random.default_rng(4)
    v = rng.uniform(1, 10, 12)
    err = rng.uniform(0.1, 0.5, 12)
    errors = np.vstack([err, err * 1.5]).T
    for log in (False, True):
        mean, std = stats._avg_and_std(v, errors, logarithmic=log)
        out = _src.summarize(
            v, err, err * 1.5, np.array([0, 12], dtype=np.int64), logarithmic=log
        )
        assert out["value"][0] == pytest.approx(mean, rel=1e-12)
        assert out["lower"][0] == pytest.approx(std[0], rel=1e-12)
        assert out["upper"][0] == pytest.approx(std[1], rel=1e-12)
