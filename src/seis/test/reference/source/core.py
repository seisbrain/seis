"""Running SourceSpec 1.8's spectrum and fit steps in process."""

from __future__ import annotations

import importlib
import importlib.util
from types import SimpleNamespace
from unittest import mock

import numpy as np
from obspy import Trace

#: The SourceSpec modules that the fit and the oracle tests use.
MODULES = ("ssp_build_spectra", "ssp_data_types", "ssp_inversion", "ssp_util")
MODULES += ("ssp_radiated_energy", "ssp_spectral_model", "ssp_summary_statistics")
MODULES += ("spectrum",)


def available() -> bool:
    """Whether ``sourcespec`` can be imported."""
    return importlib.util.find_spec("sourcespec") is not None


def modules() -> SimpleNamespace:
    """SourceSpec's modules, imported with SciPy's ``cumulative_trapezoid``
    as ``cumtrapz`` (removed in SciPy 1.14) for the import only."""
    import scipy.integrate

    with mock.patch.object(
        scipy.integrate, "cumtrapz", scipy.integrate.cumulative_trapezoid, create=True
    ):
        # By name: SourceSpec is optional (a test-only oracle).
        ssp = {name: importlib.import_module(f"sourcespec.{name}") for name in MODULES}
    return SimpleNamespace(
        build=ssp["ssp_build_spectra"],
        data_types=ssp["ssp_data_types"],
        inversion=ssp["ssp_inversion"],
        radiated_energy=ssp["ssp_radiated_energy"],
        spectral_model=ssp["ssp_spectral_model"],
        summary_statistics=ssp["ssp_summary_statistics"],
        util=ssp["ssp_util"],
        AttributeDict=ssp["spectrum"].AttributeDict,
        Spectrum=ssp["spectrum"].Spectrum,
    )


def _spectrum(ssp, x, first, *, rate, n, fmin, fmax, smooth):
    sig = x[first : first + n].copy()
    ssp.util.cosine_taper(sig, width=0.05)
    spec = ssp.Spectrum(obspy_trace=Trace(sig, header={"delta": 1 / rate}))
    spec = spec.slice(fmin, fmax)
    spec.data /= 2 * np.pi * spec.freq
    ssp.build._smooth_spectrum(spec, smooth)
    return spec


def fit_records(
    records, first, noise, *, rate, n, fmin, fmax, smooth, distance, coeff
) -> list:
    """
    For each record (a row of ``records``): SourceSpec's taper, spectrum,
    band cut and log smoothing of the S window of ``n`` samples from
    ``first`` and of the noise window from ``noise``, its noise weight, and
    its Brune fit with TNC, as ``tests/oracle_tests/test_source.py``
    compares them. ``distance`` (m) and ``coeff`` (the moment coefficient)
    turn the displacement spectrum into magnitudes. Returns the fits.
    """
    ssp = modules()
    config = ssp.AttributeDict(
        spectral_smooth_width_decades=smooth,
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
    window = dict(rate=rate, n=n, fmin=fmin, fmax=fmax, smooth=smooth)
    fits = []
    for x in records:
        spec = _spectrum(ssp, x, first, **window)
        noise_spec = _spectrum(ssp, x, noise, **window)
        weight = ssp.build._build_weight_from_noise(config, spec, noise_spec)
        f = spec.freq_logspaced
        y = ssp.util.moment_to_mag(spec.data_logspaced * coeff * distance)
        w = weight.data_logspaced
        idx0, idx1 = ssp.inversion._freq_ranges_for_Mw0_and_tstar0(config, w, f, "X")
        initial = ssp.data_types.InitialValues(np.nanmean(y[idx0:idx1]), f[idx1], 0.045)
        spec.stats.hypo_dist = distance / 1e3
        spec.stats.instrtype = "vel"
        spec.data_mag_logspaced = y
        bounds = ssp.data_types.Bounds(config, spec, initial)
        bounds.Mw_min = np.nanmin(y[idx0:idx1]) * 0.9
        bounds.Mw_max = np.nanmax(y[idx0:idx1]) * 1.1
        fits.append(
            ssp.inversion._curve_fit(config, spec, w, 1 / np.sqrt(w), initial, bounds)
        )
    return fits
