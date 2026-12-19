"""
The reported one-sigma uncertainties against the true errors, over many
realizations of noise.

Synthetic elementary seismograms of 15 trial sources (1 km apart in depth,
the pulses drifting with depth) and 17 time shifts; records of a known
tensor at the middle source, plus noise of a known per-sample variance.
For each realization: the best tensor and its Mw, the posterior's mean
depth and time, and the best cell's (the centroid the catalog reports).
The root-mean-square of their errors from the truth (so bias counts) over
the realizations is compared with the root-mean-square of the reported
ones (the posterior samples' for the tensor and Mw, the probability
grid's for depth and time). Measured ratios (the best cell's last):

| Noise | Covariance | Ratio | Best cell |
|---|---|---|---|
| white | ``"none"``, the true ``data_variance`` | 0.92-1.05 | 1.11 |
| white | ``"noise"``, a record of one window | 1.00-1.20 | 1.21 |
| white | ``"toeplitz"``, ``"nonstationary"`` | 1.00-1.20 | 1.30 |
| white | ``"toeplitz"``, ISOLA's | 1.91-2.46 (depth, time 2.9) | 3.66 |
| 0.02-0.08 Hz | ``"noise"``, one window | 1.21-1.56 | 1.41 |
| 0.02-0.08 Hz | ``"noise"``, four windows | 1.07-1.26 | 1.09 |
| 0.02-0.08 Hz | ``"toeplitz"``, ``"nonstationary"`` | 1.23-1.60 | 1.55 |
| 0.02-0.08 Hz | ``"toeplitz"``, ISOLA's | 1.59-2.20 (depth, time 2.7) | 3.50 |
| 0.02-0.08 Hz, 2 Hz | ``"noise"``, one window | 1.64-1.89 | 1.61 |
| 0.02-0.08 Hz, 2 Hz | ``"noise"``, four windows | 0.98-1.44 | 1.32 |
| 0.02-0.08 Hz, 2 Hz | ``"toeplitz"``, ``"nonstationary"`` | 1.73-2.01 | 2.07 |
| white | ``"exponential"`` (ISOLA 2024's, 100 samples) | 2.03-3.40 | 3.60 |
| 0.02-0.08 Hz | ``"exponential"`` | 6.60-11.82 | 11.85 |
| 0.02-0.08 Hz, velocity | ``"noise"``, four windows | 1.10-1.33 | 1.12 |
| 0.02-0.08 Hz, velocity | ``"toeplitz"`` | 1.46-1.95 | 1.46 |
| 0.02-0.08 Hz, velocity | ``"exponential"`` | 5.52-19.01 | 19.05 |
| rising | ``"nonstationary"``, 41-sample window | 1.00-1.22 | 1.23 |
| rising | ``"toeplitz"`` (stationary) | 0.78-0.96 | 0.98 |

Covariances estimated from records carry their own sampling error, so
their ratios sit a little above 1 even for white noise. Their lags are
tapered to a tenth of the record; band-passed noise (correlated over
about 1 / bandwidth, 17 samples here) has more beyond that, which the
taper cuts unless the record is long: the residual covariances, whose
record is the window, understate the errors of narrow bands by up to 1.6
times at 1 Hz and 2 at 2 Hz.

The window is 160 samples of displacement records, at 1 Hz, in full
mode, unless said otherwise; velocity records are integrated inside, so
their white noise is red in displacement. What sets the band-passed bias
is a tenth of the noise record against the correlation length, about
rate / bandwidth samples: 17 at 1 Hz, 33 at 2 Hz. ``"exponential"``
(ISOLA 2024's type 2, kept as defined) weighs the fit but understates the
errors several-fold. "Rising" noise's standard deviation goes from a
tenth to twice ``SIGMA`` over the window.

The tolerances hold the sampling error of 150 realizations (about 6 %)
and those biases. They would not see errors 10 % too large; the exact
model covariance of one cell does (`test_one_cell_model_covariance_is_exact`).
The same unfiltered samples at 1 and 10 Hz give the same ratios to 1e-6,
so nothing scales with the sample interval: ISOLA's made the errors 3.2
times too large at 10 Hz.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from shared import slow

import seis.source.isola as isola
from seis import source

N_POINTS, N_STATIONS, N = 15, 4, 160
TRUE_POINT = N_POINTS // 2
MAX_SHIFT = 8
SIGMA = 0.5
TRUTH = np.array([1.0, -0.6, 0.4, 0.8, -0.3, 0.2])
REALIZATIONS = 150


def elementary() -> np.ndarray:
    """(point, station, 3, 6, time): pulses whose time and width drift
    with the trial source."""
    rng = np.random.default_rng(5)
    t = np.arange(N)
    g = np.zeros((N_POINTS, N_STATIONS, 3, 6, N))
    for idx in np.ndindex(N_STATIONS, 3, 6):
        centre, width = rng.uniform(0.3, 0.5) * N, rng.uniform(5, 9)
        amp, freq = rng.normal(), rng.uniform(0.15, 0.3)
        for p in range(N_POINTS):
            x = t - centre - 0.6 * p
            envelope = np.exp(-0.5 * (x / (width * (1 + 0.03 * p))) ** 2)
            g[(p, *idx)] = amp * envelope * np.cos(freq * x)
    return g


def options(rate: float, **kw) -> dict:
    """Unfiltered displacement, full tensors, shifts of +-8 samples."""
    return (
        dict(
            sampling_rate=rate,
            freqmin=0.0,
            freqmax=np.inf,
            motion="displacement",
            mode="full",
            time_shift_min=-MAX_SHIFT / rate,
            time_shift_max=MAX_SHIFT / rate,
            n_bootstrap=0,
        )
        | kw
    )


def error_ratios(
    rate: float, covariance: str, noise_windows: int = 1, ramp: bool = False, **kw
) -> np.ndarray:
    """Per quantity (6 tensor elements, Mw, mean depth and time, best
    cell's depth and time): the root-mean-square error from the truth
    over the root-mean-square reported one; ``"noise"`` from a record of
    ``noise_windows`` windows; with ``ramp``, the noise's standard
    deviation rising from a tenth to twice ``SIGMA`` over the window;
    ``kw`` more options."""
    g = elementary()
    clean = np.einsum("scet,e->sct", g[TRUE_POINT], TRUTH)
    depths = 1000.0 * np.arange(N_POINTS)
    points = pd.DataFrame({"depth": depths})
    mw = source.decompose_moment_tensor(TRUTH[None])["moment_magnitude"].iloc[0]
    truth = np.r_[TRUTH, mw, depths[TRUE_POINT], 0.0, depths[TRUE_POINT], 0.0]
    rng = np.random.default_rng(11)
    errors, reported = [], []
    for r in range(REALIZATIONS):
        scale = SIGMA * (np.linspace(0.1, 2.0, N) if ramp else 1.0)
        data = clean + scale * rng.standard_normal(clean.shape)
        kw_r = options(rate, n_samples=300, seed=r, covariance=covariance, **kw)
        if covariance == "none":
            kw_r["data_variance"] = SIGMA**2
        elif covariance == "noise":
            shape = (N_STATIONS, 3, N * noise_windows)
            kw_r["noise"] = SIGMA * rng.standard_normal(shape)
        out = isola.moment_tensors_arrays(data, g, **kw_r)
        stats = isola.core._posterior(
            out["samples"], out["probability"], points, out["shifts"]
        )
        p, s = out["best_point"], out["best_shift"]
        best = out["tensor"][p, s]
        best_mw = source.decompose_moment_tensor(best[None])["moment_magnitude"]
        prob = out["probability"] / out["probability"].sum()
        estimate = np.r_[
            best,
            best_mw.iloc[0],
            (prob.sum(axis=1) * depths).sum(),
            (prob.sum(axis=0) * out["shifts"]).sum(),
            depths[p],
            out["shifts"][s],
        ]
        errors.append(estimate - truth)
        spread = [stats["depth"], stats["time"]]
        reported.append(np.r_[stats["errors"], stats["mw"], spread, spread])
    rms = np.sqrt(np.mean(np.square(errors), axis=0))
    return rms / np.sqrt(np.mean(np.square(reported), axis=0))


def within(ratio, low, high, best_cell):
    """``ratio`` in (low, high), the best cell's up to ``best_cell``."""
    upper = np.r_[np.full(9, high), best_cell, best_cell]
    assert np.all((ratio > low) & (ratio < upper)), np.round(ratio, 2)


@pytest.mark.parametrize("covariance", ["none", "noise", "toeplitz", "nonstationary"])
def test_one_sigma_matches_the_errors(covariance):
    ratio = error_ratios(1.0, covariance)
    np.testing.assert_allclose(error_ratios(10.0, covariance), ratio, rtol=1e-6)
    within(ratio, 0.85, 1.25, 1.35)


@pytest.mark.parametrize(
    ("band", "low", "high"),
    [({}, 1.8, 2.6), ({"freqmin": 0.02, "freqmax": 0.08}, 1.5, 2.3)],
)
def test_isola_residual_covariance_understates_the_errors(band, low, high):
    """ISOLA's untapered residual autocovariance (``legacy_isola``; at
    1 Hz its sample interval changes nothing): the tensor's and Mw's
    errors about twice too small, the centroid's about three times."""
    ratio = error_ratios(1.0, "toeplitz", legacy_isola=True, **band)
    assert np.all((ratio[:7] > low) & (ratio[:7] < high)), np.round(ratio, 2)
    assert np.all(ratio[7:] > 2.5), np.round(ratio, 2)


def test_nonstationary_noise():
    """Noise rising from a tenth to twice ``SIGMA`` over the window: the
    ``"nonstationary"`` covariance (a 41-sample moving window) follows
    it; the stationary ``"toeplitz"`` overstates the errors."""
    moving = error_ratios(1.0, "nonstationary", ramp=True, moving_window=41.0)
    within(moving, 0.85, 1.25, 1.35)
    stationary = error_ratios(1.0, "toeplitz", ramp=True)
    assert np.all(stationary < moving) and stationary.max() < 1.0


@pytest.mark.parametrize(
    ("rate", "covariance", "noise_windows", "motion", "low", "high"),
    [
        (1.0, "noise", 4, "displacement", 0.95, 1.35),
        (1.0, "toeplitz", 1, "velocity", 1.3, 2.1),
        pytest.param(1.0, "noise", 1, "displacement", 1.1, 1.7, marks=slow),
        pytest.param(1.0, "toeplitz", 1, "displacement", 1.1, 1.7, marks=slow),
        pytest.param(1.0, "nonstationary", 1, "displacement", 1.1, 1.7, marks=slow),
        pytest.param(2.0, "noise", 1, "displacement", 1.4, 2.0, marks=slow),
        pytest.param(2.0, "noise", 4, "displacement", 0.9, 1.55, marks=slow),
        pytest.param(2.0, "toeplitz", 1, "displacement", 1.5, 2.2, marks=slow),
        pytest.param(2.0, "nonstationary", 1, "displacement", 1.5, 2.2, marks=slow),
        pytest.param(1.0, "noise", 4, "velocity", 0.95, 1.45, marks=slow),
    ],
)
def test_band_passed_errors(rate, covariance, noise_windows, motion, low, high):
    """Noise band-passed to 0.02-0.08 Hz in a 160-sample window: a noise
    record of four windows (`moment_tensors`' default where the data have
    it) is the least biased; one window, and the residual covariances,
    understate the errors up to 1.6 times at 1 Hz and 2 at 2 Hz, where
    the band spans fewer samples' worth of correlation in a tenth of the
    record, or on velocity records (integrated inside: white noise in
    velocity is red in displacement)."""
    band = dict(freqmin=0.02, freqmax=0.08, motion=motion)
    within(error_ratios(rate, covariance, noise_windows, **band), low, high, high)


@pytest.mark.parametrize(
    ("kw", "low", "high", "best_cell"),
    [
        ({}, 1.9, 3.7, 3.7),
        ({"freqmin": 0.02, "freqmax": 0.08}, 6.0, 12.5, 12.5),
        ({"freqmin": 0.02, "freqmax": 0.08, "motion": "velocity"}, 5.0, 20.0, 20.0),
    ],
)
def test_exponential_understates_the_errors(kw, low, high, best_cell):
    """ISOLA 2024's ``"exponential"`` at its default correlation (100
    samples), kept as defined: 2 to 3.6 times too small for white noise,
    7 to 12 times at 0.02-0.08 Hz, and up to 19 times (the centroid's
    depth and time) on velocity records in that band."""
    within(error_ratios(1.0, "exponential", **kw), low, high, best_cell)


@pytest.mark.parametrize("rate", [1.0, 10.0])
def test_one_cell_model_covariance_is_exact(rate):
    """One trial source and shift: the model covariance is
    sigma^2 (G^T G)^-1 at any rate, and ISOLA's (``legacy_isola``) is it
    over the sample interval."""
    g = elementary()[TRUE_POINT : TRUE_POINT + 1]
    data = np.einsum("scet,e->sct", g[0], TRUTH)
    data = data + SIGMA * np.random.default_rng(3).standard_normal(data.shape)
    kw = options(rate, n_samples=0, data_variance=SIGMA**2)
    kw.update(time_shift_min=0.0, time_shift_max=0.0)
    design = g[0].transpose(0, 1, 3, 2).reshape(-1, 6)
    want = SIGMA**2 * np.linalg.inv(design.T @ design)
    ours = isola.moment_tensors_arrays(data, g, **kw)
    np.testing.assert_allclose(ours["model_covariance"], want, rtol=1e-9)
    theirs = isola.moment_tensors_arrays(data, g, legacy_isola=True, **kw)
    np.testing.assert_allclose(theirs["model_covariance"], want * rate, rtol=1e-9)
