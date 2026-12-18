"""
The reported one-sigma uncertainties against the true errors, over many
realizations of noise.

Synthetic elementary seismograms of 15 trial sources (1 km apart in depth,
the pulses drifting with depth) and 17 time shifts; records of a known
tensor at the middle source, plus white noise of a known per-sample
variance. For each realization: the best tensor and its Mw, the
posterior's mean depth and time, and the best cell's (the centroid the
catalog reports). The root-mean-square of their errors from the truth
(so bias counts) over the realizations is compared with the root-mean-
square of the reported ones (the posterior samples' for the tensor and
Mw, the probability grid's for depth and time).

- With ``data_variance`` the true variance, the ratio is 1: measured 0.92
  to 1.05, and 1.11 for the best cell's depth and time (the argmax of a
  discrete grid scatters more than the posterior's mean).
- With the ``"noise"`` covariance of a noise record as long as the window
  it is a little above 1, the covariance being itself estimated: measured
  1.00 to 1.20, 1.21 for the best cell.

The tolerance, 0.85 to 1.25 (1.35 for the best cell), holds the sampling
error of 150 realizations (about 6 %) and those biases. It would not see
errors 10 % too large; the exact model covariance of one cell does
(`test_one_cell_model_covariance_is_exact`). The same samples at 1 and
10 Hz give the same ratios to 1e-6, so nothing scales with the sample
interval: ISOLA's made the errors 3.2 times too large at 10 Hz, and the
untapered noise covariance made them 1.5 to 2 times too small.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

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
    return dict(
        sampling_rate=rate,
        freq_min=0.0,
        freq_max=np.inf,
        motion="displacement",
        mode="full",
        time_shift_min=-MAX_SHIFT / rate,
        time_shift_max=MAX_SHIFT / rate,
        n_bootstrap=0,
        **kw,
    )


def error_ratios(rate: float, covariance: str) -> np.ndarray:
    """Per quantity (6 tensor elements, Mw, mean depth and time, best
    cell's depth and time): the root-mean-square error from the truth
    over the root-mean-square reported one."""
    g = elementary()
    clean = np.einsum("scet,e->sct", g[TRUE_POINT], TRUTH)
    depths = 1000.0 * np.arange(N_POINTS)
    points = pd.DataFrame({"depth": depths})
    mw = source.decompose_moment_tensor(TRUTH[None])["moment_magnitude"].iloc[0]
    truth = np.r_[TRUTH, mw, depths[TRUE_POINT], 0.0, depths[TRUE_POINT], 0.0]
    rng = np.random.default_rng(11)
    errors, reported = [], []
    for r in range(REALIZATIONS):
        data = clean + SIGMA * rng.standard_normal(clean.shape)
        kw = options(rate, n_samples=300, seed=r, covariance=covariance)
        if covariance == "none":
            kw["data_variance"] = SIGMA**2
        else:
            kw["noise"] = SIGMA * rng.standard_normal(clean.shape)
        out = isola.moment_tensors_arrays(data, g, **kw)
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


@pytest.mark.parametrize("covariance", ["none", "noise"])
def test_one_sigma_matches_the_errors(covariance):
    ratio = error_ratios(1.0, covariance)
    np.testing.assert_allclose(error_ratios(10.0, covariance), ratio, rtol=1e-6)
    upper = np.r_[np.full(9, 1.25), 1.35, 1.35]
    assert np.all((ratio > 0.85) & (ratio < upper)), np.round(ratio, 2)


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
