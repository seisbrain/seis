"""
Differential tests of the dv/v measurements of `seis.waveform` against
SeisDvv.jl (`seis.test.reference.dvv`, run through Julia), on synthetic codas
and correlation functions of known dv/v (`seis.examples.make_dvv_pair`).

The oracle needs Julia 1.10 and a Julia project with SeisDvv.jl and
SeisNoise.jl at the pinned commits: make it once with

    julia src/seis/test/reference/dvv/setup.jl <directory>

and set ``SEIS_SEISDVV_PROJECT=<directory>`` (and ``SEIS_JULIA`` to the
Julia executable unless ``julia`` is on the PATH). All cases run in one
Julia process (about a minute, most of it compilation).

Tolerances, by method (the deviations are in ``crates/seis-dvv/PORTING.md``):

* DTW: the same integer warping path, so the shifts are equal and dv/v,
  its error and the intercept agree to rounding (1e-12).
* MWCS, in windows of 160 samples and more: per-window delays to 1e-5 s
  (SeisNoise's taper multiplies one more sample at the right end than the
  left; seis's is symmetric), dv/v to 1e-6. Except in windows where
  SeisDvv's phase, unwrapped from 0 Hz, took up whole cycles below the
  band: there the delays differ by at least ``1 / freqmax`` and seis's is
  the closer to the true delay; dv/v and its error are compared for the
  traces without such windows. In windows of 40 samples (the "short"
  case) the extra tapered sample weighs more: the delays differ by more
  than 1e-5 s but within 5 % of their error, and the delay errors agree
  to 1e-2 relative; only the per-window values are compared there.
  The window lags differ by exactly half a sample (seis puts a window of
  ``n`` samples at its centre, ``(n - 1) / 2``, SeisDvv at ``n / 2``),
  which moves only the intercept, by ``dvv * 0.5 / fs``. The
  dv/v error differs by the factor ``sqrt((sum(w) - 2) / (n - 2))``:
  GLM.jl counts the weights ``w = 1 / error^2`` as frequency weights in the
  residual degrees of freedom; seis uses ``n - 2`` (weighted least
  squares). Both are checked to 1e-3 relative after those corrections.
* WCC: SeisDvv keeps whole-sample delays and seis refines them, so each
  delay differs by at most half a sample, and dv/v by at most the slope
  that half-sample changes can make, ``0.5 / fs * sum|x - mean(x)| /
  sum((x - mean(x))^2)`` over the window lags ``x``; seis searches every
  lag (``max_dvv=inf``), as SeisDvv does.
* Stretching: SeisDvv refines the grid maximum on a cubic spline through
  five grid points, seis on the coefficient itself (golden section), so
  seis's dv/v correlates at least as well (checked with the coefficient
  recomputed in numpy) and lies within half a grid step of SeisDvv's; the
  error is Weaver et al.'s formula of each one's coefficient, so
  SeisDvv's, rescaled to seis's coefficient, matches to 1e-9 relative
  (for both sides also rescaled from SeisDvv's one interval of lags,
  smallest to largest, to seis's sum over the two sides).
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from shared import SEISDVV, requires_reference

import seis.test.reference.dvv as ref
import seis.waveform as wf
from seis import examples

# The comparisons search every WCC lag (max_dvv=inf), as SeisDvv does.
pytestmark = [
    requires_reference(SEISDVV),
    pytest.mark.filterwarnings("ignore::seis.waveform.CycleSkippingWarning"),
]

FS = 20.0

#: The synthetic datasets: (label, make_dvv_pair keywords).
DATA = {
    "coda": dict(dvv=[0.004, -0.002, 0.0, 0.008], noise=0.1, seed=1),
    "noisy-coda": dict(dvv=[0.003, -0.005], noise=0.4, seed=2),
    "correlation": dict(
        dvv=[0.004, -0.002, 0.0, 0.01], noise=0.2, correlation=True, seed=3
    ),
    # Noisy 1-7 Hz correlation functions on which WCC over every lag skips
    # a cycle (one current trace).
    "skipping": dict(
        dvv=[-0.005],
        freqmin=1.0,
        freqmax=7.0,
        duration=20.0,
        noise=0.6,
        correlation=True,
        seed=7,
    ),
    # Noisy 1-7 Hz correlation functions for MWCS's 2 s (40-sample) windows.
    "short": dict(
        dvv=[0.004, -0.002, 0.0, 0.008],
        freqmin=1.0,
        freqmax=7.0,
        duration=20.0,
        noise=1.0,
        correlation=True,
        seed=7,
    ),
}

#: The measurements: (method, dataset, keywords).
CASES = [
    ("stretching", "coda", dict(max_dvv=0.03, n_stretch=151)),
    ("stretching", "noisy-coda", dict(max_dvv=0.03, n_stretch=151)),
    ("stretching", "correlation", dict(side="both", max_dvv=0.03, n_stretch=151)),
    ("stretching", "correlation", dict(side="acausal", max_dvv=0.03, n_stretch=151)),
    ("stretching", "coda", dict(max_dvv=0.03)),
    ("mwcs", "coda", dict(window_length=10.0, window_step=5.0)),
    (
        "mwcs",
        "noisy-coda",
        dict(window_length=8.0, window_step=2.0, smoothing_half_window=3),
    ),
    ("mwcs", "correlation", dict(side="both", window_length=10.0, window_step=5.0)),
    (
        "mwcs",
        "short",
        dict(
            lag_window=(2.0, 10.0),
            side="both",
            freqmin=1.0,
            freqmax=7.0,
            window_length=2.0,
            window_step=0.5,
        ),
    ),
    ("wcc", "coda", dict(window_length=10.0, window_step=5.0)),
    ("wcc", "noisy-coda", dict(window_length=6.0)),
    ("wcc", "correlation", dict(side="both", window_length=10.0, window_step=5.0)),
    ("wcc", "skipping", dict(lag_window=(2.0, 10.0), side="both", window_length=4.0)),
    # Lag windows that end on the traces' last sample.
    ("mwcs", "coda", dict(lag_window=(20.0, 80.0), window_length=10.0)),
    ("wcc", "coda", dict(lag_window=(20.0, 80.0), window_length=10.0)),
    ("dtw", "coda", dict(max_dvv=0.02)),
    ("dtw", "noisy-coda", dict(max_dvv=0.02, b=4)),
    ("dtw", "correlation", dict(side="both", max_dvv=0.02, b=2)),
    ("dtw", "correlation", dict(side="acausal", max_dvv=0.03)),
]

#: Keywords common to the cases of a method: the band, no MWCS window
#: selection (SeisDvv's selection drops a window only when it fails all
#: three tests, a bug seis fixes; see PORTING.md) and WCC's search over
#: every lag, as SeisDvv's.
COMMON = {
    "stretching": dict(freqmin=0.5, freqmax=2.0),
    "mwcs": dict(
        freqmin=0.5,
        freqmax=2.0,
        min_coherence=0.0,
        max_delay_error=np.inf,
        max_dvv=np.inf,
    ),
    "wcc": dict(max_dvv=np.inf),
    "dtw": {},
}


def _arrays(label):
    reference, current = examples.make_dvv_pair(sampling_rate=FS, **DATA[label])
    start = (
        -DATA[label].get("duration", 80.0) if DATA[label].get("correlation") else 0.0
    )
    return reference.data, np.array([tr.data for tr in current]), start


def _case(k):
    method, label, extra = CASES[k]
    reference, current, start = _arrays(label)
    params = {"lag_window": (10.0, 60.0), **COMMON[method], **extra}
    return method, reference, current, start, params


@pytest.fixture(scope="module")
def oracle():
    jobs = []
    for k in range(len(CASES)):
        method, reference, current, start, params = _case(k)
        jobs.append(
            dict(
                method=method,
                reference=reference,
                current=current,
                sampling_rate=FS,
                start_lag=start,
                params=params,
            )
        )
    return ref.run(jobs)


def _ours(k):
    method, reference, current, start, params = _case(k)
    function = getattr(wf, f"{method}_arrays")
    return function(reference, current, FS, start_lag=start, **params)


def _cases(method):
    return [k for k, case in enumerate(CASES) if case[0] == method]


@pytest.mark.parametrize("k", _cases("dtw"))
def test_dtw_matches_seisdvv(oracle, k):
    theirs, ours = oracle[k], _ours(k)
    assert (ours["status"] == 0).all()
    np.testing.assert_array_equal(ours["shift"], theirs["shift"])
    np.testing.assert_array_equal(
        np.broadcast_to(ours["lag"], theirs["lag"].shape), theirs["lag"]
    )
    for key in ("dvv", "dvv_error", "intercept"):
        np.testing.assert_allclose(ours[key], theirs[key][:, 0], rtol=0, atol=1e-12)


@pytest.mark.parametrize("k", [k for k in _cases("mwcs") if CASES[k][1] != "short"])
def test_mwcs_matches_seisdvv(oracle, k):
    theirs, ours = oracle[k], _ours(k)
    assert (ours["status"] == 0).all() and ours["used"].all()
    half = 0.5 / FS
    np.testing.assert_allclose(
        ours["window_lag"] + half, theirs["window_lag"][0], atol=1e-9
    )
    np.testing.assert_allclose(
        ours["window_coherence"], theirs["window_coherence"], rtol=0, atol=1e-4
    )
    # SeisDvv unwraps the phase from 0 Hz, and below the band, where the
    # traces are nearly silent, it can take up whole cycles; seis unwraps
    # across the band only (PORTING.md). Those windows' delays differ by
    # about a period, and seis's is the closer to the true delay.
    same = np.abs(ours["delay"] - theirs["delay"]) <= 1e-5
    off = ~same
    truth = -np.asarray(DATA[CASES[k][1]]["dvv"])[:, None] * ours["window_lag"]
    assert same.mean() > 0.8
    assert (np.abs(ours["delay"] - theirs["delay"])[off] > 0.25).all()
    assert (np.abs(ours["delay"] - truth) < np.abs(theirs["delay"] - truth))[off].all()
    np.testing.assert_allclose(
        ours["delay_error"][same], theirs["delay_error"][same], rtol=1e-3, atol=1e-7
    )
    # The fit where every window agrees (the noisy coda has no such trace).
    rows = same.all(axis=1)
    assert rows.any() or CASES[k][1] == "noisy-coda"
    np.testing.assert_allclose(
        ours["dvv"][rows], theirs["dvv"][rows, 0], rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        (ours["intercept"] + ours["dvv"] * half)[rows],
        theirs["intercept"][rows, 0],
        rtol=0,
        atol=1e-5,
    )
    w = theirs["delay_error"] ** -2.0
    n = w.shape[1]
    glm = theirs["dvv_error"][:, 0] * np.sqrt((w.sum(axis=1) - 2) / (n - 2))
    np.testing.assert_allclose(ours["dvv_error"][rows], glm[rows], rtol=1e-3)


def test_mwcs_matches_seisdvv_in_short_windows(oracle):
    # SeisNoise's taper multiplies one more sample at the right end than at
    # the left (PORTING.md, difference 5). That sample weighs more in 40
    # samples than in the 160 to 200 of the other cases: the delays differ
    # by more than their 1e-5 s, but by a small fraction of their error
    # (case study 17 traced each such window to the taper). Where SeisDvv's
    # phase took up whole cycles below the band (difference 13), a cycle
    # moves the delay by at least 1 / freqmax, and seis's is the closer to
    # the truth.
    k = next(k for k in _cases("mwcs") if CASES[k][1] == "short")
    theirs, ours = oracle[k], _ours(k)
    params = _case(k)[-1]
    assert (ours["status"] == 0).all() and ours["used"].all()
    assert ours["window_lag"].size == 26
    np.testing.assert_allclose(
        ours["window_lag"] + 0.5 / FS, theirs["window_lag"][0], atol=1e-9
    )
    difference = np.abs(ours["delay"] - theirs["delay"])
    cycle = difference >= 0.9 / params["freqmax"]
    taper = ~cycle
    assert taper.mean() > 0.9
    assert difference[taper].max() > 1e-5
    assert (difference[taper] <= 0.05 * ours["delay_error"][taper]).all()
    # The errors bound the comparison above, so they are checked too.
    np.testing.assert_allclose(
        ours["delay_error"][taper], theirs["delay_error"][taper], rtol=1e-2
    )
    truth = -np.asarray(DATA["short"]["dvv"])[:, None] * ours["window_lag"]
    assert cycle.any()
    closer = np.abs(ours["delay"] - truth) < np.abs(theirs["delay"] - truth)
    assert closer[cycle].all()


@pytest.mark.parametrize("k", _cases("wcc"))
def test_wcc_matches_seisdvv_to_half_a_sample(oracle, k):
    theirs, ours = oracle[k], _ours(k)
    assert (ours["status"] == 0).all()
    half = 0.5 / FS
    np.testing.assert_allclose(
        ours["window_lag"] + half, theirs["window_lag"][0], atol=1e-9
    )
    assert np.abs(ours["delay"] - theirs["delay"]).max() <= half + 1e-9
    # SeisDvv's delays are whole samples.
    np.testing.assert_allclose(
        theirs["delay"] * FS, np.round(theirs["delay"] * FS), atol=1e-9
    )
    x = ours["window_lag"]
    bound = half * np.abs(x - x.mean()).sum() / ((x - x.mean()) ** 2).sum()
    assert np.abs(ours["dvv"] - theirs["dvv"][:, 0]).max() <= bound + 1e-12


def test_wcc_bound_differs_from_seisdvv_where_it_skips(oracle):
    # Over every lag, both skip a cycle in a window and get the sign of dv/v
    # wrong; seis's search bound (PORTING.md, "WCC search bound") recovers
    # it, given or by default (half a period of the dominant frequency).
    k = next(k for k in _cases("wcc") if CASES[k][1] == "skipping")
    theirs = oracle[k]
    truth = DATA["skipping"]["dvv"][0]
    assert theirs["dvv"][0, 0] > 0.01
    expected = -truth * theirs["window_lag"][0]  # later arrivals: positive
    assert np.abs(theirs["delay"][0] - expected).max() > 0.5
    _, reference, current, start, params = _case(k)
    bounded = wf.wcc_arrays(
        reference, current, FS, start_lag=start, **{**params, "max_dvv": 0.015}
    )
    assert bounded["dvv"][0] == pytest.approx(truth, abs=5e-4)
    del params["max_dvv"]
    default = wf.wcc_arrays(reference, current, FS, start_lag=start, **params)
    assert default["max_dvv"] < 0.02
    assert default["dvv"][0] == pytest.approx(truth, abs=5e-4)


def _stretched_cc(reference, current, lag, samples, e):
    """Pearson's coefficient of the reference and the current trace
    resampled at ``lag / (1 + e)`` (numpy, flat beyond the ends)."""
    stretched = np.interp(lag[samples] / (1 + e), lag, current)
    return np.corrcoef(reference[samples], stretched)[0, 1]


def _weaver(cc):
    x = np.minimum(cc, 1.0)
    return np.sqrt(1 - x * x) / (2 * x)


@pytest.mark.parametrize("k", _cases("stretching"))
def test_stretching_matches_seisdvv(oracle, k):
    theirs, ours = oracle[k], _ours(k)
    _, reference, current, start, params = _case(k)
    assert (ours["status"] == 0).all()
    lag = start + np.arange(len(reference)) / FS
    seg = ref.segments(
        len(reference), FS, start, params["lag_window"], params.get("side", "causal")
    )
    samples = np.concatenate([np.arange(a, a + n) for a, n in seg])
    t_max = np.abs(lag[samples]).max()
    n_stretch = (
        params.get("n_stretch")
        or 2 * math.ceil(4 * params["max_dvv"] * params["freqmax"] * t_max) + 1
    )
    step = 2 * params["max_dvv"] / (n_stretch - 1)
    # SeisDvv's error takes the lags from the smallest to the largest |lag|
    # as one interval; seis integrates over each side's.
    t = np.abs(lag[samples])
    sides = [np.abs(lag[[a, a + n - 1]]) for a, n in seg]
    span = np.sqrt(
        (t.max() ** 3 - t.min() ** 3) / sum(s.max() ** 3 - s.min() ** 3 for s in sides)
    )
    for row in range(len(current)):
        mine, other = ours["dvv"][row], theirs["dvv"][row, 0]
        cc_mine = _stretched_cc(reference, current[row], lag, samples, mine)
        cc_other = _stretched_cc(reference, current[row], lag, samples, other)
        assert cc_mine >= cc_other - 1e-12
        assert ours["cc"][row] == pytest.approx(cc_mine, abs=1e-12)
        assert abs(mine - other) <= step / 2
        rescaled = (
            theirs["dvv_error"][row, 0]
            * _weaver(ours["cc"][row])
            / _weaver(theirs["cc"][row, 0])
            * span
        )
        assert ours["dvv_error"][row] == pytest.approx(rescaled, rel=1e-9)


@pytest.mark.parametrize("method", ["stretching", "mwcs", "wcc", "dtw"])
def test_both_recover_the_truth(oracle, method):
    # On the clean coda both are close to the dv/v put in.
    truth = np.array(DATA["coda"]["dvv"])
    k = _cases(method)[0]
    tolerance = {"stretching": 2e-4, "mwcs": 5e-4, "wcc": 5e-4, "dtw": 1e-3}[method]
    np.testing.assert_allclose(_ours(k)["dvv"], truth, atol=tolerance)
    np.testing.assert_allclose(oracle[k]["dvv"][:, 0], truth, atol=tolerance)
