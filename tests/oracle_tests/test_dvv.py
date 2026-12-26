"""
Differential tests of the dv/v measurements of `seis.dvv` against
SeisDvv.jl (`seis.test.reference.dvv`, run through Julia), on synthetic
correlations of known dv/v (`seis.examples.make_dvv_pair`), at all their lags or
at the positive ones alone, as codas have them.

The oracle needs Julia 1.10 and a Julia project with SeisDvv.jl and
SeisNoise.jl at the pinned commits: make it once with

    julia src/seis/test/reference/dvv/setup.jl <directory>

and set ``SEIS_SEISDVV_PROJECT=<directory>`` (and ``SEIS_JULIA`` to the
Julia executable unless ``julia`` is on the PATH). All cases run in one
Julia process (about a minute, most of it compilation).

Tolerances, by method (the deviations are in ``crates/seis-dvv/PORTING.md``):

* DTW, with the same ``b`` (SeisDvv's default is 1, seis's 10): the same
  integer warping path, so the shifts are equal and dv/v
  and the intercept agree to rounding (1e-12), as do SeisDvv's error and
  the standard error of the line through seis's shifts. seis gives at least
  one sample over the lags of the window (PORTING.md, difference 15), so its
  own error is the larger of that and SeisDvv's.
* MWCS, in windows of 160 samples and more: per-window delays to 1e-5 s
  (SeisNoise's taper multiplies one more sample at the right end than the
  left; seis's is symmetric), delay errors to 1e-3 relative, dv/v to
  1e-6. Except in windows where the two phase unwrappings differ by a
  cycle (SeisDvv unwraps from 0 Hz, seis across the band; neither is
  always right): there the delays differ by between ``0.9 / frequency_max`` and
  ``1 / frequency_min``; dv/v and its error are compared for the traces without
  such windows. In windows of 40 samples (the "short" cases, six draws
  taken together) the extra tapered sample weighs more: some delays
  differ by more than 1e-5 s, and in at least 99 % of the windows that do
  not differ by a cycle the delays differ by at most 5 % of their error
  and the delay errors agree to 1e-2 relative (the taper can tip a near
  tie); dv/v and its error are not compared there.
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
  recomputed in numpy, the current trace read between its samples as seis
  reads it) and lies within half a grid step of SeisDvv's. The error is
  Weaver et al.'s formula, in which SeisDvv has the integral of ``t^2`` from
  the smallest to the largest lag, and seis that integral with the lags
  weighted by the energy of the reference (PORTING.md, difference 8). So
  SeisDvv's matches to 1e-9 relative once it is rescaled to seis's
  coefficient and integral.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from scipy.fft import next_fast_len
from seis._seis import dvv as _dvv
from shared import SEISDVV, requires_reference

import seis.test.reference.dvv as ref
from seis import examples

pytestmark = requires_reference(SEISDVV)

FS = 20.0

#: The synthetic datasets: (label, make_dvv_pair keywords).
DATA = {
    "coda": dict(dvv=[0.004, -0.002, 0.0, 0.008], noise_level=0.1, seed=1),
    "noisy-coda": dict(dvv=[0.003, -0.005], noise_level=0.4, seed=2),
    "correlation": dict(dvv=[0.004, -0.002, 0.0, 0.01], noise_level=0.2, seed=3),
    # Noisy 1-7 Hz correlation functions on which WCC over every lag skips
    # a cycle (one current trace).
    "skipping": dict(
        dvv=[-0.005],
        frequency_min=1.0,
        frequency_max=7.0,
        duration=20.0,
        noise_level=0.6,
        seed=7,
    ),
    # Noisy 1-7 Hz correlation functions for MWCS's 2 s (40-sample)
    # windows, in six draws (seeds 1 to 6), so that the test rests on no
    # one draw.
    **{
        f"short-{seed}": dict(
            dvv=[0.004, -0.002, 0.0, 0.008],
            frequency_min=1.0,
            frequency_max=7.0,
            duration=20.0,
            noise_level=1.0,
            seed=seed,
        )
        for seed in range(1, 7)
    },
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
    *(
        (
            "mwcs",
            label,
            dict(
                lag_window=(2.0, 10.0),
                side="both",
                frequency_min=1.0,
                frequency_max=7.0,
                window_length=2.0,
                window_step=0.5,
            ),
        )
        for label in DATA
        if label.startswith("short")
    ),
    ("wcc", "coda", dict(window_length=10.0, window_step=5.0)),
    ("wcc", "noisy-coda", dict(window_length=6.0)),
    ("wcc", "correlation", dict(side="both", window_length=10.0, window_step=5.0)),
    ("wcc", "skipping", dict(lag_window=(2.0, 10.0), side="both", window_length=4.0)),
    # Lag windows that end on the traces' last sample.
    ("mwcs", "coda", dict(lag_window=(20.0, 80.0), window_length=10.0)),
    ("wcc", "coda", dict(lag_window=(20.0, 80.0), window_length=10.0)),
    ("dtw", "coda", dict(max_dvv=0.02, b=1)),
    ("dtw", "noisy-coda", dict(max_dvv=0.02, b=4)),
    ("dtw", "noisy-coda", dict(max_dvv=0.02, b=10)),
    ("dtw", "correlation", dict(side="both", max_dvv=0.02, b=2)),
    ("dtw", "correlation", dict(side="acausal", max_dvv=0.03, b=1)),
]

#: Keywords common to the cases of a method: the band, no MWCS window
#: selection (SeisDvv's selection drops a window only when it fails all
#: three tests, a bug seis fixes; see PORTING.md) and WCC's search over
#: every lag, as SeisDvv's.
COMMON = {
    "stretching": dict(frequency_min=0.5, frequency_max=2.0),
    "mwcs": dict(
        frequency_min=0.5,
        frequency_max=2.0,
        min_coherence=0.0,
        max_delay_error=np.inf,
        max_dvv=np.inf,
    ),
    "wcc": dict(max_dvv=np.inf),
    "dtw": {},
}


def _arrays(label):
    reference, current = examples.make_dvv_pair(sampling_rate=FS, **DATA[label])
    if label.endswith("coda"):
        after = (0, None)
        reference, current = (
            reference.select(lag_time=after),
            current.select(lag_time=after),
        )
    start = reference.get_coord("lag_time").min() / np.timedelta64(1, "s")
    return reference.data[0], np.concatenate([p.data for p in current]), start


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
    return getattr(_dvv, method)(reference, current, FS, start, **params)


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
    for key in ("dvv", "intercept"):
        np.testing.assert_allclose(ours[key], theirs[key][:, 0], rtol=0, atol=1e-12)
    lag, error = ours["lag"], theirs["dvv_error"][:, 0]
    x = lag - lag.mean()
    misfit = ours["shift"] - ours["intercept"][:, None] + ours["dvv"][:, None] * lag
    spread = (misfit**2).sum(axis=1) / (len(lag) - 2)
    np.testing.assert_allclose(np.sqrt(spread / (x**2).sum()), error, atol=1e-12)
    least = 1 / (FS * np.ptp(lag))
    np.testing.assert_allclose(ours["dvv_error"], np.maximum(error, least), atol=1e-12)


def _short(k):
    return CASES[k][1].startswith("short")


@pytest.mark.parametrize("k", [k for k in _cases("mwcs") if not _short(k)])
def test_mwcs_matches_seisdvv(oracle, k):
    theirs, ours = oracle[k], _ours(k)
    params = _case(k)[-1]
    assert (ours["status"] == 0).all() and ours["used"].all()
    half = 0.5 / FS
    np.testing.assert_allclose(
        ours["window_lag"] + half, theirs["window_lag"][0], atol=1e-9
    )
    np.testing.assert_allclose(
        ours["window_coherence"], theirs["window_coherence"], rtol=0, atol=1e-4
    )
    # SeisDvv unwraps the phase from 0 Hz, through the bins below the band,
    # where the traces are nearly silent; seis unwraps across the band only
    # (PORTING.md, difference 13). Where the two differ by a cycle, the
    # delays differ by between 1 / frequency_max and 1 / frequency_min.
    difference = np.abs(ours["delay"] - theirs["delay"])
    same = difference <= 1e-5
    off = ~same
    assert same.mean() > 0.8
    assert (difference[off] >= 0.9 / params["frequency_max"]).all()
    assert (difference[off] <= 1 / params["frequency_min"]).all()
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
    # samples than in the 160 to 200 of the other cases: some delays differ
    # by more than 1e-5 s, but by a small fraction of their error. It can
    # also tip a near tie, an unwrapping step where the cross spectrum
    # nearly vanishes, so a few windows may fall outside those bounds (4
    # of 5,792 in 60 draws). Where the two phase unwrappings differ by a
    # cycle (difference 13), the delays differ by between 1 / frequency_max and
    # 1 / frequency_min, and either can be the closer to the truth. The windows
    # of the six draws are taken together.
    difference, ours_error, theirs_error = [], [], []
    for k in filter(_short, _cases("mwcs")):
        theirs, ours = oracle[k], _ours(k)
        params = _case(k)[-1]
        assert (ours["status"] == 0).all() and ours["used"].all()
        assert ours["window_lag"].size == 26
        np.testing.assert_allclose(
            ours["window_lag"] + 0.5 / FS, theirs["window_lag"][0], atol=1e-9
        )
        difference.append(np.abs(ours["delay"] - theirs["delay"]).ravel())
        ours_error.append(ours["delay_error"].ravel())
        theirs_error.append(theirs["delay_error"].ravel())
    difference, ours_error, theirs_error = map(
        np.concatenate, (difference, ours_error, theirs_error)
    )
    cycle = difference >= 0.9 / params["frequency_max"]
    taper = ~cycle
    assert cycle.any() and taper.mean() > 0.8
    assert (difference[cycle] <= 1 / params["frequency_min"]).all()
    assert difference[taper].max() > 1e-5
    ratio = difference[taper] / ours_error[taper]
    error = np.abs(ours_error[taper] / theirs_error[taper] - 1)
    # The errors bound the comparison of the delays, so they are checked too.
    assert np.mean((ratio > 0.05) | (error > 1e-2)) <= 0.01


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
    # it, also at half a period of the dominant frequency.
    k = next(k for k in _cases("wcc") if CASES[k][1] == "skipping")
    theirs = oracle[k]
    truth = DATA["skipping"]["dvv"][0]
    assert theirs["dvv"][0, 0] > 0.01
    expected = -truth * theirs["window_lag"][0]  # later arrivals: positive
    assert np.abs(theirs["delay"][0] - expected).max() > 0.5
    _, reference, current, start, params = _case(k)
    bounded = _dvv.wcc(reference, current, FS, start, **params | {"max_dvv": 0.015})
    assert bounded["dvv"][0] == pytest.approx(truth, abs=5e-4)
    params["max_dvv"] = bounded["safe_max_dvv"]
    assert params["max_dvv"] < 0.02
    safe = _dvv.wcc(reference, current, FS, start, **params)
    assert safe["dvv"][0] == pytest.approx(truth, abs=5e-4)


def _finer(current, lag, samples, max_dvv, times=32):
    """The current trace on finer samples (numpy): the part that stretches up to
    ``max_dvv`` read and as much again on each side, through a Fourier transform,
    less the line through its ends; what is more fades out."""
    ends = lag[samples[[0, -1]], None] / (1 + np.array([max_dvv, -max_dvv]))
    first = max(math.floor((ends.min() - lag[0]) * FS), 0)
    last = min(math.ceil((ends.max() - lag[0]) * FS), len(lag) - 1)
    more = last - first + 1
    before, after = min(more, first), min(more, len(lag) - 1 - last)
    first, last = first - before, last + after
    part, at = current[first : last + 1], np.arange(last - first + 1)
    line = np.array([part[0], (part[-1] - part[0]) / at[-1]])
    size = next_fast_len(len(part), real=True)
    fade = np.ones(len(part))
    fade[:before] = np.sin(np.pi / 2 * at[:before] / before) ** 2
    fade[len(part) - after :] *= np.sin(np.pi / 2 * at[:after][::-1] / after) ** 2
    spectrum = np.fft.rfft((part - line[0] - line[1] * at) * fade, size)
    if size % 2 == 0:
        spectrum[-1] /= 2
    fine = np.arange(at[-1] * times + 1) / times
    values = np.fft.irfft(spectrum, size * times)[: len(fine)] * times
    return lag[first] + fine / FS, values + line[0] + line[1] * fine


def _stretched_cc(reference, finer, lag, samples, e):
    """Pearson's coefficient of the reference and the current trace, on
    `_finer` samples, at ``lag / (1 + e)`` (flat beyond the ends)."""
    stretched = np.interp(lag[samples] / (1 + e), *finer)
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
        len(reference), FS, start, params["lag_window"], params.get("side", "both")
    )
    samples = np.concatenate([np.arange(a, a + n) for a, n in seg])
    t_max = np.abs(lag[samples]).max()
    n_stretch = (
        params.get("n_stretch")
        or 2 * math.ceil(4 * params["max_dvv"] * params["frequency_max"] * t_max) + 1
    )
    step = 2 * params["max_dvv"] / (n_stretch - 1)
    # SeisDvv's error has the integral of t^2 from the smallest to the largest
    # |lag|; seis weights the lags by the energy of the reference.
    t = np.abs(lag[samples])
    energy = (reference[samples] - reference[samples].mean()) ** 2
    weighted = np.average(t**2, weights=energy) * len(t) / FS
    span = np.sqrt((t.max() ** 3 - t.min() ** 3) / 3 / weighted)
    for row in range(len(current)):
        mine, other = ours["dvv"][row], theirs["dvv"][row, 0]
        finer = _finer(current[row], lag, samples, params["max_dvv"])
        cc_mine = _stretched_cc(reference, finer, lag, samples, mine)
        cc_other = _stretched_cc(reference, finer, lag, samples, other)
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


def test_the_original_refuses_an_unknown_option():
    """It would run with the default instead."""
    job = dict(method="mwcs", reference=np.ones(9), current=np.ones((1, 9)))
    job |= dict(sampling_rate=FS, start_lag=0.0, params=dict(freqmin=1.0))
    with pytest.raises(TypeError, match="takes no option freqmin"):
        ref.run([job])


@pytest.mark.parametrize("method", ["stretching", "mwcs", "wcc", "dtw"])
def test_both_recover_the_truth(oracle, method):
    # On the clean coda both are close to the dv/v put in.
    truth = np.array(DATA["coda"]["dvv"])
    k = _cases(method)[0]
    tolerance = {"stretching": 2e-4, "mwcs": 5e-4, "wcc": 5e-4, "dtw": 1e-3}[method]
    np.testing.assert_allclose(_ours(k)["dvv"], truth, atol=tolerance)
    np.testing.assert_allclose(oracle[k]["dvv"][:, 0], truth, atol=tolerance)
