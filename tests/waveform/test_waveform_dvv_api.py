"""The dv/v functions of `seis.waveform` on traces: synthetic truth, lag
conventions, statuses and warnings."""

from __future__ import annotations

import warnings
from fractions import Fraction

import numpy as np
import obspy
import pandas as pd
import pytest
from shared import dvv_traces, restated

import seis
import seis.waveform as wf
from seis import examples
from seis.warnings import CycleSkippingWarning, DvvFailedWarning

TRUTH = [0.004, -0.002, 0.0]

#: A valid call of each method on the default pair, and the tolerance on
#: dv/v against the truth (noise 0.1).
CALLS = {
    "stretching": (dict(freqmin=0.5, freqmax=2.0), 2e-4),
    "mwcs": (dict(window_length=10.0, freqmin=0.5, freqmax=2.0), 5e-4),
    "wcc": (dict(window_length=10.0, max_dvv=0.006), 5e-4),
    "dtw": (dict(max_dvv=0.02, b=2), 1e-3),
}

COLUMNS = {
    "stretching": ["dvv", "dvv_error", "cc", "status"],
    "mwcs": ["dvv", "dvv_error", "intercept", "coherence", "n_windows", "status"],
    "wcc": ["dvv", "dvv_error", "intercept", "cc", "n_windows", "status"],
    "dtw": ["dvv", "dvv_error", "intercept", "distance", "status"],
}

METHODS = list(CALLS)


def _run(method, reference, current, **kw):
    params, _ = CALLS[method]
    return getattr(wf, method)(
        reference, current, **{"lag_window": (10.0, 60.0), **params, **kw}
    )


@pytest.mark.parametrize("method", METHODS)
def test_recovers_known_dvv_of_codas(method):
    reference, current = dvv_traces(dvv=TRUTH, noise=0.1, seed=4)
    table = _run(method, reference, current)
    assert list(table.columns) == ["seed_id", "starttime", "patch", *COLUMNS[method]]
    assert table["seed_id"].tolist() == ["XX.DVV..HHZ"] * 3
    assert table["starttime"].dtype == "datetime64[ns]"
    assert table["starttime"].iloc[0] == pd.Timestamp("2020-01-02")
    assert (table["status"] == 0).all()
    np.testing.assert_allclose(table["dvv"], TRUTH, atol=CALLS[method][1])
    assert (table["dvv_error"] > 0).all()


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize("side", ["causal", "acausal", "both"])
def test_correlation_functions_on_each_side(method, side):
    reference, current = dvv_traces(dvv=TRUTH[:2], correlation=True, seed=6)
    table = _run(method, reference, current, zero_lag="center", side=side)
    np.testing.assert_allclose(table["dvv"], TRUTH[:2], atol=CALLS[method][1])


@pytest.mark.parametrize("slow", [114e-6, -114e-6])
@pytest.mark.parametrize("method", METHODS)
def test_a_clock_that_drifts(method, slow):
    """The same waves recorded by a clock that ran ``slow``, which the times
    of the samples show: without the drift, dv/v is 0."""
    reference, current = examples.make_dvv_pair(dvv=slow, seed=4)
    (same,) = current
    time = same.get_coord("time")
    step = time.step_exact * (1 + Fraction(str(slow)))
    late = seis.get_coord(start=time.min(), step=step, shape=len(time))
    coords = {n: (same.coords.dim_map[n], c) for n, c in same.coords.items()}
    coords["time"] = late
    drifted = seis.Patch(same.data, coords, same.dims, {"sample_rate": 20.0})
    (seen,), (true,) = (
        _run(method, reference, patch)["dvv"] for patch in (same, drifted)
    )
    if method != "dtw":  # (which finds lags of whole samples)
        assert seen == pytest.approx(slow, abs=3e-5)
        assert true == pytest.approx(0.0, abs=3e-5)
    assert true == pytest.approx((1 + seen) / (1 + slow) - 1, abs=1e-8)


def test_zero_lag_after_the_start():
    """A coda cut 5 s before its origin, with zero_lag=5, measures as the
    coda cut at the origin."""
    reference, current = dvv_traces(dvv=[0.003], seed=7)
    at_origin = wf.stretching(
        reference, current, lag_window=[10.0, 50.0], freqmin=0.5, freqmax=2.0
    )
    pad = np.zeros(100)  # 5 s at 20 Hz

    def early(tr):
        out = restated(tr, starttime=tr.stats.starttime - 5.0)
        return obspy.Trace(np.concatenate([pad, tr.data]), out.stats)

    shifted = wf.stretching(
        early(reference),
        [early(tr) for tr in current],
        zero_lag=5.0,
        lag_window=(10.0, 50.0),
        freqmin=0.5,
        freqmax=2.0,
    )
    # The lags round differently, and a maximum is located only to about
    # the square root of the rounding (3e-10 apart on macOS x86_64).
    np.testing.assert_allclose(shifted["dvv"], at_origin["dvv"], atol=1e-8)
    assert shifted["starttime"].iloc[0] == at_origin["starttime"].iloc[
        0
    ] - pd.Timedelta("5s")


def test_mismatched_and_bad_traces_warn_and_keep_their_rows():
    reference, current = dvv_traces(dvv=[0.002, 0.002, 0.002, 0.002])
    bad = np.array(current[3].data)
    bad[50] = np.nan
    current = obspy.Stream(
        [
            current[0],
            restated(current[1], sampling_rate=40.0),
            obspy.Trace(current[2].data[:-1], current[2].stats),
            obspy.Trace(bad, current[3].stats),
        ]
    )
    with pytest.warns(
        DvvFailedWarning, match=r"3 of 4 current trace\(s\) without a wcc dv/v"
    ):
        table = _run("wcc", reference, current)
    assert table["status"].tolist() == [0, 6, 6, 1]
    assert table["dvv"].isna().tolist() == [False, True, True, True]
    assert table["n_windows"].tolist()[1:] == [0, 0, 0]


def test_a_single_trace_and_an_empty_stream():
    reference, current = dvv_traces(dvv=0.001)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        one = _run("dtw", reference, current[0])
        none = _run("dtw", reference, obspy.Stream())
    assert len(one) == 1 and one["status"].iat[0] == 0
    assert len(none) == 0 and list(none.columns) == list(one.columns)


def test_errors():
    reference, current = dvv_traces(dvv=0.001)
    for given in ((reference.data, current), (reference, current[0].data)):
        with pytest.raises(TypeError, match=r"arrays: wcc_arrays\(\) takes them"):
            wf.wcc(*given, lag_window=(10.0, 60.0), window_length=10.0, max_dvv=0.01)
    for given in ([reference, reference], []):
        with pytest.raises(ValueError, match=f"gaps, got {len(given)} records"):
            _run("wcc", given, current)
    with pytest.raises(ValueError, match="zero_lag: must be"):
        _run("wcc", reference, current, zero_lag="middle")
    with pytest.raises(ValueError, match="zero_lag: must be finite"):
        _run("wcc", reference, current, zero_lag=np.nan)
    still = restated(reference, sampling_rate=-1.0)
    with pytest.raises(ValueError, match=r"a sampling rate of -1\.0 Hz"):
        _run("wcc", still, current, zero_lag="center")
    with pytest.raises(ValueError, match="n_stretch: must be in"):
        _run("stretching", reference, current, n_stretch=2**61)
    with pytest.raises(TypeError, match="unexpected keyword"):
        wf.dtw(reference, current, lag_window=(10.0, 60.0), maxLag=80)
    with pytest.raises(ValueError, match="lag_window is required"):
        wf.dtw(reference, current)
    # Checked before any trace is read.
    with pytest.raises(ValueError, match="window_length is required"):
        wf.mwcs(
            reference,
            ["not a trace"],
            lag_window=(10.0, 60.0),
            freqmin=0.5,
            freqmax=2.0,
        )


@pytest.mark.parametrize("method", METHODS)
def test_arrays_match_traces(method):
    reference, current = dvv_traces(dvv=TRUTH, correlation=True, seed=8)
    table = _run(method, reference, current, zero_lag="center", side="both")
    params, _ = CALLS[method]
    out = getattr(wf, f"{method}_arrays")(
        reference.data,
        np.array([tr.data for tr in current]),
        reference.stats.sampling_rate,
        start_lag=-80.0,
        lag_window=(10.0, 60.0),
        side="both",
        **params,
    )
    for column in COLUMNS[method]:
        np.testing.assert_array_equal(table[column].to_numpy(), out[column])


def test_masked_arrays():
    """Masked samples count as NaN in the array functions too: a masked
    reference is an error, a masked current trace fails (status 1)."""
    reference, current = dvv_traces(dvv=[0.002, 0.002])
    data = np.ma.masked_array(np.array([tr.data for tr in current]))
    data[1, 5] = np.ma.masked
    kw = dict(lag_window=(10.0, 60.0), window_length=10.0, max_dvv=0.006)
    out = wf.wcc_arrays(reference.data, data, 20.0, **kw)
    assert out["status"].tolist() == [0, 1]
    masked = np.ma.masked_array(reference.data, mask=reference.data > 0.9)
    with pytest.raises(ValueError, match="non-finite"):
        wf.wcc_arrays(masked, data, 20.0, **kw)


def test_dtw_error_is_at_least_a_sample():
    """Shifts of whole samples say no more, and none at all is no exact 0."""
    reference, current = examples.make_dvv_pair(dvv=[0.0, 1e-5, 0.01], correlation=True)
    rate = reference.tr.sampling_rate
    given = dict(zero_lag="center", lag_window=(10.0, 60.0), max_dvv=0.02, b=10)
    for side, span in (("causal", 50.0), ("both", 120.0)):
        out = wf.dtw(reference, current, side=side, **given)
        least = 1 / (rate * span)
        assert (out["dvv"][:2] == 0).all() and (out["status"] == 0).all()
        np.testing.assert_allclose(out["dvv_error"][:2], least, rtol=1e-9)
        assert out["dvv_error"][2] >= least
        assert (abs(out["dvv"] - [0.0, 1e-5, 0.01]) <= 2 * out["dvv_error"]).all()


def test_mwcs_selection_and_intercept():
    reference, current = dvv_traces(dvv=[0.003], noise=0.2, seed=9)
    kw = dict(lag_window=(10.0, 60.0), window_length=10.0, freqmin=0.5, freqmax=2.0)
    out = wf.mwcs_arrays(reference.data, current[0].data, 20.0, **kw)
    assert out["used"].all() and out["n_windows"][0] == out["used"].shape[1]
    # Windows of a coherence above every window's: none fitted.
    strict = wf.mwcs_arrays(
        reference.data, current[0].data, 20.0, min_coherence=1.0, **kw
    )
    assert strict["status"].tolist() == [3] and not strict["used"].any()
    origin = wf.mwcs_arrays(
        reference.data, current[0].data, 20.0, fit_intercept=False, **kw
    )
    assert origin["intercept"][0] == 0.0
    assert origin["dvv"][0] == pytest.approx(0.003, abs=5e-4)


def test_wcc_bound_stops_cycle_skipping():
    # Noisy 1-7 Hz correlation functions, 4 s windows: without a bound the
    # window at -8 s jumps to a peak 0.6 s away and the sign of dv/v flips;
    # max_dvv=0.015 keeps every window on the true delay.
    reference, current = dvv_traces(
        dvv=[-0.005],
        freqmin=1.0,
        freqmax=7.0,
        duration=20.0,
        noise=0.6,
        correlation=True,
        seed=7,
    )
    kw = dict(start_lag=-20.0, lag_window=(2.0, 10.0), side="both", window_length=4.0)
    data = current[0].data
    with pytest.warns(CycleSkippingWarning):
        free = wf.wcc_arrays(reference.data, data, 20.0, max_dvv=np.inf, **kw)
    assert free["status"][0] == 0 and free["dvv"][0] > 0.01
    assert np.abs(free["delay"][0]).max() > 0.5
    bounded = wf.wcc_arrays(reference.data, data, 20.0, max_dvv=0.015, **kw)
    assert bounded["status"][0] == 0
    assert bounded["dvv"][0] == pytest.approx(-0.005, abs=5e-4)
    assert bounded["used"].all() and not bounded["at_bound"].any()


def test_wcc_safe_bound_from_frequency_content():
    # The noisy 1-7 Hz pair above: up to safe_max_dvv each window's search
    # stays within half a period of its dominant frequency, so no window skips
    # a cycle and no warning is given; a larger max_dvv warns and names it.
    reference, current = dvv_traces(
        dvv=[-0.005],
        freqmin=1.0,
        freqmax=7.0,
        duration=20.0,
        noise=0.6,
        correlation=True,
        seed=7,
    )
    kw = dict(start_lag=-20.0, lag_window=(2.0, 10.0), side="both", window_length=4.0)
    data = current[0].data
    with pytest.raises(ValueError, match=r"^max_dvv: must be given, .* such as 0\.01"):
        wf.wcc(reference, current, zero_lag="center", **kw_table(kw))
    with pytest.warns(CycleSkippingWarning, match="max_dvv=inf allows cycle") as said:
        free = wf.wcc_arrays(reference.data, data, 20.0, max_dvv=np.inf, **kw)
    assert free["dvv"][0] > 0.01
    # what the message recommends does not warn itself
    named = float(str(said[0].message).split("; max_dvv=")[1].split()[0])
    assert named == pytest.approx(free["safe_max_dvv"], rel=0.01)
    kw["max_dvv"] = free["safe_max_dvv"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        wf.wcc_arrays(reference.data, data, 20.0, **{**kw, "max_dvv": named})
        out = wf.wcc_arrays(reference.data, data, 20.0, **kw)
        table = wf.wcc(reference, current, zero_lag="center", **kw_table(kw))
    freq, lag = out["window_frequency"], np.abs(out["window_lag"])
    assert ((freq > 2.5) & (freq < 5.0)).all()  # 1-7 Hz, noisy
    assert out["safe_max_dvv"] == pytest.approx((0.5 / (freq * lag)).min())
    assert out["status"][0] == 0 and out["used"].all()
    assert out["dvv"][0] == pytest.approx(-0.005, abs=5e-4)
    assert table["dvv"].tolist() == out["dvv"].tolist()
    assert wf.DVV_DEFAULTS["wcc"]["max_dvv"] is None
    kw["max_dvv"] = 0.1
    with pytest.warns(CycleSkippingWarning, match=r"max_dvv=0\.0\d+ keeps every"):
        wf.wcc(reference, current, zero_lag="center", **kw_table(kw))


def kw_table(kw: dict) -> dict:
    """The keywords of `wcc_arrays` without ``start_lag``, for `wcc`."""
    return {k: v for k, v in kw.items() if k != "start_lag"}


def test_wcc_windows_at_the_bound_are_not_fitted():
    reference, current = dvv_traces(dvv=[0.004], seed=3)
    kw = dict(lag_window=(10.0, 60.0), window_length=10.0)
    data = current[0].data
    out = wf.wcc_arrays(reference.data, data, 20.0, max_dvv=0.006, **kw)
    assert out["status"][0] == 0 and out["used"].all() and not out["at_bound"].any()
    # A bound below the change: the delays sit at their bounds, too few
    # windows remain and none is reported as fitted.
    low = wf.wcc_arrays(reference.data, data, 20.0, max_dvv=0.002, **kw)
    assert low["at_bound"].all() and not low["used"].any()
    assert low["status"].tolist() == [3]
    with pytest.warns(DvvFailedWarning, match="too few usable windows"):
        table = wf.wcc(reference, current, max_dvv=0.002, **kw)
    assert table["n_windows"].tolist() == [0]


def test_testing_pair():
    reference, current = dvv_traces(dvv=[0.01], noise=0.5, correlation=True)
    assert reference.stats.npts == 3201 and len(current) == 1
    rms = np.sqrt(np.mean(reference.data**2))
    _, clean = dvv_traces(dvv=[0.01], correlation=True)
    added = current[0].data - clean[0].data
    assert np.sqrt(np.mean(added**2)) == pytest.approx(0.5 * rms, rel=1e-9)
    # Negative lags have their own phases: the two sides differ.
    half = reference.stats.npts // 2
    assert not np.allclose(reference.data[:half][::-1], reference.data[half + 1 :])
