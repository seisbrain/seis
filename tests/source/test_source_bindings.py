"""The ``seis._seis.source`` bindings: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import source as _src
from seis._seis.common import _data_address
from shared import run_with_threads

from seis import source
from seis.test import assert_runs_on_seis_pool

RATE = 100.0
rng = np.random.default_rng(11)
X = rng.standard_normal(2000)
R = np.array([RATE])
I0 = np.array([0], dtype=np.int64)
F = np.geomspace(0.5, 30, 40)
SIG = np.exp(-F / 10)[None, :].copy()
ONE = np.ones(1)


def spectra_call(**kw):
    return _src.spectra(
        [X],
        R,
        I0,
        np.array([10.0]),
        np.array([15.0]),
        np.array([0.0]),
        np.array([5.0]),
        I0,
        **kw,
    )


def fit_call(**kw):
    per = [np.array([v]) for v in (2e4, 6.0, 2500.0, 3500.0, 3500.0, 2500.0, 3000.0)]
    return _src.fit_spectra(
        F, SIG, SIG * 0.01, np.ones_like(SIG), *per, ONE * 0.6, **kw
    )


def local_call(**kw):
    return _src.local_magnitudes(
        [X], R, I0, np.array([1.0]), np.array([5.0]), np.array([1e4]), **kw
    )


def moved(arr: np.ndarray) -> bool:
    return arr.flags.owndata is False and arr.base is not None


def test_inputs_are_not_copied():
    out = spectra_call(_debug_input_addresses=True)
    assert out["_input_addresses"]["traces[0]"] == _data_address(X)
    assert out["_input_addresses"]["trace"] != 0
    out = fit_call(_debug_input_addresses=True)
    assert out["_input_addresses"]["signal"] == _data_address(SIG)
    assert out["_input_addresses"]["frequency"] == _data_address(F)
    out = local_call(_debug_input_addresses=True)
    assert out["_input_addresses"]["traces[0]"] == _data_address(X)
    out = _src.peaks([X], _debug_input_addresses=True)
    assert out["_input_addresses"]["traces[0]"] == _data_address(X)
    assert "_input_addresses" not in spectra_call()


def test_the_rows_of_an_array_are_traces():
    """A 2-D array holds a trace in each row, read where it lies, not one
    by one from Python; rows that are not contiguous are copied."""

    class Whole(np.ndarray):
        def __iter__(self):
            raise AssertionError("taken apart")

    rows = np.random.default_rng(1).normal(size=(3, 50))
    expected = _src.peaks(list(rows))
    out = _src.peaks(rows.view(Whole), _debug_input_addresses=True)
    at = [_data_address(row) for row in rows]
    assert list(out.pop("_input_addresses").values()) == at
    turned = np.asfortranarray(rows)
    copied = _src.peaks(turned, _debug_input_addresses=True)
    at = [_data_address(row) for row in turned]
    assert not set(copied.pop("_input_addresses").values()) & set(at)
    for again in (out, copied):
        np.testing.assert_array_equal(again["peak"], expected["peak"])
        np.testing.assert_array_equal(again["index"], expected["index"])
    for empty in (np.zeros((0, 5)), rows[::-2][:0], rows[:0, ::-1]):
        assert len(_src.peaks(empty)["peak"]) == 0
    assert np.isnan(_src.peaks(np.zeros((2, 0)))["peak"]).all()
    _src.wood_anderson(rows, np.full(3, 100.0))
    with pytest.raises(ValueError, match="sampling_rate has 1 values but there are 3"):
        _src.wood_anderson(rows, R)
    with pytest.raises(ValueError, match="traces must have dtype float64"):
        _src.peaks(rows.astype(np.float32))
    for bad in (np.zeros((2, 2, 2)), [rows]):  # (only one array holds rows)
        with pytest.raises(ValueError, match=r"traces\[0\] must have 1 dimension"):
            _src.peaks(bad)


def test_outputs_are_moved():
    for out in (spectra_call(), fit_call(), local_call(), _src.peaks([X])):
        for key, value in out.items():
            assert moved(value), key
    assert moved(_src.wood_anderson([X], R)[0])
    assert moved(_src.moment_magnitude(ONE))
    h = _src.horizontals([X], [X])
    assert all(moved(v) for v in h.values())
    s = _src.summarize(ONE, ONE, ONE, np.array([0, 1], dtype=np.int64))
    assert all(moved(v) for v in s.values())


def test_public_array_functions_match_the_bindings():
    out = source.spectra_arrays([X], R, [0], [10.0], [15.0], [0.0], [5.0], [0])
    np.testing.assert_array_equal(out["signal"], spectra_call()["signal"])
    per = [[v] for v in (2e4, 6.0, 2500.0, 3500.0, 3500.0, 2500.0, 3000.0, 0.6)]
    fit = source.fit_spectra_arrays(
        F, SIG, SIG * 0.01, np.ones_like(SIG), *per, phase="S"
    )
    assert np.isfinite(fit["mw"][0])  # a fit (its fc at the upper bound)
    np.testing.assert_array_equal(fit["mw"], fit_call()["mw"])
    loc = source.local_magnitudes_arrays([X], R, [0], [1.0], [5.0], [1e4])
    np.testing.assert_array_equal(loc["ml"], local_call()["ml"])
    assert source.PHASE == "S" and "phase" not in source.DEFAULTS


@pytest.mark.parametrize(
    ("call", "match"),
    [
        (lambda: spectra_call(freqmin=-1.0), "freqmin"),
        (lambda: spectra_call(smooth_width=0.0), "smooth_width"),
        (lambda: spectra_call(motion=3), "motion"),
        (lambda: spectra_call(nope=1), "nope"),
        (
            lambda: _src.spectra([X], R, I0 + 1, ONE, ONE, ONE, ONE, I0),
            "trace",
        ),
        (lambda: _src.spectra([X], R, I0, ONE, ONE, ONE, ONE[:0], I0), "noise_end"),
        (lambda: _src.spectra([X], R * 0, I0, ONE, ONE, ONE, ONE, I0), "sampling"),
        (lambda: _src.spectra([X], R, I0, ONE, ONE, ONE, ONE, I0 - 2), "group"),
        (
            lambda: _src.spectra([X], R, I0.astype(float), ONE, ONE, ONE, ONE, I0),
            "int64",
        ),
        (lambda: fit_call(phase="SH"), "phase"),
        (lambda: fit_call(t_star_min=0.3), "t_star"),
        (lambda: fit_call(geometric_spreading="cubic"), "geometric_spreading"),
        (
            lambda: _src.fit_spectra(F, SIG[:, :5], SIG, SIG, *[ONE] * 8),
            "frequenc",
        ),
        (lambda: _src.fit_spectra(F, SIG, SIG, SIG, *[ONE] * 7, ONE[:0]), "radiation"),
        (lambda: local_call(distance_correction="richter"), "distance_correction"),
        (lambda: _src.local_magnitudes([X], R, I0 + 3, ONE, ONE, ONE), "trace"),
        (lambda: _src.wood_anderson([X], R[:0]), "sampling_rate"),
        (lambda: _src.wood_anderson([X], R, motion="jerk"), "motion"),
        (lambda: _src.horizontals([X], []), "second"),
        (
            lambda: _src.summarize(ONE, ONE, ONE, np.array([0, 2], dtype=np.int64)),
            "offsets",
        ),
        (
            lambda: _src.summarize(ONE, ONE, ONE, np.array([0, 1]), n_iqr=-1.0),
            "n_iqr",
        ),
        (lambda: _src.moment_magnitude(np.ones((2, 2))), "dimension"),
        (lambda: _src.source_magnitude(ONE, np.ones(2), ONE, np.ones(3)), "elements"),
        (lambda: _src.source_magnitude(ONE, ONE, ONE, ONE, n=0.0), "n must"),
        (lambda: _src.source_magnitude(ONE, ONE, ONE, ONE, gamma=-1.0), "gamma"),
        (lambda: _src.check_fit_params(n=np.nan), "n must"),
        (lambda: _src.check_fit_params(gamma=0.0), "gamma"),
        (lambda: fit_call(n="two"), "n"),
        (lambda: _src.check_fit_params(mw_variability=-1.0), "mw_variability"),
        (lambda: _src.check_spectra_params(taper_halfwidth=0.6), "taper_halfwidth"),
    ],
)
def test_invalid_input_raises_value_error(call, match):
    with pytest.raises((ValueError, TypeError), match=match):
        call()


def test_broadcast_inputs_cannot_claim_huge_outputs():
    """Broadcast (stride 0) arrays have no memory behind their length: the
    row limits refuse them before any output is sized."""
    n = 1 << 40
    big = np.broadcast_to(1.0, (n,))
    with pytest.raises(ValueError, match="spectra"):
        block = np.broadcast_to(SIG, (n, len(F)))
        _src.fit_spectra(F, block, block, block, *[big] * 8)
    with pytest.raises(ValueError, match="rows"):
        _src.local_magnitudes([X], R, np.broadcast_to(np.int64(0), (n,)), big, big, big)
    offsets = np.array([0, n], dtype=np.int64)
    with pytest.raises(ValueError, match="values"):
        _src.summarize(big, big, big, offsets)
    with pytest.raises(ValueError, match="rows"):
        _src.moment_magnitude(big)
    # The public functions refuse a broadcast before materializing it.
    with pytest.raises(ValueError, match="broadcast"):
        source.moment_magnitude(big)
    with pytest.raises(ValueError, match="broadcast"):
        source.radiation_pattern(big, 45.0, 90.0, 30.0, 10.0)


def test_check_params_accept_defaults():
    _src.check_spectra_params()
    _src.check_fit_params()
    _src.check_local_params(distance_correction="bakun_joyner_1984")
    assert set(source.STATUS) == set(range(7))
    assert set(source.ENERGY_STATUS) == set(range(6))
    assert source.LIMITS["max_rows"] > 0


FUZZ = settings(
    max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
values = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True, width=64), st.floats(-1e3, 1e3)
)
arrays = st.lists(values, max_size=40).map(lambda v: np.array(v, dtype=np.float64))
traces = st.lists(arrays, min_size=1, max_size=3)
times = st.floats(-50, 50) | st.sampled_from([np.nan, np.inf, -1e300, 1e300])
rates = st.sampled_from([1e-300, 1e-3, 1.0, 100.0, 1e300, 0.0, -1.0, np.nan])


def check(call):
    """Succeed or raise ValueError; nothing else."""
    try:
        return call()
    except ValueError:
        return None


@FUZZ
@given(traces, rates, st.lists(st.tuples(times, times, times, times), max_size=4))
def test_fuzz_spectra(data, rate, rows):
    n = len(rows)
    t = np.array([i % len(data) for i in range(n)], dtype=np.int64)
    cols = np.array(rows, dtype=np.float64).reshape(n, 4).T.copy()
    g = np.array([i % 2 - 1 for i in range(n)], dtype=np.int64)
    r = np.full(len(data), rate)
    out = check(lambda: _src.spectra(data, r, t, *cols, g))
    if out is not None:
        assert out["signal"].shape[0] == len(out["status"])


@FUZZ
@given(st.integers(1, 30), st.lists(values, min_size=11, max_size=11), arrays)
def test_fuzz_fit_spectra(nf, per, spec):
    f = np.geomspace(0.5, 30, nf)
    s = np.resize(spec if len(spec) else np.ones(1), nf)[None, :].copy()
    p = [np.array([v]) for v in per[:8]]
    with np.errstate(all="ignore"):
        noise = s * per[8]
    out = check(lambda: _src.fit_spectra(f, s, noise, np.abs(s), *p))
    if out is not None:
        assert out["status"].shape == (1,)


shape_values = st.one_of(
    st.floats(allow_nan=True, allow_infinity=True, width=64), st.floats(0.05, 20.0)
)


@FUZZ
@given(st.integers(4, 30), shape_values, shape_values, values, values)
def test_fuzz_shapes(nf, n, gamma, mw, fc):
    """Any shape: ValueError for an invalid one; otherwise a fit with its
    statuses, and a spectrum of the inputs' shape."""
    f = np.geomspace(0.5, 30, nf)
    s = np.exp(-f / 5)[None, :].copy()
    per = [np.array([v]) for v in (2e4, 6.0, 2500.0, 3500.0, 3500.0, 2500.0, 3000.0)]
    out = check(
        lambda: _src.fit_spectra(
            f, s, s * 0.01, np.ones_like(s), *per, ONE * 0.6, n=n, gamma=gamma
        )
    )
    valid = all(np.isfinite(v) and v > 0 for v in (n, gamma))
    assert (out is not None) == valid
    if out is not None:
        assert out["status"].shape == (1,)
        assert out["energy_status"][0] in source.ENERGY_STATUS
    spec = check(
        lambda: _src.source_magnitude(
            f, f * 0 + mw, f * 0 + fc, f * 0, n=n, gamma=gamma
        )
    )
    assert (spec is not None) == valid
    if spec is not None:
        assert spec.shape == f.shape


@FUZZ
@given(traces, rates, times, times, values)
def test_fuzz_local_and_peaks(data, rate, start, end, dist):
    r = np.full(len(data), rate)
    n = len(data)
    t = np.arange(n, dtype=np.int64)
    check(
        lambda: _src.local_magnitudes(
            data, r, t, np.full(n, start), np.full(n, end), np.full(n, dist)
        )
    )
    check(lambda: _src.wood_anderson(data, r))
    _src.peaks(data)
    check(lambda: _src.horizontals(data, data[::-1]))
    v = np.concatenate(data)
    check(
        lambda: _src.summarize(
            v, v, v, np.array([0, len(v)], dtype=np.int64), logarithmic=True
        )
    )
    _src.moment_magnitude(v)
    _src.local_magnitude(v, v)


def test_thread_count_does_not_change_results():
    here = Path(__file__).parent
    script = """
import pickle, sys, warnings
warnings.simplefilter("ignore")
from seis import source
from source_helpers import dataset
d = dataset()
spec = source.spectra(d.catalog, d.waveforms)
fits = source.fit_spectra(d.catalog, d.inventory, d.model, spec)
wa = source.wood_anderson(d.waveforms)
cat = source.local_magnitudes(d.catalog, d.inventory, wa)
sys.stdout.buffer.write(pickle.dumps((
    spec.signal.values, fits.drop(columns=[]).to_numpy(dtype=object),
    [m.mag for ev in cat for m in ev.magnitudes],
)))
"""
    run_with_threads(script, path=[here, here.parent])


@pytest.mark.skipif(sys.platform != "linux", reason="thread census is Linux only")
def test_runs_on_the_seis_pool():
    here = Path(__file__).parent
    assert_runs_on_seis_pool(
        f"import sys\nsys.path[:0] = [{str(here)!r}, {str(here.parent)!r}]\n"
        "import warnings\nwarnings.simplefilter('ignore')\n"
        "from seis import source\n"
        "from source_helpers import dataset\n"
        "d = dataset()\n"
        "spec = source.spectra(d.catalog, d.waveforms)\n"
        "source.fit_spectra(d.catalog, d.inventory, d.model, spec)\n"
        "wa = source.wood_anderson(d.waveforms)\n"
        "source.local_magnitudes(d.catalog, d.inventory, wa)\n"
        "source.horizontal_peaks(d.waveforms)\n"
    )
