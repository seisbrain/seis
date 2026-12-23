"""The ``seis._seis.xcorr`` binding: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import os
import sys

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import xcorr as _xcorr
from seis._seis.common import _data_address
from shared import fresh_value_error, run_with_threads
from waveform_helpers import RATE, shifted_pair

from seis.test import assert_runs_on_seis_pool

A, B = shifted_pair(0.013, noise=0.05)
T1 = np.array([[0, 1], [1, -1]], dtype=np.int64)
I1 = np.array([[300.0, 300.0], [300.0, 0.0]])
T2 = np.array([[1, 0], [0, 0]], dtype=np.int64)
I2 = np.array([[300.4, 300.0], [299.0, 0.0]])
RATES = np.full(2, RATE)
ROWS = [A, B], RATES, T1, I1, T2, I2
TT = np.array([1.0, 2.0])
COLUMNS = ["lag", "dt", "cc", "status", "n_components", "component"]


def test_inputs_are_not_copied():
    travel = {"travel_time_1": TT, "travel_time_2": TT}
    out = _xcorr.measure(*ROWS, **travel, _debug_input_addresses=True)
    expected = {
        "traces[0]": A,
        "traces[1]": B,
        "sampling_rate": RATES,
        "trace_1": T1,
        "index_1": I1,
        "trace_2": T2,
        "index_2": I2,
        "travel_time_1": TT,
        "travel_time_2": TT,
    }
    seen = dict(out["_input_addresses"])
    assert seen == {k: _data_address(v) for k, v in expected.items()}
    plain = _xcorr.measure(*ROWS)
    assert "_input_addresses" not in plain
    # A 1-D row array is read as one column, still without a copy; so are
    # the rates, broadcast ones included.
    for rates in (np.array([RATE, RATE]), np.broadcast_to(np.float64(RATE), (2,))):
        one = _xcorr.measure(
            [A, B],
            rates,
            T1[:, 0].copy(),
            I1[:, 0].copy(),
            T2[:, 0].copy(),
            I2[:, 0].copy(),
            _debug_input_addresses=True,
        )
        assert set(one["_input_addresses"]) >= {"trace_1", "index_2"}
        assert one["_input_addresses"]["sampling_rate"] == _data_address(rates)


def test_outputs_are_moved():
    out = _xcorr.measure(*ROWS)
    assert sorted(out) == sorted(COLUMNS)
    for key in COLUMNS:
        assert out[key].flags.owndata is False and out[key].base is not None, key
    assert out["status"].tolist() == [0, 0]
    assert out["n_components"].tolist() == [2, 1]
    assert out["dt"].dtype == np.float64 and out["status"].dtype == np.int64


def test_binding_errors():
    r = np.array([RATE, RATE])
    with pytest.raises(TypeError, match="unexpected keyword"):
        _xcorr.check_params(window=1)
    with pytest.raises(ValueError, match="pre: expected a number"):
        _xcorr.check_params(pre="x")
    with pytest.raises(ValueError, match="combine: expected a str"):
        _xcorr.check_params(combine=1)
    with pytest.raises(ValueError, match="combine: must be one of"):
        _xcorr.check_params(combine="max")
    _xcorr.check_params(pre=None, combine="best")
    with pytest.raises(ValueError, match="trace_1: must be 1-D or 2-D"):
        _xcorr.measure([A, B], r, np.zeros((1, 1, 1), np.int64), I1, T2, I2)
    with pytest.raises(ValueError, match="trace_1"):
        _xcorr.measure([A, B], r, T1.astype(np.float64), I1, T2, I2)
    with pytest.raises(ValueError, match="index_2 has shape"):
        _xcorr.measure([A, B], r, T1, I1, T2, I2[:1])
    with pytest.raises(ValueError, match="sequence of 1-D float64"):
        _xcorr.measure("ab", r, T1, I1, T2, I2)
    with pytest.raises(ValueError, match="sampling_rate has 1 values"):
        _xcorr.measure([A, B], r[:1], T1, I1, T2, I2)
    # (In a fresh interpreter: a copy of the rates would abort the process.)
    message = fresh_value_error(
        "import numpy as np\nfrom seis._seis import xcorr\n"
        "rates = np.broadcast_to(100.0, (1 << 40,))\n"
        "i, f = np.zeros(1, np.int64), np.zeros(1)\n"
        "xcorr.measure([np.zeros(100)], rates, i, f, i, f)"
    )
    assert message.startswith(f"sampling_rate has {1 << 40} values"), message
    with pytest.raises(ValueError, match=r"travel_time_2\[1\] is inf"):
        _xcorr.measure([A, B], r, T1, I1, T2, I2, travel_time_2=np.array([1.0, np.inf]))
    with pytest.raises(ValueError, match="travel_time_1 has 1 values"):
        _xcorr.measure([A, B], r, T1, I1, T2, I2, travel_time_1=TT[:1])
    with pytest.raises(
        ValueError, match=r"row 0: .* one sampling rate, not 100 and 40"
    ):
        _xcorr.measure([A, B, A], np.array([RATE, RATE, 40.0]), T1, I1, T2 * 2, I2)


def test_both_picks_on_one_trace():
    """Within the search the window would find itself; far enough apart they are
    measured."""
    row, a, rate = np.array([0]), shifted_pair(0.02, noise=0.0)[0], np.array([RATE])
    near = _xcorr.measure([a], rate, row, np.array([300.0]), row, np.array([310.0]))
    assert near["status"].tolist() == [7] and np.isnan(near["lag"][0])
    x = np.concatenate([a, a])
    far = _xcorr.measure([x], rate, row, np.array([300.0]), row, np.array([900.0]))
    assert far["status"].tolist() == [0]
    assert far["lag"][0] == pytest.approx(0.0, abs=1e-4 / RATE)


def test_strided_inputs():
    """Are copied, with the same results; those of another type are refused."""
    base = _xcorr.measure(*ROWS)
    wide = np.zeros((2, 2 * len(A)))
    wide[0, ::2], wide[1, ::2] = A, B
    strided = _xcorr.measure([wide[0, ::2], wide[1, ::2]], *ROWS[1:])
    for key in COLUMNS:
        np.testing.assert_array_equal(strided[key], base[key])
    with pytest.raises(ValueError, match="must have dtype float64, got float32"):
        _xcorr.measure([x.astype(np.float32) for x in ROWS[0]], *ROWS[1:])


finite = st.floats(-1e6, 1e6, allow_nan=False)
values = st.one_of(finite, st.just(np.nan), st.just(np.inf), st.just(-np.inf))


@st.composite
def calls(draw):
    """Valid calls (two shifted wavelets) perturbed in one aspect, or random
    inputs."""
    if draw(st.booleans()):
        n_tr = draw(st.integers(0, 3))
        traces = [
            np.array(draw(st.lists(values, max_size=60)), dtype=np.float64)
            for _ in range(n_tr)
        ]
        rate = draw(st.one_of(st.floats(0.1, 500.0), st.just(0.0), st.just(np.nan)))
        shape = (draw(st.integers(0, 4)), draw(st.integers(0, 3)))
        ints = st.integers(-2, 3)
        size = shape[0] * shape[1]

        def array(elements, dtype):
            drawn = draw(st.lists(elements, min_size=size, max_size=size))
            return np.array(drawn, dtype).reshape(shape)

        t1, t2 = array(ints, np.int64), array(ints, np.int64)
        i1, i2 = array(values, np.float64), array(values, np.float64)
        return traces, np.full(n_tr, rate), t1, i1, t2, i2, {}, False
    shift = draw(st.floats(-0.1, 0.1))
    a, b = shifted_pair(shift, noise=0.05, seed=draw(st.integers(0, 50)))
    i2 = 300.0 + draw(st.floats(-3.0, 3.0))
    kw = {
        "pre": draw(st.floats(0.0, 1.0)),
        "post": draw(st.floats(0.1, 1.0)),
        "max_lag": draw(st.floats(0.0, 0.3)),
        "combine": draw(st.sampled_from(["mean", "best"])),
        "allow_negative": draw(st.booleans()),
    }
    if draw(st.booleans()):
        b = b.copy()
        b[draw(st.integers(0, len(b) - 1))] = draw(values)
    rows = (np.array([[0]]), np.array([[300.0]]), np.array([[1]]), np.array([[i2]]))
    return [a, b], np.array([RATE, RATE]), *rows, kw, True


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(calls())
def test_fuzz_never_crashes(call):
    traces, rates, t1, i1, t2, i2, kw, _ = call
    try:
        out = _xcorr.measure(traces, rates, t1, i1, t2, i2, **kw)
    except ValueError:
        return
    n = t1.shape[0]
    assert all(len(out[k]) == n for k in COLUMNS)
    ok = out["status"] == 0
    assert np.isfinite(out["lag"][ok]).all() and (np.abs(out["cc"][ok]) <= 1).all()
    assert np.isnan(out["cc"][~ok]).all()
    assert set(out["status"].tolist()) <= set(range(8))


_MEASURED: list[int] = []


@settings(max_examples=200, deadline=None, derandomize=True)
@given(calls())
def _reach(call):
    traces, rates, t1, i1, t2, i2, kw, valid = call
    if valid:
        out = _xcorr.measure(traces, rates, t1, i1, t2, i2, **kw)
        _MEASURED.append(int(out["status"][0] == 0))


def test_fuzz_reaches_measurements():
    """The valid branch of the strategy measures most of the time
    (derandomized, so the fraction is fixed)."""
    _MEASURED.clear()
    _reach()
    assert len(_MEASURED) > 50
    assert sum(_MEASURED) / len(_MEASURED) > 0.3


SCRIPT = """
import pickle, sys
import numpy as np
from waveform_helpers import shifted_pair
from seis._seis import xcorr as x
traces = []
for k in range(16):
    traces.extend(shifted_pair(0.003 * k, noise=0.1, seed=k, n=1200, at=6.0))
n = 400
rng = np.random.default_rng(0)
t1 = rng.integers(0, 32, size=(n, 2))
t2 = rng.integers(0, 32, size=(n, 2))
i1 = 600.0 + rng.uniform(-1, 1, size=(n, 2))
i2 = 600.0 + rng.uniform(-1, 1, size=(n, 2))
rates = np.full(32, 100.0)
# (the second call's windows, 591 samples at 81 lags, take the FFT)
out = [x.measure(traces, rates, t1, i1, t2, i2),
       x.measure(traces, rates, t1, i1, t2, i2, pre=3.0, post=2.9, max_lag=0.4,
                 combine="best")]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here, os.path.dirname(here)])
    assert (one[0]["status"] == 0).sum() > 100
    assert (one[1]["status"] == 0).sum() > 100


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "from seis._seis import xcorr\n"
        "x = np.random.default_rng(0).normal(size=(8, 3000))\n"
        "t, at = np.arange(8), np.full(8, 1500.0)\n"
        "xcorr.measure(list(x), np.full(8, 100.0), t, at, t[::-1].copy(), at)\n",
        threads=3,
    )
