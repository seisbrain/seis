"""The ``seis._seis.dvv`` binding: zero copy, validation, fuzzing and
thread-count determinism."""

from __future__ import annotations

import sys

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import dvv as _dvv
from seis._seis.common import _data_address
from shared import dvv_traces, run_with_threads

import seis.waveform as wf
from seis.test import assert_runs_on_seis_pool

FS = 20.0
REF, CUR = dvv_traces(dvv=[0.004, -0.002], noise=0.1)
R = np.ascontiguousarray(REF.data)
C = np.array([tr.data for tr in CUR])

#: Keywords of a valid call of each method.
PARAMS = {
    "stretching": dict(lag_window=(10.0, 60.0), freqmin=0.5, freqmax=2.0),
    "mwcs": dict(lag_window=(10.0, 60.0), window_length=10.0, freqmin=0.5, freqmax=2.0),
    "wcc": dict(lag_window=(10.0, 60.0), window_length=10.0, max_dvv=0.006),
    "dtw": dict(lag_window=(10.0, 60.0), max_dvv=0.02),
}

#: The keys of each method's result.
KEYS = {
    "stretching": ["cc", "dvv", "dvv_error", "status"],
    "mwcs": [
        "coherence",
        "delay",
        "delay_error",
        "dvv",
        "dvv_error",
        "intercept",
        "n_windows",
        "status",
        "used",
        "window_coherence",
        "window_lag",
    ],
    "wcc": [
        "at_bound",
        "cc",
        "delay",
        "dvv",
        "dvv_error",
        "intercept",
        "n_windows",
        "safe_max_dvv",
        "status",
        "used",
        "window_cc",
        "window_frequency",
        "window_lag",
    ],
    "dtw": ["distance", "dvv", "dvv_error", "intercept", "lag", "shift", "status"],
}

METHODS = list(PARAMS)

#: The outputs that are one float per call, not arrays.
SCALARS = {"safe_max_dvv"}


def _call(method, reference=R, current=C, **extra):
    function = getattr(wf, f"{method}_arrays")
    return function(reference, current, FS, **{**PARAMS[method], **extra})


@pytest.mark.parametrize("method", METHODS)
def test_inputs_are_not_copied(method):
    out = _call(method, _debug_input_addresses=True)
    assert out["_input_addresses"] == {
        "reference": _data_address(R),
        "current": _data_address(C),
    }
    assert "_input_addresses" not in _call(method)


@pytest.mark.parametrize("method", METHODS)
def test_outputs_are_moved(method):
    out = _call(method)
    assert sorted(out) == KEYS[method]
    for key in KEYS[method]:
        if key in SCALARS:
            assert type(out[key]) is float, key
            continue
        assert out[key].flags.owndata is False and out[key].base is not None, key
    assert out["status"].tolist() == [0, 0]
    assert out["dvv"].dtype == np.float64 and out["status"].dtype == np.int64


def test_defaults_status_and_limits():
    assert set(_dvv.DEFAULTS) == set(METHODS)
    assert wf.DVV_DEFAULTS == _dvv.DEFAULTS
    assert wf.DVV_DEFAULTS["stretching"]["n_stretch"] is None
    assert wf.DVV_DEFAULTS["mwcs"]["window_step"] is None
    assert wf.DVV_STATUS[0] == "measured" and len(wf.DVV_STATUS) == 7
    assert dict(wf.DVV_LIMITS) == {
        "max_dtw_cells": 1 << 24,
        "max_spectrum_values": 1 << 26,
        "max_stretch": 1 << 20,
    }
    with pytest.raises(TypeError, match="read-only"):
        wf.DVV_DEFAULTS["dtw"]["b"] = 2


def test_binding_errors():
    with pytest.raises(TypeError, match="unexpected keyword"):
        _dvv.check_params("stretching", window=1)
    with pytest.raises(ValueError, match="method: must be"):
        _dvv.check_params("cwt")
    with pytest.raises(ValueError, match="side: must be one of"):
        _dvv.check_params("dtw", lag_window=(1.0, 2.0), side="left")
    with pytest.raises(ValueError, match="side: expected a str"):
        _dvv.check_params("dtw", lag_window=(1.0, 2.0), side=1)
    with pytest.raises(ValueError, match="lag_window is required"):
        _dvv.check_params("wcc", window_length=1.0)
    with pytest.raises(ValueError, match="freqmin and freqmax are required"):
        _dvv.check_params("stretching", lag_window=(1.0, 2.0))
    with pytest.raises(ValueError, match="max_dvv: must be given"):
        _dvv.check_params("wcc", lag_window=(1.0, 2.0), window_length=1.0)
    with pytest.raises(ValueError, match="window_length is required"):
        _dvv.check_params("mwcs", lag_window=(1.0, 2.0), freqmin=1.0, freqmax=2.0)
    for bad in (0.0, -0.1, np.nan):
        with pytest.raises(ValueError, match="max_dvv: must be positive"):
            _dvv.check_params("wcc", **{**PARAMS["wcc"], "max_dvv": bad})
    for method, params in PARAMS.items():
        _dvv.check_params(method, **params)
    with pytest.raises(ValueError, match="current: must have 2 dimension"):
        _dvv.stretching(R, R, FS, 0.0, **PARAMS["stretching"])
    with pytest.raises(ValueError, match="reference: must have dtype float64"):
        _dvv.dtw(R.astype(np.float32), C, FS, 0.0, **PARAMS["dtw"])
    with pytest.raises(ValueError, match="must match"):
        _call("wcc", current=C[:, :-1])
    with pytest.raises(ValueError, match="reach outside"):
        _call("dtw", lag_window=(10.0, 90.0))
    with pytest.raises(ValueError, match="reach outside"):
        _call("dtw", side="both")
    with pytest.raises(ValueError, match="sampling_rate: must be finite and positive"):
        wf.wcc_arrays(R, C, 0.0, **PARAMS["wcc"])
    with pytest.raises(ValueError, match="constant"):
        _call("stretching", reference=np.ones_like(R))
    with pytest.raises(ValueError, match="non-finite"):
        _call("mwcs", reference=np.full_like(R, np.nan))
    with pytest.raises(ValueError, match="Nyquist"):
        _call("mwcs", freqmax=11.0)
    with pytest.raises(ValueError, match="largest shift"):
        _call("dtw", lag_window=(59.0, 60.0), max_dvv=0.5)


def test_one_row_and_converted_inputs():
    """A 1-D current array is one row; float32 and strided inputs are
    converted (copied); results agree."""
    base = _call("stretching")
    one = _call("stretching", current=C[0])
    assert one["dvv"].shape == (1,) and one["dvv"][0] == base["dvv"][0]
    as32 = _call(
        "stretching", reference=R.astype(np.float32), current=C.astype(np.float32)
    )
    np.testing.assert_allclose(as32["dvv"], base["dvv"], atol=1e-5)
    wide = np.zeros((2, 2 * C.shape[1]))
    wide[:, ::2] = C
    strided = _call("stretching", current=wide[:, ::2])
    np.testing.assert_array_equal(strided["dvv"], base["dvv"])
    empty = _call("dtw", current=np.zeros((0, len(R))))
    assert empty["dvv"].shape == (0,) and empty["shift"].shape[0] == 0


finite = st.floats(-1e6, 1e6, allow_nan=False)
values = st.one_of(finite, st.just(np.nan), st.just(np.inf), st.just(-np.inf))


@st.composite
def calls(draw):
    """Random arrays and parameters, or a valid call with one bad value."""
    method = draw(st.sampled_from(METHODS))
    if draw(st.booleans()):
        n = draw(st.integers(0, 80))
        rows = draw(st.integers(0, 3))
        ref = np.array(draw(st.lists(values, min_size=n, max_size=n)), np.float64)
        m = draw(st.sampled_from([n, max(n - 1, 0)]))
        cur = np.array(
            draw(st.lists(values, min_size=rows * m, max_size=rows * m)), np.float64
        ).reshape(rows, m)
        rate = draw(st.one_of(st.floats(0.1, 100.0), st.just(0.0), st.just(np.nan)))
        start = draw(st.one_of(st.floats(-5.0, 1.0), st.just(np.inf)))
        lo = draw(st.floats(0.0, 3.0))
        kw = {
            "lag_window": (lo, lo + draw(st.floats(0.0, 3.0))),
            "side": draw(st.sampled_from(["causal", "acausal", "both"])),
        }
        if method in ("stretching", "mwcs"):
            kw |= {
                "freqmin": draw(st.floats(0.01, 5.0)),
                "freqmax": draw(st.floats(0.01, 10.0)),
            }
        if method in ("mwcs", "wcc"):
            kw |= {"window_length": draw(st.floats(0.05, 2.0))}
        if method in ("stretching", "dtw"):
            kw |= {"max_dvv": draw(st.floats(0.001, 0.99))}
        if method == "wcc":
            kw |= {"max_dvv": draw(st.one_of(st.floats(0.001, 10.0), st.just(np.inf)))}
        if method == "dtw":
            kw |= {"b": draw(st.integers(1, 4))}
        return method, ref, cur, rate, start, kw
    cur = C.copy()
    if draw(st.booleans()):
        cur[draw(st.integers(0, 1)), draw(st.integers(0, cur.shape[1] - 1))] = draw(
            values
        )
    return method, R, cur, FS, 0.0, dict(PARAMS[method])


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(calls())
def test_fuzz_never_crashes(call):
    method, ref, cur, rate, start, kw = call
    try:
        out = getattr(_dvv, method)(ref, cur, rate, start, **kw)
    except ValueError:
        return
    n = cur.shape[0]
    assert len(out["dvv"]) == len(out["status"]) == n
    ok = out["status"] == 0
    assert np.isfinite(out["dvv"][ok]).all()
    assert np.isnan(out["dvv"][~ok]).all()
    assert set(out["status"].tolist()) <= set(wf.DVV_STATUS)
    if method == "wcc":
        assert out["safe_max_dvv"] > 0


SCRIPT = """
import pickle, sys
import numpy as np
import seis.waveform as wf
from seis import examples
ref, cur = examples.make_dvv_pair(dvv=np.linspace(-0.006, 0.006, 24), noise=0.3,
                                 correlation=True, seed=5)
r = ref.data[0]
c = np.concatenate([patch.data for patch in cur])
kw = dict(start_lag=-80.0, lag_window=(10.0, 60.0), side="both")
out = [
    wf.stretching_arrays(r, c, 20.0, freqmin=0.5, freqmax=2.0, **kw),
    wf.mwcs_arrays(r, c, 20.0, window_length=8.0, freqmin=0.5, freqmax=2.0, **kw),
    wf.wcc_arrays(r, c, 20.0, window_length=8.0, max_dvv=0.006, **kw),
    wf.dtw_arrays(r, c, 20.0, max_dvv=0.02, b=2, **kw),
]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    one, *_ = run_with_threads(SCRIPT, threads=("1", "4", None))
    for result in one:
        assert (result["status"] == 0).sum() >= 20


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "import seis.waveform as wf\n"
        "from seis import examples\n"
        "ref, cur = examples.make_dvv_pair(dvv=[0.001] * 8)\n"
        "c = np.concatenate([patch.data for patch in cur])\n"
        "wf.dtw_arrays(ref.data[0], c, 20.0, lag_window=(10.0, 60.0))\n",
        threads=3,
    )
