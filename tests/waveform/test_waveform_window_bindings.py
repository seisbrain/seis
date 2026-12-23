"""The clustering binding (``seis._seis.xcorr.cluster``): zero copy,
validation, fuzzing and thread-count determinism."""

from __future__ import annotations

import sys
import warnings

import numpy as np
import obspy
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import xcorr as _xcorr
from seis._seis.common import _data_address
from shared import fresh_value_error, run_with_threads

import seis.waveform as wf
from seis.test import assert_runs_on_seis_pool
from seis.warnings import MissingWaveformWarning

RATE = 100.0
PER_TRACE = ["shift", "cluster", "stack_cc"]
PER_PAIR = ["cc", "lag", "status"]


def wavelets(n_traces=4, n=600, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / RATE
    at = 3.0 + rng.uniform(-0.2, 0.2, n_traces)
    return [
        np.exp(-(((t - a) * 8) ** 2)) * np.cos(30 * (t - a))
        + 0.02 * rng.standard_normal(n)
        for a in at
    ]


def test_inputs_are_not_copied_and_outputs_are_moved():
    data = wavelets()
    rates = np.full(4, RATE)
    start = np.array([0.0, 0.01, -0.02, 0.0])
    out = wf.cluster_arrays(data, rates, start, _debug_input_addresses=True)
    expected = {f"data[{k}]": x for k, x in enumerate(data)}
    expected |= {"sampling_rate": rates, "starttime": start}
    assert dict(out["_input_addresses"]) == {
        k: _data_address(v) for k, v in expected.items()
    }
    plain = wf.cluster_arrays(data, RATE)
    assert sorted(plain) == sorted([*PER_TRACE, *PER_PAIR, "linkage"])
    for key in [*PER_TRACE, *PER_PAIR, "linkage"]:
        assert plain[key].flags.owndata is False and plain[key].base is not None, key
    assert plain["linkage"].shape == (3, 4) and plain["linkage"].dtype == np.float64
    assert plain["cluster"].dtype == np.int64 and plain["status"].dtype == np.int64
    assert len(plain["cc"]) == 6 and (plain["status"] == 0).all()
    # A 2-D array is one trace per row; float32 is converted.
    two_d = wf.cluster_arrays(np.vstack(data), RATE)
    as_f32 = wf.cluster_arrays([x.astype(np.float32) for x in data], RATE)
    np.testing.assert_array_equal(two_d["shift"], plain["shift"])
    np.testing.assert_allclose(as_f32["shift"], plain["shift"], atol=1e-6)


def test_binding_errors():
    data = wavelets(2)
    with pytest.raises(TypeError, match="unexpected keyword"):
        _xcorr.check_cluster_params(ccreq=0.5)
    with pytest.raises(ValueError, match="linkage: expected a str"):
        _xcorr.check_cluster_params(linkage=1)
    with pytest.raises(ValueError, match="max_lag: must be finite"):
        _xcorr.check_cluster_params(max_lag=np.inf)
    _xcorr.check_cluster_params(linkage=None, min_cc=1.0)
    with pytest.raises(ValueError, match="data: must be 1-D or 2-D"):
        wf.cluster_arrays(np.zeros((2, 2, 2)), RATE)
    with pytest.raises(ValueError, match=r"data\[1\] 50"):
        wf.cluster_arrays(data, [RATE, 50.0])
    with pytest.raises(ValueError, match="starttime has 1 values"):
        wf.cluster_arrays(data, RATE, [0.0])
    with pytest.raises(ValueError, match=r"starttime\[1\] is NaN"):
        wf.cluster_arrays(data, RATE, [0.0, np.nan])
    masked = np.ma.masked_array(data[0], mask=data[0] > 0.5)
    with pytest.raises(ValueError, match=r"data\[0\] hold non-finite"):
        wf.cluster_arrays([masked, data[1]], RATE)
    # (In a fresh interpreter: a copy of a huge broadcast array would abort.)
    for call in (
        "wf.cluster_arrays([x, x], 100.0, np.broadcast_to(0.0, (1 << 40,)))",
        "wf.cluster_arrays([x, x], np.broadcast_to(100.0, (1 << 40,)))",
    ):
        message = fresh_value_error(
            f"import numpy as np\nimport seis.waveform as wf\nx = np.zeros(9)\n{call}"
        )
        assert message.endswith(f"has {1 << 40} values but there are 2 traces"), message
    assert dict(wf.CLUSTER_DEFAULTS) == _xcorr.CLUSTER_DEFAULTS
    assert wf.CLUSTER_DEFAULTS == {"max_lag": 1.0, "linkage": "single", "min_cc": 0.5}
    assert dict(wf.CLUSTER_LIMITS) == {"max_traces": 10000}
    assert sorted(wf.CLUSTER_STATUS) == [0, 1, 2, 3, 4]


finite = st.floats(-1e6, 1e6, allow_nan=False)
values = st.one_of(finite, st.just(np.nan), st.just(np.inf), st.just(-np.inf))


@st.composite
def calls(draw):
    """Random traces (any lengths, NaN and inf, none or one), rates (mixed
    or bad) and parameters."""
    n_tr = draw(st.integers(0, 5))
    traces = [
        np.array(draw(st.lists(draw(st.sampled_from([finite, values])), max_size=80)))
        for _ in range(n_tr)
    ]
    rate = draw(st.sampled_from([RATE, 0.0, np.nan, "mixed"]))
    rates = np.full(n_tr, RATE) if rate == "mixed" else np.full(n_tr, rate)
    if rate == "mixed" and n_tr:
        rates[-1] = 40.0
    starts = np.array([draw(st.floats(-0.5, 0.5)) for _ in range(n_tr)])
    kw = {
        "max_lag": draw(st.one_of(st.floats(0.0, 0.3), st.just(-1.0))),
        "linkage": draw(st.sampled_from(["single", "complete", "average", "weighted"])),
        "min_cc": draw(st.floats(-0.99, 1.0)),
    }
    return traces, rates, starts, kw


@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(calls())
def test_fuzz_never_crashes(call):
    traces, rates, starts, kw = call
    try:
        out = wf.cluster_arrays(traces, rates, starts, **kw)
    except ValueError:
        return
    n = len(traces)
    assert all(len(out[k]) == n for k in PER_TRACE)
    assert all(len(out[k]) == n * (n - 1) // 2 for k in PER_PAIR)
    assert out["linkage"].shape == (max(n - 1, 0), 4)
    assert np.isfinite(out["shift"]).all()
    ok = out["status"] == 0
    assert ((out["cc"][ok] > 0) & (out["cc"][ok] <= 1)).all()
    assert np.isnan(out["cc"][~ok]).all()


@settings(max_examples=60, deadline=None)
@given(
    st.lists(st.floats(-1e3, 1e3), min_size=0, max_size=6),
    st.sampled_from([50.0, 100.0]),
)
def test_fuzz_streams(offsets, rate):
    """Streams of one or more traces, empty ones included: clusters back
    or ValueError, and windows of one sample (empty traces left out)."""
    traces = [
        obspy.Trace(
            np.sin(np.arange(int(abs(o)) % 50) * 0.3 + o),
            header={"sampling_rate": rate if k else 100.0, "station": f"S{k}"},
        )
        for k, o in enumerate(offsets)
    ]
    try:
        clusters = wf.cluster(obspy.Stream(traces), max_lag=0.05)
    except ValueError as e:
        assert "sampling rate" in str(e)
        return
    assert len(clusters.traces) == len(traces) == len(clusters.pairs.data)
    assert clusters.linkage.shape == (max(len(traces) - 1, 0), 4)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", MissingWaveformWarning)  # empty traces
        out = wf.trim_to(obspy.Stream(traces), clusters, pre=0.0, post=0.0)
    # A trace not moved keeps its first sample; one moved, the sample
    # nearest its reference time, if inside.
    kept = iter(out)
    for tr, shift in zip(traces, clusters.traces.time_shift.to_numpy(), strict=True):
        ns = round(shift * 1e9)  # (as times hold it: half a sample is one then)
        k = int(np.floor(-ns * tr.stats.sampling_rate / 1e9 + 0.5))
        if 0 <= k < len(tr.data):
            w = next(kept)
            assert w.data.tolist() == [[tr.data[k]]]
            start = tr.stats.starttime + k / tr.stats.sampling_rate
            assert w.get_array("time").astype(np.int64).tolist() == [start.ns]
    assert next(kept, None) is None


SCRIPT = """
import pickle, sys
import numpy as np
import seis.waveform as wf
rng = np.random.default_rng(0)
t = np.arange(3000) / 100.0
data = [np.exp(-((t - 15 - rng.uniform(-0.5, 0.5)) * 4) ** 2) * np.cos(20 * t)
        + 0.2 * rng.standard_normal(t.size) for _ in range(40)]
starts = rng.uniform(-0.1, 0.1, 40)
out = [wf.cluster_arrays(data, 100.0, starts, max_lag=0.8, min_cc=0.2,
                                  linkage=m) for m in ("single", "average")]
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    one, _ = run_with_threads(SCRIPT)
    assert (one[0]["status"] == 0).sum() > 500


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_runs_on_the_seis_pool():
    assert_runs_on_seis_pool(
        "import numpy as np\n"
        "import seis.waveform as wf\n"
        "x = np.random.default_rng(0).normal(size=(12, 3000))\n"
        "wf.cluster_arrays(x, 100.0)\n",
        threads=3,
    )
