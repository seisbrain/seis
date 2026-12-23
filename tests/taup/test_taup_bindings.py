"""The seis._seis.taup binding: zero copy, fuzzing, thread-count
determinism."""

from __future__ import annotations

import contextlib

import numpy as np
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import common as _common
from seis._seis import taup as _taup
from shared import run_with_threads

MODEL = _taup.Model.builtin("iasp91")


def moved(arr: np.ndarray) -> bool:
    return arr.flags.owndata is False and arr.base is not None


def test_travel_times_zero_copy():
    sd = np.array([10000.0, 50000.0])
    d = np.array([1e6, 3e6])
    rd = np.array([0.0, 0.0])
    out = MODEL.travel_times(sd, d, rd, ["P", "S"], _debug_input_addresses=True)
    addresses = out["_input_addresses"]
    assert addresses["source_depth"] == _common._data_address(sd)
    assert addresses["distance"] == _common._data_address(d)
    assert addresses["receiver_depth"] == _common._data_address(rd)
    for k in ("index", "time", "ray_parameter", "takeoff_angle", "incidence_angle"):
        assert moved(out[k]), k
    assert "_input_addresses" not in MODEL.travel_times(sd, d, rd, ["P"])


def test_first_arrivals_zero_copy():
    d = np.array([0.0, 1e5, 2e5])
    sd = np.array([0.0, 1e4])
    out = MODEL.first_arrivals(d, sd, 0.0, ["ttp"], _debug_input_addresses=True)
    assert out["_input_addresses"] == {
        "distance": _common._data_address(d),
        "source_depth": _common._data_address(sd),
    }
    for k in ("time", "ray_parameter", "takeoff_angle", "incidence_angle"):
        assert moved(out[k]) and out[k].shape == (3, 2), k


def test_python_api_passes_arrays_without_copy(monkeypatch):
    """travel_times_arrays hands float64 inputs to the binding as they are."""
    import seis.taup.core as tcore
    from seis import taup

    seen = {}

    class Spy:
        def travel_times(self, *args):
            seen["args"] = args
            return MODEL.travel_times(*args)

    monkeypatch.setattr(tcore, "_model", lambda velocity_model=None: Spy())
    sd, d = np.array([10000.0, 20000.0]), np.array([1e6, 2e6])
    taup.travel_times_arrays(sd, d, phases="P")
    assert np.shares_memory(seen["args"][0], sd) and np.shares_memory(
        seen["args"][1], d
    )


def test_shape_errors():
    with pytest.raises(ValueError, match="same length"):
        MODEL.travel_times(np.zeros(2), np.zeros(3), np.zeros(2), ["P"])
    with pytest.raises(ValueError, match="nodes"):
        big = np.broadcast_to(0.0, 1 << 14)
        MODEL.first_arrivals(big, big, 0.0, ["P"])
    with pytest.raises(ValueError):
        _taup.Model.builtin("nope")
    with pytest.raises(ValueError):
        _taup.Model.from_profile("x", np.zeros(1), np.zeros(1), np.zeros(1))
    # a 2D array or another dtype is a ValueError, not pyo3's TypeError
    two = np.zeros((2, 2))
    with pytest.raises(ValueError, match="dimension"):
        MODEL.travel_times(two, np.zeros(2), np.zeros(2), ["P"])
    with pytest.raises(ValueError, match="dimension"):
        MODEL.first_arrivals(np.zeros(2), two, 0.0, ["P"])
    with pytest.raises(ValueError, match="dtype"):
        _taup.Model.from_profile("x", np.zeros(2, "i8"), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match=r"receiver_depth: must be .* got -1"):
        MODEL.first_arrivals(np.zeros(2), np.zeros(2), -1.0, ["P"])
    with pytest.raises(ValueError, match=r"distance\[1\]: must be finite"):
        MODEL.first_arrivals(np.array([0.0, np.inf]), np.zeros(2), 0.0, ["P"])


finite = st.one_of(
    st.floats(-1e7, 1e8), st.sampled_from([np.nan, np.inf, -np.inf, 0.0, 6371000.0])
)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    n=st.integers(0, 4),
    data=st.data(),
    phases=st.lists(
        st.sampled_from(
            ["P", "S", "PKP", "Pn", "pP", "ScS", "4kmps", "Xx", "P'P'", "ttp", ""]
        ),
        min_size=0,
        max_size=3,
    ),
)
def test_fuzz_travel_times(n, data, phases):
    """Any shapes and values: ValueError or a result, never a crash."""
    sd = np.array(data.draw(st.lists(finite, min_size=n, max_size=n)))
    d = np.array(data.draw(st.lists(finite, min_size=n, max_size=n)))
    rd = np.array(data.draw(st.lists(finite, min_size=n, max_size=n)))
    try:
        out = MODEL.travel_times(sd, d, rd, phases)
    except ValueError:
        return
    assert np.all(out["index"] < max(n, 1))
    assert np.all(np.isfinite(out["time"]))


@settings(max_examples=60, deadline=None)
@given(
    depth=st.lists(st.one_of(st.floats(-10.0, 7e6), st.just(np.nan)), max_size=6),
    vp=st.lists(st.one_of(st.floats(-1.0, 2e4), st.just(np.nan)), max_size=6),
    vs=st.lists(st.one_of(st.floats(-1.0, 1e4), st.just(np.nan)), max_size=6),
)
def test_fuzz_profiles(depth, vp, vs):
    try:
        m = _taup.Model.from_profile("f", np.array(depth), np.array(vp), np.array(vs))
    except ValueError:
        return
    with contextlib.suppress(ValueError):
        m.travel_times(np.array([0.0]), np.array([1e5]), np.array([0.0]), ["P", "S"])


@settings(max_examples=100, deadline=None)
@given(text=st.text(max_size=200))
def test_fuzz_model_files(text):
    for parse in (_taup.parse_nd, _taup.parse_tvel):
        with contextlib.suppress(ValueError):
            parse(text)


def test_thread_count_determinism():
    script = """
import pickle, sys
import numpy as np
from seis._seis import taup
m = taup.Model.builtin("ak135")
sd = np.repeat([0.0, 10e3, 35e3, 410e3, 660e3], 40)
d = np.tile(np.linspace(0.0, 2.0e7, 40), 5)
out = m.travel_times(sd, d, np.zeros(200), ["ttall"])
first = m.first_arrivals(np.linspace(0, 2e6, 50), np.linspace(0, 6e5, 13), 0.0, ["ttp"])
text = ("phase", "purist_name", "skipped")
r = {k: np.asarray(v) for k, v in out.items() if k not in text}
r["phase"] = out["phase"].to_pylist()
r.update({"first_" + k: v for k, v in first.items()})
sys.stdout.buffer.write(pickle.dumps(r))
"""
    run_with_threads(script, threads=("1", "4", None))
