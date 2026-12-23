"""The binding ``seis._seis.catalog``: views, keywords, odd input."""

from __future__ import annotations

from functools import partial
from pathlib import Path

import numpy as np
import pytest
from catalog_helpers import located, on_fault, sample, sequences
from hypothesis import given, settings
from hypothesis import strategies as st
from hypothesis.extra import numpy as hnp
from seis._seis import catalog as _catalog
from shared import run_with_threads

from seis import catalog

CALLS = {
    "b_value": (1.0,),
    "b_positive": (),
    "completeness_magnitude": ("maximum_curvature",),
}


@pytest.mark.parametrize("name", CALLS)
def test_magnitudes_are_read_without_a_copy(name):
    magnitudes = sample(np.random.default_rng(1), 100)
    before = magnitudes.copy()
    out = getattr(_catalog, name)(magnitudes, *CALLS[name], _debug_input_addresses=True)
    address = magnitudes.__array_interface__["data"][0]
    assert out.pop("_input_addresses") == {"magnitudes": address}
    np.testing.assert_array_equal(magnitudes, before)
    # Every other value of an array, which are not side by side.
    strided = np.repeat(magnitudes, 2)[::2]
    np.testing.assert_equal(getattr(_catalog, name)(strided, *CALLS[name]), out)


#: A region around the sequences, and a model of them.
REGION = [[-3.0, 177.0], [-3.0, 183.0], [3.0, 183.0], [3.0, 177.0]]
MODEL = {"background_rate": 0.1, "k": 0.2, "alpha": 1.0, "c": 100.0, "p": 1.1}
MODEL |= {"tau": 1e7, "d": 1e6, "gamma": 1.0, "q": 1.7, "b_value": 1.0}
MODEL |= {"reference_magnitude": 1.95}
#: The functions of catalogs of events, with their arguments after the
#: magnitudes.
DECLUSTER = {
    "decluster_windows": {},
    "decluster_links": {"completeness_magnitude": 2.0},
    "decluster_nearest_neighbors": {"threshold": 1e-5},
    "fit_etas": {"completeness_magnitude": 2.0, "region": REGION},
    "simulate_etas": {"model": MODEL, "region": REGION, "start": 1.5e9, "end": 1.6e9},
}


def event_arrays(name: str) -> dict[str, np.ndarray]:
    """The columns that a function of `DECLUSTER` takes."""
    table, _ = sequences(1, 50)
    names = ["latitude", "longitude", "magnitude"]
    names += ["depth"] if name == "decluster_links" else []
    time = table["time"].to_numpy().astype("datetime64[us]").astype(np.float64) / 1e6
    return {"time": time} | {k: table[k].to_numpy(np.float64, copy=True) for k in names}


@pytest.mark.parametrize("name", DECLUSTER)
def test_events_are_read_without_a_copy(name):
    function, given = getattr(_catalog, name), event_arrays(name)
    out = function(**given, **DECLUSTER[name], _debug_input_addresses=True)
    assert out.pop("_input_addresses") == {
        k: v.__array_interface__["data"][0] for k, v in given.items()
    }
    for key, column in out.items():
        if isinstance(column, np.ndarray):
            if name != "simulate_etas":  # (which has other events)
                assert len(column) == len(given["time"]), key
            assert column.flags.owndata is False and column.base is not None, key
    strided = {k: np.repeat(v, 2)[::2] for k, v in given.items()}
    np.testing.assert_equal(function(**strided, **DECLUSTER[name]), out)
    with pytest.raises(ValueError, match="latitude: must have length"):
        function(**given | {"latitude": given["latitude"][:-1]}, **DECLUSTER[name])


def test_keywords():
    assert _catalog.check_params(magnitude_bin=0.2, min_difference=0.4) is None
    with pytest.raises(TypeError, match="unexpected keyword argument 'mc'"):
        _catalog.check_params(mc=1.0)
    with pytest.raises(ValueError, match=r"^magnitude_bin: expected a number"):
        _catalog.check_params(magnitude_bin="0.1")
    with pytest.raises(ValueError, match=r"^stability_range"):
        _catalog.check_params(stability_range=-1.0)
    with pytest.raises((TypeError, ValueError), match="magnitudes"):
        _catalog.b_value(np.arange(3), 1.0)
    assert _catalog.check_decluster_params(tau_min=1.0, threshold=1e-4) is None
    with pytest.raises(TypeError, match="unexpected keyword argument 'xmeff'"):
        _catalog.check_decluster_params(xmeff=1.5)
    with pytest.raises(ValueError, match=r"^radius_factor: expected a number"):
        _catalog.check_decluster_params(radius_factor="10")
    with pytest.raises(TypeError, match="unexpected keyword argument 'mu'"):
        _catalog.simulate_etas(*[np.zeros(0)] * 4, MODEL | {"mu": 1.0}, REGION, 0, 1)


def fault_columns() -> dict[str, np.ndarray]:
    """What ``event_planes`` and ``fault_planes`` take: 60 events on a fault,
    with errors."""
    table = located(on_fault(np.random.default_rng(1), 60, 30.0, 60.0, 200.0))
    names = ("latitude", "longitude", "depth")
    given = {name: table[name].to_numpy(np.float64, copy=True) for name in names}
    errors = {"major_error": 6.0, "minor_error": 4.0, "error_azimuth": 30.0}
    errors |= {"depth_error": 9.0, "time": 0.0}
    return given | {name: np.full(60, value) for name, value in errors.items()}


def test_the_limit_of_the_trials_is_the_one_stated():
    most = catalog.LIMITS["max_trials"]
    for check, distance in (
        (_catalog.check_planes_params, [100.0]),
        (_catalog.check_faults_params, []),
    ):
        check(*distance, n_trials=most)
        with pytest.raises(ValueError, match=f"^n_trials: must be from 1 to {most}, "):
            check(*distance, n_trials=most + 1)


def test_events_on_a_fault_are_read_without_a_copy():
    given = fault_columns()
    run = partial(_catalog.event_planes, max_separation=150.0, n_trials=20)
    out = run(given, _debug_input_addresses=True)
    assert out.pop("_input_addresses") == {
        f"events['{k}']": v.__array_interface__["data"][0] for k, v in given.items()
    }
    for name, column in out.items():
        assert len(column) == 60, name
        assert column.flags.owndata is False and column.base is not None, name
    strided = {k: np.repeat(v, 2)[::2] for k, v in given.items()}
    np.testing.assert_equal(run(strided), out)
    with pytest.raises(ValueError, match="latitude: must have length"):
        run(given | {"latitude": given["latitude"][:-1]})
    with pytest.raises(ValueError, match="events needs the column 'depth_error'"):
        run({k: v for k, v in given.items() if k != "depth_error"})
    with pytest.raises(TypeError, match="unexpected keyword argument 'r_nn'"):
        _catalog.check_planes_params(100.0, r_nn=100.0)


def test_faults_are_found_without_a_copy():
    given = fault_columns()
    out = _catalog.fault_planes(given, n_trials=5, _debug_input_addresses=True)
    assert out.pop("_input_addresses") == {
        f"events['{k}']": v.__array_interface__["data"][0] for k, v in given.items()
    }
    # One value for each event, none for groups left out, else one for the plane.
    sizes = {"plane_id": 60, "membership": 60}
    sizes |= {"left_out_events": 0, "left_out_fraction": 0}
    for name, column in out.items():
        assert len(column) == sizes.get(name, 1), name
        assert column.flags.owndata is False and column.base is not None, name
    with pytest.raises(TypeError, match="unexpected keyword argument 'epsilon'"):
        _catalog.check_faults_params(epsilon=0.3)


@settings(deadline=None, max_examples=200)
@given(data=st.data(), distance=st.floats(0.1, 1e7), samples=st.integers(1, 9))
def test_fuzz_of_event_planes(data, distance, samples):
    n = data.draw(st.integers(0, 30))
    value = st.floats(-90, 90) | st.sampled_from([0.0, np.nan, np.inf, 1e300])
    columns = {
        name: data.draw(hnp.arrays(np.float64, n, elements=value))
        for name in fault_columns()
    }
    try:
        out = _catalog.event_planes(columns, distance, n_trials=samples, min_events=4)
    except ValueError:
        return
    found = ~np.isnan(out["strike"])
    assert ((out["strike"][found] >= 0) & (out["strike"][found] < 360)).all()
    assert ((out["dip"][found] >= 0) & (out["dip"][found] <= 90)).all()
    np.testing.assert_array_equal(found, out["plane_fraction"] >= 0.8)


@settings(deadline=None, max_examples=200)
@given(data=st.data(), neighbors=st.integers(4, 40), trials=st.integers(1, 9))
def test_fuzz_of_fault_planes(data, neighbors, trials):
    n = data.draw(st.integers(0, 40))
    value = st.floats(-90, 90) | st.sampled_from([0.0, np.nan, np.inf, 1e300])
    columns = {
        name: data.draw(hnp.arrays(np.float64, n, elements=value))
        for name in fault_columns()
    }
    try:
        out = _catalog.fault_planes(
            columns, max_neighbors=neighbors, n_trials=trials, min_events=4
        )
    except ValueError:
        return
    assert ((out["strike"] >= 0) & (out["strike"] < 360)).all()
    assert ((out["dip"] >= 0) & (out["dip"] <= 90)).all()
    assert (out["plane_fraction"] >= 0.8).all()
    on = np.bincount(out["plane_id"] + 1, minlength=len(out["strike"]) + 1)[1:]
    np.testing.assert_array_equal(on, out["n_events"])


@settings(deadline=None)
@given(
    magnitudes=hnp.arrays(
        np.float64,
        st.integers(0, 40),
        elements=st.floats(-2, 9) | st.sampled_from([np.nan, np.inf, -99.0, 1e300]),
    ),
    name=st.sampled_from(list(CALLS)),
    magnitude_bin=st.sampled_from([0.0, 0.01, 0.1, 1.0]) | st.floats(),
)
def test_fuzz_never_crashes(magnitudes, name, magnitude_bin):
    try:
        out = getattr(_catalog, name)(
            magnitudes, *CALLS[name], magnitude_bin=magnitude_bin
        )
    except ValueError:
        return
    if name == "completeness_magnitude":
        assert len({len(v) for v in out.values() if isinstance(v, np.ndarray)}) == 1
        assert out["n_events"][0] == len(magnitudes)
    else:
        assert 0 < out["b_value"] < np.inf
        assert 0 < out["b_value_uncertainty"] < np.inf


@settings(deadline=None, max_examples=200)
@given(data=st.data(), magnitude_bin=st.sampled_from([0.0, 0.1]))
def test_fuzz_of_fit_etas(data, magnitude_bin):
    n = data.draw(st.integers(0, 30))
    value = st.floats(-90, 90) | st.sampled_from([0.0, 1e300, np.nan, 45.0])
    columns = [data.draw(hnp.arrays(np.float64, n, elements=value)) for _ in range(3)]
    columns.append(data.draw(hnp.arrays(np.float64, n, elements=st.floats(2, 9))))
    corners = data.draw(st.lists(st.tuples(value, value), min_size=3, max_size=5))
    region = [list(c) for c in corners]
    try:
        out = _catalog.fit_etas(*columns, 2.0, region, magnitude_bin=magnitude_bin)
    except ValueError:
        return
    p = out["background_probability"]
    assert ((p[~np.isnan(p)] >= 0) & (p[~np.isnan(p)] <= 1)).all()
    assert np.isfinite(out["expected_aftershocks"]).all()
    assert np.isfinite([value for _, value, *_ in out["parameters"][:-1]]).all()


SCRIPT = """
import pickle, sys
from catalog_helpers import located, on_fault, sample, sequences
import numpy as np
from seis import catalog
m = sample(np.random.default_rng(1), 50_000)
out = [
    catalog.b_value_arrays(m, 1.0),
    catalog.b_positive_arrays(m),
    catalog.completeness_magnitude_arrays(m, "b_value_stability"),
]
events = {"events": sequences(1)[0]}
for table in (
    catalog.decluster_windows(events),
    catalog.decluster_links(events, 2.0),
    catalog.decluster_nearest_neighbors(events),
):
    table = table.fillna({"parent_event_id": ""})
    out.append({k: table[k].to_numpy() for k in table} | table.attrs)
events = {"events": located(on_fault(np.random.default_rng(1), 200, 30, 60, 300))}
errors = {"horizontal_uncertainty": 5, "depth_uncertainty": 9}
planes = catalog.event_planes(events, 150, n_trials=50, **errors)
out.append({k: planes[k].to_numpy() for k in planes})
rng = np.random.default_rng(2)
faults = [on_fault(rng, 200, 20, 80, 300), on_fault(rng, 200, 110, 40, 300) + 1000.0]
events = {"events": located(np.concatenate(faults))}
planes, members = catalog.fault_planes(events, n_trials=50, **errors)
assert len(planes) == 2
out += [{k: table[k].to_numpy() for k in table} for table in (planes, members)]
events = {"events": sequences(1)[0]}
region = [(-3, 177), (-3, 183), (3, 183), (3, 177)]
for table in catalog.fit_etas(events, 2.0, region):
    table = table.fillna({"parent_event_id": ""})
    out.append({k: table[k].to_numpy() for k in table} | table.attrs)
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    run_with_threads(SCRIPT, threads=("1", "4", None), path=[Path(__file__).parent])
