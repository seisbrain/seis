"""The ``seis._seis.hypodd`` bindings: zero copy, validation, fuzzing
and thread-count determinism."""

from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np
import pyarrow as pa
import pytest
import shared
from hypodd_helpers import exact_dataset, synthetic_arrays
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import hypodd as _hypodd
from seis._seis.common import _data_address
from shared import SAMPLE_SEED, run_with_threads, slow

import seis.locate.hypodd as hypodd
from seis import examples
from seis.core import channel_table
from seis.core.traveltime import first_arrival
from seis.core.velocity import layered_model
from seis.locate.hypodd._catalog import catalog_picks, collect, model_columns
from seis.test import assert_runs_on_seis_pool

PH2DT = dict(min_links=2, min_observations=4, max_pair_station_distance=200000.0)
MODEL = layered_model(
    [0.0, 4000.0, 15000.0], [5000.0, 6000.0, 6600.0], [2900.0, 3500.0, 3800.0]
)


@pytest.fixture
def arrays():
    return synthetic_arrays()


def ph2dt_run(arrays, **kw):
    inputs, picks, _ = arrays
    return hypodd.ph2dt_differential_times_arrays(
        inputs.events, inputs.stations, picks, **{**PH2DT, **kw}
    )


def catalog_dt(arrays):
    dt = ph2dt_run(arrays)["dt"]
    return {k: v for k, v in dt.items() if k not in ("pick_1", "pick_2")}


def assert_moved(table: dict):
    """Result arrays are moved from Rust (not copied): numpy does not own
    their data. Text columns are pyarrow large_string arrays (written once
    into Arrow buffers)."""
    for key, a in table.items():
        if isinstance(a, np.ndarray):
            assert a.flags.owndata is False and a.base is not None, key
        else:
            assert a.type == pa.large_string(), key


def test_ph2dt_borrows_inputs_and_moves_outputs(arrays):
    inputs, picks, _ = arrays
    out = ph2dt_run(arrays, _debug_input_addresses=True)
    seen = out["_input_addresses"]
    tables = {"events": inputs.events, "stations": inputs.stations, "picks": picks}
    n = 0
    for table, cols in tables.items():
        for key, a in cols.items():
            assert seen[f"{table}['{key}']"] == _data_address(a), (table, key)
            n += 1
    assert len(seen) == n == 17
    for key in ("dt", "outliers"):
        assert_moved(out[key])
    assert_moved({"status": out["status"], "invalid_row": out["invalid_row"]})
    assert len(out["dt"]["weight"]) > 1000


def test_relocate_borrows_inputs_and_moves_outputs(arrays):
    inputs, _, _ = arrays
    ct = catalog_dt(arrays)
    cc = {
        "event_1": ct["event_1"],
        "event_2": ct["event_2"],
        "station": ct["station"],
        "phase": ct["phase"],
        "dt": ct["travel_time_1"] - ct["travel_time_2"],
        "weight": np.full(len(ct["weight"]), 0.8),
        "origin_time_correction": np.zeros(len(ct["weight"])),
    }
    out = hypodd.relocate_arrays(
        inputs.events,
        inputs.stations,
        MODEL,
        catalog_dt=ct,
        cross_dt=cc,
        min_obs_ct=4,
        solver="svd",
        _debug_input_addresses=True,
    )
    seen = out["_input_addresses"]
    n = 0
    for table, cols in (
        ("events", inputs.events),
        ("stations", inputs.stations),
        ("catalog_dt", ct),
        ("cross_dt", cc),
    ):
        for key, a in cols.items():
            assert seen[f"{table}['{key}']"] == _data_address(a), (table, key)
            n += 1
    assert len(seen) == n == 26
    for key in ("events", "clusters", "stations", "residuals", "iterations"):
        assert_moved(out[key])
    assert (out["events"]["status"] == 0).all()
    # Strided views are borrowed too.
    strided = {k: np.repeat(v, 2)[::2] for k, v in inputs.events.items()}
    out = hypodd.relocate_arrays(
        strided,
        inputs.stations,
        MODEL,
        catalog_dt=ct,
        min_obs_ct=4,
        _debug_input_addresses=True,
    )
    assert out["_input_addresses"]["events['time']"] == _data_address(strided["time"])


def _recording(monkeypatch, name: str) -> dict:
    """Replace ``_hypodd.<name>`` by a wrapper that records the data
    addresses (as Rust reads them) of its model arrays, then calls it."""
    seen = {}
    real = getattr(_hypodd, name)

    def wrapper(*args, **kwargs):
        if name == "relocate":
            top, vp, vs = args[2:5]
        else:
            top, vp, vs = args[:3]
        seen.update(top=_data_address(top), vp=_data_address(vp), vs=_data_address(vs))
        return real(*args, **kwargs)

    monkeypatch.setattr(_hypodd, name, wrapper)
    return seen


def test_array_depths_are_below_sea_level(arrays):
    """The public arrays hold depths and elevations of sea level, whatever
    the model's top: a model moved up by 1000 m with the events and stations
    gives depths 1000 m shallower, in and out (before: depths below the
    model's top, so the same depths relocated alike in both models)."""
    inputs, _, _ = arrays
    model = exact_dataset().model
    up = layered_model(model["depth"] - 1000.0, model["vp"], model["vs"])
    assert float(up["depth"][0]) == -1000.0
    events = {**inputs.events, "depth": inputs.events["depth"] - 1000.0}
    stations = {**inputs.stations, "elevation": inputs.stations["elevation"] + 1000.0}
    kw = dict(catalog_dt=catalog_dt(arrays), min_obs_ct=4, solver="svd")
    a = hypodd.relocate_arrays(inputs.events, inputs.stations, model, **kw)
    b = hypodd.relocate_arrays(events, stations, up, **kw)
    assert (a["events"]["status"] == 0).all()
    np.testing.assert_allclose(
        b["events"]["depth"], a["events"]["depth"] - 1000.0, rtol=0, atol=1e-6
    )
    np.testing.assert_allclose(
        b["clusters"]["depth"], a["clusters"]["depth"] - 1000.0, rtol=0, atol=1e-6
    )
    for name in ("latitude", "longitude"):
        np.testing.assert_allclose(b["events"][name], a["events"][name], atol=1e-9)
    # The given arrays are not changed, and the results stay Rust's.
    assert events["depth"][0] == inputs.events["depth"][0] - 1000.0
    assert_moved(b["events"])


def test_model_arrays_reach_rust_without_a_copy(arrays, monkeypatch):
    """The vp and vs buffers of the checked model (and, for travel_times, its
    depth) are the arrays Rust reads; relocate's layer tops below the datum
    are a new array."""
    inputs, _, _ = arrays
    model = layered_model(
        np.array([0.0, 4000.0, 15000.0]),
        np.array([5000.0, 6000.0, 6600.0]),
        np.array([2900.0, 3500.0, 3800.0]),
    )
    from seis.locate.hypodd import _catalog, core

    for module in (core, _catalog):
        monkeypatch.setattr(module, "check_layered_model", lambda model: model)
    own = {k: _data_address(model[k].to_numpy()) for k in ("depth", "vp", "vs")}
    seen = _recording(monkeypatch, "travel_times")
    hypodd.travel_times(model, "P", 0.0, 0.0, 5000.0, 10000.0, 0.0, 0.0)
    assert seen == {"top": own["depth"], "vp": own["vp"], "vs": own["vs"]}
    seen = _recording(monkeypatch, "relocate")
    out = hypodd.relocate_arrays(
        inputs.events,
        inputs.stations,
        model,
        catalog_dt=catalog_dt(arrays),
        min_obs_ct=4,
    )
    assert (out["events"]["status"] == 0).all()
    assert seen["vp"] == own["vp"] and seen["vs"] == own["vs"]
    assert seen["top"] != own["depth"]


def test_input_validation(arrays):
    inputs, picks, _ = arrays
    ev, st_ = inputs.events, inputs.stations

    def raises(match, **kw):
        args = dict(events=ev, stations=st_, picks=picks)
        args.update(kw)
        with pytest.raises(ValueError, match=match):
            _hypodd.ph2dt(args["events"], args["stations"], args["picks"])

    raises(
        "needs the column 'time'", events={k: v for k, v in ev.items() if k != "time"}
    )
    raises("int64", events={**ev, "id": ev["id"].astype(np.int32)})
    raises("float64", stations={**st_, "latitude": st_["latitude"].astype(np.float32)})
    rec = np.zeros(len(ev["time"]), dtype=[("a", "i1"), ("t", "f8")])
    raises("ascontiguousarray", events={**ev, "time": rec["t"]})
    raises("time", events={**ev, "time": ev["time"][:-1]})
    raises(
        r"picks.event\[0\]: must be at least 0 and below",
        picks={**picks, "event": picks["event"] + 1000},
    )
    with pytest.raises(ValueError, match="must not be negative"):
        _hypodd.ph2dt(ev, st_, picks, max_neighbors=-1)
    with pytest.raises(ValueError, match="must not be NaN"):
        _hypodd.ph2dt(ev, st_, picks, max_separation=np.nan)
    top, vp, vs = (np.array(v, dtype=float) for v in ([0.0], [5.0], [3.0]))
    ct = catalog_dt(arrays)
    reloc = _hypodd.relocate
    with pytest.raises(ValueError, match="catalog_dt, cross_dt or both"):
        reloc(ev, st_, top, vp, vs)
    for kw, match in (
        (dict(phases="Q"), "phases"),
        (dict(start="x"), "start"),
        (dict(solver="x"), "solver"),
        (dict(min_obs_ct=-1), "negative"),
        (dict(iterations=np.ones((1, 9))), r"\(n, 10\)"),
        (dict(iterations=np.ones((0, 10))), r"\(n, 10\)"),
        (dict(iterations=np.full((1, 10), 0.5)), "whole number"),
        (dict(iterations=np.full((2, 10), 6e4)), "at most"),
        (dict(iterations=np.zeros((1, 10))), "at least one iteration"),
        (dict(max_centroid_distance=np.nan), "must not be NaN"),
    ):
        with pytest.raises(ValueError, match=match):
            reloc(ev, st_, top, vp, vs, catalog_dt=ct, **kw)
    with pytest.raises(ValueError, match="velocities"):
        reloc(ev, st_, top, vp, -vs, catalog_dt=ct)
    with pytest.raises(ValueError, match="increasing"):
        reloc(ev, st_, np.array([0.0, 0.0]), np.ones(2), np.ones(2), catalog_dt=ct)
    with pytest.raises(ValueError, match="needs the column"):
        reloc(ev, st_, top, vp, vs, cross_dt={"dt": np.zeros(1)})
    # check_params checks a model given first, as relocate does.
    _hypodd.check_params(data="cc", model=(top, vp, vs), phases="P")
    with pytest.raises(ValueError, match="velocities"):
        _hypodd.check_params(model=(top, vp, -vs), phases="Q")
    with pytest.raises(ValueError, match="phases"):
        _hypodd.check_params(model=(top, vp, vs), phases="Q")
    with pytest.raises(ValueError, match="source_x has 1 elements but phase has 2"):
        _hypodd.travel_times(
            top, vp, vs, np.zeros(2, dtype=np.int64), *[np.zeros(1)] * 6
        )
    with pytest.raises(ValueError, match="numpy array of float64, int64 or bool"):
        _data_address(np.zeros(2, dtype=np.float32))


def test_invalid_values_fail_single_events(arrays):
    inputs, picks, _ = arrays
    ev = {k: v.copy() for k, v in inputs.events.items()}
    ev["latitude"][3] = np.nan
    out = hypodd.ph2dt_differential_times_arrays(ev, inputs.stations, picks, **PH2DT)
    assert out["status"][3] == 2 and (np.delete(out["status"], 3) == 0).all()
    bad = {k: v.copy() for k, v in picks.items()}
    bad["time"][5] = np.inf
    out = hypodd.ph2dt_differential_times_arrays(
        inputs.events, inputs.stations, bad, **PH2DT
    )
    row = int(bad["event"][5])
    assert out["status"][row] == 3 and out["invalid_row"][row] == 5
    ct = catalog_dt(arrays)
    ct["travel_time_1"] = ct["travel_time_1"].copy()
    ct["travel_time_1"][0] = np.nan
    r = hypodd.relocate_arrays(
        inputs.events, inputs.stations, MODEL, catalog_dt=ct, min_obs_ct=4
    )
    status = r["events"]["status"]
    first = (int(ct["event_1"][0]), int(ct["event_2"][0]))
    assert status[first[0]] == 3 and status[first[1]] == 3
    assert r["events"]["invalid_row"][first[0]] == 0
    assert np.isnan(r["events"]["latitude"][first[0]])
    assert (np.delete(status, first) == 0).all()


def finite_or_nan(x):
    return st.one_of(x, st.just(np.nan), st.just(np.inf))


class Draws(shared.Draws):
    """:class:`shared.Draws` with non-finite reals."""

    def real_or_nonfinite(self, lo: float, hi: float) -> float:
        """A real in [lo, hi], NaN or inf."""
        if self.draw is not None:
            return self.draw(finite_or_nan(st.floats(lo, hi)))
        return self.choice([self.real(lo, hi), np.nan, np.inf])


@st.composite
def ph2dt_inputs(draw):
    return build_ph2dt_case(Draws(draw=draw))


def build_ph2dt_case(d: Draws):
    """Valid small inputs with occasional bad values or parameters."""
    n_ev = d.integer(0, 8)
    n_st = d.integer(0, 6)
    rng = np.random.default_rng(d.integer(0, 2**32 - 1))
    events = {
        "id": np.arange(1, n_ev + 1, dtype=np.int64),
        "time": rng.uniform(0, 1e9, n_ev),
        "latitude": 40 + rng.normal(0, 0.03, n_ev),
        "longitude": -120 + rng.normal(0, 0.03, n_ev),
        "depth": rng.uniform(0, 15000, n_ev),
    }
    stations = {
        "latitude": 40 + rng.normal(0, 0.3, n_st),
        "longitude": -120 + rng.normal(0, 0.3, n_st),
        "elevation": rng.uniform(0, 2000, n_st),
    }
    # Most event, station and phase combinations, with travel times of
    # about 6000 and 3500 m/s plus noise, in random order.
    ev, sta, ph = (
        a.ravel() for a in np.meshgrid(np.arange(n_ev), np.arange(n_st), [0, 1])
    )
    keep = rng.uniform(size=len(ev)) < d.real(0.0, 1.0)
    order = rng.permutation(int(keep.sum()))
    ev, sta, ph = ev[keep][order], sta[keep][order], ph[keep][order]
    dist = np.hypot(
        (events["latitude"][ev] - stations["latitude"][sta]) * 111000.0,
        (events["longitude"][ev] - stations["longitude"][sta]) * 85000.0,
    )
    picks = {
        "event": ev.astype(np.int64),
        "station": sta.astype(np.int64),
        "time": np.hypot(dist, events["depth"][ev]) / np.where(ph == 0, 6000.0, 3500.0)
        + rng.normal(0, 0.05, len(ev)),
        "weight": rng.uniform(-0.2, 1, len(ev)),
        "phase": ph.astype(np.int64),
    }
    n_pk = len(ev)
    perturb = d.choice(["none"] * 4 + ["value", "index", "phase", "param"])
    if perturb == "value" and n_ev:
        column = d.choice(["latitude", "depth", "time"])
        events[column][0] = d.real_or_nonfinite(-1e300, 1e300)
    elif perturb == "index" and n_pk:
        picks["event"][0] = d.integer(-5, 20)
    elif perturb == "phase" and n_pk:
        picks["phase"][0] = d.integer(-2, 3)
    params = dict(
        min_links=d.integer(0, 4),
        min_observations=d.integer(0, 6),
        max_observations=d.integer(0, 10),
    )
    if perturb == "param":
        params["max_separation"] = d.real_or_nonfinite(-10000, 1e9)
    return events, stations, picks, params


def ph2dt_and_relocate(case) -> str:
    """Run ph2dt on a case and relocate with its output; the outcome. Only
    ValueError may be raised."""
    events, stations, picks, params = case
    try:
        out = hypodd.ph2dt_differential_times_arrays(events, stations, picks, **params)
    except ValueError:
        return "ph2dt error"
    assert len(out["status"]) == len(events["id"])
    dt = {k: v for k, v in out["dt"].items() if k not in ("pick_1", "pick_2")}
    try:
        r = hypodd.relocate_arrays(
            events,
            stations,
            MODEL,
            catalog_dt=dt,
            min_obs_ct=1,
            iterations=[[2, -9, -9, -9, -9, 1, 0.5, -9, -9, 5]],
        )
    except ValueError:
        return "relocate error"
    assert len(r["events"]["status"]) == len(events["id"])
    return "relocated" if (r["events"]["status"] == 0).any() else "relocate ok"


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(ph2dt_inputs())
def test_fuzz_ph2dt_and_relocate(case):
    ph2dt_and_relocate(case)


def test_fuzzing_reaches_the_success_paths():
    """The case builder, over a fixed sample of 150 cases (a seeded numpy
    generator, so the same in every run, install and test selection; not
    hypothesis's example sequence), mostly produces valid inputs, and some
    relocate events (``pytest -s`` prints the counts). Measured: 118 of
    150 pass ph2dt (32 errors), and 35 relocate events."""
    outcomes = Counter()
    rng = np.random.default_rng(SAMPLE_SEED)
    for _ in range(150):
        outcomes[ph2dt_and_relocate(build_ph2dt_case(Draws(rng=rng)))] += 1
    print(dict(outcomes))
    assert sum(outcomes.values()) == 150, outcomes
    assert 10 <= outcomes["ph2dt error"] <= 50, outcomes
    assert outcomes["relocated"] >= 20, outcomes


#: Ways :func:`relocate_inputs` breaks a valid table.
PERTURBATIONS = (
    "none",
    "empty",
    "nan time",
    "inf weight",
    "event index",
    "station index",
    "phase",
    "length",
    "nan event",
    "unknown otc",
    "parameter",
)


@st.composite
def relocate_inputs(draw):
    return build_relocate_case(Draws(draw=draw))


def build_relocate_case(d: Draws):
    """Arbitrary event, station and differential time tables for the
    relocate binding: valid ones with exact data for a few events, broken
    in one way (:data:`PERTURBATIONS`)."""
    perturb = d.choice(PERTURBATIONS)
    empty = d.choice(["events", "stations", "rows"])
    n_ev = 0 if perturb == "empty" and empty == "events" else d.integer(2, 7)
    n_st = 0 if perturb == "empty" and empty == "stations" else d.integer(1, 6)
    rng = np.random.default_rng(d.integer(0, 2**32 - 1))
    events = {
        "id": np.arange(1, n_ev + 1, dtype=np.int64),
        "time": rng.uniform(0, 1e9, n_ev),
        "latitude": 40 + rng.normal(0, 0.02, n_ev),
        "longitude": -120 + rng.normal(0, 0.02, n_ev),
        "depth": rng.uniform(2000, 12000, n_ev),
    }
    stations = {
        "latitude": 40 + rng.normal(0, 0.3, n_st),
        "longitude": -120 + rng.normal(0, 0.3, n_st),
        "elevation": rng.uniform(0, 2000, n_st),
    }
    n = 0 if perturb == "empty" and empty != "stations" else d.integer(1, 80)
    e1 = rng.integers(0, max(n_ev, 1), n)
    e2 = (e1 + rng.integers(1, max(n_ev, 2), n)) % max(n_ev, 1)
    table = {
        "event_1": e1.astype(np.int64),
        "event_2": e2.astype(np.int64),
        "station": rng.integers(0, max(n_st, 1), n).astype(np.int64),
        "phase": rng.integers(0, 2, n).astype(np.int64),
        "weight": rng.uniform(0.1, 1, n),
    }
    tt = rng.uniform(1, 10, n)
    kind = d.choice(["ct", "cc", "both"])
    ct = {**table, "travel_time_1": tt, "travel_time_2": tt - rng.normal(0, 0.1, n)}
    cc = {**table, "dt": rng.normal(0, 0.1, n), "origin_time_correction": np.zeros(n)}
    target = ct if kind != "cc" else cc
    params = {}
    if perturb == "nan time":
        key = "travel_time_1" if target is ct else "dt"
        target[key][0] = d.choice([np.nan, np.inf, -np.inf])
    elif perturb == "inf weight":
        target["weight"][0] = d.choice([np.nan, np.inf])
    elif perturb == "event index":
        target["event_1"][0] = d.choice([-1, n_ev, 2**40])
    elif perturb == "station index":
        target["station"][0] = d.choice([-3, n_st])
    elif perturb == "phase":
        target["phase"][0] = d.integer(2, 5)
    elif perturb == "length":
        target["weight"] = np.append(target["weight"], 1.0)
    elif perturb == "nan event":
        events["latitude"][0] = d.choice([np.nan, 200.0])
    elif perturb == "unknown otc":
        cc["origin_time_correction"][0] = np.nan
    elif perturb == "parameter":
        params = d.choice(
            [
                dict(max_centroid_distance=np.nan),
                dict(min_obs_ct=-1),
                dict(phases="X"),
                dict(iterations=np.full((1, 10), 1.5)),
            ]
        )
    data = {
        "catalog_dt": ct if kind != "cc" else None,
        "cross_dt": cc if kind != "ct" else None,
    }
    return events, stations, data, params, perturb


def relocate_outcome(case) -> str:
    """Relocate a case; the outcome. Only ValueError may be raised."""
    events, stations, data, params, perturb = case
    top, vp, vs = model_columns(MODEL)
    kw = dict(
        min_obs_ct=1,
        min_obs_cc=1,
        iterations=np.array([[2, 1, 0.5, -9, -9, 1, 0.5, -9, -9, 5]], dtype=float),
    )
    try:
        r = _hypodd.relocate(events, stations, top, vp, vs, **data, **(kw | params))
    except ValueError:
        return f"{perturb}: error"
    assert len(r["events"]["status"]) == len(events["id"])
    assert np.isin(r["events"]["status"], list(hypodd.STATUS)).all()
    ok = r["events"]["status"] == 0
    assert np.isfinite(r["events"]["latitude"][ok]).all()
    return f"{perturb}: relocated" if ok.any() else f"{perturb}: ok"


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(relocate_inputs())
def test_fuzz_relocate(case):
    relocate_outcome(case)


def test_relocate_fuzzing_reaches_validation_and_success():
    """Over a fixed sample of 300 cases (seeded as above): every
    perturbation is reached, the invalid indices, phase codes, lengths and
    parameters are errors, the bad values fail only their events, and
    clean tables relocate (``pytest -s`` prints the counts). Measured:
    25 to 32 errors per invalid kind and no success; 25 to 28 successes
    per bad-value kind and no error; 31 of 32 clean tables relocate (one
    runs without relocating); of 21 empty cases 18 run and 3 (no
    stations) are errors."""
    outcomes = Counter()
    rng = np.random.default_rng(SAMPLE_SEED)
    for _ in range(300):
        outcomes[relocate_outcome(build_relocate_case(Draws(rng=rng)))] += 1
    print(dict(sorted(outcomes.items())))
    assert sum(outcomes.values()) == 300, outcomes
    for p in ("event index", "station index", "phase", "length", "parameter"):
        assert outcomes[f"{p}: error"] >= 15, (p, outcomes)
        assert outcomes[f"{p}: relocated"] + outcomes[f"{p}: ok"] == 0, (p, outcomes)
    for p in ("nan time", "inf weight", "nan event", "unknown otc"):
        assert outcomes[f"{p}: error"] == 0, (p, outcomes)
        assert outcomes[f"{p}: relocated"] + outcomes[f"{p}: ok"] >= 15, (p, outcomes)
    clean = outcomes["none: relocated"] + outcomes["none: ok"]
    assert clean >= 20 and outcomes["none: error"] == 0, outcomes
    assert outcomes["none: relocated"] >= 0.8 * clean, outcomes
    # Empty events or rows run; no stations leave the station rows invalid.
    assert outcomes["empty: ok"] >= 10 and outcomes["empty: error"] >= 1, outcomes


def test_broadcast_tables_are_bounded():
    """Tables made with ``np.broadcast_to`` describe 2**32 rows in a few
    bytes; their length is checked before anything is allocated."""
    n = 2**32
    f = np.broadcast_to(np.zeros(1), n)
    i = np.broadcast_to(np.zeros(1, dtype=np.int64), n)
    big_events = {"id": i, "time": f, "latitude": f, "longitude": f, "depth": f}
    events = {k: np.zeros(1, dtype=v.dtype) for k, v in big_events.items()}
    stations = {k: np.zeros(1) for k in ("latitude", "longitude", "elevation")}
    big_stations = {k: f for k in stations}
    no_picks = {
        k: np.zeros(0, dtype=t)
        for k, t in (
            ("event", np.int64),
            ("station", np.int64),
            ("time", float),
            ("weight", float),
            ("phase", np.int64),
        )
    }
    big_picks = {k: (i if v.dtype == np.int64 else f) for k, v in no_picks.items()}
    # (the crate's check, or the binding's before the event lengths are
    # copied to km)
    limit = "must be at most"
    for args in (
        (big_events, stations, no_picks),
        (events, big_stations, no_picks),
        (events, stations, big_picks),
    ):
        with pytest.raises(ValueError, match=limit):
            _hypodd.ph2dt(*args)
    top, vp, vs = model_columns(MODEL)
    ct = {
        k: i if k in ("event_1", "event_2", "station", "phase") else f
        for k in ("event_1", "event_2", "station", "phase", "travel_time_1")
    } | {"travel_time_2": f, "weight": f}
    cc = {k: v for k, v in ct.items() if not k.startswith("travel")} | {"dt": f}
    for evs, data in (
        (big_events, {"cross_dt": {k: v[:0] for k, v in cc.items()}}),
        (events, {"catalog_dt": ct}),
        (events, {"cross_dt": cc}),
    ):
        with pytest.raises(ValueError, match=limit):
            _hypodd.relocate(evs, stations, top, vp, vs, **data)
    with pytest.raises(ValueError, match="length of event_ids: must be at most"):
        _hypodd.relocate(events, stations, top, vp, vs, cross_dt=cc, event_ids=i)
    # Also through relocate_arrays with a model top off sea level, whose
    # depths and elevations it shifts (not before the limits are checked).
    up = layered_model(MODEL["depth"] - 1000.0, MODEL["vp"], MODEL["vs"])
    no_cc = {k: v[:0] for k, v in cc.items()}
    for evs, sts in ((big_events, stations), (events, big_stations)):
        with pytest.raises(ValueError, match=limit):
            hypodd.relocate_arrays(evs, sts, up, cross_dt=no_cc)
    # The binding limits travel_times only when every input is broadcast
    # (stored inputs bound its outputs).
    broadcast = "rows of broadcast inputs: must be at most .*, got 4294967296"
    with pytest.raises(ValueError, match=broadcast):
        _hypodd.travel_times(top, vp, vs, i, f, f, f, f, f, f)
    stored = np.linspace(0.0, 10.0, 7)
    r = hypodd.travel_times(MODEL, "P", 0.0, 0.0, 1.0, stored, 0.0, 0.0)
    assert len(r["time"]) == 7


def _window(n_values: int, width: int) -> np.ndarray:
    """Overlapping windows: (n_values - width + 1) x width values from
    n_values stored ones."""
    return np.lib.stride_tricks.sliding_window_view(np.zeros(n_values), width)


@pytest.mark.parametrize(
    ("name", "inputs"),
    [
        # 2**32 rays from one broadcast value (32 GiB per output).
        ("broadcast", lambda: (np.broadcast_to(np.zeros(1), 2**32), 0.0)),
        # The same of float32: no float64 copy before the check.
        ("float32", lambda: (np.broadcast_to(np.float32(0), 2**32), 0.0)),
        # One more ray than the limit, from one value.
        ("limit + 1", lambda: (np.broadcast_to(np.zeros(1), 2**25 + 1), 0.0)),
        # A grid of 2**13 sources by 2**13 receivers: 2**26 rays from 2**14
        # stored values, which flattening would copy into 7 x 512 MiB.
        (
            "grid",
            lambda: (np.zeros((2**13, 1)), np.linspace(1.0, 50.0, 2**13)[None, :]),
        ),
        # Two stored values broadcast over 2**25 + 1 rows.
        ("rows", lambda: (np.broadcast_to([0.0, 1.0], (2**25 + 1, 2)), 0.0)),
        # Overlapping windows: 2**26 values with strides, over 128 KiB.
        ("windows", lambda: (_window(2**14 - 1, 2**13), 0.0)),
        # The same reversed (negative strides).
        ("reversed windows", lambda: (_window(2**14 - 1, 2**13)[::-1, ::-1], 0.0)),
        # A 0-d input against a broadcast one.
        ("0-d", lambda: (np.float64(0.0), np.broadcast_to(np.zeros(1), 2**26))),
    ],
)
def test_broadcast_rays_are_bounded_before_any_copy(name, inputs):
    """More than ``LIMITS["max_broadcast_rays"]`` rays are a ValueError
    unless an input holds a value for every ray in memory of its own; it is raised from
    the inputs as given, before anything is converted, broadcast,
    flattened or allocated."""
    import tracemalloc

    source_x, receiver_x = inputs()
    tracemalloc.start()
    try:
        with pytest.raises(
            ValueError, match=r"more than LIMITS\['max_broadcast_rays'\]"
        ):
            hypodd.travel_times(MODEL, "P", source_x, 0.0, 5000.0, receiver_x, 0.0, 0.0)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 1 << 20, (name, peak)


@pytest.mark.parametrize(
    ("name", "source_x", "exempt"),
    [
        # Stored values, not contiguous: every other value of real storage.
        ("strided slice", lambda: np.linspace(0.0, 1.0, 4000)[::2], True),
        ("negative strides", lambda: np.linspace(0.0, 1.0, 4000)[::-2], True),
        ("float32 slice", lambda: np.zeros(4000, np.float32)[::2], True),
        # Values overlapping by half (a stride of half an item).
        (
            "overlapping",
            lambda: np.lib.stride_tricks.as_strided(
                np.zeros(1001), shape=(2000,), strides=(4,)
            ),
            False,
        ),
        ("2-d windows", lambda: _window(1009, 200), False),
        ("broadcast", lambda: np.broadcast_to(np.zeros(1), 2000), False),
        ("0-d", lambda: np.float64(0.0), False),
    ],
)
def test_the_ray_limit_counts_stored_memory(monkeypatch, name, source_x, exempt):
    """Which inputs lift the limit, with the limit lowered to 1,000 rays: an
    input holding a value for every ray in memory of its own (any strides,
    any dtype), but not broadcast or overlapping-window views."""
    from seis.locate.hypodd import core

    monkeypatch.setattr(core, "LIMITS", {**core.LIMITS, "max_broadcast_rays": 1000})
    x = source_x()
    receiver_x = 10000.0 if np.ndim(x) else np.broadcast_to(10000.0, 2000)
    args = (MODEL, "P", x, 0.0, 5000.0, receiver_x, 0.0, 0.0)
    if exempt:
        r = hypodd.travel_times(*args)
        assert len(r["time"]) == np.size(x) > 1000
    else:
        with pytest.raises(ValueError, match="no input holds a value for every"):
            hypodd.travel_times(*args)


def test_broadcast_grids_are_traced_flat():
    """A source grid against a receiver grid within the limit: one ray per
    pair, in C order of the broadcast shape, as the rays of flat inputs."""
    src = np.array([[1000.0], [2000.0], [3000.0]])
    rec = np.array([[10000.0, 20000.0]])
    r = hypodd.travel_times(MODEL, ["P", "S"], src, 0.0, 5000.0, rec, 0.0, 0.0)
    flat = hypodd.travel_times(
        MODEL,
        np.tile(["P", "S"], 3),
        np.repeat([1000.0, 2000.0, 3000.0], 2),
        0.0,
        5000.0,
        np.tile([10000.0, 20000.0], 3),
        0.0,
        0.0,
    )
    for key in r:
        np.testing.assert_array_equal(r[key], flat[key], err_msg=key)


@slow
def test_stored_inputs_are_not_limited():
    """An input holding one value per ray lifts the limit: 2**25 + 1 rays
    of one stored array and broadcast scalars (about 4 GiB of results)."""
    n = hypodd.LIMITS["max_broadcast_rays"] + 1
    receiver_x = np.linspace(1000.0, 50000.0, n)
    r = hypodd.travel_times(MODEL, "P", 0.0, 0.0, 5000.0, receiver_x, 0.0, 0.0)
    assert len(r["time"]) == n and np.isfinite(r["time"][[0, -1]]).all()
    del r
    top, vp, vs = model_columns(MODEL)
    b = np.broadcast_to(np.zeros(1), n)
    i = np.broadcast_to(np.zeros(1, dtype=np.int64), n)
    r = _hypodd.travel_times(top, vp, vs, i, b, b, b + 5000.0, receiver_x, b, b)
    assert len(r["time"]) == n


def test_text_columns_go_back_into_the_bindings():
    """The text columns the bindings return (pyarrow large_string) are
    taken back as station codes, as are lists, numpy str arrays and pandas
    Series; nulls and other types are a ValueError."""
    import pandas as pd

    text = "AAA 37.0 -122.0 120\nBBB 37.5 -122.25 0\n"
    s = _hypodd.parse_stations(text)
    assert s["code"].type == pa.large_string()
    written = _hypodd.format_stations(s["code"], s)
    for codes in (["AAA", "BBB"], np.array(["AAA", "BBB"]), pd.Series(["AAA", "BBB"])):
        assert _hypodd.format_stations(codes, s) == written
    again = _hypodd.parse_stations(written)
    assert again["code"].to_pylist() == ["AAA", "BBB"]
    phase = (
        "# 1985  1 24  2 19 58.71  37.8832 -122.2415    9.80 1.40  0.15  0.51  "
        "0.02      38542\nBBB 2.85 -0.00001 P\nAAA 3.43 0.5 S\n"
    )
    p = _hypodd.parse_phase(phase, s["code"])
    out = _hypodd.format_phase(p["events"], p["picks"], s["code"])
    q = _hypodd.parse_phase(out, again["code"])
    for key in p["picks"]:
        np.testing.assert_array_equal(q["picks"][key], p["picks"][key], err_msg=key)
    assert q["picks"]["weight"][0] == -0.00001
    with pytest.raises(ValueError, match=r"codes must not hold missing values"):
        _hypodd.format_stations(pa.array(["AAA", None]), s)
    with pytest.raises(ValueError, match=r"codes must not hold missing values"):
        _hypodd.format_stations(["AAA", None], s)
    with pytest.raises(ValueError, match="not a string type"):
        _hypodd.format_stations(pa.array([1, 2]), s)
    with pytest.raises(ValueError, match=r"Arrow string array .* or a sequence of str"):
        _hypodd.format_stations(5, s)


@settings(max_examples=100, deadline=None)
@given(
    st.lists(finite_or_nan(st.floats(-1e6, 1e6)), min_size=6, max_size=6),
    st.integers(-1, 2),
    st.lists(st.one_of(st.floats(-5, 50), st.just(np.nan)), min_size=1, max_size=4),
)
def test_fuzz_travel_times(coords, phase, tops):
    top = np.array(tops)
    try:
        r = _hypodd.travel_times(
            top,
            np.full(len(top), 6.0),
            np.full(len(top), 3.5),
            np.array([phase], dtype=np.int64),
            *[np.array([c]) for c in coords],
        )
    except ValueError:
        return
    assert np.isfinite(r["time"]).all() and (r["time"] >= 0).all()
    assert 0 <= r["takeoff"][0] <= 180


def test_travel_times_match_the_python_solver():
    """The Rust first arrivals (`seis_core::ray::layered`, shared with the
    Green's functions) against the independent solver of
    `seis.core.traveltime`, over random models, low-velocity layers included,
    with receivers at the top."""
    rng = np.random.default_rng(11)
    refracted = 0
    for _ in range(60):
        n = int(rng.integers(1, 7))
        top = np.concatenate([[0.0], np.cumsum(rng.uniform(200.0, 9000.0, n - 1))])
        vp = rng.uniform(2000.0, 8500.0, n)
        model = layered_model(top, vp, vp / rng.uniform(1.6, 2.2, n))
        depth = rng.uniform(1.0, top[-1] + 10000.0, 12)
        distance = rng.uniform(0.0, 250000.0, 12) * rng.random(12)
        for wave in ("P", "S"):
            ray = hypodd.travel_times(
                model, wave, 0.0, 0.0, depth, distance, 0.0, np.zeros(12)
            )
            refracted += ray["refracted"].sum()
            for k in range(12):
                time, takeoff = first_arrival(model, depth[k], distance[k], wave)
                assert ray["time"][k] == pytest.approx(time, rel=1e-9)
                assert ray["takeoff"][k] == pytest.approx(takeoff, abs=1e-4)
    assert refracted > 100


@pytest.mark.parametrize("ends", [(2000.0, 2000.0), (2000.0, 1000.0), (1000.0, 2000.0)])
def test_travel_times_under_a_fast_lid(ends):
    """A lid of 8 km/s hides no head wave along the 6 km/s layer from rays
    that do not cross it, also from an end on its bottom (1 km)."""
    model = layered_model(
        [0.0, 1000.0, 4000.0], [8000.0, 3000.0, 6000.0], [4500.0, 1700.0, 3500.0]
    )
    source, receiver = ends
    ray = hypodd.travel_times(model, "P", 0.0, 0.0, source, 60000.0, 0.0, receiver)
    vertical = np.sqrt(1 / 3000.0**2 - 1 / 6000.0**2)
    time = 60000.0 / 6000.0 + (8000.0 - source - receiver) * vertical
    assert ray["refracted"].all()
    np.testing.assert_allclose(ray["time"], time, rtol=1e-12)
    np.testing.assert_allclose(ray["takeoff"], 30.0, atol=1e-9)
    np.testing.assert_allclose(ray["dtdx"], -1 / 6000.0, rtol=1e-12)
    np.testing.assert_allclose(ray["dtdz"], -vertical, rtol=1e-12)


SCRIPT = """
import pickle, sys
import numpy as np
from seis.locate.hypodd._catalog import catalog_picks, collect
from shared import make_synthetic
import seis.locate.hypodd as hypodd
d = make_synthetic(n_events=16, pick_noise=0.01, seed=5)
inputs = collect(d.catalog, d.inventory)
picks, _ = catalog_picks(inputs)
p = hypodd.ph2dt_differential_times_arrays(
    inputs.events, inputs.stations, picks, min_links=2, min_observations=4,
    max_pair_station_distance=200000.0)
ct = {k: v for k, v in p["dt"].items() if k not in ("pick_1", "pick_2")}
out = []
for solver in ("svd", "lsqr"):
    r = hypodd.relocate_arrays(inputs.events, inputs.stations, d.model, catalog_dt=ct,
                               min_obs_ct=4, solver=solver, lsqr_errors=True)
    out.append(r["events"])
out.append(p["dt"])
# Eight copies of the table: several of format_dt_ct's parallel groups of
# 4096 rows, written in order (as the copies one by one).
big = {k: np.tile(v, 8) for k, v in ct.items()}
one = hypodd.io._hypodd.format_dt_ct(ct, inputs.events["id"], inputs.codes)
text = hypodd.io._hypodd.format_dt_ct(big, inputs.events["id"], inputs.codes)
assert len(big["weight"]) > 3 * 4096 and text == one * 8
out.append({"dt.ct": np.array([text])})
sys.stdout.buffer.write(pickle.dumps(out))
"""


@pytest.fixture(scope="module")
def pool_inputs() -> dict:
    """Inputs of the pool checks: twelve events, their picks and differential
    times (made here, as seis makes them on its pool)."""
    d = examples.make_synthetic(n_events=12, pick_noise=0.01, seed=3)
    i = collect(d.catalog, d.inventory)
    p, _ = catalog_picks(i)
    links = {"min_links": 2, "min_observations": 4}
    dt = hypodd.ph2dt_differential_times_arrays(i.events, i.stations, p, **links)["dt"]
    return {
        "catalog": d.catalog,
        "inventory": channel_table(d.inventory),
        "model": d.model,
        "events": i.events,
        "stations": i.stations,
        "codes": i.codes,
        "picks": p,
        "ct": {k: v for k, v in dt.items() if k not in ("pick_1", "pick_2")},
    }


_POOL_SETUP = (
    "import warnings\nwarnings.simplefilter('ignore')\nimport seis.locate.hypodd as h\n"
)

#: One call of each binding entry point that runs rayon work.
POOL_CODE = {
    "ph2dt": _POOL_SETUP + "h.ph2dt_differential_times_arrays(events, stations, picks,"
    " min_links=2, min_observations=4)\n",
    "relocate_arrays": _POOL_SETUP
    + "h.relocate_arrays(events, stations, model, catalog_dt=ct,"
    " min_obs_ct=4, solver='lsqr')\n",
    "travel_times": "import numpy as np\n"
    "from seis.core.velocity import layered_model\n"
    "import seis.locate.hypodd as h\n"
    "m = layered_model([0.0, 5000.0], [5000.0, 8000.0], [3000.0, 4600.0])\n"
    "h.travel_times(m, 'P', 0.0, 0.0, 2000.0, np.linspace(0, 50000, 1000), 0.0, 0.0)\n",
    "format_dt_ct": _POOL_SETUP
    + "h.io._hypodd.format_dt_ct(ct, events['id'], codes)\n",
    # The catalog API: ph2dt and hypoDD.
    "relocate": _POOL_SETUP + "dt = h.ph2dt_differential_times(catalog, inventory,"
    " min_links=2, min_observations=4, max_pair_station_distance=200000.0)\n"
    "h.relocate(catalog, inventory, model, differential_times=dt,"
    " min_obs_ct=4, max_centroid_distance=200000.0, solver='lsqr')\n",
}


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
@pytest.mark.parametrize("entry", sorted(POOL_CODE))
def test_runs_on_the_seis_pool(entry, pool_inputs):
    """The rayon work of every parallel entry point runs on seis's pool,
    not rayon's global one."""
    assert_runs_on_seis_pool(POOL_CODE[entry], given=pool_inputs, threads=3)


def test_thread_count_does_not_change_results():
    tests = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    one, four = run_with_threads(SCRIPT, path=[tests])
    assert one[3]["dt.ct"][0] == four[3]["dt.ct"][0]
    assert (one[0]["status"] == 0).sum() == 16
    assert len(one[2]["weight"]) > 1000
