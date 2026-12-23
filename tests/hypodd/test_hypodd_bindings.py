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
from hypodd_helpers import codes_of, layers, pick_times, synthetic_arrays
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import hypodd as _hypodd
from seis._seis.common import _data_address
from shared import SAMPLE_SEED, run_with_threads

from seis import examples
from seis.core import channel_table, to_tables
from seis.core.velocity import layered_model
from seis.locate import hypodd
from seis.locate.hypodd import core
from seis.locate.hypodd._catalog import catalog_picks, collect
from seis.test import assert_runs_on_seis_pool

PH2DT = dict(min_obs=4, maxdist=200000.0)
MODEL = layered_model(
    [0.0, 4000.0, 15000.0], [5000.0, 6000.0, 6600.0], [2900.0, 3500.0, 3800.0]
)
LAYERS = layers(MODEL)
#: No cutoff in a schedule.
OFF = np.inf


@pytest.fixture
def arrays():
    return synthetic_arrays()


def catalog_dt(arrays):
    inputs, picks, _ = arrays
    return pick_times(inputs.events, inputs.stations, picks, **PH2DT)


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
    out = _hypodd.ph2dt(
        inputs.events, inputs.stations, picks, _debug_input_addresses=True, **PH2DT
    )
    seen = out.pop("_input_addresses")
    tables = {"events": inputs.events, "stations": inputs.stations, "picks": picks}
    n = 0
    for table, cols in tables.items():
        for key, a in cols.items():
            assert seen[f"{table}['{key}']"] == _data_address(a), (table, key)
            n += 1
    assert len(seen) == n == 13
    assert_moved(out)
    assert len(out["weight"]) > 1000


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
    out = _hypodd.relocate(
        inputs.events,
        inputs.stations,
        *LAYERS,
        catalog_dt=ct,
        cross_dt=cc,
        min_obs=4,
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
    assert len(seen) == n == 22
    for key in ("events", "clusters", "residuals", "iterations"):
        assert_moved(out[key])
    assert (out["events"]["status"] == 0).all()
    # Strided views are borrowed too.
    strided = {k: np.repeat(v, 2)[::2] for k, v in inputs.events.items()}
    out = _hypodd.relocate(
        strided,
        inputs.stations,
        *LAYERS,
        catalog_dt=ct,
        min_obs=4,
        _debug_input_addresses=True,
    )
    assert out["_input_addresses"]["events['time']"] == _data_address(strided["time"])


def test_model_arrays_reach_rust_without_a_copy(monkeypatch):
    """vp and vs are read where the checked model's table has them; the layer
    tops below the datum are a new array."""
    dataset = shared.make_synthetic(n_events=4, n_stations=8, seed=1)
    dt = hypodd.ph2dt_differential_times(dataset.catalog, dataset.inventory, min_obs=4)
    checked, seen = [], {}

    def check(*args):
        checked.append(core_check(*args))
        return checked[-1]

    def record(events, stations, top, vp, vs, **kw):
        seen.update(
            depth=_data_address(top), vp=_data_address(vp), vs=_data_address(vs)
        )
        return relocate(events, stations, top, vp, vs, **kw)

    core_check, relocate = core._checked_1d, _hypodd.relocate
    monkeypatch.setattr(core, "_checked_1d", check)
    monkeypatch.setattr(core._hypodd, "relocate", record)
    hypodd.relocate(
        dataset.catalog, dataset.inventory, dataset.model, differential_times=dt
    )
    (model,) = checked
    own = {k: _data_address(model[k].to_numpy()) for k in ("depth", "vp", "vs")}
    assert seen["vp"] == own["vp"] and seen["vs"] == own["vs"]
    assert seen["depth"] != own["depth"]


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
    with pytest.raises(ValueError, match="max_separation: must be above 0"):
        _hypodd.ph2dt(ev, st_, picks, max_separation=np.nan)
    top, vp, vs = (np.array(v, dtype=float) for v in ([0.0], [5.0], [3.0]))
    ct = catalog_dt(arrays)
    reloc = _hypodd.relocate
    with pytest.raises(ValueError, match="catalog_dt, cross_dt or both"):
        reloc(ev, st_, top, vp, vs)
    for kw, match in (
        (dict(start_from="x"), "start_from"),
        (dict(solver="x"), "solver"),
        (dict(min_obs=0), "min_obs: must be at least 1"),
        (dict(maxds=0.0), "maxds: must be above 0"),
        (dict(maxgap=-1.0), "maxgap: must be above 0"),
        (dict(schedule=np.ones((1, 9))), "10 columns"),
        (dict(schedule=np.ones((0, 10))), "10 columns"),
        (dict(schedule=np.full((1, 10), 0.5)), "whole number"),
        (dict(schedule=np.full((2, 10), 6e4)), "at most"),
        (dict(schedule=np.array([[0, 1, 1, OFF, OFF] * 2])), "at least one it"),
        (dict(maxds=np.nan), "maxds: must be above 0"),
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
    _hypodd.check_params(data="cc", model=(top, vp, vs))
    with pytest.raises(ValueError, match="velocities"):
        _hypodd.check_params(data="cc", model=(top, vp, -vs), solver="x")
    with pytest.raises(ValueError, match="solver"):
        _hypodd.check_params(data="cc", model=(top, vp, vs), solver="x")
    with pytest.raises(ValueError, match="numpy array of float64, int64 or bool"):
        _data_address(np.zeros(2, dtype=np.float32))


def test_invalid_values_fail_single_events(arrays):
    inputs, picks, _ = arrays
    ev = {k: v.copy() for k, v in inputs.events.items()}
    ev["latitude"][3] = np.nan
    dt = _hypodd.ph2dt(ev, inputs.stations, picks, **PH2DT)
    used = np.union1d(dt["event_1"], dt["event_2"])
    np.testing.assert_array_equal(used, np.delete(np.arange(len(ev["id"])), 3))
    bad = {k: v.copy() for k, v in picks.items()}
    bad["time"][5] = np.inf
    dt = _hypodd.ph2dt(inputs.events, inputs.stations, bad, **PH2DT)
    used = np.union1d(dt["event_1"], dt["event_2"])
    rest = np.delete(np.arange(len(ev["id"])), bad["event"][5])
    np.testing.assert_array_equal(used, rest)
    ct = catalog_dt(arrays)
    ct["travel_time_1"] = ct["travel_time_1"].copy()
    ct["travel_time_1"][0] = np.nan
    with pytest.raises(ValueError, match=r"catalog_dt.travel_time_1\[0\]: must be f"):
        _hypodd.relocate(
            inputs.events, inputs.stations, *LAYERS, catalog_dt=ct, min_obs=4
        )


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
        minlnk=d.integer(0, 4),
        min_obs=d.integer(1, 6),
        max_obs=d.integer(1, 10),
    )
    if perturb == "param":
        params["max_separation"] = d.real_or_nonfinite(-10000, 1e9)
    return events, stations, picks, params


def ph2dt_and_relocate(case) -> str:
    """Run ph2dt on a case and relocate with its output; the outcome. Only
    ValueError may be raised."""
    events, stations, picks, params = case
    try:
        dt = pick_times(events, stations, picks, **params)
    except ValueError:
        return "ph2dt error"
    try:
        r = _hypodd.relocate(
            events,
            stations,
            *LAYERS,
            catalog_dt=dt,
            min_obs=1,
            schedule=np.array([[2, -9, -9, OFF, OFF, 1, 0.5, OFF, OFF, 5]]),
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
                dict(maxds=np.nan),
                dict(min_obs=-1),
                dict(solver="X"),
                dict(schedule=np.full((1, 10), 1.5)),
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
    kw = dict(
        min_obs=1,
        schedule=np.array([[2, 1, 0.5, OFF, OFF, 1, 0.5, OFF, OFF, 5]]),
    )
    try:
        r = _hypodd.relocate(events, stations, *LAYERS, **data, **(kw | params))
    except ValueError:
        return f"{perturb}: error"
    assert len(r["events"]["status"]) == len(events["id"])
    assert np.isin(r["events"]["status"], list(_hypodd.EVENT_STATUS)).all()
    ok = r["events"]["status"] == 0
    assert np.isfinite(r["events"]["latitude"][ok]).all()
    return f"{perturb}: relocated" if ok.any() else f"{perturb}: ok"


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(relocate_inputs())
def test_fuzz_relocate(case):
    relocate_outcome(case)


def test_relocate_fuzzing_reaches_validation_and_success():
    """Over a fixed sample of 300 cases (seeded as above): every
    perturbation is reached, the invalid indices, phase codes, lengths,
    times, weights and parameters are errors, a bad event or an unknown
    correction costs only its own data, and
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
    for p in (
        *("event index", "station index", "phase", "length", "parameter"),
        *("nan time", "inf weight"),
    ):
        assert outcomes[f"{p}: error"] >= 15, (p, outcomes)
        assert outcomes[f"{p}: relocated"] + outcomes[f"{p}: ok"] == 0, (p, outcomes)
    for p in ("nan event", "unknown otc"):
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
            _hypodd.relocate(evs, stations, *LAYERS, **data)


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
    with pytest.raises(ValueError, match=r"codes: must not hold missing values"):
        _hypodd.format_stations(pa.array(["AAA", None]), s)
    with pytest.raises(ValueError, match=r"codes: must not hold missing values"):
        _hypodd.format_stations(["AAA", None], s)
    with pytest.raises(ValueError, match="not a string type"):
        _hypodd.format_stations(pa.array([1, 2]), s)
    with pytest.raises(ValueError, match=r"Arrow string array .* or a sequence of str"):
        _hypodd.format_stations(5, s)


SCRIPT = """
import pickle, sys
import numpy as np
from hypodd_helpers import codes_of, layers, pick_times
from shared import make_synthetic
from seis._seis import hypodd
from seis.core import to_tables
from seis.locate.hypodd._catalog import catalog_picks, collect
d = make_synthetic(n_events=16, pick_noise=0.01, seed=5)
inputs = collect(to_tables(d.catalog), d.inventory)
picks, _ = catalog_picks(inputs)
ct = pick_times(inputs.events, inputs.stations, picks, min_obs=4, maxdist=200000.0)
out = []
for solver in ("svd", "lsqr"):
    r = hypodd.relocate(inputs.events, inputs.stations, *layers(d.model),
                        catalog_dt=ct, min_obs=4, solver=solver)
    out.append(r["events"])
out.append(ct)
# Eight copies of the table: several of format_dt_ct's parallel groups of
# 4096 rows, written in order (as the copies one by one).
big = {k: np.tile(v, 8) for k, v in ct.items()}
codes = codes_of(inputs)
one = hypodd.format_dt_ct(ct, inputs.events["id"], codes)
text = hypodd.format_dt_ct(big, inputs.events["id"], codes)
assert len(big["weight"]) > 3 * 4096 and text == one * 8
out.append({"dt.ct": np.array([text])})
sys.stdout.buffer.write(pickle.dumps(out))
"""


@pytest.fixture(scope="module")
def pool_inputs() -> dict:
    """Inputs of the pool checks: twelve events, their picks and differential
    times (made here, as seis makes them on its pool)."""
    d = examples.make_synthetic(n_events=12, pick_noise=0.01, seed=3)
    i = collect(to_tables(d.catalog), d.inventory)
    p, _ = catalog_picks(i)
    return {
        "catalog": d.catalog,
        "inventory": channel_table(d.inventory),
        "model": d.model,
        "layers": layers(d.model),
        "events": i.events,
        "stations": i.stations,
        "codes": codes_of(i),
        "picks": p,
        "ct": pick_times(i.events, i.stations, p, min_obs=4),
    }


_POOL_SETUP = (
    "import warnings\nwarnings.simplefilter('ignore')\n"
    "import seis.locate.hypodd as h\nfrom seis._seis import hypodd as b\n"
)

#: One call of each function that runs rayon work.
POOL_CODE = {
    "ph2dt": _POOL_SETUP + "b.ph2dt(events, stations, picks, min_obs=4)\n",
    "relocate": _POOL_SETUP
    + "b.relocate(events, stations, *layers, catalog_dt=ct, min_obs=4, solver='lsqr')",
    "format_dt_ct": _POOL_SETUP + "b.format_dt_ct(ct, events['id'], codes)\n",
    # The catalog API: ph2dt and hypoDD.
    "catalogs": _POOL_SETUP + "dt = h.ph2dt_differential_times(catalog, inventory,"
    " min_obs=4, settings={'maxdist': 200000.0})\n"
    "h.relocate(catalog, inventory, model, differential_times=dt,"
    " min_obs=4, solver='lsqr', max_station_distance=200000.0)\n",
}


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
@pytest.mark.parametrize("entry", sorted(POOL_CODE))
def test_runs_on_the_seis_pool(entry, pool_inputs):
    """The rayon work of every parallel entry point runs on seis's pool,
    not rayon's global one."""
    assert_runs_on_seis_pool(POOL_CODE[entry], given=pool_inputs, threads=3)


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    one, four = run_with_threads(SCRIPT, path=[os.path.dirname(here), here])
    assert one[3]["dt.ct"][0] == four[3]["dt.ct"][0]
    assert (one[0]["status"] == 0).sum() == 16
    assert len(one[2]["weight"]) > 1000
