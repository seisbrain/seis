"""The ``seis._seis.growclust`` bindings: zero copy, validation, fuzzing
and thread-count determinism."""

from __future__ import annotations

import math
import os
import subprocess
import sys
from collections import Counter

import numpy as np
import pytest
from growclust_helpers import Draws, cluster_arrays, seeded_cases, small_tables
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import growclust as _gc
from seis._seis.common import _data_address
from shared import run_with_threads

from seis.core.proj import Projection
from seis.core.velocity import layer_nodes
from seis.examples import DEFAULT_MODEL
from seis.locate.growclust import TravelTimeTables, relocate_arrays
from seis.test import assert_runs_on_seis_pool

EVENT_COLUMNS = {
    "event_index",
    "latitude",
    "longitude",
    "depth",
    "time",
    "time_offset",
    "cluster",
    "cluster_size",
    "x",
    "y",
    "z",
    "n_pairs",
    "n_dt_p",
    "n_dt_s",
    "rms",
    "rms_p",
    "rms_s",
    "mad_h",
    "mad_z",
    "mad_t",
    "se_h",
    "se_z",
    "se_t",
}


@pytest.fixture(scope="module")
def tables():
    return small_tables()


@pytest.fixture(scope="module")
def data():
    return cluster_arrays()[0]


def positional(a):
    """Arguments of the raw binding, in order."""
    keys = [
        "time",
        "latitude",
        "longitude",
        "depth",
        "station_latitude",
        "station_longitude",
        "station_elevation",
        "event_1",
        "event_2",
        "station",
        "phase",
        "dt",
        "cc",
    ]
    return [a[k] for k in keys]


def run(a, tables, **kw):
    return _gc.relocate(*positional(a), tables=tables, **kw)


def test_inputs_are_not_copied(data, tables):
    for a in (np.arange(5.0), np.arange(5)):
        assert _data_address(a) == a.ctypes.data
    # Through the real entry points, which then relocate as usual: the
    # pointers Rust reads are the caller's arrays, also when strided.
    strided = {k: np.repeat(v, 2)[::2] for k, v in data.items()}
    plain = run(data, tables)
    for given_arrays in (data, strided):
        out = relocate_arrays(
            **given_arrays, tables=tables, _debug_input_addresses=True
        )
        seen = out["_input_addresses"]
        assert seen == {k: v.ctypes.data for k, v in given_arrays.items()}
        raw = run(given_arrays, tables, _debug_input_addresses=True)
        assert raw["_input_addresses"] == seen
        np.testing.assert_array_equal(out["events"]["depth"], plain["events"]["depth"])
    assert "_input_addresses" not in plain


def test_unrepresentable_layouts_are_rejected(data, tables):
    """A field of a structured array has strides that are not a multiple of
    the item size; Rust must not misread it."""
    rec = np.zeros(len(data["dt"]), dtype=[("a", "i1"), ("dt", "f8")])
    rec["dt"] = data["dt"]
    field = rec["dt"]
    assert field.strides[0] % 8 != 0
    with pytest.raises(ValueError, match="ascontiguousarray"):
        run(dict(data, dt=field), tables)
    unaligned = np.frombuffer(np.zeros(8 * len(data["time"]) + 1, np.uint8)[1:], "f8")
    assert not unaligned.flags.aligned
    with pytest.raises(ValueError, match="ascontiguousarray"):
        run(dict(data, time=unaligned), tables)
    np.testing.assert_array_equal(
        run(dict(data, dt=np.ascontiguousarray(field)), tables)["events"]["depth"],
        run(data, tables)["events"]["depth"],
    )


#: GrowClust3D's frame, in which ``tables`` select it.
TMERC = Projection.from_proj("tmerc", "WGS84", 35.0, -117.0, 0.0)


def colocated():
    """Two events at one place, and which of their rows are P."""
    a = dict(cluster_arrays(n_events=2)[0])
    for key in ("latitude", "longitude", "depth"):
        a[key] = np.full(2, a[key][0])
    return a, a["phase"] == 0


def test_mean_residuals_are_observed_less_predicted(tables):
    """Two events at one place (every predicted dt 0) that do not merge
    (``max_rms`` too small to accept them): the mean residuals are the mean
    observed dt, P 0.01 s and S -0.01 s (regression: they had the opposite
    sign), and 0 without data, not -0. GrowClust3D averages only the pairs
    within one cluster: none, so NaN."""
    a, p = colocated()
    early = np.arange(len(p)) % 4 < 2
    a["dt"] = np.where(p, np.where(early, 0.03, -0.01), np.where(early, -0.02, 0.0))
    out = relocate_arrays(**a, tables=tables, max_rms=1e-4)
    summary = out["summary"]
    assert summary["n_relocated"] == 0
    assert summary["mean_res_p"] == pytest.approx(0.01, abs=1e-12)
    assert summary["mean_res_s"] == pytest.approx(-0.01, abs=1e-12)
    rows = ("event_1", "event_2", "station", "phase", "dt", "cc")
    only_p = {k: v[p] if k in rows else v for k, v in a.items()}
    summary = relocate_arrays(**only_p, tables=tables, max_rms=1e-4)["summary"]
    assert summary["mean_res_s"] == 0.0
    assert math.copysign(1.0, summary["mean_res_s"]) == 1.0
    summary = relocate_arrays(**a, tables=tables, max_rms=1e-4, projection=TMERC)[
        "summary"
    ]
    assert math.isnan(summary["mean_res_p"]) and math.isnan(summary["mean_res_s"])


@pytest.mark.parametrize("projection", [None, TMERC], ids=["growclust", "3d"])
def test_mean_residuals_include_the_predictions(tables, projection):
    """The two events merge: every dt 0.03 s but the first P (0.04 s) and
    the first S (0.02 s) sets their origin times 0.03 s apart, so the
    predicted dt is 0.03 s and the mean residuals are P 0.001 s and S
    -0.001 s (the observed means less 0.03 s), in both algorithms."""
    a, p = colocated()
    dt = np.full(len(p), 0.03)
    dt[np.flatnonzero(p)[0]] = 0.04
    dt[np.flatnonzero(~p)[0]] = 0.02
    out = relocate_arrays(
        **dict(a, dt=dt), tables=tables, max_rms=0.1, projection=projection
    )
    summary = out["summary"]
    assert summary["n_relocated"] == 2
    np.testing.assert_allclose(out["events"]["time_offset"], [0.015, -0.015])
    assert summary["mean_res_p"] == pytest.approx(0.001, abs=1e-12)
    assert summary["mean_res_s"] == pytest.approx(-0.001, abs=1e-12)


def test_outputs_are_moved_not_copied(data, tables):
    out = run(data, tables, nboot=3)
    assert set(out["events"]) == EVENT_COLUMNS
    groups = ["events", "clusters", "merges", "bootstrap"]
    for group in groups:
        for key, arr in out[group].items():
            assert arr.flags.owndata is False, (group, key)
            assert arr.base is not None, (group, key)
    for key, arr in out["summary"].items():
        if isinstance(arr, np.ndarray):
            assert arr.flags.owndata is False and arr.base is not None, key
    assert out["bootstrap"]["latitude"].shape == (3, len(data["time"]))
    assert set(out["clusters"]) == {
        "size",
        "latitude",
        "longitude",
        "depth",
        "time_offset",
    }
    assert {"delta_latitude", "delta_longitude", "delta_depth"} <= set(out["merges"])
    assert out["bootstrap"]["cluster"].dtype == np.int64
    assert len(out["merges"]["event_1"]) == len(data["time"]) - 1


def test_tables_are_lent_read_only(tables):
    t = small_tables()
    for arr in (t.p, t.s, t.distance, t.depth, *t.fine_model):
        assert arr.flags.owndata is False
        assert arr.base is t
        assert not arr.flags.writeable
        with pytest.raises(ValueError):
            arr[0] = 1.0
    assert t.p.shape == (len(t.distance), len(t.depth)) == t.s.shape
    p = t.p
    del t
    assert np.all(p[1:, :] > 0)
    # The P table is consistent with a 5000 m/s top layer near the source
    # (within the earth-flattening correction).
    assert tables.p[1, 0] == pytest.approx(tables.distance[1] / 5000.0, rel=1e-4)
    # Axes in m: the grid of small_tables (2000 m and 1000 m steps).
    assert tables.distance[1] == 2000.0 and tables.depth[1] == 1000.0
    assert tables.grid["distance_spacing"] == 2000.0


def test_strided_inputs_match_contiguous(data, tables):
    strided = {k: np.repeat(v, 2)[::2] for k, v in data.items()}
    assert not strided["dt"].flags.c_contiguous
    a = run(data, tables, nboot=3, seed=4)
    b = run(strided, tables, nboot=3, seed=4)
    for group in ("events", "merges", "bootstrap"):
        for key in a[group]:
            np.testing.assert_array_equal(a[group][key], b[group][key], err_msg=key)


def test_model_and_tables_give_the_same_result(data, tables):
    depth, vp = layer_nodes(DEFAULT_MODEL, 60000.0, "P")
    _, vs = layer_nodes(DEFAULT_MODEL, 60000.0, "S")
    grid = dict(
        max_depth=30000.0,
        depth_spacing=1000.0,
        max_distance=60000.0,
        distance_spacing=2000.0,
    )
    a = run(data, tables, **grid)
    b = _gc.relocate(
        *positional(data), model_depth=depth, model_vp=vp, model_vs=vs, **grid
    )
    for key in a["events"]:
        np.testing.assert_array_equal(a["events"][key], b["events"][key], err_msg=key)


def test_config_parameters(data, tables):
    out = run(
        data,
        tables,
        rmsmax=0.5,
        rmin=0.5,
        delmax=100000.0,
        rpsavgmin=0.1,
        rmincut=0.1,
        ngoodmin=2,
        p_only=True,
        nbranch_min=2,
        distmax=5000.0,
        distmax2=3000.0,
        nclustshiftmin=10,
        hshiftmax=2000.0,
        vshiftmax=2000.0,
        rmedmax=0.1,
        boxwid=2000.0,
        n_iterations=8,
        norm=2,
        tdifmax=1.0,
        seed=7,
        samp_type=2,
        vzmodel_type=1,
        tdif_fmt=12,
        datum=100.0,
        vp_vs_ratio=1.75,
        min_ray_parameter=0.0,
        min_depth=0.0,
        max_depth=30000.0,
        depth_spacing=1000.0,
        min_distance=0.0,
        max_distance=60000.0,
        distance_spacing=2000.0,
        nboot=0,
    )
    assert out["summary"]["n_dt_s"] == 0
    assert out["datum"] == 100.0
    # The settings as resolved, in the units given (m).
    assert out["settings"]["datum"] == 100.0
    assert out["settings"]["delmax"] == 100000.0
    assert out["settings"]["boxwid"] == 2000.0
    assert out["bootstrap"] is None
    assert np.isnan(out["events"]["mad_h"]).all()
    stations = run(data, tables, datum="stations")
    assert stations["datum"] == 0.0
    # None (and "zero") give the Rust default.
    for default in (None, "zero"):
        same = run(data, tables, datum=default, rmsmax=None)
        assert same["datum"] == 0.0
        np.testing.assert_array_equal(
            same["events"]["depth"], stations["events"]["depth"]
        )


def test_sign_convention(data, tables):
    """dt = t1 - t2 by default; tdif_fmt=21 takes t2 - t1."""
    a = run(data, tables)
    flipped = dict(data, dt=-data["dt"])
    b = run(flipped, tables, tdif_fmt=21)
    for key in a["events"]:
        np.testing.assert_array_equal(a["events"][key], b["events"][key], err_msg=key)
    c = run(flipped, tables)
    assert not np.allclose(a["events"]["depth"], c["events"]["depth"])


BAD_PARAMS = [
    ({"rmsmax": "x"}, "rmsmax"),
    ({"nboot": -1}, "nboot"),
    ({"nboot": True}, "nboot"),
    ({"nboot": 1.5}, "nboot"),
    ({"p_only": "yes"}, "p_only"),
    ({"norm": 4}, "^norm: must be 1, 2 or 3, got 4$"),
    ({"samp_type": 0}, "^samp_type: must be 1 or 2, got 0$"),
    ({"vzmodel_type": 5}, "vzmodel_type"),
    ({"tdif_fmt": 11}, "^tdif_fmt: must be 12 or 21, got 11$"),
    ({"datum": "sea"}, "datum"),
    ({"datum": [1]}, "datum"),
    ({"datum": float("nan")}, "datum"),
    ({"n_iterations": 0}, "n_iterations"),
    ({"nboot": 10**9}, "nboot"),
    ({"bogus": 1}, "bogus"),
    ({"rms_nan": -1.0}, "rms_nan"),
    ({"rmin": float("nan")}, "rmin"),
    ({"maxlink": 3}, "maxlink"),
]


@pytest.mark.parametrize(("params", "match"), BAD_PARAMS)
def test_invalid_parameters(data, tables, params, match):
    with pytest.raises(ValueError, match=match):
        run(data, tables, **params)


def test_invalid_inputs(data, tables):
    def bad(match, **changes):
        with pytest.raises(ValueError, match=match):
            run(dict(data, **changes), tables)

    bad("length|len", dt=data["dt"][:-1])
    bad("length|len", latitude=data["latitude"][:-1])
    bad("length|len", station_elevation=data["station_elevation"][:-1])
    bad("event|index", event_1=data["event_1"] + 100)
    bad("event|index", event_2=-data["event_2"] - 1)
    bad("station|index", station=data["station"] + 100)
    bad("phase", phase=data["phase"] + 5)
    # 0 P and 1 S, as in every public array (2 was S before).
    bad(r"must be 0 \(P\) or 1 \(S\)", phase=np.full_like(data["phase"], 2))
    nan = data["latitude"].copy()
    nan[0] = np.nan
    bad("lat|finite|NaN", latitude=nan)
    with pytest.raises(ValueError, match="tables, or model"):
        _gc.relocate(*positional(data))
    with pytest.raises(ValueError, match="tables, or model"):
        _gc.relocate(*positional(data), tables=tables, model_depth=np.zeros(2))
    with pytest.raises(TypeError):
        _gc.relocate(*positional(data)[:-1], tables=tables)


def test_invalid_tables():
    depth, vp = layer_nodes(DEFAULT_MODEL, 60000.0, "P")
    _, vs = layer_nodes(DEFAULT_MODEL, 60000.0, "S")
    for kw in (
        dict(depth_spacing=0.0),
        dict(distance_spacing=-1000.0),
        dict(max_depth=1e15, depth_spacing=1e-3),
        dict(vp_vs_ratio=float("nan")),
    ):
        with pytest.raises(ValueError):
            TravelTimeTables(depth, vp, vs, **kw)
    with pytest.raises(ValueError):
        TravelTimeTables(depth[:-1], vp, vs)
    with pytest.raises(ValueError):
        TravelTimeTables(np.array([]), np.array([]), np.array([]))
    with pytest.raises(ValueError):
        TravelTimeTables(depth, -vp, vs)
    with pytest.raises(ValueError):
        TravelTimeTables(depth[::-1].copy(), vp, vs)


def test_lower_level_function_converts_types(data, tables):
    as_lists = {k: v.tolist() for k, v in data.items()}
    a = relocate_arrays(**as_lists, tables=tables)
    b = relocate_arrays(**data, tables=tables)
    np.testing.assert_array_equal(a["events"]["latitude"], b["events"]["latitude"])


def test_empty_inputs(tables):
    e = np.zeros(0)
    i = np.zeros(0, np.int64)
    out = _gc.relocate(e, e, e, e, e, e, e, i, i, i, i, e, e, tables=tables)
    assert len(out["events"]["latitude"]) == 0
    assert out["summary"]["n_events"] == 0
    one = np.ones(1)
    out = _gc.relocate(one, one, one, one * 5, e, e, e, i, i, i, i, e, e, tables=tables)
    assert out["events"]["cluster_size"].tolist() == [1]
    assert np.isnan(out["events"]["rms"][0])


#: The aspect a fuzz case breaks (None: none).
PERTURBATIONS = [
    None,
    None,
    None,
    None,
    None,
    "nan",
    "inf",
    "length",
    "event index",
    "station index",
    "phase",
    "latitude",
    "empty",
    "param",
]


def build_relocation(d: Draws):
    """Valid inputs (events near 35 N 117 W, stations within 30000 m, small
    differential times) and parameters, then at most one aspect broken
    (an input, or one parameter set to any float or an invalid code).
    Returns ``(kw, params)``."""
    nq = d.integer(1, 6)
    ns = d.integer(1, 4)
    nd = d.integer(0, 40)
    kw = dict(
        time=d.reals(nq, 0.0, 1e9),
        latitude=35.0 + d.reals(nq, -0.02, 0.02),
        longitude=-117.0 + d.reals(nq, -0.02, 0.02),
        depth=d.reals(nq, 0.0, 20000.0),
        station_latitude=35.0 + d.reals(ns, -0.2, 0.2),
        station_longitude=-117.0 + d.reals(ns, -0.2, 0.2),
        station_elevation=d.reals(ns, 0.0, 2000.0),
        event_1=d.integers(nd, 0, nq - 1),
        event_2=d.integers(nd, 0, nq - 1),
        station=d.integers(nd, 0, ns - 1),
        phase=d.integers(nd, 0, 1),
        dt=d.reals(nd, -1.0, 1.0),
        cc=d.reals(nd, 0.0, 1.0),
    )
    what = d.choice(PERTURBATIONS)
    key = d.choice(sorted(kw))
    if what in ("nan", "inf") and kw[key].dtype == np.float64 and len(kw[key]):
        kw[key] = kw[key].copy()
        kw[key][d.integer(0, len(kw[key]) - 1)] = np.nan if what == "nan" else -np.inf
    elif what == "length":
        a = kw[key]
        kw[key] = a[:-1] if len(a) else np.zeros(1, a.dtype)
    elif what == "event index" and nd:
        kw["event_1"] = kw["event_1"] + d.choice([-nq - 1, nq, 2**62])
    elif what == "station index" and nd:
        kw["station"] = kw["station"] + d.choice([-ns - 1, ns])
    elif what == "phase" and nd:
        kw["phase"] = kw["phase"] + d.choice([2, -1, 5])
    elif what == "latitude":
        kw["latitude"] = kw["latitude"] + d.choice([60.0, -200.0])
    elif what == "empty":
        kw = {k: v[:0] for k, v in kw.items()}
    params = d.options(
        {
            "nboot": lambda d: d.integer(0, 4),
            "rmin": lambda d: d.real(-1, 2),
            "boxwid": lambda d: d.real(100.0, 5000.0),
            "datum": lambda d: d.choice([None, "stations", d.real(-1000.0, 1000.0)]),
            "norm": lambda d: d.integer(1, 3),
            "tdifmax": lambda d: d.real(1.0, 30.0),
        }
    )
    if what == "param":
        name = d.choice(["boxwid", "tdifmax", "norm", "nboot", "datum"])
        params[name] = {
            "norm": lambda: d.choice([0, 4]),
            "nboot": lambda: d.choice([-1, 10**9]),
            "datum": lambda: d.choice(["sea", d.any_real()]),
        }.get(name, d.any_real)()
    return kw, params


@st.composite
def relocation_cases(draw):
    return build_relocation(Draws(draw=draw))


FUZZ = settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])


def relocate_outcome(kw, params) -> str:
    """Run one fuzz case: "ok" or "error" (ValueError); anything else
    fails."""
    try:
        out = _gc.relocate(*positional(kw), tables=small_tables(), **params)
    except ValueError:
        return "error"
    n = len(kw["time"])
    assert len(out["events"]["latitude"]) == n
    assert out["summary"]["n_events"] == n
    assert np.isfinite(out["events"]["latitude"]).all()
    return "ok"


@settings(FUZZ, max_examples=200)
@given(relocation_cases())
def test_fuzz_relocate(case):
    """Unseeded: a ValueError or a result, never a crash."""
    relocate_outcome(*case)


#: The aspect a tables case breaks (None: none).
TABLE_PERTURBATIONS = [None, None, None, None, "model", "values", "param"]


def build_tables(d: Draws):
    """A valid layered model (depths from 0, Vs below Vp or 0 for
    Vp/vp_vs_ratio) and table parameters, then at most one aspect broken
    (arbitrary model arrays, one model value, or one parameter set to any
    float). Returns ``(model, params)``."""
    n = d.integer(1, 6)
    depth = np.cumsum(np.r_[0.0, d.reals(n - 1, 500.0, 10000.0)])
    vp = d.reals(n, 3000.0, 8000.0)
    vs = (
        vp
        / d.choice([1.6, 1.732, 2.0])
        * np.array([d.choice([0.0, 1.0]) for _ in range(n)], dtype=np.float64)
    )
    model = (depth, vp, vs)
    params = d.options(
        {
            "depth_spacing": lambda d: d.real(500.0, 5000.0),
            "distance_spacing": lambda d: d.real(1000.0, 10000.0),
            "max_depth": lambda d: d.real(10000.0, 100000.0),
            "max_distance": lambda d: d.real(20000.0, 200000.0),
            "min_ray_parameter": lambda d: d.real(0.0, 0.2e-3),
            "vp_vs_ratio": lambda d: d.real(1.5, 2.0),
            "vzmodel_type": lambda d: d.choice([1, 3]),
        }
    )
    what = d.choice(TABLE_PERTURBATIONS)
    if what == "model":
        model = tuple(d.any_reals(d.integer(0, 6)) for _ in range(3))
    elif what == "values":
        k = d.integer(0, 2)
        values = model[k].copy()
        values[d.integer(0, n - 1)] = d.any_real()
        model = (*model[:k], values, *model[k + 1 :])
    elif what == "param":
        name = d.choice(
            [
                "depth_spacing",
                "distance_spacing",
                "max_depth",
                "max_distance",
                "min_ray_parameter",
                "vp_vs_ratio",
            ]
        )
        params[name] = d.any_real()
        if d.boolean():
            params["vzmodel_type"] = d.choice([0, 2, 4])
    return model, params


@st.composite
def table_cases(draw):
    return build_tables(Draws(draw=draw))


def tables_outcome(model, params) -> str:
    depth, vp, vs = model
    params = {"depth_spacing": 2000.0, "distance_spacing": 5000.0, **params}
    try:
        t = TravelTimeTables(depth, vp, vs, **params)
    except ValueError:
        return "error"
    assert t.p.shape == t.s.shape
    return "ok"


@settings(FUZZ, max_examples=60)
@given(table_cases())
def test_fuzz_tables(case):
    """Unseeded: a ValueError or tables, never a crash."""
    tables_outcome(*case)


def test_fuzzing_reaches_the_success_path():
    """Cases drawn from a seeded numpy generator through the same builders
    as the hypothesis properties, so the counts do not depend on
    hypothesis's example sequence (which changes with the install and the
    modules imported before): enough succeed that the fuzzing exercises
    more than input checks. Measured: 102 of 200 relocations (51 %) and
    128 of 200 tables (64 %), the others being the perturbed cases;
    checked against 40 % (80) and 45 % (90)."""
    outcomes = Counter()
    for case in seeded_cases(build_relocation, 200):
        outcomes["relocate " + relocate_outcome(*case)] += 1
    for case in seeded_cases(build_tables, 200):
        outcomes["tables " + tables_outcome(*case)] += 1
    print(dict(outcomes))
    assert outcomes["relocate ok"] >= 80, dict(outcomes)
    assert outcomes["tables ok"] >= 90, dict(outcomes)


SCRIPT = """
import pickle, sys
from growclust_helpers import (
    cluster_arrays, heterogeneous_dataset, small_tables, with_arrays
)
from seis.locate.growclust import relocate, relocate_arrays
a, _ = cluster_arrays(n_events=12, seed=3)
out = []
for samp in (1, 2):
    r = relocate_arrays(
        **a, tables=small_tables(), n_bootstrap=6, samp_type=samp, seed=9
    )
    out.append((r["events"], r["merges"], r["bootstrap"]))
d = heterogeneous_dataset(n_events=8, n_stations=6)
_, r = with_arrays(
    relocate, d["catalog"], d["stations"], differential_times=d["dts"],
    grids=d["grids"],
    n_bootstrap=5, seed=4,
)
out.append((r["events"], r["merges"], r["bootstrap"]))
sys.stdout.buffer.write(pickle.dumps(out))
"""


def test_thread_count_does_not_change_results():
    """GrowClust (both resampling schemes) and GrowClust3D with 1 and 4
    threads: identical arrays."""
    # tests/growclust, and tests for shared.py (growclust_helpers)
    here = os.path.dirname(os.path.abspath(__file__))
    one, _ = run_with_threads(SCRIPT, path=[here, os.path.dirname(here)])
    # The bootstrap clustered something in most resamples.
    for run in one:
        assert (run[2]["cluster_size"] > 1).mean() > 0.5


#: Binding entry points, each with one input broadcast (stride 0) to far
#: more entries than any limit: each must fail with ValueError before
#: allocating anything sized by it (run under a 3 GB address-space limit).
BROADCAST_CASES = {
    "relocate events": "g.relocate(B, B, B, B, s, s, s, i, i, i, i, f, f, tables=T)",
    "relocate dts": "g.relocate(e, e, e, e, s, s, s, BI, BI, BI, BI, B, B, tables=T)",
    "relocate stations": "g.relocate(e, e, e, e, B, B, B, i, i, i, i, f, f, tables=T)",
    "relocate model": (
        "g.relocate(e, e, e, e, s, s, s, i, i, i, i, f, f, "
        "model_depth=B, model_vp=B6, model_vs=B3)"
    ),
    "tables model": "g.TravelTimeTables(B, B6, B3, max_depth=5000.0)",
    "relocate_3d p_grid": (
        "g.relocate_3d(e, e, e, e, s, s, s, i, i, i, i, f, f, projection=P, "
        "grids=[], p_grid=BM)"
    ),
    "relocate_3d s_grid": (
        "g.relocate_3d(e, e, e, e, s, s, s, i, i, i, i, f, f, projection=P, "
        "grids=[], s_grid=BM)"
    ),
    "relocate_3d events": (
        "g.relocate_3d(B, B, B, B, s, s, s, i, i, i, i, f, f, projection=P, tables=T)"
    ),
    "relocate_3d dts": (
        "g.relocate_3d(e, e, e, e, s, s, s, BI, BI, BI, BI, B, B, projection=P, "
        "tables=T)"
    ),
    "relocate_3d stations": (
        "g.relocate_3d(e, e, e, e, B, B, B, i, i, i, i, f, f, projection=P, tables=T)"
    ),
    "relocate_3d grid": (
        "g.relocate_3d(e, e, e, e, s, s, s, i, i, i, i, f, f, projection=P, "
        "grids=[(np.broadcast_to(np.float64(1), (100000, 100000, 1000)), "
        "'volume', (0, 0, 0), (1, 1, 1), 1.0)])"
    ),
}
BROADCAST_SETUP = """
import resource
resource.setrlimit(resource.RLIMIT_AS, (3 * 2**30, 3 * 2**30))
import numpy as np
from seis._seis import growclust as g
from seis.core.proj import Projection
N = 10**10
B = np.broadcast_to(np.float64(0.5), (N,))
BI = np.broadcast_to(np.int64(0), (N,))
BM = np.broadcast_to(np.int64(-1), (N,))
B6 = np.broadcast_to(np.float64(6), (N,))
B3 = np.broadcast_to(np.float64(3), (N,))
e = np.zeros(2); s = np.zeros(1); i = np.zeros(0, np.int64); f = np.zeros(0)
P = Projection.from_proj("tmerc", "WGS84", 0.0, 0.0)
T = g.TravelTimeTables(
    np.array([0., 1e4]), np.array([6e3, 6e3]), np.array([3.5e3, 3.5e3])
)
try:
    {call}
except ValueError as exc:
    print("ValueError", exc)
"""


@pytest.mark.skipif(sys.platform != "linux", reason="RLIMIT_AS is Linux-specific")
@pytest.mark.parametrize("case", sorted(BROADCAST_CASES))
def test_broadcast_inputs_are_bounded_before_allocation(case):
    code = BROADCAST_SETUP.format(call=BROADCAST_CASES[case])
    # With the default thread count: seis's pool caps itself under
    # RLIMIT_AS (each worker reserves a stack and a malloc arena), so no
    # thread or arena setting is needed (before: RAYON_NUM_THREADS=2 and
    # MALLOC_ARENA_MAX=2, without which the table build aborted on 16 cores).
    env = {
        k: v
        for k, v in os.environ.items()
        if k not in ("RAYON_NUM_THREADS", "MALLOC_ARENA_MAX")
    }
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=120,
        env=env,
    )
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.startswith("ValueError"), proc.stdout


#: A call of each binding entry point, and of each branch of one, that runs
#: parallel work (``relocate`` with tables and with a velocity model).
POOL_CALLS = {
    "TravelTimeTables": "small_tables()",
    "relocate": (
        "a, _ = cluster_arrays(n_events=10, seed=3)\n"
        "relocate_arrays(**a, tables=small_tables(), n_bootstrap=4)"
    ),
    "relocate model": (
        "from seis._seis import growclust as g\n"
        "from seis.core.velocity import layer_nodes\n"
        "from seis.examples import DEFAULT_MODEL\n"
        "a, _ = cluster_arrays(n_events=10, seed=3)\n"
        "depth, vp = layer_nodes(DEFAULT_MODEL, 60000.0, 'P')\n"
        "_, vs = layer_nodes(DEFAULT_MODEL, 60000.0, 'S')\n"
        "keys = ('time latitude longitude depth station_latitude station_longitude '\n"
        "        'station_elevation event_1 event_2 station phase dt cc').split()\n"
        "g.relocate(*(a[k] for k in keys), model_depth=depth, model_vp=vp, "
        "model_vs=vs, max_depth=30000.0, depth_spacing=1000.0, max_distance=60000.0, "
        "distance_spacing=2000.0, nboot=4)"
    ),
    "relocate_3d": (
        "d = heterogeneous_dataset(n_events=6, n_stations=5)\n"
        "relocate(d['catalog'], d['stations'], differential_times=d['dts'], "
        "grids=d['grids'], "
        "n_bootstrap=3)"
    ),
}


@pytest.mark.skipif(sys.platform != "linux", reason="thread census is Linux-only")
@pytest.mark.parametrize("entry", sorted(POOL_CALLS))
def test_parallel_work_runs_on_the_seis_pool(entry):
    here = os.path.dirname(os.path.abspath(__file__))
    # tests/growclust, and tests for shared.py (growclust_helpers)
    code = (
        f"import sys; sys.path[:0] = [{here!r}, {os.path.dirname(here)!r}]\n"
        "from growclust_helpers import cluster_arrays, heterogeneous_dataset, "
        "small_tables\n"
        "from seis.locate.growclust import relocate, relocate_arrays\n"
        + POOL_CALLS[entry]
    )
    assert_runs_on_seis_pool(code, threads=3)
