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
from growclust_helpers import MODEL, Draws, cluster_arrays, seeded_cases
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import growclust as _gc
from seis._seis.common import _data_address
from shared import run_with_threads

from seis.core.proj import Projection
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
def data():
    return cluster_arrays()[0]


def run(a, **kw):
    return _gc.relocate(**a, **{**MODEL, **kw})


def test_inputs_are_not_copied(data):
    for a in (np.arange(5.0), np.arange(5)):
        assert _data_address(a) == a.ctypes.data
    # Through the real entry point, which then relocates as usual: the
    # pointers Rust reads are the caller's arrays, also when strided.
    strided = {k: np.repeat(v, 2)[::2] for k, v in data.items()}
    plain = run(data)
    model = {k: v for k, v in MODEL.items() if k.startswith("model_")}
    for given_arrays in (data, strided):
        out = run(given_arrays, _debug_input_addresses=True)
        addresses = {k: v.ctypes.data for k, v in (given_arrays | model).items()}
        assert out["_input_addresses"] == addresses
        np.testing.assert_array_equal(out["events"]["depth"], plain["events"]["depth"])
    assert "_input_addresses" not in plain


def test_unrepresentable_layouts_are_rejected(data):
    """A field of a structured array has strides that are not a multiple of
    the item size; Rust must not misread it."""
    rec = np.zeros(len(data["dt"]), dtype=[("a", "i1"), ("dt", "f8")])
    rec["dt"] = data["dt"]
    field = rec["dt"]
    assert field.strides[0] % 8 != 0
    with pytest.raises(ValueError, match="ascontiguousarray"):
        run(dict(data, dt=field))
    unaligned = np.frombuffer(np.zeros(8 * len(data["time"]) + 1, np.uint8)[1:], "f8")
    assert not unaligned.flags.aligned
    with pytest.raises(ValueError, match="ascontiguousarray"):
        run(dict(data, time=unaligned))
    np.testing.assert_array_equal(
        run(dict(data, dt=np.ascontiguousarray(field)))["events"]["depth"],
        run(data)["events"]["depth"],
    )


def run_3d(a, **kw):
    """GrowClust3D with the times of ``MODEL``, as grids by distance."""
    distance, depth = np.arange(31) * 2000.0, np.arange(31) * 1000.0
    path = np.hypot(distance[:, None], depth)[None]
    axes = ("distance", (0.0, 0.0, 0.0), (1000.0, 2000.0, 1000.0))
    stations = np.zeros(len(a["station_latitude"]), np.int64)
    return _gc.relocate_3d(
        **a,
        projection=Projection.from_proj("tmerc", "WGS84", 35.0, -117.0, 0.0),
        grids=[(path / MODEL[v][0], *axes) for v in ("model_vp", "model_vs")],
        p_grid=stations,
        s_grid=stations + 1,
        **kw,
    )


def colocated():
    """Two events at one place, and which of their rows are P."""
    a = dict(cluster_arrays(n_events=2)[0])
    for key in ("latitude", "longitude", "depth"):
        a[key] = np.full(2, a[key][0])
    return a, a["phase"] == 0


def test_mean_residuals_are_observed_less_predicted():
    """Two events at one place (every predicted dt 0) that do not merge
    (``max_rms`` too small to accept them): the mean residuals are the mean
    observed dt, P 0.01 s and S -0.01 s (regression: they had the opposite
    sign), and 0 without data, not -0. GrowClust3D averages only the pairs
    within one cluster: none, so NaN."""
    a, p = colocated()
    early = np.arange(len(p)) % 4 < 2
    a["dt"] = np.where(p, np.where(early, 0.03, -0.01), np.where(early, -0.02, 0.0))
    out = run(a, max_rms=1e-4)
    summary = out["summary"]
    assert summary["n_relocated"] == 0
    assert summary["mean_res_p"] == pytest.approx(0.01, abs=1e-12)
    assert summary["mean_res_s"] == pytest.approx(-0.01, abs=1e-12)
    rows = ("event_1", "event_2", "station", "phase", "dt", "cc")
    only_p = {k: v[p] if k in rows else v for k, v in a.items()}
    summary = run(only_p, max_rms=1e-4)["summary"]
    assert summary["mean_res_s"] == 0.0
    assert math.copysign(1.0, summary["mean_res_s"]) == 1.0
    summary = run_3d(a, max_rms=1e-4)["summary"]
    assert math.isnan(summary["mean_res_p"]) and math.isnan(summary["mean_res_s"])


@pytest.mark.parametrize("run", [run, run_3d])
def test_mean_residuals_include_the_predictions(run):
    """The two events merge: every dt 0.03 s but the first P (0.04 s) and
    the first S (0.02 s) sets their origin times 0.03 s apart, so the
    predicted dt is 0.03 s and the mean residuals are P 0.001 s and S
    -0.001 s (the observed means less 0.03 s), in both algorithms."""
    a, p = colocated()
    dt = np.full(len(p), 0.03)
    dt[np.flatnonzero(p)[0]] = 0.04
    dt[np.flatnonzero(~p)[0]] = 0.02
    out = run(dict(a, dt=dt), max_rms=0.1)
    summary = out["summary"]
    assert summary["n_relocated"] == 2
    np.testing.assert_allclose(out["events"]["time_offset"], [0.015, -0.015])
    assert summary["mean_res_p"] == pytest.approx(0.001, abs=1e-12)
    assert summary["mean_res_s"] == pytest.approx(-0.001, abs=1e-12)


def test_outputs_are_moved_not_copied(data):
    out = run(data, n_bootstrap=3)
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


def test_strided_inputs_match_contiguous(data):
    strided = {k: np.repeat(v, 2)[::2] for k, v in data.items()}
    assert not strided["dt"].flags.c_contiguous
    a = run(data, n_bootstrap=3, seed=4)
    b = run(strided, n_bootstrap=3, seed=4)
    for group in ("events", "merges", "bootstrap"):
        for key in a[group]:
            np.testing.assert_array_equal(a[group][key], b[group][key], err_msg=key)


def test_config_parameters(data):
    given = dict(
        max_rms=0.5,
        min_good_cc=0.5,
        min_obs=2,
        n_bootstrap=0,
        seed=7,
        rpsavgmin=0.1,
        delmax=100000.0,
        distmax=5000.0,
        distmax2=3000.0,
        nclustshiftmin=10,
        hshiftmax=2000.0,
        vshiftmax=2000.0,
        rmedmax=0.1,
        boxwid=2000.0,
        nit=8,
        irelonorm=2,
        samp_type=2,
        vpvs_factor=1.75,
        rayparam_min=0.0,
        tt_dep0=0.0,
        tt_dep1=30000.0,
        tt_ddep=1000.0,
        tt_del0=0.0,
        tt_del1=60000.0,
        tt_ddel=2000.0,
    )
    out = run(data, datum=100.0, **given)
    # The settings as resolved, in the units given (m).
    assert out["settings"] == given
    assert out["datum"] == 100.0
    assert out["bootstrap"] is None
    assert np.isnan(out["events"]["mad_h"]).all()
    # None is the default.
    default, none = run(data), run(data, max_rms=None)
    np.testing.assert_array_equal(none["events"]["depth"], default["events"]["depth"])


BAD_PARAMS = [
    ({"max_rms": "x"}, "max_rms"),
    ({"n_bootstrap": -1}, "n_bootstrap"),
    ({"n_bootstrap": True}, "n_bootstrap"),
    ({"n_bootstrap": 1.5}, "n_bootstrap"),
    ({"n_bootstrap": 10**9}, "n_bootstrap"),
    ({"n_bootstrap": 2}, "^n_bootstrap: must be 0 or at least 3, got 2$"),
    ({"irelonorm": 4}, "^irelonorm: must be 1, 2 or 3, got 4$"),
    ({"samp_type": 0}, "^samp_type: must be 1 or 2, got 0$"),
    ({"nit": 0}, "nit"),
    ({"min_good_cc": float("nan")}, "min_good_cc"),
    ({"tt_ddep": 0.0}, "tt_ddep"),
    ({"tt_del1": 5000.0}, "extend tt_del1"),
    ({"tt_dep1": 3000.0}, "extend tt_dep1"),
    ({"datum": float("nan")}, "datum"),
    ({"bogus": 1}, "bogus: unknown parameter"),
    ({"maxlink": 3}, "maxlink: unknown parameter"),
]


@pytest.mark.parametrize(("params", "match"), BAD_PARAMS)
def test_invalid_parameters(data, params, match):
    with pytest.raises(ValueError, match=match):
        run(data, **params)


def test_invalid_inputs(data):
    def bad(match, **changes):
        with pytest.raises(ValueError, match=match):
            run(dict(data, **changes))

    bad("length|len", dt=data["dt"][:-1])
    bad("length|len", latitude=data["latitude"][:-1])
    bad("length|len", station_latitude=data["station_latitude"][:-1])
    bad("event|index", event_1=data["event_1"] + 100)
    bad("event|index", event_2=-data["event_2"] - 1)
    bad("station|index", station=data["station"] + 100)
    bad("phase", phase=data["phase"] + 5)
    # 0 P and 1 S, as in every public array (2 was S before).
    bad(r"must be 0 \(P\) or 1 \(S\)", phase=np.full_like(data["phase"], 2))
    nan = data["latitude"].copy()
    nan[0] = np.nan
    bad("lat|finite|NaN", latitude=nan)
    # (longer than the catalog's origin times shift; see tdifmax)
    big = data["dt"].copy()
    big[3] = -40.0
    bad(r"dt\[3\]: must be within tdifmax, 30 s: take it out, got -40", dt=big)


def test_invalid_models(data):
    depth, vp, vs = (MODEL[k] for k in ("model_depth", "model_vp", "model_vs"))
    none = np.array([])
    for kw in (
        dict(model_depth=depth[:-1]),
        dict(model_depth=none, model_vp=none, model_vs=none),
        dict(model_vp=-vp),
        dict(model_vs=vs * np.nan),
        dict(model_depth=depth[::-1].copy()),
        dict(tt_ddel=-1000.0),
        dict(tt_dep1=1e15, tt_ddep=1e-3),
        dict(vpvs_factor=float("nan")),
    ):
        with pytest.raises(ValueError):
            run(data, **kw)


def test_empty_inputs(data):
    empty = {k: v[:0] for k, v in data.items()}
    out = run(empty)
    assert len(out["events"]["latitude"]) == 0
    assert out["summary"]["n_events"] == 0
    one = {k: data[k][:1] for k in ("time", "latitude", "longitude", "depth")}
    out = run(empty | one)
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
            "n_bootstrap": lambda d: d.choice([0, 3, 4]),
            "min_good_cc": lambda d: d.real(-1, 1),
            "boxwid": lambda d: d.real(100.0, 5000.0),
            "datum": lambda d: d.real(-1000.0, 1000.0),
            "irelonorm": lambda d: d.integer(1, 3),
        }
    )
    if what == "param":
        name = d.choice(["boxwid", "irelonorm", "n_bootstrap", "datum"])
        params[name] = {
            "irelonorm": lambda: d.choice([0, 4]),
            "n_bootstrap": lambda: d.choice([-1, 10**9]),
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
        out = run(kw, **params)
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


#: The aspect a model case breaks (None: none).
MODEL_PERTURBATIONS = [None, None, None, None, "model", "values", "param"]


def build_model(d: Draws):
    """A valid layered model (depths from 0, Vs below Vp or 0 for
    Vp/vpvs_factor) and table parameters, then at most one aspect broken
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
            "tt_ddep": lambda d: d.real(500.0, 5000.0),
            "tt_ddel": lambda d: d.real(1000.0, 10000.0),
            "tt_dep1": lambda d: d.real(10000.0, 100000.0),
            "tt_del1": lambda d: d.real(20000.0, 200000.0),
            "rayparam_min": lambda d: d.real(0.0, 0.2e-3),
            "vpvs_factor": lambda d: d.real(1.5, 2.0),
        }
    )
    what = d.choice(MODEL_PERTURBATIONS)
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
                "tt_ddep",
                "tt_ddel",
                "tt_dep1",
                "tt_del1",
                "rayparam_min",
                "vpvs_factor",
            ]
        )
        params[name] = d.any_real()
    return model, params


@st.composite
def model_cases(draw):
    return build_model(Draws(draw=draw))


def model_outcome(model, params) -> str:
    """Tables of the model for one event 5000 m below one station."""
    depth, vp, vs = model
    one, none, index = np.zeros(1), np.zeros(0), np.zeros(0, np.int64)
    params = {"tt_ddep": 2000.0, "tt_ddel": 5000.0, **params}
    try:
        _gc.relocate(
            *(one, one, one, one + 5000.0, one, one),
            *(index, index, index, index, none, none),
            model_depth=depth,
            model_vp=vp,
            model_vs=vs,
            **params,
        )
    except ValueError:
        return "error"
    return "ok"


@settings(FUZZ, max_examples=60)
@given(model_cases())
def test_fuzz_models(case):
    """Unseeded: a ValueError or a result, never a crash."""
    model_outcome(*case)


def test_fuzzing_reaches_the_success_path():
    """Cases drawn from a seeded numpy generator through the same builders
    as the hypothesis properties, so the counts do not depend on
    hypothesis's example sequence (which changes with the install and the
    modules imported before): enough succeed that the fuzzing exercises
    more than input checks. Measured: 98 of 200 relocations (49 %) and
    130 of 200 models (65 %), the others being the perturbed cases;
    checked against 40 % (80) and 45 % (90)."""
    outcomes = Counter()
    for case in seeded_cases(build_relocation, 200):
        outcomes["relocate " + relocate_outcome(*case)] += 1
    for case in seeded_cases(build_model, 200):
        outcomes["model " + model_outcome(*case)] += 1
    print(dict(outcomes))
    assert outcomes["relocate ok"] >= 80, dict(outcomes)
    assert outcomes["model ok"] >= 90, dict(outcomes)


SCRIPT = """
import pickle, sys
from growclust_helpers import (
    MODEL, cluster_arrays, heterogeneous_dataset, with_arrays
)
from seis._seis import growclust
from seis.locate.growclust import relocate
a, _ = cluster_arrays(n_events=12, seed=3)
out = []
for samp in (1, 2):
    r = growclust.relocate(**a, **MODEL, n_bootstrap=6, samp_type=samp, seed=9)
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
    "relocate events": "g.relocate(B, B, B, B, s, s, i, i, i, i, f, f, **M)",
    "relocate dts": "g.relocate(e, e, e, e, s, s, BI, BI, BI, BI, B, B, **M)",
    "relocate stations": "g.relocate(e, e, e, e, B, B, i, i, i, i, f, f, **M)",
    "relocate model": (
        "g.relocate(e, e, e, e, s, s, i, i, i, i, f, f, "
        "model_depth=B, model_vp=B6, model_vs=B3)"
    ),
    "relocate_3d p_grid": (
        "g.relocate_3d(e, e, e, e, s, s, i, i, i, i, f, f, projection=P, "
        "grids=[], p_grid=BM, s_grid=n)"
    ),
    "relocate_3d s_grid": (
        "g.relocate_3d(e, e, e, e, s, s, i, i, i, i, f, f, projection=P, "
        "grids=[], p_grid=n, s_grid=BM)"
    ),
    "relocate_3d events": (
        "g.relocate_3d(B, B, B, B, s, s, i, i, i, i, f, f, projection=P, "
        "grids=[], p_grid=n, s_grid=n)"
    ),
    "relocate_3d dts": (
        "g.relocate_3d(e, e, e, e, s, s, BI, BI, BI, BI, B, B, projection=P, "
        "grids=[], p_grid=n, s_grid=n)"
    ),
    "relocate_3d stations": (
        "g.relocate_3d(e, e, e, e, B, B, i, i, i, i, f, f, projection=P, "
        "grids=[], p_grid=BM, s_grid=BM)"
    ),
    "relocate_3d grid": (
        "g.relocate_3d(e, e, e, e, s, s, i, i, i, i, f, f, projection=P, "
        "grids=[(np.broadcast_to(np.float64(1), (100000, 100000, 1000)), "
        "'volume', (0, 0, 0), (1, 1, 1))], p_grid=n, s_grid=n)"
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
n = np.array([-1])
P = Projection.from_proj("tmerc", "WGS84", 0.0, 0.0)
M = dict(
    model_depth=np.array([0., 1e4]),
    model_vp=np.array([6e3, 6e3]),
    model_vs=np.array([3.5e3, 3.5e3]),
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


#: A call of each binding entry point that runs parallel work.
POOL_CALLS = {
    "relocate": (
        "a, _ = cluster_arrays(n_events=10, seed=3)\n"
        "growclust.relocate(**a, **MODEL, n_bootstrap=4)"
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
        "from growclust_helpers import MODEL, cluster_arrays, heterogeneous_dataset\n"
        "from seis._seis import growclust\n"
        "from seis.locate.growclust import relocate\n" + POOL_CALLS[entry]
    )
    assert_runs_on_seis_pool(code, threads=3)
