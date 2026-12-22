"""The ``seis._seis.nonlinloc`` bindings: zero copy, validation,
hypothesis fuzzing and thread-count determinism."""

from __future__ import annotations

import os
import sys
from collections import Counter

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest
from hypothesis import HealthCheck, example, given, settings
from hypothesis import strategies as st
from nll_helpers import SEARCH, Draws, is_mapped, pick_arrays, small_grids
from seis._seis import common as _common
from seis._seis import nonlinloc as _nll
from shared import SAMPLE_SEED, run_with_threads

from seis import examples
from seis.core import channel_table
from seis.core import grid as G
from seis.core.proj import Projection
from seis.locate import nonlinloc as nll
from seis.test import assert_runs_on_seis_pool
from seis.warnings import PickSkippedWarning

SPECIAL = [np.nan, np.inf, -np.inf, 1e300, -1e300, 0.0, -1.0]
#: Vel2Grid layers: top (m), vp, its gradient, vs, its gradient (m/s, 1/s),
#: density and its gradient.
LAYERS = np.array(
    [
        [-1000.0, 5000.0, 0.0, 2900.0, 0.0, 2700.0, 0.0],
        [5000.0, 6000.0, 0.0, 3400.0, 0.0, 2700.0, 0.0],
    ]
)


@pytest.fixture(scope="module")
def grids():
    return small_grids()


@pytest.fixture(scope="module")
def picks(grids):
    return pick_arrays(
        grids,
        [
            (1000.0, 2000.0, 6000.0),
            (-3000.0, 1000.0, 9000.0),
            (4000.0, -5000.0, 3000.0),
        ],
        [100.0, 300.0, 1e9],
    )


def strided(a):
    """A non-contiguous view of a copy of ``a``."""
    view = np.repeat(a, 2, axis=0)[::2]
    assert not view.flags.c_contiguous
    return view


def test_locate_inputs_reach_rust_without_copies(grids, picks):
    """Addresses Rust read are those of the caller's arrays, strided and
    float32 memory-mapped ones included, through ``locate_arrays``."""
    kw = dict(
        weight=np.ones(len(picks["time"])),
        random_stream=np.array([3, 4, 5], dtype=np.int64),
    )
    for p, g in (
        (picks, grids),
        (
            {**picks, "time": strided(picks["time"]), "error": strided(picks["error"])},
            grids,
        ),
    ):
        out = nll.locate_arrays(
            **p, grids=g, search_grid=SEARCH, _debug_input_addresses=True, **kw
        )
        a = out["_input_addresses"]
        assert a["time"] == _common._data_address(p["time"])
        assert a["error"] == _common._data_address(p["error"])
        assert a["offsets"] == _common._data_address(p["offsets"])
        assert a["weight"] == _common._data_address(kw["weight"])
        assert a["random_stream"] == _common._data_address(kw["random_stream"])
        for i, x in enumerate(g.values()):
            # float32 grids: numpy's data pointer (common's helper takes
            # float64, int64 and bool)
            assert a[f"grid_times[{i}]"] == x["time"].values.ctypes.data
            assert a[f"grid_angles[{i}]"] == x["angles"].values.ctypes.data
        assert list(out["status"]) == [0, 0, 0]


def test_memory_mapped_float32_grids_are_borrowed(grids, picks, tmp_path):
    files = []
    for (label, phase), g in grids.items():
        files.append(G._write_grid(g["time"], tmp_path / f"m.{phase}.{label}.time"))
    mapped = [G._read_grid(f) for f in files]
    assert all(is_mapped(g.values) and g.dtype == np.float32 for g in mapped)
    out = nll.locate_arrays(
        **picks, grids=mapped, search_grid=SEARCH, _debug_input_addresses=True
    )
    a = out["_input_addresses"]
    assert [a[f"grid_times[{i}]"] for i in range(len(mapped))] == [
        g.values.ctypes.data for g in mapped
    ]
    ref = nll.locate_arrays(**picks, grids=grids, search_grid=SEARCH)
    # float32 times: same cells, hypocenters within the oct-tree cell size
    np.testing.assert_allclose(out["hypocenter"], ref["hypocenter"], atol=0.05)


def test_grid2time_inputs_are_borrowed():
    model = _nll.vel2grid(
        LAYERS, [2, 21, 15], [0.0, 0.0, -1000.0], [500.0] * 3, wave="P"
    )
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1000.0]])
    out = _nll.grid2time(
        model,
        [0.0, 0.0, -1000.0],
        [500.0] * 3,
        ["A", "B"],
        xyz,
        phase="P",
        _debug_input_addresses=True,
    )
    assert out[-1] == {
        "_input_addresses": {
            "model[0]": _common._data_address(model),
            "station_xyz": _common._data_address(xyz),
        }
    }
    assert len(out) == 3 and out[0]["times"].shape == (1, 21, 15)
    # one model per phase, all borrowed
    s_model = _nll.vel2grid(
        LAYERS, [2, 21, 15], [0.0, 0.0, -1000.0], [500.0] * 3, wave="S"
    )
    out = _nll.grid2time(
        [model, s_model],
        [0.0, 0.0, -1000.0],
        [500.0] * 3,
        ["A", "B"],
        xyz,
        phase=["P", "S"],
        _debug_input_addresses=True,
    )
    a = out[-1]["_input_addresses"]
    assert [a["model[0]"], a["model[1]"]] == [
        _common._data_address(m) for m in (model, s_model)
    ]


def test_grid2time_phases_and_solvers(tmp_path):
    """
    Several phases in one call equal one call per phase (phase-major; the
    phase fan-out does not depend on the solver); both solvers are exact in
    a homogeneous model; bad options raise.
    """
    shape, origin, spacing = [2, 31, 21], [0.0, 0.0, -1000.0], [500.0] * 3
    models = [_nll.vel2grid(LAYERS, shape, origin, spacing, wave=w) for w in ("P", "S")]
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 2000.0]])
    args = (origin, spacing, ["A", "B"], xyz)
    both = _nll.grid2time(models, *args, phase=["P", "S"], solver="plfd")
    one = [
        r
        for m, p in zip(models, ("P", "S"), strict=True)
        for r in _nll.grid2time(m, *args, phase=p, solver="plfd")
    ]
    assert len(both) == 4
    for a, b in zip(both, one, strict=True):
        np.testing.assert_array_equal(a["times"], b["times"])
        np.testing.assert_array_equal(a["angles"], b["angles"])
    homogeneous = np.full(shape, 0.5 / 5.0)
    exact = np.hypot(*np.meshgrid(np.arange(31), np.arange(21) - 6.0, indexing="ij"))
    for solver in ("fmm", "plfd"):
        (r,) = _nll.grid2time(
            homogeneous, origin, spacing, ["A"], xyz[1:], phase="P", solver=solver
        )
        np.testing.assert_allclose(r["times"][0], exact * 0.5 / 5.0, rtol=1e-6)
    assert _nll.DEFAULTS["solver"] == nll.DEFAULTS["solver"] == "plfd"
    for bad, match in [
        ({"solver": "podvin"}, "solver"),
        ({"phase": ["P"]}, "2 models for 1 phases"),
        ({"phase": "P"}, "2 models for 1 phases"),
    ]:
        with pytest.raises(ValueError, match=match):
            _nll.grid2time(models, *args, **{"phase": ["P", "S"], **bad})
    with pytest.raises(ValueError, match="no models"):
        _nll.grid2time([], *args, phase=[])
    # grids written to one file root (repeated phase or station names,
    # names whose dots join alike, or names differing only in case, one
    # file on case-insensitive file systems) are refused before any is
    # computed
    for phase, station in [
        (["P", "P"], ["A", "B"]),
        (["P", "S"], ["A", "A"]),
        (["P.A", "P"], ["B", "A.B"]),
        (["P", "p"], ["A", "B"]),
        (["P", "S"], ["\u00c4", "\u00e4"]),
    ]:
        with pytest.raises(ValueError, match="two grids would be written"):
            _nll.grid2time(
                models, origin, spacing, station, xyz, phase=phase, directory=tmp_path
            )
    assert not any(tmp_path.iterdir())
    # a bad slowness value fails the call once, not each station
    bad = models[0].copy()
    bad[0, 3, 4] = 1e-310
    with pytest.raises(ValueError, match="subnormal"):
        _nll.grid2time(bad, *args, phase="P")
    with pytest.raises(ValueError, match="shape"):
        _nll.grid2time([models[0], models[1][:, :-1]], *args, phase=["P", "S"])


def test_outputs_are_moved_not_copied(grids, picks):
    out = nll.locate_arrays(
        **picks, grids=grids, search_grid=SEARCH, keep_scatter=True, n_samples=10
    )
    arrays = [v for v in out.values() if isinstance(v, np.ndarray)]
    assert len(arrays) > 30
    for a in arrays:
        assert a.flags.owndata is False and a.base is not None
    model = _nll.vel2grid(LAYERS, [2, 5, 5], [0, 0, -1000], [1000.0] * 3, wave="S")
    assert model.flags.owndata is False and model.base is not None
    m = _nll.model_grid(np.full((2, 2, 2), 5.0), 1.0)
    assert m.flags.owndata is False and m.base is not None


def test_misaligned_or_odd_strided_inputs_are_rejected(grids, picks):
    rec = np.zeros(len(picks["time"]), dtype=[("a", "u1"), ("t", "<f8")])
    rec["t"] = picks["time"]
    with pytest.raises(ValueError, match="ascontiguousarray"):
        nll.locate_arrays(
            **{**picks, "time": rec["t"]}, grids=grids, search_grid=SEARCH
        )
    raw = np.zeros(8 * 30 + 1, np.uint8)[1:].view(np.float64)
    with pytest.raises(ValueError, match="ascontiguousarray"):
        _nll.model_grid(raw[:8].reshape(2, 2, 2), 1.0)
    with pytest.raises(ValueError, match="ascontiguousarray"):
        _common._data_address(rec["t"])


def test_validation(grids, picks):
    def run(**kw):
        return nll.locate_arrays(
            **{**picks, **kw.pop("p", {})},
            grids=kw.pop("g", grids),
            search_grid=kw.pop("s", SEARCH),
            **kw,
        )

    for kw in (
        dict(p={"offsets": np.array([0, 5], np.int64)}),
        dict(p={"offsets": np.array([1, len(picks["time"])], np.int64)}),
        dict(p={"time": picks["time"][:-1]}),
        dict(p={"station": picks["station"][:-1]}),
        dict(s=([0, 21, 13], [0, 0, 0], [1, 1, 1])),
        # the grid search allocates the search grid (the oct-tree does not)
        dict(s=([10**6, 10**6, 10**3], [0, 0, 0], [1, 1, 1]), search="grid"),
        dict(s=([21, 21, 13], [0, 0, np.nan], [1, 1, 1])),
        dict(search="random"),
        dict(search="grid", octree=(2, 2, 2, 100.0, 100, True)),
        dict(method="L1"),
        dict(octree=(0, 1, 1, 100.0, 10, True)),
        dict(n_samples=-1),
        dict(sigma_time=np.nan),
        dict(gau2=(0.1, -1.0, 2.0)),
        dict(duplicates="sometimes"),
        dict(projection="LAMBERT"),
        dict(weight=np.ones(2)),
        dict(random_stream=np.ones(1, np.int64)),
        dict(min_picks=-1),
        dict(delays=[("A", "P", np.nan)]),
    ):
        with pytest.raises(ValueError):
            run(**kw)
    velocity = G.make_grid(
        np.zeros((2, 2, 2)), origin=(0, 0, 0), spacing=(1, 1, 1), grid_type="VELOCITY"
    )
    with pytest.raises(ValueError, match="TIME/TIME2D"):
        run(g=[velocity])
    first = next(iter(grids.values()))
    no_phase = first["time"].copy()
    del no_phase.attrs["phase"]
    with pytest.raises(ValueError, match="phase None"):
        run(g=[no_phase])


def test_text_inputs_of_every_kind(grids, picks):
    """Station, phase and instrument codes go in as lists, numpy arrays,
    pandas ``str`` Series or pyarrow arrays, with the same result (delays
    and the warnings read them too); a missing value is refused by name."""
    kw = dict(grids=grids, search_grid=SEARCH)
    text = {
        "station": [str(s) for s in picks["station"]],
        "phase": [str(p) for p in picks["phase"]],
    }
    text["instrument"] = ["?"] * len(text["station"])
    kw["delays"] = [(text["station"][0], text["phase"][0], 0.01)]
    text["phase"][1] = "$X"  # (dropped, and named by the warning)
    with pytest.warns(PickSkippedWarning):
        expected = nll.locate_arrays(**{**picks, **text}, **kw)

    def series(v):
        return pd.Series(v, index=range(len(v), 0, -1))

    def categorical(v):
        return pd.Series(v, dtype="category")

    for make in (np.array, series, pa.array, categorical, tuple):
        columns = {k: make(v) for k, v in text.items()}
        with pytest.warns(PickSkippedWarning, match=r"\(\$X 1\)"):
            out = nll.locate_arrays(**{**picks, **columns}, **kw)
        np.testing.assert_array_equal(out["hypocenter"], expected["hypocenter"])
        np.testing.assert_array_equal(out["arrival_pick"], expected["arrival_pick"])
    for name, values in text.items():
        with pytest.raises(ValueError, match=f"^{name} must not hold missing"):
            nll.locate_arrays(**{**picks, **text, name: [None, *values[1:]]}, **kw)


def test_delays_must_name_a_label(grids, picks):
    """A delay whose station is no pick's or grid's label raises: NLLoc
    ignores it without a word (Green River B1)."""
    label = str(picks["station"][0])
    kw = dict(grids=grids, search_grid=SEARCH)
    out = nll.locate_arrays(**picks, **kw, delays=[(label, "P", 0.2)])
    rows = out["arrival_pick"][out["arrival_delay"] != 0.0]
    assert len(rows) and {str(picks["station"][k]) for k in rows} == {label}
    code = label.split("_")[1]
    with pytest.raises(ValueError, match=f"match no pick's station label .*: {code}"):
        nll.locate_arrays(**picks, **kw, delays=[(code, "P", 0.2)])


def test_invalid_pick_fails_only_its_event(grids, picks):
    """Bad data fails its event with a code and the offending index."""
    time = picks["time"].copy()
    n0 = picks["offsets"][1]
    time[n0 + 2] = np.nan
    out = nll.locate_arrays(**{**picks, "time": time}, grids=grids, search_grid=SEARCH)
    assert [nll.STATUS[s] for s in out["status"]] == ["located", "invalid", "located"]
    assert nll.REASONS[out["reason"][1]] == "invalid_pick"
    assert out["failure_index"].tolist() == [-1, n0 + 2, -1]
    assert np.isnan(out["hypocenter"][1]).all()


def test_dropped_picks_are_counted(grids, picks):
    station = list(picks["station"])
    station[0] = "NOPE"
    phase = list(picks["phase"])
    phase[1] = "X"  # LOCPHASEID $ X: never used
    ids = [("P", ["P"]), ("S", ["S"]), ("$", ["X"])]
    out = nll.locate_arrays(
        **{**picks, "station": station, "phase": phase},
        grids=grids,
        search_grid=SEARCH,
        phase_ids=ids,
    )
    dropped = sorted(
        zip(
            out["dropped_pick"].tolist(),
            [nll.DROP_REASONS[r] for r in out["dropped_reason"]],
            strict=True,
        )
    )
    assert dropped == [(0, "no_grid"), (1, "dollar_phase")]
    assert out["dropped_event"].tolist() == [0, 0]


def test_grid2time_to_files(tmp_path):
    """grid2time with directory= writes Grid2Time files per station and
    returns their roots; names and transform lines are validated."""
    model = _nll.vel2grid(
        LAYERS, [2, 21, 11], [0.0, 0.0, -1000.0], [500.0] * 3, wave="P"
    )
    args = (model, [0, 0, -1000], [500.0] * 3, ["A", "B"], np.zeros((2, 3)))
    kw = dict(phase="P", mode="2D", directory=str(tmp_path), max_memory=0)
    out = _nll.grid2time(*args, **kw, prefix="m")
    assert [r["root"] for r in out] == [str(tmp_path / f"m.P.{s}") for s in "AB"]
    mem = _nll.grid2time(*args, phase="P", mode="2D")
    for r, m in zip(out, mem, strict=True):
        g = G._read_grid(r["root"] + ".time")
        assert G.projection_of(g) is None
        np.testing.assert_array_equal(g["time"].values, m["times"][0])
        np.testing.assert_array_equal(
            g["angles"].values.view(np.uint32), m["angles"][0].view(np.uint32)
        )
    # the TRANSFORM line of a projection
    proj = Projection.from_trans("SIMPLE 40 -120 10")
    (r, _) = _nll.grid2time(*args, **kw, prefix="p", projection=proj)
    assert G.projection_of(G._read_grid(r["root"] + ".time")) == proj
    # a station outside the grid fails alone; default prefix "seis"
    xyz = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 99000.0]])
    out = _nll.grid2time(model, [0, 0, -1000], [500.0] * 3, ["A", "B"], xyz, **kw)
    assert out[0]["root"].endswith("seis.P.A") and "error" in out[1]
    for bad in (
        dict(projection=Projection.from_proj("tmerc", "WGS84", 40, -120)),
        dict(prefix="a/b"),
        dict(prefix=".."),
        dict(prefix=""),
    ):
        with pytest.raises(ValueError):
            _nll.grid2time(*args, **kw, **bad)
    with pytest.raises(ValueError, match="cannot be part of a file name"):
        _nll.grid2time(*args, **{**kw, "phase": "P/S"})
    with pytest.raises(ValueError, match="does not exist"):
        _nll.grid2time(*args, **{**kw, "directory": str(tmp_path / "nope")})
    # a directory that cannot be written: each station reports the error
    ro = tmp_path / "ro"
    ro.mkdir()
    ro.chmod(0o500)
    try:
        if os.access(ro, os.W_OK):
            pytest.skip("running as a user that can write read-only directories")
        out = _nll.grid2time(*args, **{**kw, "directory": str(ro)})
        assert all("error" in r for r in out)
    finally:
        ro.chmod(0o700)


def test_low_level_grid_functions():
    model = _nll.vel2grid(
        LAYERS, [2, 41, 21], [0.0, 0.0, -1000.0], [500.0] * 3, wave="P"
    )
    assert model.shape == (2, 41, 21)
    np.testing.assert_allclose(model[0, 0, :3], 0.5 / 5.0)  # SLOW_LEN: spacing / v
    vel = _nll.vel2grid(
        LAYERS,
        [2, 4, 21],
        [0.0, 0.0, -1000.0],
        [500.0] * 3,
        wave="S",
        grid_type="VELOCITY",
    )
    assert vel[0, 0, 0] == 2.9 and vel[0, 0, -1] == 3.4
    res = _nll.grid2time(
        model,
        [0, 0, -1000],
        [500.0] * 3,
        ["A"],
        np.zeros((1, 3)),
        phase="P",
        mode="2D",
        angles=True,
    )
    (r,) = res
    assert set(r) == {"times", "angles"}
    assert r["times"].dtype == np.float32 and r["angles"].dtype == np.float32
    t = G.travel_time_and_angles(
        G.time_dataset(
            G.make_grid(
                r["times"][0],
                origin=(0, -1),
                spacing=(0.5, 0.5),
                grid_type="TIME2D",
                station="A",
                source=(0, 0, 0),
            ),
            G.make_grid(
                r["angles"][0],
                origin=(0, -1),
                spacing=(0.5, 0.5),
                grid_type="ANGLE2D",
                station="A",
                source=(0, 0, 0),
            ),
        ),
        3.0,
        4.0,
        0.0,
    )
    assert t["time"] == pytest.approx(1.0, rel=0.01)
    assert 80 < t["takeoff_angle"] < 100 and t["ray_quality"] > 0
    with pytest.raises(ValueError):
        _nll.grid2time(
            model, [0, 0, -1000], [500.0] * 3, ["A", "B"], np.zeros((1, 3)), phase="P"
        )
    with pytest.raises(ValueError):
        _nll.grid2time(
            model,
            [0, 0, -1000],
            [500.0] * 3,
            ["A"],
            np.zeros((1, 3)),
            phase="P",
            mode="4D",
        )
    # a station outside the grid fails alone
    res = _nll.grid2time(
        model,
        [0, 0, -1000],
        [500.0] * 3,
        ["A", "B"],
        np.array([[0, 0, 0], [0, 0, 50000.0]]),
        phase="P",
    )
    assert (
        "times" in res[0] and "outside" in res[1]["error"].lower()
    ) or "inside" in res[1]["error"]
    with pytest.raises(ValueError):
        _nll.vel2grid(LAYERS[:, :6], [2, 4, 4], [0, 0, 0], [1] * 3, wave="P")
    with pytest.raises(ValueError):
        _nll.vel2grid(LAYERS, [2, 4, 4], [0, 0, 0], [1] * 3, wave="X")
    with pytest.raises(ValueError):
        _nll.vel2grid(LAYERS, [-2, 4, 4], [0, 0, 0], [1] * 3, wave="P")
    with pytest.raises(ValueError):
        _nll.vel2grid(LAYERS, [2**20, 2**20, 2**20], [0, 0, 0], [1] * 3, wave="P")
    with pytest.raises(ValueError, match="3 values"):
        _nll.vel2grid(LAYERS, [2, 4], [0, 0, 0], [1] * 3, wave="P")
    for bad, match in (
        ((np.full((2, 2), 5.0), 1.0), "3-dimensional|dimension"),
        ((np.full((2, 2, 2), 5.0), 0.0), "spacing"),
        ((np.full((2, 2, 2), np.nan), 1.0), r"node \(0, 0, 0\)"),
        ((np.full((2, 2, 2), 5), 1.0), "float"),
    ):
        with pytest.raises((ValueError, TypeError), match=match):
            _nll.model_grid(*bad)
    with pytest.raises(ValueError, match="grid type"):
        _nll.model_grid(np.full((2, 2, 2), 5.0), 1.0, grid_type="BANANA")


def test_defaults_and_control_kwargs():
    assert _nll.DEFAULTS["search"] == "octree" and _nll.DEFAULTS["min_picks"] == 4
    assert _nll.LIMITS["max_grid_nodes"] == nll.LIMITS["max_grid_nodes"] == 2**27
    assert "limits" not in _nll.DEFAULTS
    kw = _nll.control_inputs(
        "LOCSEARCH OCT 4 4 2 0.1 100 50 0 1\n"
        "LOCGRID 5 5 5 0 0 0 1 1 1 PROB_DENSITY SAVE\n"
        "LOCMETH EDT 9999.0 4 -1 -1 -1 6 -1.0 1\nLOCGAU 0.1 0.0\n"
    )["locate"]
    # LOCSEARCH's km minimum node size in m
    assert kw["octree"] == (4, 4, 2, 100.0, 100, True) and kw["n_samples"] == 50
    assert kw["search_shape"] == [5, 5, 5]
    # a grid search takes no octree, so its keywords leave it out
    grid = _nll.control_inputs(
        "LOCSEARCH GRID 50\nLOCGRID 5 5 5 0 0 0 1 1 1 PROB_DENSITY SAVE\n"
        "LOCMETH EDT 9999.0 4 -1 -1 -1 6 -1.0 1\nLOCGAU 0.1 0.0\n"
    )["locate"]
    assert grid["search"] == "grid" and "octree" not in grid
    _nll.check_params(**grid)
    assert set(kw) - {"search_shape", "search_origin", "search_spacing"} == set(
        _nll.DEFAULTS
    ) - {"mode", "max_memory", "solver", "grid_type", "qual2err"}


def test_check_params():
    """The location parameters are checked without data, with the search
    grid when it is given."""
    _nll.check_params()
    _nll.check_params(**{k: None for k in ("method", "octree", "gau2")})
    _nll.check_params(gau2=False, duplicates="keep", phase_ids=[("P", ["P"])])
    with pytest.raises(TypeError, match="unexpected keyword argument 'nonsense'"):
        _nll.check_params(nonsense=1)
    for kw, match in [
        ({"method": "L1"}, "method: .*location method L1 not supported"),
        ({"duplicates": "some"}, "duplicates must be 'reject'"),
        ({"search": "random"}, "search must be 'octree' or 'grid'"),
        ({"octree": [10, 10, 5, 0.01, 20000, True]}, "octree: expected a tuple"),
        ({"octree": (10, 10, 5, 0.01, -1, True)}, "octree"),
        ({"gau2": True}, "gau2: expected"),
        ({"phase_ids": "P"}, "phase_ids: expected"),
        ({"projection": "NONE"}, "projection: expected a seis Projection"),
        ({"delays": [("A", "P")]}, "delays: expected"),
        ({"exclude": [("A",)]}, "exclude: expected"),
        ({"seed": -1}, "seed"),
        ({"sigma_time": -1.0}, "LOCGAU"),
        ({"search": "grid", "octree": (4, 4, 2, 0.1, 100, True)}, "octree applies"),
        ({"search_shape": [2, 2, 2]}, "all of search_shape"),
        (
            {
                "search_shape": [1, 2, 2],
                "search_origin": [0.0] * 3,
                "search_spacing": [1.0] * 3,
            },
            ">= 2 nodes per axis",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            _nll.check_params(**kw)


# ------------------------------------------------------------- fuzzing


@st.composite
def locate_inputs(draw, grids, picks):
    return build_locate_inputs(Draws(draw=draw), picks)


LOCATE_PARAMS = [
    ("n_samples", -1),
    ("sigma_time", np.nan),
    ("correlation_length", np.inf),
    ("min_picks", -3),
    ("max_picks", -1),
    ("octree", (1, 1, 1, np.nan, 10, True)),
    ("octree", (1, 1, 1, 0.1, -10, True)),
    ("seed", -1),
    ("max_station_grid_distance", np.nan),
]


def build_locate_inputs(d: Draws, picks):
    """Valid picks of three events, then at most one perturbation."""
    kw = {
        k: (v.copy() if isinstance(v, np.ndarray) else list(v))
        for k, v in picks.items()
    }
    kw["time"] = kw["time"] + d.real(-0.05, 0.05)
    kw["search"] = d.choice(["octree", "grid"])
    if kw["search"] == "octree":
        kw["octree"] = (
            d.integer(2, 5),
            d.integer(2, 5),
            d.integer(1, 3),
            0.1,
            300,
            True,
        )
    kw["n_samples"] = d.integer(0, 30)
    kw["keep_scatter"] = d.boolean()
    kw["keep_pdf"] = d.boolean()
    kw["method"] = d.choice(["EDT", "EDT_OT_WT", "EDT_OT_WT_ML", "GAU_ANALYTIC"])
    kw["legacy_nonlinloc"] = d.boolean()
    kw["min_picks"] = d.integer(1, 10)
    perturb = d.choice(
        [None, None, None, "value", "length", "offsets", "phase", "param"]
    )
    n = len(kw["time"])
    if perturb == "value":
        key = d.choice(["time", "error"])
        kw[key][d.integer(0, n - 1)] = d.choice(SPECIAL)
    elif perturb == "length":
        key = d.choice(["time", "error", "station", "phase"])
        kw[key] = kw[key][:-1]
    elif perturb == "offsets":
        off = kw["offsets"]
        choice = d.choice(["start", "end", "order", "empty"])
        if choice == "start":
            off[0] = 1
        elif choice == "end":
            off[-1] += 1
        elif choice == "order":
            off[1] = off[2] + 1
        else:
            off = off[:0]
        kw["offsets"] = off
    elif perturb == "phase":
        i = d.integer(0, n - 1)
        kw[d.choice(["phase", "station"])][i] = d.choice(
            ["", "$P", "*P", "X", "é", "P" * 50]
        )
    elif perturb == "param":
        name, value = d.choice(LOCATE_PARAMS)
        kw[name] = value
    return perturb, kw


def check_locate(case, grids, outcomes: Counter) -> None:
    """Locate one fuzz case: ValueError exactly for the invalid inputs."""
    perturb, kw = case
    must_fail = perturb in ("length", "offsets", "param")
    try:
        out = nll.locate_arrays(**kw, grids=grids, search_grid=SEARCH)
    except ValueError:
        outcomes["locate error"] += 1
        assert must_fail or perturb == "value", perturb
        return
    assert not must_fail, perturb
    n_events = len(kw["offsets"]) - 1
    assert len(out["status"]) == n_events
    ok = out["status"] == 0
    # located and rejected (on the search-grid boundary, as NLLoc) events
    # have a hypocenter; not-located and invalid ones have none
    found = np.isin(out["status"], [0, 1])
    assert np.all(np.isfinite(out["hypocenter"][found]))
    assert np.all(np.isnan(out["hypocenter"][~found]))
    outcomes["rejected events"] += int((out["status"] == 1).sum())
    assert np.all(np.diff(out["arrival_event"]) >= 0)
    assert np.all(np.isin(out["status"], list(nll.STATUS)))
    if kw["keep_scatter"]:
        assert np.all(out["scatter_event"] < n_events)
    outcomes["located events"] += int(ok.sum())
    outcomes["events"] += n_events
    outcomes["locate calls"] += 1


def test_fuzz_locate(grids, picks):
    @settings(max_examples=120, deadline=None, suppress_health_check=list(HealthCheck))
    @given(locate_inputs(grids, picks))
    def check(case):
        check_locate(case, grids, Counter())

    check()


@st.composite
def grid_inputs(draw):
    return build_grid_inputs(Draws(draw=draw))


def build_grid_inputs(d: Draws):
    """A valid layered model and grid, then at most one perturbation."""
    n = d.integer(1, 4)
    depth = np.sort(np.concatenate([[-1.0], [d.real(0, 8) for _ in range(n - 1)]]))
    vp = np.array([d.real(2.0, 8.0) for _ in range(n)])
    layers = np.column_stack(
        [
            depth,
            vp,
            np.zeros(n),
            vp / 1.75,
            np.zeros(n),
            np.full(n, 2700.0),
            np.zeros(n),
        ]
    )
    shape = [2, d.integer(3, 25), d.integer(3, 20)]
    spacing = d.choice([0.25, 0.5, 1.0])
    sta = np.array([[0.0, 0.0, d.real(-1.0, -1.0 + (shape[2] - 1) * spacing)]])
    mode = d.choice(["2D", "3D"])
    if mode == "3D":
        shape[0] = shape[1]
        sta[0, :2] = (
            d.real(0, (shape[0] - 1) * spacing),
            d.real(0, (shape[1] - 1) * spacing),
        )
    perturb = d.choice([None, None, None, "layer", "shape", "station"])
    if perturb == "layer":
        layers[d.integer(0, n - 1), d.integer(0, 6)] = d.choice(SPECIAL)
    elif perturb == "shape":
        shape[d.integer(0, 2)] = d.choice([0, 1, -1])
    elif perturb == "station":
        sta[0, d.integer(0, 2)] = d.choice([*SPECIAL, 100.0])
    return perturb, layers, shape, spacing, sta, mode


def check_grids(case, seed: int, outcomes: Counter) -> None:
    """Compute one fuzz grid and read times from it; ValueError (or a
    station error) only for a perturbed case."""
    perturb, layers, shape, spacing, sta, mode = case
    origin = [0.0, 0.0, -1.0]
    try:
        model = _nll.vel2grid(layers, shape, origin, [spacing] * 3, wave="P")
        (res,) = _nll.grid2time(
            model, origin, [spacing] * 3, ["S"], sta, phase="P", mode=mode, angles=True
        )
    except ValueError:
        outcomes["grid error"] += 1
        assert perturb is not None
        return
    if "error" in res:
        outcomes["station error"] += 1
        assert perturb is not None
        return
    outcomes["grids"] += 1
    t = res["times"]
    assert np.all(np.isfinite(t)) and np.all(t >= 0)
    rng = np.random.default_rng(seed)
    # mostly inside the grid: 2D grids are read by distance from the station
    top, bottom = origin[2], origin[2] + (shape[2] - 1) * spacing
    reach = (shape[1] - 1) * spacing if mode == "2D" else (shape[0] - 1) * spacing
    pts = [
        rng.uniform(-0.1 * reach, 1.1 * reach, 30),
        rng.uniform(-0.1 * reach, 1.1 * reach, 30),
    ]
    if mode == "2D":
        pts = [sta[0, 0] + pts[0] / 2, sta[0, 1] + pts[1] / 2]
    pts.append(rng.uniform(top - 0.5, bottom + 0.5, 30))
    packed = res["angles"]
    out = _common.grid_travel_times(
        t, origin, [spacing] * 3, list(sta[0]), *pts, mode=mode, angles=packed
    )
    inside = np.isfinite(out["time"])
    outcomes["lookups"] += 30
    outcomes["lookup times"] += int(inside.sum())
    assert np.all(out["time"][inside] >= 0)
    q = out["ray_quality"]
    assert np.all((q >= 0) & (q <= 10))


#: A station on the grid's bottom edge (10 m), which in km rounds to just
#: below it.
EDGE_CASE = (
    None,
    np.array([[-1.0, 2.0, 0.0, 2.0 / 1.75, 0.0, 2700.0, 0.0]]),
    [2, 3, 12],
    1.0,
    np.array([[0.0, 0.0, 10.0]]),
    "2D",
)


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(grid_inputs(), st.integers(0, 2**31))
@example(EDGE_CASE, 0)
def test_fuzz_grids(case, seed):
    check_grids(case, seed, Counter())


def test_fuzzing_reached_the_success_path(grids, picks):
    """
    Over a fixed sample of fuzz cases (from a seeded numpy generator, so the
    same in every run, install and test selection) most locate calls and
    grids succeed and some inputs are refused (``pytest -s`` prints the
    counts). Measured: 77 of 120 locate calls succeed (0.64) and 43 are
    refused (0.36), 217 of their 231 events located (0.94; 2 rejected on
    the search-grid boundary); 95 of 150 grids computed (0.63; 35 refused,
    20 station errors), 1961 of 2850 lookups inside a grid (0.69).
    """
    outcomes: Counter = Counter()
    d = Draws(rng=np.random.default_rng(SAMPLE_SEED))
    for _ in range(120):
        check_locate(build_locate_inputs(d, picks), grids, outcomes)
    for _ in range(150):
        check_grids(build_grid_inputs(d), d.integer(0, 2**31), outcomes)
    print(dict(outcomes))
    total = outcomes["locate calls"] + outcomes["locate error"]
    assert total == 120
    assert outcomes["locate calls"] >= 0.5 * total
    assert outcomes["located events"] >= 0.5 * outcomes["events"]
    assert outcomes["locate error"] >= 0.1 * total
    grids_total = outcomes["grids"] + outcomes["grid error"] + outcomes["station error"]
    assert grids_total == 150
    assert outcomes["grids"] >= 0.5 * grids_total
    assert outcomes["lookup times"] >= 0.5 * outcomes["lookups"]


SCRIPT = """
import pickle, sys
import numpy as np
from nll_helpers import SEARCH, pick_arrays, small_grids
from seis.locate import nonlinloc as nll
grids = small_grids(mode="3D", grid_spacing=1000.0)
hypos = [
    (x, y, z)
    for x in (-4000.0, 0.0, 3000.0)
    for y in (-2000.0, 2000.0)
    for z in (3000.0, 8000.0)
]
p = pick_arrays(grids, hypos, [10.0 * i for i in range(len(hypos))])
out = nll.locate_arrays(**p, grids=grids, search_grid=SEARCH, keep_scatter=True,
                        n_samples=20,
                        octree=(4, 4, 2, 100.0, 400, True))
grid = nll.locate_arrays(**p, grids=grids, search_grid=SEARCH, search="grid",
                         keep_pdf=True, method="GAU_ANALYTIC")
for r in (out, grid):
    r["search_info"] = r["search_info"].to_pylist()
times = [g["time"].values for g in grids.values()]
angles = [g["angles"].values for g in grids.values()]
sys.stdout.buffer.write(pickle.dumps((out, grid, times, angles)))
"""


def test_thread_count_does_not_change_results():
    here = os.path.dirname(os.path.abspath(__file__))
    path = (here, os.path.dirname(here))  # nll_helpers and shared
    (out, grid, _, _), _ = run_with_threads(SCRIPT, path=path)
    # the oct-tree draws about n_samples samples per event
    assert len(out["scatter"]) > 12 * 15 and (out["status"] == 0).all()
    assert len(grid["pdf"]) == 12 * 21 * 21 * 13


def test_model_grids_are_bounded():
    """Sizes implied by broadcast views are checked before allocating."""
    for dtype in (np.float32, np.float64):
        huge = np.broadcast_to(dtype(5.0), (2**40, 1, 1))
        with pytest.raises(ValueError, match="nodes"):
            _nll.model_grid(huge, 1.0)


@st.composite
def velocity_arrays(draw):
    shape = draw(st.tuples(*(st.integers(0, 4),) * 3))
    dtype = draw(st.sampled_from([np.float32, np.float64]))
    values = draw(
        st.lists(
            st.one_of(st.floats(0.5, 9.0), st.sampled_from(SPECIAL)),
            min_size=int(np.prod(shape)),
            max_size=int(np.prod(shape)),
        )
    )
    a = np.array(values, dtype=np.float64).reshape(shape).astype(dtype)
    if draw(st.booleans()):
        a = a[::-1, :, ::2]
    return a


@settings(max_examples=200, deadline=None)
@given(
    velocity_arrays(),
    st.one_of(st.floats(0.01, 5.0), st.sampled_from(SPECIAL)),
    st.sampled_from([None, "SLOW_LEN", "VELOCITY", "SLOWNESS", "SLOW2_METERS"]),
)
def test_fuzz_model_grid(velocity, spacing, grid_type):
    """Any velocities, spacings, strides and float types: a model grid of
    the same shape (``spacing / v`` for SLOW_LEN), or ValueError for a
    velocity or spacing that is not finite and positive."""
    wide = velocity.astype(np.float64)
    ok = (
        np.isfinite(spacing)
        and spacing > 0
        and bool(np.all(np.isfinite(wide) & (wide > 0)))
    )
    try:
        out = _nll.model_grid(velocity, spacing, grid_type=grid_type)
    except ValueError:
        assert not ok
        return
    assert ok and out.shape == velocity.shape and out.dtype == np.float64
    if grid_type in (None, "SLOW_LEN"):
        # (in km and km/s, as Vel2Grid divides: to rounding of the m values)
        np.testing.assert_allclose(out, spacing / wide, rtol=1e-15)


def test_model_grid_inputs_are_borrowed():
    """Velocities reach Rust without a copy, strided and float32 included."""
    base = np.full((4, 3, 6), 5.0)
    for v in (base, base[::-1, :, ::2], base.astype(np.float32)):
        out, addresses = _nll.model_grid(v, 0.5, _debug_input_addresses=True)
        assert addresses == {"velocity": v.ctypes.data}
        np.testing.assert_array_equal(out, 0.5 / v.astype(np.float64))


def _pool_inputs() -> dict:
    """Inputs of the pool checks (made here, as seis makes them on its pool)."""
    ds = examples.make_synthetic(n_events=2, n_stations=6, seed=3)
    stations = channel_table(ds.inventory)
    return {"catalog": ds.catalog, "stations": stations, "model": ds.model}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
def test_grid2time_runs_on_the_seis_pool():
    """Travel-time grids (Grid2Time, angles, projections) run on seis's
    pool, never on rayon's global one."""
    assert_runs_on_seis_pool(
        "from seis.locate import nonlinloc as nll\n"
        "nll.travel_time_angle_grids(stations, model, grid_spacing=1000.0)\n",
        given=_pool_inputs(),
        threads=3,
    )


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="Linux only")
def test_locate_runs_on_the_seis_pool(tmp_path):
    """Locations on grids read from files (so no grid is computed in the
    checked process) run on seis's pool."""
    inputs = _pool_inputs()
    grids = nll.travel_time_angle_grids(
        inputs["stations"], inputs["model"], grid_spacing=1000.0, directory=tmp_path
    )
    assert_runs_on_seis_pool(
        "import pathlib\n"
        "from seis.locate import nonlinloc as nll\n"
        f"paths = sorted(pathlib.Path({str(tmp_path)!r}).glob('*.time.hdr'))\n"
        "import seis.io as sio\n"
        "grids = [sio.read_grid(p) for p in paths]\n"
        f"assert len(grids) == {len(grids)}\n"
        "nll.locate(catalog, stations, grids=grids, search_spacing=2000.0, "
        f"projection={G.projection_of(next(iter(grids.values()))).trans!r})\n",
        given=inputs,
        threads=3,
    )
