"""
Differential tests against the original PyOcto (``pyocto==0.2.2`` from
PyPI, see :mod:`seis.test.reference.pyocto`); they run with ``pytest
--oracle``. Legacy mode (``legacy_pyocto=True``) must reproduce the
original bit for bit; the default mode differs only where the cache of
tried pick groups mattered (PORTING.md, deviation 1), which these inputs
do not reach.

The original's own test data (``tests/data`` of its sdist) is read from
the unpacked sdist named by ``SEIS_PYOCTO_SDIST``, when set.
"""

from __future__ import annotations

import importlib.util
import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from octo_helpers import (
    PYOCTO_SMALL,
    SMALL,
    VP,
    VS,
    grid_stations,
    in_metres,
    limits,
    limits_m,
    match,
    synthetic_picks,
)
from shared import requires_reference

import seis.associate.octo as po
import seis.associate.octo.compat as compat
from seis.test.reference import pyocto as ref

pytestmark = requires_reference("pyocto")

SDIST = os.environ.get("SEIS_PYOCTO_SDIST", "")
DATA = Path(SDIST) / "tests" / "data"


def _compare(orig, port, *, exact: bool):
    """Legacy mode: identical. Default mode: nearly the same number of
    events, at least 95% of them with the same picks (deviation 1 changes
    a few groups), and those with the same origins and residuals."""
    (e0, a0), (e1, a1) = orig, port
    assert list(e0.columns) == list(e1.columns)
    assert list(a0.columns) == list(a1.columns)
    if exact:
        assert len(e0) == len(e1)
        pd.testing.assert_frame_equal(
            a0[["event_idx", "pick_idx"]], a1[["event_idx", "pick_idx"]]
        )
        for c in ("time", "x", "y", "z"):
            np.testing.assert_array_equal(e0[c].to_numpy(), e1[c].to_numpy(), c)
        np.testing.assert_array_equal(a0["residual"], a1["residual"])
        return
    assert abs(len(e0) - len(e1)) <= max(1, len(e0) // 100)
    groups0 = _groups(e0, a0)
    groups1 = _groups(e1, a1)
    shared = groups0.keys() & groups1.keys()
    assert len(shared) >= 0.95 * max(len(groups0), len(groups1))
    # events of the same picks: the same origin (the O(n) EDT loss can
    # only break ties between search cells differently, which these
    # inputs do not reach) and residuals
    for picks in shared:
        (r0, res0), (r1, res1) = groups0[picks], groups1[picks]
        np.testing.assert_allclose(r0, r1, rtol=0, atol=1e-6)
        np.testing.assert_allclose(res0, res1, rtol=0, atol=1e-6)


def _groups(events, assignments) -> dict:
    """Each event's pick rows -> (time, x, y, z) and residuals by pick."""
    out = {}
    for idx, a in assignments.sort_values("pick_idx").groupby("event_idx"):
        row = events.loc[events["idx"] == idx, ["time", "x", "y", "z"]]
        out[tuple(a["pick_idx"])] = (row.to_numpy()[0], a["residual"].to_numpy())
    return out


def _port(picks, stations, model, legacy, **config):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assoc = compat.OctoAssociator(
            velocity_model=model, legacy_pyocto=legacy, **config
        )
    return assoc.associate(picks, stations)


@pytest.fixture(scope="module")
def synthetic():
    stations = grid_stations(6, 15.0)
    picks, _ = synthetic_picks(stations, 60, gap=12.0, false_per_event=15, seed=3)
    return stations, picks[["station", "phase", "time"]]


@pytest.fixture(scope="module")
def table_path(tmp_path_factory):
    path = tmp_path_factory.mktemp("pyocto") / "model1d"
    df = pd.DataFrame(
        {"depth": [0.0, 10.0, 30.0], "vp": [5.8, 6.3, 7.0], "vs": [3.4, 3.6, 4.0]}
    )
    compat.VelocityModel1D.create_model(df, 1.0, 200.0, 60.0, path)
    return path


@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("kind", ["0d", "1d"])
def test_synthetic(synthetic, table_path, kind, legacy):
    stations, picks = synthetic
    config = limits(stations) | PYOCTO_SMALL | {"time_slicing": 300.0}
    args = (VP, VS, 1.0) if kind == "0d" else (str(table_path), 1.0)
    orig = ref.associate(picks, stations, (kind, *args), **config)
    model = (compat.VelocityModel0D if kind == "0d" else compat.VelocityModel1D)(*args)
    port = _port(picks, stations, model, legacy, **config)
    assert len(orig[0]) > 40
    _compare(orig, port, exact=legacy)


def test_second_pass_and_location_model(synthetic, table_path):
    stations, picks = synthetic
    config = limits(stations) | {"n_picks": 30, "time_slicing": 300.0}
    config["second_pass_overwrites"] = {"n_picks": 8, "iterations": 2} | PYOCTO_SMALL
    orig = ref.associate(
        picks,
        stations,
        ("0d", VP, VS, 1.0),
        velocity_model_location=("1d", str(table_path), 1.0),
        **config,
    )
    port = _port(
        picks,
        stations,
        compat.VelocityModel0D(VP, VS, 1.0),
        True,
        velocity_model_location=compat.VelocityModel1D(table_path, 1.0),
        **config,
    )
    _compare(orig, port, exact=True)


def test_search_above_sea_level_with_a_1d_table(synthetic, table_path):
    """PyOcto's VelocityModel1D has no travel times above sea level (its
    docs say it does not allow such search spaces) but searches the rest of
    a volume that reaches up there; the port does the same, bit for bit."""
    stations, picks = synthetic
    config = (
        limits(stations, zlim=(-5.0, 40.0)) | PYOCTO_SMALL | {"time_slicing": 300.0}
    )
    orig = ref.associate(picks, stations, ("1d", str(table_path), 1.0), **config)
    port = _port(
        picks, stations, compat.VelocityModel1D(table_path, 1.0), True, **config
    )
    assert len(orig[0]) > 40 and np.all(orig[0]["z"] >= 0)
    _compare(orig, port, exact=True)


@pytest.mark.parametrize("legacy", [True, False])
def test_sources_above_sea_level_with_station_tables(tmp_path, legacy):
    """PyOcto 0.2.2 supports sources above sea level with
    StationSpecificVelocityModel1D (padding nodes above each station): with
    the same tables, stations 2 km up and events 1.8 to 0.8 km above sea
    level, the port gives the original's events, which are the true ones."""
    stations = grid_stations(6, 5.0, elevation=2000.0)
    picks, truth = synthetic_picks(stations, 6, depth=(-1.8, -0.8), noise=0.01, seed=4)
    picks = picks[["station", "phase", "time"]]
    frame = pd.DataFrame({"depth": [0.0], "vp": [VP], "vs": [VS]})
    elevations = pd.DataFrame({"id": stations["id"], "elevation": 2000.0})
    compat.StationSpecificVelocityModel1D.create_model(
        frame, 0.5, 60.0, 15.0, 1.0, elevations, tmp_path
    )
    config = limits(stations, zlim=(-2.5, 10.0)) | PYOCTO_SMALL
    config["min_node_size_location"] = 0.5
    original = ref.load().StationSpecificVelocityModel1D(str(tmp_path), 1.0)
    orig = ref.associate(picks, stations, original, **config)
    model = compat.StationSpecificVelocityModel1D(tmp_path, 1.0)
    port = _port(picks, stations, model, legacy, **config)
    _compare(orig, port, exact=legacy)
    events = port[0]
    rows = match(events, truth)
    assert np.all(rows >= 0) and len(events) == len(truth)
    np.testing.assert_allclose(events["z"].iloc[rows], truth["z"], atol=0.75)


def test_search_above_station_tables(tmp_path):
    """PyOcto 0.2.2 searches above the top of its station tables (1 km of
    padding over stations 2 km up, so from 3 km above sea level) without a
    word, with NaN travel times there; OctoAssociator in legacy mode does
    the same, bit for bit, and associate_tables (in m) refuses (PORTING.md)."""
    stations = grid_stations(6, 5.0, elevation=2000.0)
    picks, _ = synthetic_picks(stations, 6, depth=(-1.8, -0.8), noise=0.01, seed=4)
    picks = picks[["station", "phase", "time"]]
    frame = pd.DataFrame({"depth": [0.0], "vp": [VP], "vs": [VS]})
    elevations = pd.DataFrame({"id": stations["id"], "elevation": 2000.0})
    compat.StationSpecificVelocityModel1D.create_model(
        frame, 0.5, 60.0, 15.0, 1.0, elevations, tmp_path
    )
    config = limits(stations, zlim=(-3.5, 10.0)) | PYOCTO_SMALL
    config["min_node_size_location"] = 0.5
    original = ref.load().StationSpecificVelocityModel1D(str(tmp_path), 1.0)
    orig = ref.associate(picks, stations, original, **config)
    model = compat.StationSpecificVelocityModel1D(tmp_path, 1.0)
    port = _port(picks, stations, model, True, **config)
    assert len(orig[0]) > 0
    _compare(orig, port, exact=True)
    native = limits_m(in_metres(stations), depth_range=(-3500.0, 10000.0)) | SMALL
    native["min_node_size_location"] = 500.0
    tables = po.StationTables.read(tmp_path)  # the same tables, natively
    with pytest.raises(ValueError, match="above the top of the velocity model's"):
        po.associate_tables(picks, in_metres(stations), tables, **native)


@pytest.mark.skipif(not (DATA / "picks").exists(), reason="SEIS_PYOCTO_SDIST not set")
@pytest.mark.parametrize("legacy", [True, False])
@pytest.mark.parametrize("kind", ["0d", "1d"])
def test_original_test_data(kind, legacy, tmp_path):
    """The original's tests/data, with the settings of its test_interface."""
    pyocto = ref.load()
    stations = pd.read_parquet(DATA / "stations")
    picks = pd.read_parquet(DATA / "picks")
    picks["time"] = picks["time"].apply(lambda x: x.timestamp())
    # the original's station projection (on its datum) for both
    crs = pyocto.OctoAssociator.get_crs(stations)
    stations = pyocto.OctoAssociator(
        (0, 1), (0, 1), (0, 1), pyocto.VelocityModel0D(7, 4, 2), 1, crs=crs
    ).transform_stations(stations.copy())
    config = dict(
        xlim=(-200.0, 200.0),
        ylim=(-400.0, 400.0),
        zlim=(0.0, 250.0),
        time_before=300.0,
        n_picks=10,
        n_p_picks=2,
        n_s_picks=2,
        n_p_and_s_picks=4,
        pick_match_tolerance=2.0,
    )
    if kind == "0d":
        args = (7.0, 4.0, 2.0)
    else:
        path = tmp_path / "graeber"
        layers = pd.read_csv(DATA / "graeber.csv")
        compat.VelocityModel1D.create_model(layers, 1.0, 400.0, 250.0, path)
        args = (str(path), 2.0)
    orig = ref.associate(picks, stations, (kind, *args), **config)
    model = (compat.VelocityModel0D if kind == "0d" else compat.VelocityModel1D)(*args)
    port = _port(picks, stations, model, legacy, **config)
    assert len(orig[0]) > 40
    _compare(orig, port, exact=legacy)


def test_projection_matches_pyproj():
    pyocto = ref.load()
    stations = pd.DataFrame(
        {
            "latitude": [-21.0, -20.2, -22.4],
            "longitude": [-69.5, -68.1, -70.3],
            "elevation": [100.0, 2500.0, 0.0],
        }
    )
    crs = pyocto.OctoAssociator.get_crs(stations)
    kw = dict(xlim=(0, 1), ylim=(0, 1), zlim=(0, 1), time_before=1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = pyocto.OctoAssociator(velocity_model=None, crs=crs, **kw)
        b = compat.OctoAssociator(velocity_model=None, crs=crs, **kw)
    sa = a.transform_stations(stations.copy())
    sb = b.transform_stations(stations.copy())
    np.testing.assert_allclose(sa[["x", "y", "z"]], sb[["x", "y", "z"]], atol=1e-9)
    ea = a.transform_events(sa.assign(z=5.0)[["x", "y", "z"]].copy())
    eb = b.transform_events(sa.assign(z=5.0)[["x", "y", "z"]].copy())
    np.testing.assert_allclose(ea, eb, atol=1e-9)
    fa = pyocto.OctoAssociator.from_area((-22, -20), (-70, -68), (0, 30), None, 60)
    fb = compat.OctoAssociator.from_area((-22, -20), (-70, -68), (0, 30), None, 60)
    np.testing.assert_allclose(fa.xlim, fb.xlim, atol=1e-6)
    np.testing.assert_allclose(fa.ylim, fb.ylim, atol=1e-6)


@pytest.mark.skipif(
    importlib.util.find_spec("pyrocko") is None, reason="pyrocko is not installed"
)
@pytest.mark.parametrize("solver", ["plfd", "fmm"])
def test_tables_against_pyrocko(tmp_path, solver):
    """pyrocko's first-order fast marching is slow on oblique paths (up to
    2.4% in a half-space, PORTING.md, deviation 8), where seis's tables
    are exact: on a gradient model the two differ by at most 0.25 s plus
    0.5% of the time, and seis's times are the shorter on average."""
    pyocto = ref.load()
    df = pd.DataFrame(
        {
            "depth": [0.0, 10.0, 35.0, 80.0],
            "vp": [5.8, 6.4, 8.0, 8.2],
            "vs": [3.4, 3.7, 4.5, 4.6],
        }
    )
    pyocto.VelocityModel1D.create_model(df, 1.0, 300.0, 100.0, tmp_path / "o")
    compat.VelocityModel1D.create_model(
        df, 1.0, 300.0, 100.0, tmp_path / "a", solver=solver
    )
    o = po.TravelTimeTable.read(tmp_path / "o")
    a = po.TravelTimeTable.read(tmp_path / "a")
    assert (o.nx, o.nz, o.grid_spacing) == (a.nx, a.nz, a.grid_spacing)
    for p in ("p_times", "s_times"):
        to, ta = getattr(o, p), getattr(a, p)
        assert np.all(np.abs(to - ta) <= 0.25 + 0.005 * to), p
        assert (ta - to).mean() < 0, p
