"""
NonLinLoc with 3D velocity models: ``travel_time_grids`` and ``locate``
with a model grid (:func:`seis.core.velocity.velocity_grid`). The
original Grid2Time on a 3D model is in ``tests/grids.rs``
(``laterally_varying_model_matches_original``); NLLoc on 3D grids in
``tests/oracle_tests/test_nonlinloc.py``.
"""

from __future__ import annotations

import inspect
import os
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from nll_helpers import MODEL, PROJECTION, is_mapped, stations, with_arrays
from shared import run_with_threads

from seis import examples
from seis.core.grid import geometry, projection_of
from seis.core.proj import Projection
from seis.core.velocity import layered_to_grid, velocity_grid
from seis.locate import nonlinloc as nll
from seis.locate.nonlinloc import core
from seis.locate.nonlinloc.core import _velocity_model
from seis.warnings import GridFailedWarning, PickSkippedWarning


@pytest.fixture(scope="module")
def ex():
    return examples.load("synthetic3d")


def fresh():
    return examples.load("synthetic3d")


def xy(projection, lat, lon):
    x, y = projection.to_xy(np.asarray(lat, float), np.asarray(lon, float))
    return np.column_stack([x, y])


def errors(catalog, truth, projection):
    """Epicentre (km), depth (km) and origin time (s) errors per event."""
    origins = [e.preferred_origin() for e in catalog]
    got = xy(projection, [o.latitude for o in origins], [o.longitude for o in origins])
    want = xy(projection, truth["latitude"], truth["longitude"])
    epi = np.hypot(*(got - want).T) / 1000.0
    depth = (np.array([o.depth for o in origins]) - truth["depth"].values) / 1000.0
    time = np.array([o.time - t for o, t in zip(origins, truth["time"], strict=True)])
    rms = np.array([o.quality.standard_error for o in origins])
    return epi, np.abs(depth), np.abs(time), rms


@pytest.mark.parametrize("solver", ["plfd", "fmm"])
def test_a_1d_model_on_the_grid_nodes_gives_the_1d_grids(solver):
    """A 1D model sampled onto the nodes of a 1D call's 3D grids
    (``velocity.layered_to_grid``) gives those grids exactly: the 3D path
    converts each cell velocity as Vel2Grid does."""
    sta = stations()
    kw = dict(grid_spacing=500.0, max_depth=8000.0, margin=4000.0, solver=solver)
    one = nll.travel_time_angle_grids(
        sta, MODEL, projection=PROJECTION, mode="3D", **kw
    )
    first = next(iter(one.values()))["time"]
    assert all(geometry(g["time"]) == geometry(first) for g in one.values())
    model = layered_to_grid(
        MODEL, first["x"].values, first["y"].values, first["depth"].values, PROJECTION
    )
    three = nll.travel_time_angle_grids(sta, model, solver=solver)
    assert list(three) == list(one) and len(one) == 16
    for key, g in one.items():
        xr.testing.assert_identical(three[key], g)
        assert three[key]["time"].attrs == g["time"].attrs
    # and in float32 the values are the float32 model's
    model32 = model.astype(np.float32)
    three32 = nll.travel_time_grids(sta, model32, solver=solver)
    for key, g in three32.items():
        assert np.abs(g.values - one[key]["time"].values).max() < 1e-4


def test_locations_recover_the_truth(ex):
    """``locate(catalog, inventory, velocity_model=model)`` with the
    defaults: grids on the model's nodes, the search over the model's
    volume. The picks are the model's (exact) travel times, so the
    locations are those of the events to the search's resolution, where
    the four-layer 1D model the 3D one perturbs is about 1 km off."""
    projection = projection_of(ex.model["vp"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = nll.locate(ex.catalog, ex.inventory, velocity_model=ex.model)
    epi, depth, time, rms = errors(out, ex.truth, projection)
    # measured 0.023 km, 0.067 km, 0.007 s, 0.0041 s
    assert epi.max() < 0.04 and depth.max() < 0.1
    assert time.max() < 0.012 and rms.max() < 0.006
    one_d = examples.load("synthetic").model
    out1 = nll.locate(ex.catalog, ex.inventory, velocity_model=one_d)
    epi1, _, _, rms1 = errors(out1, ex.truth, projection)
    assert epi1.min() > 0.5 and rms1.min() > 0.04


def test_default_search_spans_the_model(ex, monkeypatch):
    """The automatic search grid of a 3D model: the model's volume with
    ``search_spacing``, to ``max_depth``; the grids are on the model's nodes
    and in its frame."""
    seen = []
    real = core._locate

    def spy(*args, **kw):
        a = inspect.signature(real).bind(*args, **kw).arguments
        seen.append((a["grids"], a["search_grid"], a["params"]["projection"]))
        return real(*args, **kw)

    monkeypatch.setattr(core, "_locate", spy)
    cat = fresh().catalog
    nll.locate(cat, ex.inventory, velocity_model=ex.model, search_spacing=2000.0)
    nll.locate(cat, ex.inventory, velocity_model=ex.model, max_depth=20500.0)
    (grids, search, frame), (_, deeper, _) = seen
    assert search == ([46, 46, 14], [-45000.0, -45000.0, -1000.0], [2000.0] * 3)
    assert deeper == ([91, 91, 22], [-45000.0, -45000.0, -1000.0], [1000.0] * 3)
    assert frame == projection_of(ex.model["vp"])
    assert len(grids) == 32
    for g in grids:
        assert geometry(g["time"]) == geometry(ex.model["vp"])
        assert projection_of(g["time"]) == frame


def test_a_given_search_grid_inside_the_model(ex):
    search = ([21, 21, 16], [-10000.0, -10000.0, 0.0], [1000.0] * 3)
    out = nll.locate(
        ex.catalog, ex.inventory, velocity_model=ex.model, search_grid=search
    )
    epi, depth, _, _ = errors(out, ex.truth, projection_of(ex.model["vp"]))
    assert epi.max() < 0.04 and depth.max() < 0.1


def test_invalid_3d_arguments(ex):
    sta, model = ex.inventory, ex.model
    cat = ex.catalog
    other = "AZIMUTHAL_EQUIDIST WGS-84 41 -120 0"
    for kw, match in [
        (dict(grid_spacing=1000.0), "grid_spacing and margin"),
        (dict(margin=5000.0), "grid_spacing and margin"),
        (dict(projection=other), "not the frame"),
        (dict(max_depth=30000.0), "max_depth 30000.0 is outside"),
        (dict(max_depth=-1000.0), "max_depth -1000.0 is outside"),
        (
            dict(search_grid=([10, 10, 10], [40000.0, 0.0, 0.0], [1000.0] * 3)),
            "search_grid x 40000.0 to 49000.0 m",
        ),
        (
            dict(search_grid=([10, 10, 10], [0.0, 0.0, 20000.0], [1000.0] * 3)),
            "search_grid depth",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            nll.locate(cat, sta, velocity_model=model, **kw)
    # the model's own frame is accepted, as text or object
    nll.locate(
        cat[:1], sta, velocity_model=model, projection=projection_of(model["vp"])
    )
    for kw, match in [
        (dict(mode="2D"), "needs mode='3D'"),
        (dict(projection=other), "not the frame"),
        (dict(phases=["P", "Pn"]), "phase must be 'P' or 'S'"),
        (dict(grid_spacing=1000.0, top=0.0), "grid_spacing, top: a 3D"),
        (dict(max_distance=10000.0), "max_distance: a 3D"),
    ]:
        with pytest.raises(ValueError, match=match):
            nll.travel_time_angle_grids(sta, model, **kw)
    with pytest.raises(ValueError, match="phase S needs vs"):
        nll.travel_time_angle_grids(sta, model[["vp"]])
    stretched = velocity_grid(
        model["vp"].values[:, :, :10],
        model["vs"].values[:, :, :10],
        x=model["x"].values,
        y=model["y"].values,
        depth=np.arange(10) * 500.0,
        projection=model.attrs["projection"],
    )
    with pytest.raises(ValueError, match="equal spacings"):
        nll.travel_time_angle_grids(sta, stretched)
    with pytest.raises(ValueError, match="equal spacings"):
        nll.locate(cat, sta, velocity_model=stretched)


def test_stations_outside_the_model(ex):
    """A station outside the model has no grid (``GridFailedWarning``); its
    picks are dropped and the events are located from the others."""
    small = ex.model.isel(x=slice(30, 61), y=slice(30, 61))  # -15 to 15 km
    with pytest.warns(
        GridFailedWarning,
        match=r"at \[-?\d+\.\d+, -?\d+\.\d+, -?\d+\.\d+\] m is not inside the model",
    ):
        grids = nll.travel_time_angle_grids(ex.inventory, small, phases=["P"])
    assert 0 < len(grids) < 16
    with (
        pytest.warns(GridFailedWarning),
        pytest.warns(PickSkippedWarning, match="no_grid"),
    ):
        out = nll.locate(fresh().catalog, ex.inventory, velocity_model=small)
    epi, depth, _, _ = errors(out, ex.truth, projection_of(small["vp"]))
    assert epi.max() < 0.1 and depth.max() < 0.3


def test_a_p_only_model(ex):
    """With ``vp`` alone, S picks have no grid and are dropped."""
    with pytest.warns(PickSkippedWarning, match="no_grid"):
        out, arrays = with_arrays(
            nll.locate, fresh().catalog, ex.inventory, velocity_model=ex.model[["vp"]]
        )
    # 16 stations, P picks alone
    assert (arrays["status"] == 0).all() and arrays["used_phase_count"].max() == 16
    epi, depth, _, _ = errors(out, ex.truth, projection_of(ex.model["vp"]))
    assert epi.max() < 0.1 and depth.max() < 0.3


def test_cropped_mapped_grids_are_borrowed(ex, tmp_path, monkeypatch):
    """Grids written to files, memory-mapped and cropped with ``isel`` reach
    the location without a copy (strided views of the maps)."""
    written = nll.travel_time_angle_grids(ex.inventory, ex.model, directory=tmp_path)
    cropped = [
        g.isel(x=slice(2, -2), y=slice(3, -3), depth=slice(1, None))
        for g in written.values()
    ]
    times = [g["time"].values for g in cropped]
    assert all(is_mapped(t) and not t.flags.c_contiguous for t in times)
    addresses = []
    real = core._locate

    def spy(*args, **kw):
        out = real(*args, **kw, _debug_input_addresses=True)
        addresses.append(out.pop("_input_addresses"))
        return out

    monkeypatch.setattr(core, "_locate", spy)
    search = ([41, 41, 20], [-20000.0, -20000.0, 0.0], [1000.0] * 3)
    out = nll.locate(ex.catalog, ex.inventory, grids=cropped, search_grid=search)
    (a,) = addresses
    for i, t in enumerate(times):
        assert a[f"grid_times[{i}]"] == t.ctypes.data  # float32
    epi, depth, _, _ = errors(out, ex.truth, projection_of(ex.model["vp"]))
    assert epi.max() < 0.04 and depth.max() < 0.1


SCRIPT = """
import pickle, sys, warnings
import numpy as np
from nll_helpers import with_arrays
from seis import examples
from seis.locate import nonlinloc as nll
warnings.simplefilter("ignore")
solver = {solver!r}
ex = examples.load("synthetic3d")
grids = nll.travel_time_angle_grids(ex.inventory, ex.model, solver=solver)
_, arrays = with_arrays(
    nll.locate, ex.catalog, ex.inventory, velocity_model=ex.model, solver=solver,
    keep_scatter=True,
)
arrays["search_info"] = arrays["search_info"].to_pylist()
times = [g["time"].values for g in grids.values()]
angles = [g["angles"].values for g in grids.values()]
sys.stdout.buffer.write(pickle.dumps((arrays, times, angles)))
"""


@pytest.mark.parametrize("solver", ["plfd", "fmm"])
def test_thread_count_does_not_change_3d_results(solver):
    # tests/nonlinloc (nll_helpers), and tests for shared.py
    here = os.path.dirname(os.path.abspath(__file__))
    script = SCRIPT.format(solver=solver)
    (arrays, times, _), _ = run_with_threads(script, path=[here, os.path.dirname(here)])
    assert len(times) == 32 and (arrays["status"] == 0).all()


def small_model(x0: float = 100.0, n: int = 4, spacing: float = 0.1):
    """A homogeneous model whose node coordinates are inferred with
    rounding (x from ``x0``)."""
    x = x0 + spacing * np.arange(n)
    return velocity_grid(
        np.full((n, n, n), 5.0),
        1.75,
        x=x,
        y=spacing * np.arange(n),
        depth=spacing * np.arange(n),
        projection=PROJECTION,
    )


def test_spacings_rounded_from_the_node_coordinates():
    """Spacings inferred from node coordinates differ in their last bits;
    the model is still cubic, and the automatic search keeps every plane of
    nodes."""
    model = small_model()
    _, sp, _ = geometry(model["vp"])
    assert sp[0] != sp[1]
    sta = pd.DataFrame(
        dict(network="XX", station=["A"], latitude=[40.0], longitude=[-120.0])
    )
    x, y = PROJECTION.to_latlon(np.array([100.1]), np.array([0.1]))
    sta = sta.assign(latitude=x, longitude=y, elevation=[0.0])
    grids = nll.travel_time_angle_grids(sta, model)
    g = grids["XX_A_--", "P"]["time"]
    assert g.shape == (4, 4, 4) and geometry(g)[1] == (sp[0],) * 3
    _, *bounds, _ = _velocity_model(model, None)
    assert core._model_search_grid(bounds, None, None, sp[0]) == (
        [4, 4, 4],
        bounds[0],
        [sp[0]] * 3,
    )
    # a search spacing that does not fit keeps the nodes inside
    shape = core._model_search_grid(bounds, None, None, 0.25)[0]
    assert shape == [2, 2, 2]


def test_model_checks(ex):
    model = ex.model
    rotated = model.assign(
        vs=model["vs"].assign_attrs(
            projection=Projection.from_trans(
                "AZIMUTHAL_EQUIDIST WGS-84 40 -120 90"
            ).to_string()
        )
    )
    with pytest.raises(ValueError, match="vs is in projection"):
        nll.travel_time_angle_grids(ex.inventory, rotated)
    with pytest.raises(ValueError, match="vs is in projection"):
        nll.locate(ex.catalog, ex.inventory, velocity_model=rotated)
    # variables without a grid_type are velocity grids
    bare = model.copy()
    for v in bare.data_vars.values():
        del v.attrs["grid_type"]
    assert len(nll.travel_time_angle_grids(ex.inventory, bare, phases=["P"])) == 16
    # sizes are checked before any value is looked at
    huge = np.broadcast_to(np.float32(5.0), (2048, 2048, 64))
    big = xr.Dataset({"vp": (("x", "y", "depth"), huge)}, attrs=model.attrs)
    with pytest.raises(ValueError, match="more than 134217728 nodes"):
        nll.travel_time_angle_grids(ex.inventory, big)
    # the model's bounds are checked also without events to locate
    with pytest.raises(ValueError, match=r"max_depth 100000\.0 is outside"):
        nll.locate(
            ex.catalog[:0], ex.inventory, velocity_model=model, max_depth=100000.0
        )


def test_control_inputs_without_a_projection():
    """``TRANS NONE`` (or none) is the identity projection, which passed on
    keeps rectangular coordinates."""
    inputs = nll.io.read_control_inputs(text="TRANS NONE\n")
    p = inputs["projection"]
    assert (
        p.kind == "identity" and nll.io.read_control_inputs(text="")["projection"] == p
    )
    sta = pd.DataFrame(
        dict(
            network="XX",
            station=["A"],
            latitude=[2.0],
            longitude=[1.0],
            elevation=[0.0],
        )
    )
    grids = nll.travel_time_angle_grids(
        sta, MODEL, projection=p, grid_spacing=500.0, margin=2000.0, max_depth=3000.0
    )
    # the identity takes the degrees as NonLinLoc's km (TRANS NONE)
    assert grids["XX_A_--", "P"].attrs["source"][:2] == (1000.0, 2000.0)


def test_dataset_phases_select_grids():
    """A grid Dataset's own phase is known to the pick-phase selection, as
    to the location."""
    g = nll.travel_time_angle_grids(stations(), MODEL, projection=PROJECTION)[
        "XX_S00_--", "P"
    ]
    g = g.assign(time=g["time"].copy())
    del g["time"].attrs["phase"]
    g.attrs["phase"] = "Pb"
    assert "Pb" in core._known_phases([g], None)
