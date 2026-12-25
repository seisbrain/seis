"""
NonLinLoc with 3D velocity models: ``travel_time_grids`` and ``locate``
with a model grid (:func:`seis.core.velocity.velocity_grid`). The
original Grid2Time on a 3D model is in ``tests/grids.rs``
(``laterally_varying_model_matches_original``); NLLoc on 3D grids in
``tests/oracle_tests/test_nonlinloc.py``.
"""

from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
import pytest
from nll_helpers import MODEL, PROJECTION, stations, with_arrays
from seis._seis import nonlinloc as _nll
from shared import assert_mapped, assert_same_grids, by_station, load, run_with_threads

from seis import Patch, Spool, examples
from seis.core.grid import geometry, projection_of
from seis.core.proj import Projection
from seis.core.velocity import layered_to_grid, old_form, velocity_grid
from seis.locate import nonlinloc as nll
from seis.locate.nonlinloc import core
from seis.locate.nonlinloc.core import _velocity_model
from seis.warnings import (
    FitFailedWarning,
    LocationFailedWarning,
    PickSkippedWarning,
)


@pytest.fixture(scope="module")
def ex():
    return load("synthetic3d")


def fresh():
    return load("synthetic3d")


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


def test_a_1d_model_on_the_grid_nodes_gives_the_1d_grids():
    """A 1D model sampled onto the nodes of a 1D call's 3D grids
    (``velocity.layered_to_grid``) gives those grids exactly: the 3D path
    converts each cell velocity as Vel2Grid does."""
    sta = stations()
    kw = dict(grid_spacing=500.0, depth_max=8000.0, margin=4000.0)
    one = nll.travel_time_grids(
        sta,
        MODEL,
        settings={"projection": PROJECTION, "grid_mode": "3D"},
        angles=True,
        **kw,
    )
    first = one[0]
    assert all(geometry(g) == geometry(first) for g in one)
    model = layered_to_grid(MODEL, *map(first.get_array, first.dims), PROJECTION)
    three = nll.travel_time_grids(sta, model, angles=True)
    assert len(one) == 32
    assert_same_grids(three, one)
    # and in float32 the values are the float32 model's
    model32 = Spool([v.update(v.data.astype(np.float32)) for v in model])
    three32 = nll.travel_time_grids(sta, model32)
    times = one.select(grid_type="TIME")
    for g, want in zip(three32, times, strict=True):
        assert np.abs(g.data - want.data).max() < 1e-4


def test_locations_recover_the_truth(ex):
    """``locate(catalog, inventory, velocity_model=model)`` with the
    defaults: grids on the model's nodes, the search over the model's
    volume. The picks are the model's (exact) travel times, so the
    locations are those of the events to the search's resolution, where
    the four-layer 1D model the 3D one perturbs is about 1 km off."""
    projection = projection_of(ex.model.patches["vp"])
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
    ``search_spacing``, to ``depth_max``; the grids are on the model's nodes
    and in its frame."""
    seen = searches(monkeypatch)
    cat = fresh().catalog
    nll.locate(
        cat, ex.inventory, velocity_model=ex.model, settings={"search_spacing": 4000.0}
    )
    nll.locate(cat, ex.inventory, velocity_model=ex.model, depth_max=20500.0)
    (search, kw), (deeper, _) = seen
    assert search == (
        [24, 24, 8],
        [-45000.0, -45000.0, -1000.0],
        [90000.0 / 23] * 2 + [26000.0 / 7],
    )
    assert deeper == (
        [91, 91, 23],
        [-45000.0, -45000.0, -1000.0],
        [1000.0] * 2 + [21500.0 / 22],
    )
    assert kw["projection"] == projection_of(ex.model.patches["vp"])
    assert len(kw["grid_times"]) == 32
    origin, spacing, shape = geometry(ex.model.patches["vp"])
    assert all(t.shape == shape for t in kw["grid_times"])
    assert np.all(kw["grid_origin"] == origin)
    assert np.all(kw["grid_spacing"] == spacing)


@pytest.fixture(scope="module")
def model_grids(ex):
    return nll.travel_time_grids(ex.inventory, ex.model, angles=True)


def searches(monkeypatch) -> list:
    """The search grid of each location from here on, and what else goes to the
    binding."""
    seen = []
    real = _nll.locate

    def spy(*args, **kw):
        names = ("search_shape", "search_origin", "search_spacing")
        seen.append((tuple(kw[n] for n in names), kw))
        return real(*args, **kw)

    monkeypatch.setattr(_nll, "locate", spy)
    return seen


def caught(category, *args, **kw) -> tuple:
    """The catalog that ``locate`` gives and its one warning of ``category``."""
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        out = nll.locate(*args, **kw)
    [said] = [str(w.message) for w in record if w.category is category]
    return out, said


def part(grids, **ranges):
    """``grids`` cut to the ranges (m) of their dims."""
    return [g.select(**ranges) for g in grids]


def by_halves_of_the_stations(grids):
    labels = sorted({g.attrs["station"] for g in grids})
    half = len(labels) // 2
    return grids.select(station=labels[:half]), grids.select(station=labels[half:])


def test_the_search_covers_the_grids_of_a_3d_model(ex, model_grids, monkeypatch):
    """``grids=`` of a 3D model are searched as ``velocity_model=`` is: all of
    their volume, and no pick is dropped."""
    seen = searches(monkeypatch)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = nll.locate(ex.catalog, ex.inventory, grids=model_grids)
        nll.locate(ex.catalog, ex.inventory, velocity_model=ex.model)
    epi, depth, _, _ = errors(out, ex.truth, projection_of(ex.model.patches["vp"]))
    assert len(epi) == 12 and epi.max() < 0.04 and depth.max() < 0.1
    assert seen[0][0] == seen[1][0]


def test_the_search_ends_at_the_area_that_all_grids_share(ex, model_grids, monkeypatch):
    """3D grids of different areas: the search covers what they share, so
    every pick is used, the stations outside it included. An event beyond is
    rejected at a side."""
    seen = searches(monkeypatch)
    one, other = by_halves_of_the_stations(model_grids)
    west, south = part(one, x=(None, 3000.0)), part(other, y=(None, -1000.0))
    out, said = caught(
        LocationFailedWarning, ex.catalog, ex.inventory, grids=[*west, *south]
    )
    [((shape, origin, spacing), _)] = seen
    ends = [o + (n - 1) * s for n, o, s in zip(shape, origin, spacing, strict=True)]
    assert ends[:2] == [3000.0, -1000.0]
    frame = projection_of(ex.model.patches["vp"])
    x, y = xy(frame, ex.truth["latitude"], ex.truth["longitude"]).T
    inside = (x < ends[0] - 1000.0) & (y < ends[1] - 1000.0)
    beyond = (x > ends[0] + 1000.0) | (y > ends[1] + 1000.0)
    assert inside.any() and beyond.any()
    origins = [e.preferred_origin() for e in out]
    for k in np.flatnonzero(inside):
        assert origins[k].quality.used_phase_count == len(ex.catalog[k].picks)
        got = xy(frame, [origins[k].latitude], [origins[k].longitude])
        assert np.hypot(*(got[0] - (x[k], y[k]))) < 100.0
    assert "(east)" in said and "(north)" in said


@pytest.mark.parametrize("first, last", [(-10000.0, 10000.0), (0.0, 0.0)])
def test_grids_that_share_no_volume(ex, model_grids, first, last):
    """Apart, or with a side in common."""
    one, other = by_halves_of_the_stations(model_grids)
    apart = [*part(one, x=(None, first)), *part(other, x=(last, None))]
    with pytest.raises(ValueError, match="grids: the 3D grids share no volume"):
        nll.locate(ex.catalog, ex.inventory, grids=apart)


def test_the_last_node_is_inside_in_the_km_of_the_locator(ex, monkeypatch):
    """The last y of these grids, 31000 m, is 30.999999999999993 km as the
    locator computes it: a search node at 31 km was beyond, and every pick
    dropped."""
    seen = searches(monkeypatch)
    y = -32000.0 + 1400.0 * np.arange(46)
    depth = -1000.0 + 1400.0 * np.arange(20)
    vp = np.full((46, 46, 20), 6000.0)
    frame = projection_of(ex.model.patches["vp"])
    model = velocity_grid(vp, vp / 1.73, x=y, y=y, depth=depth, projection=frame)
    grids = nll.travel_time_grids(ex.inventory, model, angles=True)
    for kw in (dict(grids=grids), dict(velocity_model=model)):
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            nll.locate(ex.catalog, ex.inventory, **kw)
        dropped = [str(w.message) for w in record if w.category is PickSkippedWarning]
        assert not any("grid_too_small" in said for said in dropped)
    assert [s[0][0][1] for s in seen] == [64, 64]


def test_a_given_search_grid_beyond_the_grids(ex, model_grids):
    search = ([61, 41, 16], [-60000.0, -20000.0, 0.0], [2000.0, 1000.0, 1000.0])
    extent = "x -60000 to 60000 m, y -20000 to 20000 m and depth 0 to 15000 m"
    with pytest.raises(
        ValueError, match=f"none reaches all .* is {extent}.* search_grid$"
    ):
        nll.locate(
            ex.catalog,
            ex.inventory,
            grids=model_grids,
            settings={"search_grid": search},
        )


def test_a_given_search_grid_inside_the_model(ex):
    search = ([21, 21, 16], [-10000.0, -10000.0, 0.0], [1000.0] * 3)
    out = nll.locate(
        ex.catalog,
        ex.inventory,
        velocity_model=ex.model,
        settings={"search_grid": search},
    )
    epi, depth, _, _ = errors(out, ex.truth, projection_of(ex.model.patches["vp"]))
    assert epi.max() < 0.04 and depth.max() < 0.1


def test_invalid_3d_arguments(ex):
    sta, model = ex.inventory, ex.model
    cat = ex.catalog
    other = "AZIMUTHAL_EQUIDIST WGS-84 41 -120 0"
    for kw, match in [
        (dict(settings={"projection": other}), "not the frame"),
        (dict(depth_max=30000.0), "depth_max: 30000.0 is outside"),
        (dict(depth_max=-1000.0), "depth_max: -1000.0 is outside"),
        (
            dict(
                settings={
                    "search_grid": ([10, 10, 10], [40000.0, 0.0, 0.0], [1000.0] * 3)
                }
            ),
            "search_grid: x 40000.0 to 49000.0 m",
        ),
        (
            dict(
                settings={
                    "search_grid": ([10, 10, 10], [0.0, 0.0, 20000.0], [1000.0] * 3)
                }
            ),
            "search_grid: depth",
        ),
    ]:
        with pytest.raises(ValueError, match=match):
            nll.locate(cat, sta, velocity_model=model, **kw)
    # the model's own frame is accepted, as text or object
    nll.locate(
        cat[:1],
        sta,
        velocity_model=model,
        settings={"projection": projection_of(model.patches["vp"])},
    )
    for kw, match in [
        (dict(settings={"projection": other}), "not the frame"),
        (dict(phases=["P", "Pn"]), "phase: must be 'P' or 'S'"),
    ]:
        with pytest.raises(ValueError, match=match):
            nll.travel_time_grids(sta, model, **kw, angles=True)
    with pytest.raises(ValueError, match="phase S needs vs"):
        nll.travel_time_grids(sta, old_form(model).select(quantity="vp"), angles=True)
    stretched = velocity_grid(
        *(v.data[:, :, :10] for v in model.patches.values()),
        x=model.patches["vp"].get_array("x"),
        y=model.patches["vp"].get_array("y"),
        depth=np.arange(10) * 500.0,
        projection=projection_of(model.patches["vp"]),
    )
    with pytest.raises(ValueError, match="equal spacings"):
        nll.travel_time_grids(sta, stretched, angles=True)
    with pytest.raises(ValueError, match="equal spacings"):
        nll.locate(cat, sta, velocity_model=stretched)


def test_stations_outside_the_model(ex):
    """A station outside the model has no grid (``FitFailedWarning``); its
    picks are dropped and the events are located from the others."""
    small = old_form(ex.model).select(x=(-15000.0, 15000.0), y=(-15000.0, 15000.0))
    with pytest.warns(
        FitFailedWarning,
        match=r"at \[-?\d+\.\d+, -?\d+\.\d+, -?\d+\.\d+\] m is not inside the model",
    ):
        grids = nll.travel_time_grids(ex.inventory, small, phases=["P"], angles=True)
    assert 0 < len(by_station(grids)) < 16
    with (
        pytest.warns(FitFailedWarning),
        pytest.warns(PickSkippedWarning, match="no_grid"),
    ):
        out = nll.locate(fresh().catalog, ex.inventory, velocity_model=small)
    epi, depth, _, _ = errors(out, ex.truth, projection_of(small[0]))
    assert epi.max() < 0.1 and depth.max() < 0.3


def test_a_p_only_model(ex):
    """With ``vp`` alone, S picks have no grid and are dropped."""
    with pytest.warns(PickSkippedWarning, match="no_grid"):
        out, arrays = with_arrays(
            nll.locate,
            fresh().catalog,
            ex.inventory,
            velocity_model=old_form(ex.model)[:1],
        )
    # 16 stations, P picks alone
    assert (arrays["status"] == 0).all() and arrays["used_phase_count"].max() == 16
    epi, depth, _, _ = errors(out, ex.truth, projection_of(ex.model.patches["vp"]))
    assert epi.max() < 0.1 and depth.max() < 0.3


def test_cropped_mapped_grids_are_borrowed(ex, tmp_path, monkeypatch):
    """Grids written to files, memory-mapped and cropped with ``select`` reach
    the location without a copy (strided views of the maps)."""
    written = nll.travel_time_grids(
        ex.inventory, ex.model, directory=tmp_path, angles=True
    )
    cropped = written.select(
        x=(-43000.0, 43000.0), y=(-42000.0, 42000.0), depth=(0.0, None)
    )
    assert cropped[0].shape == (87, 85, 26)
    times = [g.data for g in cropped.select(grid_type="TIME")]
    for t in times:
        assert_mapped(t)
        assert not t.flags.c_contiguous
    addresses = []
    real = _nll.locate

    def spy(*args, **kw):
        out = real(*args, **kw, _debug_input_addresses=True)
        addresses.append(out.pop("_input_addresses"))
        return out

    monkeypatch.setattr(_nll, "locate", spy)
    search = ([41, 41, 20], [-20000.0, -20000.0, 0.0], [1000.0] * 3)
    out = nll.locate(
        ex.catalog, ex.inventory, grids=cropped, settings={"search_grid": search}
    )
    (a,) = addresses
    for i, t in enumerate(times):
        assert a[f"grid_times[{i}]"] == t.ctypes.data  # float32
    epi, depth, _, _ = errors(out, ex.truth, projection_of(ex.model.patches["vp"]))
    assert epi.max() < 0.04 and depth.max() < 0.1


SCRIPT = """
import pickle, sys, warnings
import numpy as np
from nll_helpers import with_arrays
from seis import examples
from seis.locate import nonlinloc as nll
warnings.simplefilter("ignore")
ex = examples.load("synthetic3d")
grids = nll.travel_time_grids(ex.inventory, ex.model, angles=True)
_, arrays = with_arrays(
    nll.locate, ex.catalog, ex.inventory, velocity_model=ex.model,
)
arrays["search_info"] = arrays["search_info"].to_pylist()
times = [g.data for g in grids.select(grid_type="TIME")]
angles = [g.data for g in grids.select(grid_type="ANGLE")]
sys.stdout.buffer.write(pickle.dumps((arrays, times, angles)))
"""


def test_thread_count_does_not_change_3d_results():
    # tests/nonlinloc (nll_helpers), and tests for shared.py
    here = os.path.dirname(os.path.abspath(__file__))
    (arrays, times, _), _ = run_with_threads(SCRIPT, path=[here, os.path.dirname(here)])
    assert len(times) == 32 and list(arrays["status"]) == [0] * 12


def small_model(x0: float = 100.0, n: int = 4, spacing: float = 0.1):
    """A homogeneous model whose node coordinates are inferred with
    rounding (x from ``x0``)."""
    x = x0 + spacing * np.arange(n)
    return velocity_grid(
        np.full((n, n, n), 5000.0),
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
    _, sp, _ = geometry(model[0])
    assert sp[0] != sp[1]
    sta = pd.DataFrame(
        dict(network="XX", station=["A"], latitude=[40.0], longitude=[-120.0])
    )
    x, y = PROJECTION.to_latlon(np.array([100.1]), np.array([0.1]))
    sta = sta.assign(latitude=x, longitude=y, elevation=[0.0])
    grids = nll.travel_time_grids(sta, model, angles=True)
    [g] = grids.select(phase="P", grid_type="TIME")
    assert g.shape == (4, 4, 4) and geometry(g)[1] == (sp[0],) * 3
    _, *bounds, _ = _velocity_model(model, None)
    volume = core._shared_volume([bounds])
    lo, hi = core._in_volume(volume, None)
    shape, origin, step = core._box(lo, hi, sp[0])
    assert shape == [4, 4, 4] and origin == bounds[0]
    assert step == pytest.approx([sp[0]] * 3)
    # a search spacing that does not fit reaches the last node too
    shape, _, step = core._box(lo, hi, 0.25)
    assert shape == [3, 3, 3] and step == pytest.approx([1.5 * sp[0]] * 3)


def test_model_checks(ex):
    model = ex.model
    vp, vs = model.patches.values()
    other = Projection.from_trans("SIMPLE 40 -120 90").to_string()
    rotated = Spool([vp, vs.update_attrs(projection=other)])
    with pytest.raises(ValueError, match="need one projection"):
        nll.travel_time_grids(ex.inventory, rotated, angles=True)
    with pytest.raises(ValueError, match="need one projection"):
        nll.locate(ex.catalog, ex.inventory, velocity_model=rotated)
    # sizes are checked before any value is looked at
    huge = np.broadcast_to(np.float32(5000.0), (2048, 2048, 64))
    axes = {d: np.arange(float(n)) for d, n in zip(vp.dims, huge.shape, strict=True)}
    big = Spool([Patch(huge, axes, vp.dims, vp.attrs)])
    with pytest.raises(ValueError, match="nodes"):
        nll.travel_time_grids(ex.inventory, big, angles=True)
    # the model's bounds are checked also without events to locate
    with pytest.raises(ValueError, match=r"depth_max: 100000\.0 is outside"):
        nll.locate(
            ex.catalog[:0], ex.inventory, velocity_model=model, depth_max=100000.0
        )


def test_grids_without_a_projection():
    """The identity takes the degrees as NonLinLoc's km (``TRANS NONE``)."""
    sta = pd.DataFrame(
        dict(
            network="XX",
            station=["A"],
            latitude=[2.0],
            longitude=[1.0],
            elevation=[0.0],
        )
    )
    grids = nll.travel_time_grids(
        sta, MODEL, settings={"projection": "NONE"}, margin=2000.0, depth_max=3000.0
    )
    assert grids[0].attrs["source"][:2] == (1000.0, 2000.0)


def test_the_phase_of_a_grid_selects_picks():
    """A grid's own phase is known to the pick-phase selection, as to the
    location."""
    [g] = nll.travel_time_grids(stations(), MODEL, phases=["P"], labels=["XX_S00_--"])
    pairs = core._grid_pairs([g.update_attrs(phase="Pb")])
    assert "Pb" in core._known_phases(pairs, None)
    # a grid without one is refused
    with pytest.raises(ValueError, match="travel-time grids with a phase"):
        core._grid_pairs([g.update_attrs(phase=None)])
