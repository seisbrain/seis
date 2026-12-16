"""GrowClust3D on travel-time grids of NonLinLoc (``aseis.nonlinloc``):
grids computed in NonLinLoc's frames, and ``relocate`` with a 3D velocity
model, against synthetic truth."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import xarray as xr
from growclust_helpers import VPVS, heterogeneous_dataset, relative_error, with_arrays

from aseis import examples
from aseis.core.grid import station_label, travel_time
from aseis.core.proj import Projection
from aseis.core.velocity import layered_model, layered_to_grid, velocity_grid
from aseis.growclust import MissingStationWarning, relocate
from aseis.nonlinloc import (
    GridFailedWarning,
    travel_time_angle_grids,
    travel_time_grids,
)

#: The frame of the medium below: the dataset's (36°N 117°W, rotated 20°)
#: in NonLinLoc's TRANS_MERC.
MEDIUM = Projection.from_trans("TRANS_MERC WGS-84 36 -117 20")
#: Nodes (m) of the model grids, in each frame: the stations (up to
#: 35000 m from the origin) and the cluster (8000 m deep).
AXIS = np.arange(-36000.0, 36250.0, 500.0)
DEPTH = np.arange(-1000.0, 14250.0, 500.0)


def medium(projection: Projection) -> tuple[np.ndarray, np.ndarray]:
    """P and S velocities on the nodes of ``projection``: 5500 m/s rising
    0.05 m/s per m of depth, 40 % faster per 30000 m toward +x of
    :data:`MEDIUM` (the same geographic field in every frame)."""
    x, y = np.meshgrid(AXIS, AXIS, indexing="ij")
    lat, lon = projection.to_latlon(x.ravel(), y.ravel())
    east, _ = MEDIUM.to_xy(lat, lon)
    lateral = 1.0 + 0.4 * np.clip(east.reshape(x.shape), -30000, 30000) / 30000.0
    vp = (5500.0 + 0.05 * DEPTH)[None, None, :] * lateral[:, :, None]
    return vp, vp / VPVS


def grids_in(projection: Projection, stations) -> dict:
    vp, vs = medium(projection)
    model = velocity_grid(vp, vs, x=AXIS, y=AXIS, depth=DEPTH, projection=projection)
    return travel_time_grids(stations, model, phases=("P",))


@pytest.fixture(scope="module")
def case():
    """The geometry of the GrowClust3D tests (8 stations up to 35000 m from
    a 3000 m cluster) with differential times from NonLinLoc's grids of the
    medium in its own frame, interpolated at the true hypocentres."""
    data = heterogeneous_dataset()
    truth_grids = grids_in(MEDIUM, data["stations"])
    x, y, z = data["true_xyz"].T
    rng = np.random.default_rng(5)
    times = {
        label[0].split("_")[1]: travel_time(g, x, y, z)
        for label, g in truth_grids.items()
    }
    dts = data["dts"].copy()
    e1 = dts["event_id_1"].str.removeprefix("smi:local/e").astype(int).to_numpy()
    e2 = dts["event_id_2"].str.removeprefix("smi:local/e").astype(int).to_numpy()
    p = np.array(
        [
            times[s][a] - times[s][b]
            for s, a, b in zip(dts["station"], e1, e2, strict=True)
        ]
    )
    factor = np.where(dts["phase"] == "S", VPVS, 1.0)
    dts["dt"] = p * factor + rng.normal(0, 0.002, len(dts))
    return data, dts


@pytest.mark.parametrize(
    "frame",
    [
        "TRANS_MERC WGS-84 36 -117 20",
        "AZIMUTHAL_EQUIDIST WGS-84 36 -117 20",
        "SIMPLE 36 -117 20",
    ],
)
def test_nonlinloc_grids_in_its_frames(case, frame):
    """Grids of the medium computed by NonLinLoc in each frame: the truth
    is recovered within the bound of GrowClust's own synthetic grids
    (``test_three_d_grids_beat_a_one_d_model``, 60 m), and better than
    with the 1D model of the medium at the origin. Measured: 33 m
    (TRANS_MERC, the truth's frame), 40 (AZIMUTHAL_EQUIDIST), 38
    (SIMPLE); the 1D model 160 in each."""
    data, dts = case
    projection = Projection.from_trans(frame)
    grids = grids_in(projection, data["stations"])
    assert {g.attrs["projection"] for g in grids.values()} == {projection.to_string()}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat, res = with_arrays(
            relocate,
            data["catalog"],
            data["stations"],
            dts,
            grids=grids,
            vpvs_factor=VPVS,
        )
    assert (res["events"]["cluster_size"] == 12).all()
    # the grids, not a table grid, gave the travel times
    grid = ("tt_dep0", "tt_dep1", "tt_ddep", "tt_del0", "tt_del1", "tt_ddel")
    assert {res["settings"][k] for k in grid} == {None}
    x, y = projection.to_xy(
        np.array([e.preferred_origin().latitude for e in cat]),
        np.array([e.preferred_origin().longitude for e in cat]),
    )
    depth = np.array([e.preferred_origin().depth for e in cat])
    tx, ty = projection.to_xy(*data["projection"].to_latlon(*data["true_xyz"][:, :2].T))
    truth = np.column_stack([tx, ty, data["true_xyz"][:, 2]])
    err = relative_error(np.column_stack([x, y, depth]), truth)
    assert err < 60.0, err
    # The 1D model of the medium at the origin (x = 0).
    one_d = layered_model(
        depth=DEPTH[2:],
        vp=5500.0 + 0.05 * DEPTH[2:],
        vs=(5500.0 + 0.05 * DEPTH[2:]) / VPVS,
    )
    cat1 = relocate(data["catalog"], data["stations"], dts, one_d)
    o = [e.preferred_origin() for e in cat1]
    x1, y1 = projection.to_xy(
        np.array([v.latitude for v in o]), np.array([v.longitude for v in o])
    )
    err1 = relative_error(np.column_stack([x1, y1, [v.depth for v in o]]), truth)
    assert err1 > 3 * err, (err1, err)


def north(station, degrees: float) -> None:
    """Move a station and its channels north."""
    for item in (station, *station):
        item.latitude = float(item.latitude) + degrees


def cluster_error(cat, res, truth, projection):
    """RMS (m) of centroid-relative errors of the clustered events, in 3D
    and horizontally."""
    m = res["events"]["cluster_size"] > 1
    o = [e.preferred_origin() for e in cat]
    x, y = projection.to_xy(
        np.array([v.latitude for v in o]), np.array([v.longitude for v in o])
    )
    xyz = np.column_stack([x, y, [v.depth for v in o]])[m]
    tx, ty = projection.to_xy(truth["latitude"].values, truth["longitude"].values)
    t = np.column_stack([tx, ty, truth["depth"].values])[m]
    a, b = xyz - xyz.mean(axis=0), t - t.mean(axis=0)
    d = a - b
    return np.sqrt((d**2).sum(axis=1).mean()), np.sqrt(
        (d[:, :2] ** 2).sum(axis=1).mean()
    )


def test_a_three_d_velocity_model():
    """``velocity_model=<3D Dataset>`` (the ``synthetic3d`` example, picks
    from NonLinLoc's grids of that model): travel-time grids of the model
    by NonLinLoc, then GrowClust3D, recovers the truth at least as well as
    the layered model it was made from, through the same solver on the
    same nodes and GrowClust3D, and better than that model's 1D tables and
    GrowClust. Measured RMS of the clustered events' centroid-relative
    errors: 294 m (67 m horizontally; P residual RMS 33 ms), against
    297 m (105 m; 38 ms) for the sampled layered model and 353 m
    (107 m; 43 ms) for the 1D path."""
    ex = examples.load("synthetic3d")
    one_d = examples.load("synthetic").model
    projection = Projection.from_string(ex.model.attrs["projection"])
    args = (ex.catalog, ex.inventory, ex.differential_times)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat3, res3 = with_arrays(relocate, *args, ex.model)
    cat1, res1 = with_arrays(relocate, *args, one_d)
    m = ex.model
    sampled = layered_to_grid(
        one_d,
        m["x"].values,
        m["y"].values,
        m["depth"].values,
        projection,
        spacing=1000.0,
    )
    cats, ress = with_arrays(relocate, *args, sampled)
    assert res3["settings"]["datum"] == "zero"
    np.testing.assert_array_equal(
        res3["events"]["cluster_size"], res1["events"]["cluster_size"]
    )
    assert (res3["events"]["cluster_size"] > 1).sum() >= 9
    err3, h3 = cluster_error(cat3, res3, ex.truth, projection)
    err1, h1 = cluster_error(cat1, res1, ex.truth, projection)
    errs, hs = cluster_error(cats, ress, ex.truth, projection)
    assert err3 <= errs and h3 < 0.75 * hs, (err3, errs, h3, hs)
    assert res3["summary"]["rms_p"] < 0.95 * ress["summary"]["rms_p"]
    assert err3 < 0.9 * err1 and h3 < 0.75 * h1, (err3, err1, h3, h1)
    assert res3["summary"]["rms_p"] < 0.85 * res1["summary"]["rms_p"]
    # The same as the model's grids given as grids (Datasets of time and
    # angles, whose times are used).
    grids = travel_time_angle_grids(ex.inventory, ex.model)
    assert all(isinstance(g, xr.Dataset) for g in grids.values())
    _, again = with_arrays(relocate, *args, grids=grids)
    for name in ("latitude", "longitude", "depth"):
        np.testing.assert_array_equal(again["events"][name], res3["events"][name])
    # A P-only model gives P grids alone (S from vpvs_factor).
    p_only = ex.model.drop_vars("vs")
    relocate(*args, p_only)
    # The model fixes the frame; another projection is refused.
    other = Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 40 -120 10")
    with pytest.raises(ValueError, match="differs from the relocation projection"):
        relocate(*args, ex.model, projection=other)
    with pytest.raises(ValueError, match="min_ray_parameter"):
        relocate(*args, ex.model, min_ray_parameter=0.1e-3)
    # A station outside the model: NonLinLoc's warning, then this module's.
    moved = ex.inventory.copy()
    north(moved[0][0], 1.0)
    name = f"{moved[0].code}.{moved[0][0].code}"
    with (
        pytest.warns(GridFailedWarning, match=station_label(*name.split("."))),
        pytest.warns(MissingStationWarning, match=f": {name}$"),
    ):
        relocate(ex.catalog, moved, ex.differential_times, ex.model)


def test_no_station_inside_a_three_d_model():
    """No station inside the model, or no differential times: nothing
    relocated, in the model's frame."""
    ex = examples.load("synthetic3d")
    far = ex.inventory.copy()
    for s in far[0]:
        north(s, 2.0)
    with (
        pytest.warns(GridFailedWarning),
        pytest.warns(MissingStationWarning, match="16 station"),
    ):
        _, res = with_arrays(relocate, ex.catalog, far, ex.differential_times, ex.model)
    assert (res["events"]["cluster_size"] == 1).all()
    empty = ex.differential_times.iloc[:0]
    _, res = with_arrays(relocate, ex.catalog, ex.inventory, empty, ex.model)
    assert (res["events"]["cluster_size"] == 1).all()


def test_three_d_model_checks():
    """The model and its frame are checked before any work, also without
    differential times; stations the differential times do not use are not
    computed (one far outside the model does not warn)."""
    ex = examples.load("synthetic3d")
    args = (ex.catalog, ex.inventory, ex.differential_times.iloc[:0])
    other = Projection.from_trans("AZIMUTHAL_EQUIDIST WGS-84 40 -120 10")
    with pytest.raises(ValueError, match="differs from the relocation projection"):
        relocate(*args, ex.model, projection=other)
    for bad, match in (
        (xr.Dataset(), "vp"),
        (
            ex.model.isel(depth=slice(0, None, 2)).assign_attrs(ex.model.attrs),
            "cubic|spacing",
        ),
    ):
        with pytest.raises(ValueError, match=match):
            relocate(*args, bad)
    # GrowClust3D's reading of the model's frame, given as the projection.
    legacy = Projection.from_string(ex.model.attrs["projection"]).with_proj_ellipsoid()
    relocate(*args, ex.model, projection=legacy, legacy_growclust=True)
    far = ex.inventory.copy()
    extra = far[0][0].copy()
    extra.code = "FAR"
    for c in (extra, *extra):
        c.latitude = -60.0
    far[0].stations.append(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        relocate(ex.catalog, far, ex.differential_times, ex.model)
