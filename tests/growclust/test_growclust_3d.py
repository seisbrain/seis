"""GrowClust3D through ``seis.locate.growclust``: 3-D travel-time grids
(``seis.core.grid`` DataArrays) in a laterally heterogeneous medium against
a 1-D approximation, NonLinLoc grid files, station labels, projections
(the shared ``seis.core.proj.Projection``, ``legacy_growclust``) and the
``relocate_3d`` binding."""

from __future__ import annotations

import re
import warnings
from collections import Counter

import numpy as np
import pytest
import xarray as xr
from growclust_helpers import (
    VP,
    VPVS,
    Draws,
    heterogeneous_dataset,
    relative_error,
    seeded_cases,
    small_tables,
    with_arrays,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import growclust as _gc

import seis.io as sio
from seis import locate
from seis.core.grid import make_grid, station_label
from seis.core.proj import Projection
from seis.core.velocity import layered_model
from seis.locate.growclust import DEFAULTS, relocate, relocate_arrays, relocate_tables
from seis.warnings import GridSourceWarning, MissingStationWarning


@pytest.fixture(scope="module")
def data():
    return heterogeneous_dataset()


def positions(cat, proj):
    o = [e.preferred_origin() for e in cat]
    x, y = proj.to_xy(
        np.array([v.latitude for v in o]), np.array([v.longitude for v in o])
    )
    return np.column_stack([x, y, [v.depth for v in o]])


def regrid(grids, **changes):
    """The grids rebuilt with ``make_grid`` with some attrs changed (None
    drops one)."""
    out = {}
    for key, g in grids.items():
        attrs = {k: v for k, v in g.attrs.items() if k not in ("grid_type", "spacing")}
        attrs.update(changes)
        attrs = {k: v for k, v in attrs.items() if v is not None}
        attrs.pop("nll_transform", None)
        origin = tuple(float(g.coords[d][0]) for d in g.dims)
        out[key] = make_grid(
            g.data,
            origin=origin,
            spacing=g.attrs["spacing"],
            grid_type=g.attrs["grid_type"],
            **attrs,
        )
    return out


def test_three_d_grids_beat_a_one_d_model(data):
    proj = data["projection"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat3, res3 = with_arrays(
            relocate,
            data["catalog"],
            data["stations"],
            differential_times=data["dts"],
            grids=data["grids"],
            vp_vs_ratio=VPVS,
        )
    model = layered_model(depth=[0.0], vp=[VP], vs=[VP / VPVS])
    cat1, res1 = with_arrays(
        relocate,
        data["catalog"],
        data["stations"],
        model,
        differential_times=data["dts"],
        projection=proj,
    )
    before = relative_error(positions(data["catalog"], proj), data["true_xyz"])
    err3 = relative_error(positions(cat3, proj), data["true_xyz"])
    err1 = relative_error(positions(cat1, proj), data["true_xyz"])
    assert before > 400.0
    assert err3 < 60.0, err3
    assert err1 > 2.5 * err3, (err1, err3)
    for res in (res3, res1):
        assert (res["events"]["cluster_size"] == 12).all()
        assert res["datum"] == 0.0
    assert res3["summary"]["rms_p"] < 0.006
    assert res1["summary"]["rms_p"] > 2 * res3["summary"]["rms_p"]
    # Origins carry the depth in m and the cluster comment.
    o = cat3[0].preferred_origin()
    assert o.depth == res3["events"]["depth"][0]
    assert "GrowClust cluster 1 with 12 events" in o.comments[0].text
    # An iterable of grids (keyed by their station and phase attrs) and a
    # mapping give the same result; so does the projection given as text.
    _, again = with_arrays(
        relocate,
        data["catalog"],
        data["stations"],
        differential_times=data["dts"],
        grids=list(data["grids"].values()),
        projection=proj.to_string(),
        vp_vs_ratio=VPVS,
    )
    for name in ("latitude", "longitude", "depth", "time_offset"):
        np.testing.assert_array_equal(again["events"][name], res3["events"][name])


def test_bootstrap_and_options(data):
    cat, res = with_arrays(
        relocate,
        data["catalog"],
        data["stations"],
        differential_times=data["dts"],
        grids=data["grids"],
        n_bootstrap=4,
        seed=2,
        maxlink=6,
        nbeststa=10,
        shallow="reflect",
    )
    assert res["bootstrap"]["latitude"].shape == (4, 12)
    assert np.isfinite(res["events"]["mad_h"]).all()
    h = cat[0].preferred_origin().origin_uncertainty.horizontal_uncertainty
    assert 0 < h < 200.0


def test_missing_grids_and_projection_checks(data):
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    grids = dict(data["grids"])
    del grids[("XX_S03_--", "P")]
    only = r"^1 station\(s\) without travel-time grids.*: XX.S03$"
    with pytest.warns(MissingStationWarning, match=only):
        relocate(*args, differential_times=dts, grids=grids)
    # An S grid alone serves P as well (scaled by 1/vpvs).
    s_only = {(k[0], "S"): v for k, v in data["grids"].items()}
    relocate(*args, differential_times=dts, grids=s_only)

    bare = regrid(data["grids"], projection=None)
    with pytest.raises(ValueError, match="give the projection"):
        relocate(*args, differential_times=dts, grids=bare)
    relocate(*args, differential_times=dts, grids=bare, projection=data["projection"])
    other = Projection.from_proj("tmerc", "WGS84", 36.0, -117.0, 0.0)
    with pytest.raises(ValueError, match="differs from the relocation projection"):
        relocate(*args, differential_times=dts, grids=data["grids"], projection=other)
    mixed = dict(bare)
    mixed.update(
        regrid({("XX_S00_--", "P"): bare[("XX_S00_--", "P")]}, projection=other)
    )
    mixed[("XX_S01_--", "P")] = data["grids"][("XX_S01_--", "P")]
    with pytest.raises(ValueError, match="different projections"):
        relocate(*args, differential_times=dts, grids=mixed)
    with pytest.raises(ValueError, match="need a projection"):
        relocate_arrays(*([np.zeros(0)] * 13), grids=[])
    # the parameters of travel-time tables belong to the tables
    with pytest.raises(
        TypeError, match="'depth_spacing': a setting of the travel-time"
    ):
        relocate_arrays(
            *([np.zeros(0)] * 13),
            grids=[],
            projection=data["projection"],
            depth_spacing=250.0,
        )
    with pytest.raises(ValueError, match="NONE"):
        relocate(*args, differential_times=dts, grids=bare, projection="NONE")
    # relocate_arrays compares the grids' frames too, taking a NonLinLoc
    # frame as read or as GrowClust3D reads it (relocate_tables decides).
    grid = data["grids"][("XX_S00_--", "P")]
    nll = regrid(
        {0: grid}, projection=Projection.from_trans("TRANS_MERC WGS-84 36 -117 20")
    )[0]
    arrays = raw_args(n_stations=1)
    simple = regrid({0: grid}, projection=Projection.from_trans("SIMPLE 36 -117 20"))[0]
    for g in (grid, nll, simple):
        with pytest.raises(ValueError, match="differs from the relocation"):
            relocate_arrays(*arrays, grids=[g], p_grid=[0], projection=other)
    for frame in (nll.attrs["projection"], _legacy(nll.attrs["projection"])):
        relocate_arrays(*arrays, grids=[nll], p_grid=[0], projection=frame)
    # legacy_growclust is a bool.
    with pytest.raises(ValueError, match="legacy_growclust must be True or False"):
        relocate(
            *args, differential_times=dts, grids=data["grids"], legacy_growclust="False"
        )
    # Grids that are not travel-time grids, or not grids, and bad keys.
    velocity = make_grid(
        np.ones((2, 2, 2)), origin=(0, 0, 0), spacing=(1, 1, 1), grid_type="VELOCITY"
    )
    key = ("XX_S00_--", "P")
    for bad, match in (
        ({key: velocity}, "not a travel-time grid"),
        ({key: np.ones((2, 2, 2))}, "not ndarray"),
        ({key: xr.Dataset({"v": velocity})}, "not Dataset"),
        ({("XX.S00", "P"): data["grids"][key]}, None),
        ({"XX_S00_--": data["grids"][key]}, "keyed by"),
        ({("XX_S00_--", "Pn"): data["grids"][key]}, "keyed by"),
        (data["grids"][key], "not one grid"),
        ([data["grids"][key]] * 2, "two grids"),
        ([regrid({key: data["grids"][key]}, phase=None)[key]], "keyed by"),
    ):
        if match is None:
            # A key in the former "NET.STA" form names no station label.
            with pytest.warns(MissingStationWarning):
                relocate(
                    *args,
                    differential_times=dts,
                    grids=bad,
                    projection=data["projection"],
                )
            continue
        with pytest.raises(ValueError, match=match):
            relocate(*args, differential_times=dts, grids=bad)
    # min_ray_parameter shapes the tables of a velocity model only: with
    # grids it is refused, in both APIs and before any work, also when the
    # grids map is empty.
    only = r"\['min_ray_parameter'\] apply only to the travel-time tables"
    for grid_map in (data["grids"], {}):
        with pytest.raises(ValueError, match=only):
            relocate(
                *args, differential_times=dts, grids=grid_map, min_ray_parameter=0.1e-3
            )
    with pytest.raises(ValueError, match=only):
        relocate_tables(
            locate.events_table(data["catalog"]),
            data["stations"],
            differential_times=data["dts"],
            grids=data["grids"],
            min_ray_parameter=0.1e-3,
        )
    # With a velocity model it applies, with or without a projection;
    # legacy_growclust (grids only) is refused there, False accepted.
    model = layered_model(depth=[0.0], vp=[VP], vs=[VP / VPVS])
    for proj in (None, data["projection"]):
        relocate(
            *args,
            model,
            differential_times=dts,
            projection=proj,
            min_ray_parameter=0.1e-3,
        )
        relocate(
            *args,
            model,
            differential_times=dts,
            projection=proj,
            legacy_growclust=False,
        )
        with pytest.raises(ValueError, match="legacy_growclust applies only"):
            relocate(
                *args,
                model,
                differential_times=dts,
                projection=proj,
                legacy_growclust=True,
            )
    assert DEFAULTS["legacy_growclust"] is False


def test_station_labels_and_locations(data):
    """Grids are found by network and station: the one location there is,
    or the first channel's; a grid away from its station warns."""
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    _, base = with_arrays(relocate, *args, differential_times=dts, grids=data["grids"])

    def located(location):
        out = {}
        for (label, phase), g in data["grids"].items():
            net, sta, _ = label.split("_")
            out[(station_label(net, sta, location), phase)] = g
        return out

    # One location, whatever it is (and whatever the stations' channel).
    for location in ("00", "10"):
        _, res = with_arrays(
            relocate, *args, differential_times=dts, grids=located(location)
        )
        np.testing.assert_array_equal(res["events"]["depth"], base["events"]["depth"])
    # Two locations: the first channel's ("00" for every station here).
    stations = data["stations"].assign(location="00")
    stations = stations.loc[stations.index.repeat(2)].reset_index(drop=True)
    stations.loc[1::2, "location"] = "10"
    wrong = regrid(data["grids"], source=(50000.0, 50000.0, 0.0))
    two = located("00") | {
        (station_label("XX", k[0].split("_")[1], "10"), "P"): g
        for k, g in wrong.items()
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _, res = with_arrays(
            relocate,
            data["catalog"],
            stations,
            differential_times=data["dts"],
            grids=two,
        )
    np.testing.assert_array_equal(res["events"]["depth"], base["events"]["depth"])
    # Locations other than the first channel's: none taken.
    other = {k: v for k, v in two.items() if not k[0].endswith("_00")}
    other |= {(k[0].replace("_10", "_20"), k[1]): v for k, v in other.items()}
    with (
        pytest.warns(MissingStationWarning, match="8 station"),
        pytest.raises(ValueError, match="no station has travel-time grids"),
    ):
        relocate(data["catalog"], stations, differential_times=data["dts"], grids=other)
    # A grid whose source is not at its station: used, with a warning
    # naming the distance.
    moved = dict(data["grids"])
    moved.update(
        regrid({("XX_S02_--", "P"): moved[("XX_S02_--", "P")]}, source=(0, 0, 0))
    )
    off = re.escape(f"{np.hypot(*data['station_xy'][2]):.2g}")
    with pytest.warns(
        GridSourceWarning, match=rf"1 station\(s\).*: XX.S02 \({off} m\)"
    ):
        _, res = with_arrays(relocate, *args, differential_times=dts, grids=moved)
    np.testing.assert_array_equal(res["events"]["depth"], base["events"]["depth"])
    # A grid without a projection is compared in the relocation frame.
    bare = regrid(data["grids"], projection=None)
    away = regrid({("XX_S02_--", "P"): moved[("XX_S02_--", "P")]}, projection=None)
    with pytest.warns(GridSourceWarning, match=rf": XX.S02 \({off} m\)"):
        relocate(
            *args,
            differential_times=dts,
            grids=bare | away,
            projection=data["projection"],
        )
    # Within 1 m (and with the station's burial depth) it does not warn.
    near = regrid(data["grids"])
    for g in near.values():
        x, y, z = g.attrs["source"]
        g.attrs["source"] = (x + 0.4, y - 0.4, z + 10.0)
    buried = data["stations"].assign(depth=10.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        relocate(data["catalog"], buried, differential_times=data["dts"], grids=near)


def write_nll(
    stem,
    values,
    grid_type,
    transform,
    origin=(-6.0, -6.0, 0.0),
    spacing=(0.25, 0.25, 0.5),
):
    """A NonLinLoc grid file pair written by hand (GrowClust3D's TRANS form
    or a TRANSFORM line), ``origin`` and ``spacing`` in the file's km."""
    shape = " ".join(str(n) for n in values.shape)
    o = " ".join(str(v) for v in origin)
    d = " ".join(str(v) for v in spacing)
    head = f"{shape}  {o}  {d} {grid_type} FLOAT\nS00 1.0 2.0 0.0\n{transform}\n"
    with open(f"{stem}.hdr", "w") as f:
        f.write(head)
    values.astype("<f4").tofile(f"{stem}.buf")


def test_nonlinloc_grid_files(tmp_path, data):
    """NonLinLoc TIME files (as Grid2Time or seis.io.write_grid write
    them) read memory-mapped, in NonLinLoc's own frame by default and
    in GrowClust3D's with legacy_growclust."""
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    nll = Projection.from_trans("TRANS_MERC WGS-84 36 -117 20")
    files = {}
    for key, g in regrid(data["grids"], projection=nll).items():
        root = tmp_path / f"gc.P.{key[0]}.time"
        sio.write_grid(g, root, format="nonlinloc.grid")
        files[key] = sio.read_grid(root, format="nonlinloc.grid")
    g = files[("XX_S00_--", "P")]
    # (mapped read-only from the file, not read into memory)
    assert not g.data.flags.writeable and not g.data.flags.owndata
    assert g.attrs["grid_type"] == "TIME"
    np.testing.assert_array_equal(g.data, data["grids"][("XX_S00_--", "P")].data)
    # The binding reads the mapped file in place.
    seen = relocate_arrays(
        *([np.zeros(1)] * 7),
        *([np.zeros(0, np.int64)] * 4),
        np.zeros(0),
        np.zeros(0),
        grids=[g],
        p_grid=[0],
        s_grid=[-1],
        projection=nll,
        _debug_input_addresses=True,
    )["_input_addresses"]
    assert seen["grids[0]"] == g.data.ctypes.data

    def run(grids, **kw):
        kw = dict(grids=grids, vp_vs_ratio=VPVS, n_bootstrap=3, **kw)
        _, r = with_arrays(relocate, *args, differential_times=dts, **kw)
        ev = r["events"]
        cols = ("latitude", "longitude", "depth", "time_offset", "mad_h")
        return np.column_stack([ev[c] for c in cols]), r["bootstrap"]["latitude"]

    # GrowClust3D's reading of the WGS-84 header: PROJ's WGS84, the frame of
    # the in-memory grids, so the results are those, bit for bit (as the
    # port's read_nll_grid gave before the shared projection).
    proj_frame = run(data["grids"])
    legacy = run(files, legacy_growclust=True)
    for a, b in zip(legacy, proj_frame, strict=True):
        np.testing.assert_array_equal(a, b)
    # NonLinLoc's own WGS-84 (1/f = 298.254 instead of 298.257223563)
    # moves the events of this dataset (within 3000 m of the projection
    # origin) by 0.04 mm (PORTING.md, deviation 41).
    default = run(files)[0]
    x0, y0 = data["projection"].to_xy(proj_frame[0][:, 0], proj_frame[0][:, 1])
    x1, y1 = data["projection"].to_xy(default[:, 0], default[:, 1])
    shift = np.hypot(x1 - x0, y1 - y0)
    assert 0 < shift.max() < 1e-3, shift.max()
    # A PROJ projection given with NonLinLoc-frame grids differs; with
    # legacy_growclust it is the grids' frame.
    with pytest.raises(ValueError, match="differs from the relocation projection"):
        relocate(
            *args, differential_times=dts, grids=files, projection=data["projection"]
        )
    relocate(
        *args,
        differential_times=dts,
        grids=files,
        projection=data["projection"],
        legacy_growclust=True,
    )
    # A UTM-style header: false easting and scale factor are honoured.
    utm_stem = tmp_path / "utm.P.S00.time"
    write_nll(
        utm_stem,
        data["grids"][("XX_S00_--", "P")].data,
        "TIME",
        "TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 36.0  LongOrig -117.0  "
        "RotCW 0.0  UseFalseEasting 1  FalseEasting 500000  ScaleFactor 0.9996",
    )
    grid = sio.read_grid(utm_stem, format="nonlinloc.grid")
    utm = Projection.from_string(grid.attrs["projection"])
    assert (utm.scale, utm.false_easting, utm.ellipsoid) == (0.9996, 500000.0, "WGS-84")
    # PROJ 9.5.1 (+proj=tmerc +lat_0=36 +lon_0=-117 +k_0=0.9996
    # +x_0=500000 +ellps=WGS84) through GrowClust3D's reading (m; the km
    # pins times 1000, to 1 um).
    x, y = utm.with_proj_ellipsoid().to_xy(36.5, -117.5)
    assert (x, y) == pytest.approx((455222.2001952508, 55575.84742478494), abs=1e-6)


@pytest.mark.parametrize(
    "transform, kind, legacy",
    [
        ("TRANS AZIMUTHAL_EQUIDIST WGS-84 36 -117 20", "aeqd_sphere", "aeqd"),
        ("TRANS SIMPLE 36 -117 20", "simple", None),
        ("TRANSFORM  SDC LatOrig 36  LongOrig -117  RotCW 20", "sdc", None),
    ],
)
# (one distance grid serves every station, so its source is not theirs)
@pytest.mark.filterwarnings("ignore::seis.warnings.GridSourceWarning")
def test_nonlinloc_frames_are_accepted(tmp_path, data, transform, kind, legacy):
    """NonLinLoc's AZIMUTHAL_EQUIDIST, SIMPLE and SDC grids (refused before
    seis shared its projections) relocate in NonLinLoc's own formulas;
    GrowClust3D reads AZIMUTHAL_EQUIDIST as PROJ's aeqd and refuses the
    others (PORTING.md, deviation 41)."""
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    # Distance grids of a homogeneous medium: the frame changes only the
    # stations' and events' projected positions.
    # (axes in the file's km; VP in m/s)
    dist, depth = np.arange(161) * 0.5, np.arange(41) * 0.5
    times = (np.hypot(dist[:, None], depth[None, :]) * 1000.0 / VP)[np.newaxis]
    stem = tmp_path / "frame.P.S00.time"
    write_nll(stem, times, "TIME2D", transform, (0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
    g = sio.read_grid(stem, format="nonlinloc.grid")
    p = Projection.from_string(g.attrs["projection"])
    assert p.kind == kind
    grids = {(k[0], "P"): g for k in data["grids"]}
    _, res = with_arrays(
        relocate, *args, differential_times=dts, grids=grids, vp_vs_ratio=VPVS
    )
    assert res["summary"]["n_relocated"] >= 6
    if legacy is None:
        with pytest.raises(ValueError, match=f"GrowClust3D cannot read a {kind}"):
            relocate(*args, differential_times=dts, grids=grids, legacy_growclust=True)
    else:
        _, old = with_arrays(
            relocate, *args, differential_times=dts, grids=grids, legacy_growclust=True
        )
        assert old["summary"]["n_relocated"] >= 6
        # The spherical and geodesic frames differ by up to 0.33 % of the
        # distance from the origin here (36N): the stations, 15000 to
        # 35000 m away, by up to 115 m, which moves the events by up to
        # 11.3 m.
        x0, y0 = p.to_xy(res["events"]["latitude"], res["events"]["longitude"])
        x1, y1 = p.to_xy(old["events"]["latitude"], old["events"]["longitude"])
        shift = np.hypot(x1 - x0, y1 - y0)
        assert 3 < shift.max() < 30, shift.max()


def test_projection_pins():
    """The shared projection reproduces GrowClust3D's PROJ frames: PROJ 9
    through GrowClust3D's Proj.jl (see seis-core's projection tests), in
    m (the km pins times 1000, to 1 um)."""
    p = Projection.from_proj("tmerc", "WGS84", 39.665, -119.69, 0.0)
    x, y = p.to_xy(np.array([38.1]), np.array([-118.2]))
    assert x[0] == pytest.approx(130696.00657286443, abs=1e-6)
    assert y[0] == pytest.approx(-172687.01954157729, abs=1e-6)
    lat, lon = p.to_latlon(x, y)
    assert (lat[0], lon[0]) == pytest.approx((38.1, -118.2), abs=1e-9)
    utm = Projection.from_proj(
        "tmerc", "WGS84", 36.0, -117.0, scale=0.9996, false_easting=500000.0
    )
    x, y = utm.to_xy(np.array([36.5, 35.4]), np.array([-117.5, -116.2]))
    np.testing.assert_allclose(
        x, [455222.2001952508, 572645.0758234498], atol=1e-6, rtol=0
    )
    np.testing.assert_allclose(
        y, [55575.84742478494, -66251.6442119232], atol=1e-6, rtol=0
    )
    # Outside the transverse Mercator's domain, PROJ and the port give
    # infinity (and relocation refuses such events).
    x, _ = Projection.from_proj("tmerc", "WGS84", 0.0, 0.0).to_xy(0.0, [80.0, 85.0])
    assert np.isfinite(x[0]) and np.isinf(x[1])


def _legacy(text: str) -> Projection:
    """GrowClust3D's reading of a projection's text."""
    return Projection.from_string(text).with_proj_ellipsoid()


def raw_args(n_events=3, n_stations=2):
    e = np.zeros(n_events)
    s = np.zeros(n_stations)
    i = np.zeros(0, np.int64)
    return (
        e,
        e + 36.0,
        e - 117.0,
        e + 5.0,
        s + 36.1,
        s - 117.1,
        s,
        i,
        i,
        i,
        i,
        np.zeros(0),
        np.zeros(0),
    )


def test_relocate_3d_binding_checks():
    proj = Projection.from_proj("aeqd", "WGS84", 36.0, -117.0)
    vol = np.ones((2, 2, 2))
    ok = [(vol, "volume", (0, 0, 0), (1, 1, 1), 1.0)]
    out = _gc.relocate_3d(
        *raw_args(), projection=proj, grids=ok, p_grid=np.array([0, -1])
    )
    assert len(out["events"]["latitude"]) == 3
    # GrowClust3D with 1-D tables, also in NonLinLoc's frames.
    for p in (proj, Projection.from_trans("SIMPLE 36 -117 10")):
        out = _gc.relocate_3d(*raw_args(), projection=p, tables=small_tables())
        assert out["events"]["cluster_size"].tolist() == [1, 1, 1]

    def bad(match, **kw):
        kw.setdefault("projection", proj)
        with pytest.raises((ValueError, TypeError), match=match):
            _gc.relocate_3d(*raw_args(), **kw)

    bad("Projection", projection="tmerc", tables=small_tables())
    bad("NONE", projection=Projection.from_trans("NONE"), grids=ok)
    bad("either tables or grids")
    bad("either tables or grids", grids=ok, tables=small_tables())
    bad("need grids", tables=small_tables(), p_grid=np.zeros(2, np.int64))
    bad("expected", grids=[vol])
    bad("expected", grids=[(vol, "volume")])
    bad("3-D float64 or float32", grids=[(vol[0], "volume", (0, 0, 0), (1, 1, 1), 1.0)])
    bad(
        "3-D float64 or float32",
        grids=[(vol.astype(int), "volume", (0, 0, 0), (1, 1, 1), 1.0)],
    )
    bad("kind", grids=[(vol, "cube", (0, 0, 0), (1, 1, 1), 1.0)])
    bad("origin", grids=[(vol, "volume", (0, 0), (1, 1, 1), 1.0)])
    bad("spacing", grids=[(vol, "volume", (0, 0, 0), "x", 1.0)])
    bad("scale", grids=[(vol, "volume", (0, 0, 0), (1, 1, 1), "x")])
    bad("spacing", grids=[(vol, "volume", (0, 0, 0), (1, 0, 1), 1.0)])
    bad(
        r"p_grid\[1\]: must be -1 \(none\), or at least 0 and below",
        grids=ok,
        p_grid=np.array([0, 1]),
    )
    bad(r"s_grid\[0\]: must be -1", grids=ok, s_grid=np.array([-2, 0]))
    bad("p_grid: must have length 2, got 1", grids=ok, p_grid=np.array([0]))
    bad("maxlink", grids=ok, maxlink=0)
    bad("maxlink", grids=ok, maxlink=True)
    bad("nbeststa", grids=ok, nbeststa="many")
    bad("torgdifmax", grids=ok, torgdifmax="x")
    bad("torgdifmax", grids=ok, torgdifmax=-1.0)
    bad("shallow", grids=ok, shallow="deep")
    bad("shallow", grids=ok, shallow=1)
    bad("datum", grids=ok, datum="stations")
    bad("unknown parameter", grids=ok, bogus=1)
    # Strides that are not a multiple of the item size.
    odd = np.lib.stride_tricks.as_strided(np.ones(16), (2, 2, 2), (36, 12, 4))
    bad("ascontiguousarray", grids=[(odd, "volume", (0, 0, 0), (1, 1, 1), 1.0)])


def test_grid_inputs_are_not_copied():
    proj = Projection.from_proj("tmerc", "WGS84", 36.0, -117.0)
    g64 = np.ones((2, 3, 4))
    g32 = np.ones((1, 3, 4), np.float32)[:, :, ::-1]
    args = raw_args()
    seen = _gc.relocate_3d(
        *args,
        projection=proj,
        grids=[
            (g64, "volume", (0, 0, 0), (1, 1, 1), 1.0),
            (g32, "distance", (0, 0, 0), (1, 1, 1), 1.0),
        ],
        _debug_input_addresses=True,
    )["_input_addresses"]
    assert seen["grids[0]"] == g64.ctypes.data
    assert seen["grids[1]"] == g32.ctypes.data
    assert seen["time"] == args[0].ctypes.data
    assert seen["cc"] == args[12].ctypes.data
    # A DataArray's values through relocate_arrays, a 2D grid as a view
    # with a leading axis of one node, strided values included.
    v3 = np.ones((4, 3, 2), np.float32)[::-1]
    v2 = np.ones((5, 2))[:, ::-1]
    grids = [
        make_grid(v3, origin=(0, 0, 0), spacing=(1, 1, 1), grid_type="TIME",
                  station="XX_A_--", source=(0, 0, 0), phase="P"),
        make_grid(v2, origin=(0, 0), spacing=(1, 1), grid_type="TIME2D",
                  station="XX_A_--", source=(0, 0, 0), phase="S"),
    ]  # fmt: skip
    seen = relocate_arrays(
        *args,
        grids=grids,
        p_grid=[0, -1],
        s_grid=[1, -1],
        projection=proj,
        _debug_input_addresses=True,
    )["_input_addresses"]
    assert seen["grids[0]"] == v3.ctypes.data
    assert seen["grids[1]"] == v2.ctypes.data


#: Frames of the fuzz cases: GrowClust3D's PROJ projections and NonLinLoc's.
FRAMES = {
    "tmerc": lambda: Projection.from_proj("tmerc", "WGS84", 36.0, -117.0, 10.0),
    "aeqd": lambda: Projection.from_proj("aeqd", "WGS84", 36.0, -117.0, 10.0),
    "merc": lambda: Projection.from_proj("merc", "WGS84", 36.0, -117.0, 10.0),
    "lcc": lambda: Projection.from_proj(
        "lcc", "WGS84", 36.0, -117.0, 10.0, (35.0, 37.0)
    ),
    "simple": lambda: Projection.from_trans("SIMPLE 36 -117 10"),
    "sdc": lambda: Projection.from_trans("SDC 36 -117 10"),
    "aeqd_sphere": lambda: Projection.from_trans(
        "AZIMUTHAL_EQUIDIST Sphere 36 -117 10"
    ),
}


def build_grid_case(d: Draws):
    """A small valid GrowClust3D problem, then at most one aspect broken."""
    nq = d.integer(1, 5)
    ns = d.integer(1, 3)
    nd = d.integer(0, 30)
    args = [
        d.reals(nq, 0, 1e6),
        36.0 + d.reals(nq, -0.01, 0.01),
        -117.0 + d.reals(nq, -0.01, 0.01),
        d.reals(nq, 0.0, 10000.0),
        36.0 + d.reals(ns, -0.1, 0.1),
        -117.0 + d.reals(ns, -0.1, 0.1),
        d.reals(ns, 0, 100),
        d.integers(nd, 0, nq - 1),
        d.integers(nd, 0, nq - 1),
        d.integers(nd, 0, ns - 1),
        d.integers(nd, 0, 1),
        d.reals(nd, -0.5, 0.5),
        d.reals(nd, 0.0, 1.0),
    ]
    shape = (d.integer(1, 4), d.integer(1, 4), d.integer(1, 4))
    kind = d.choice(["volume", "distance"])
    if kind == "distance":
        shape = (1, *shape[1:])
    dtype = d.choice([np.float32, np.float64])
    values = d.reals(shape, 0, 30, dtype=dtype)
    spacing = tuple(d.real(100.0, 20000.0) for _ in range(3))
    origin = tuple(d.real(-20000.0, 0.0) for _ in range(3))
    grid = (values, kind, origin, spacing, d.real(0.5, 2.0))
    p_grid = np.zeros(ns, np.int64)
    s_grid = np.full(ns, -1, np.int64)
    what = d.choice([*[None] * 6, "nan grid", "grid index", "kind", "spacing"])
    if what == "nan grid":
        values = values.copy()
        values.flat[0] = np.nan
        grid = (values, *grid[1:])
    elif what == "grid index":
        s_grid[0] = d.choice([1, -2])
    elif what == "kind":
        # A distance grid must have a single x node.
        grid = (np.ones((2, 2, 2)), "distance", *grid[2:])
    elif what == "spacing":
        grid = (*grid[:3], (0.0, 1000.0, 1000.0), grid[4])
    frame = d.choice(sorted(FRAMES))
    params = d.options(
        {
            "nboot": lambda d: d.integer(0, 3),
            "shallow": lambda d: d.choice(["flat", "reflect", "linear", "throw"]),
            "maxlink": lambda d: d.integer(1, 3),
            "norm": lambda d: d.integer(1, 3),
        }
    )
    return args, grid, p_grid, s_grid, frame, params, what


@st.composite
def grid_inputs(draw):
    return build_grid_case(Draws(draw=draw))


def relocate_3d_outcome(case) -> str:
    """Run one fuzz case: "ok" or "error" (ValueError); anything else
    fails."""
    args, grid, p_grid, s_grid, frame, params, what = case
    try:
        out = _gc.relocate_3d(
            *args,
            projection=FRAMES[frame](),
            grids=[grid],
            p_grid=p_grid,
            s_grid=s_grid,
            **params,
        )
    except ValueError:
        return "error"
    assert what is None
    assert len(out["events"]["latitude"]) == len(args[0])
    assert np.isfinite(out["events"]["latitude"]).all()
    return "ok"


FUZZ = settings(deadline=None, suppress_health_check=[HealthCheck.too_slow])


@settings(FUZZ, max_examples=150)
@given(grid_inputs())
def test_fuzz_relocate_3d(case):
    """Unseeded: a ValueError or a result, never a crash."""
    relocate_3d_outcome(case)


def test_fuzzing_3d_reaches_the_success_path():
    """Cases drawn from a seeded numpy generator through the same builder
    as the hypothesis property, so the count does not depend on
    hypothesis's example sequence (which changes with the install and the
    modules imported before): enough relocate that the fuzzing exercises
    more than input checks. Measured: 62 of 150 (41 %; the others are the
    perturbed cases and grids too small for the stations); checked against
    30 % (45)."""
    outcomes = Counter(
        relocate_3d_outcome(c) for c in seeded_cases(build_grid_case, 150)
    )
    print(dict(outcomes))
    assert outcomes["ok"] >= 45, dict(outcomes)


def build_lookup_case(d: Draws):
    """Grids keyed by labels of random networks, stations and locations
    (some the dataset's), with random phases and sources, and a projection
    or none: the station lookup either relocates or raises ValueError."""
    data = _small()
    names = [f"S{k:02d}" for k in range(4)]
    base = data["grids"][(station_label("XX", "S00"), "P")]
    grids = {}
    bad_phase = d.choice([*[None] * 5, "Sn"])
    for n in range(d.integer(0, 8)):
        net = d.choice(["XX", "XX", "YY", "X_X"])
        sta = d.choice([*names, "ZZ"])
        loc = d.choice(["", "00", "10"])
        phase = bad_phase if n == 0 and bad_phase else d.choice(["P", "S"])
        attrs = {"source": (d.real(-30000, 30000), d.real(-30000, 30000), 0.0)}
        if d.choice([False, False, False, True]):
            attrs["projection"] = None
        grids[(station_label(net, sta, loc), phase)] = regrid({0: base}, **attrs)[0]
    projection = d.choice(
        [None, None, data["projection"], data["projection"], "NONE", "SIMPLE 36 -117 0"]
    )
    legacy = d.choice([None, False, True])
    return data, grids, projection, legacy


_SMALL = {}


def _small():
    if not _SMALL:
        _SMALL.update(heterogeneous_dataset(n_events=4, n_stations=4))
    return _SMALL


def lookup_outcome(case) -> str:
    data, grids, projection, legacy = case
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            relocate(
                data["catalog"],
                data["stations"],
                differential_times=data["dts"],
                grids=grids,
                projection=projection,
                legacy_growclust=legacy,
            )
    except ValueError:
        return "error"
    return "ok"


@settings(FUZZ, max_examples=60)
@given(st.composite(lambda draw: build_lookup_case(Draws(draw=draw)))())
def test_fuzz_station_lookup(case):
    """Unseeded: a ValueError or a result, never another error."""
    lookup_outcome(case)


def test_fuzzing_the_lookup_reaches_the_success_path():
    """Seeded, as above. Measured: 26 of 60; checked against 15."""
    outcomes = Counter(lookup_outcome(c) for c in seeded_cases(build_lookup_case, 60))
    print(dict(outcomes))
    assert outcomes["ok"] >= 15, dict(outcomes)
