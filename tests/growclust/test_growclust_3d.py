"""GrowClust3D through ``seis.locate.growclust``: 3-D travel-time grids
(``seis.core.grid``) in a laterally heterogeneous medium against
a 1-D approximation, NonLinLoc grid files, station labels, projections
(the shared ``seis.core.proj.Projection``) and the
``relocate_3d`` binding."""

from __future__ import annotations

import warnings
from collections import Counter

import numpy as np
import pytest
from growclust_helpers import (
    VP,
    VPVS,
    Draws,
    heterogeneous_dataset,
    relative_error,
    seeded_cases,
    with_arrays,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from seis._seis import growclust as _gc
from shared import spy_arrays

import seis.io as sio
from seis import Spool
from seis.core.grid import make_grid, station_label
from seis.core.proj import Projection
from seis.core.velocity import layered_model
from seis.locate.growclust import relocate
from seis.warnings import MissingStationWarning


@pytest.fixture(scope="module")
def data():
    return heterogeneous_dataset()


def positions(cat, proj):
    o = [e.preferred_origin() for e in cat]
    x, y = proj.to_xy(
        np.array([v.latitude for v in o]), np.array([v.longitude for v in o])
    )
    return np.column_stack([x, y, [v.depth for v in o]])


def with_attrs(grids, **changes) -> Spool:
    """The grids with some attrs changed (None drops one)."""
    projection = changes.get("projection")
    if isinstance(projection, Projection):
        changes["projection"] = projection.to_string()
    if "projection" in changes:
        changes.setdefault("nll_transform", None)
    return Spool([g.update_attrs(**changes) for g in grids])


def replaced(grids, new) -> Spool:
    """The grids with those of ``new`` in place of their stations'."""
    names = {g.attrs["station"] for g in new}
    return Spool([*(g for g in grids if g.attrs["station"] not in names), *new])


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
        )
    model = layered_model(depth=[0.0], vp=[VP], vs=[VP / VPVS])
    cat1, res1 = with_arrays(
        relocate,
        data["catalog"],
        data["stations"],
        model,
        differential_times=data["dts"],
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
    # A list of grids and a spool give the same result.
    _, again = with_arrays(
        relocate,
        data["catalog"],
        data["stations"],
        differential_times=data["dts"],
        grids=list(data["grids"]),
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
        settings=dict(maxlink=6, nbeststa=10, shallowmode="reflect"),
    )
    assert res["bootstrap"]["latitude"].shape == (4, 12)
    assert np.isfinite(res["events"]["mad_h"]).all()
    h = cat[0].preferred_origin().origin_uncertainty.horizontal_uncertainty
    assert 0 < h < 200.0


def test_missing_grids_and_projection_checks(data):
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    grids = data["grids"]
    some = Spool([g for g in grids if g.attrs["station"] != "XX_S03_--"])
    only = r"^1 station\(s\) without travel-time grids.*: XX.S03$"
    with pytest.warns(MissingStationWarning, match=only):
        relocate(*args, differential_times=dts, grids=some)
    for match, option in (
        ("n_bootstrap: must be 0", dict(n_bootstrap=2)),
        (r"no .* good.*delmax, 1 m", dict(settings={"delmax": 1.0})),
    ):
        with pytest.raises(ValueError, match=match):
            relocate(*args, differential_times=dts, grids=grids, **option)
    # Every phase with times at a station needs its grid.
    one = [
        g for g in grids if g.attrs["station"] != "XX_S03_--" or g.attrs["phase"] == "P"
    ]
    with pytest.raises(ValueError, match=r"XX\.S03 has S differential times and no S"):
        relocate(*args, differential_times=dts, grids=one)
    relocate(*args, differential_times=dts[dts["phase"] == "P"], grids=one)

    other = Projection.from_proj("tmerc", "WGS84", 36.0, -117.0, 0.0)
    for bad in (
        with_attrs(grids, projection=None),
        replaced(grids, with_attrs(grids[:2], projection=other)),
    ):
        with pytest.raises(ValueError, match="all with the same projection"):
            relocate(*args, differential_times=dts, grids=bad)
    with pytest.raises(ValueError, match="NONE"):
        relocate(
            *args, differential_times=dts, grids=with_attrs(grids, projection="NONE")
        )
    # Grids that are not travel-time grids, or not grids, and bad labels.
    grid = grids[0]
    velocity = make_grid(
        np.ones((2, 2, 2)),
        origin=(0, 0, 0),
        grid_spacing=(1, 1, 1),
        grid_type="VELOCITY",
    )
    for bad, match in (
        ([velocity], "not a VELOCITY grid"),
        ([np.ones((2, 2, 2))], "not ndarray"),
        ({("XX_S00_--", "P"): grid}, "not tuple"),
        (with_attrs([grid], phase="Pn"), "need the phase 'P' or 'S', not 'Pn'"),
        (with_attrs([grid], phase=None), "need the phase 'P' or 'S', not None"),
        ([grid, grid], "two P grids of station XX_S00_--"),
    ):
        with pytest.raises(ValueError, match=match):
            relocate(*args, differential_times=dts, grids=bad)
    # The former "NET.STA" form names no station label.
    label = with_attrs([grid], station="XX.S00")
    with pytest.raises(ValueError, match=r"is for XX\.S00, the .* station XX_S00_--"):
        relocate(*args, differential_times=dts, grids=label)


def test_station_labels_and_locations(data):
    """Grids are found by network and station: the one location there is,
    or the first channel's."""
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    _, base = with_arrays(relocate, *args, differential_times=dts, grids=data["grids"])

    def located(location):
        return Spool(
            [
                g.update_attrs(station=g.attrs["station"].replace("--", location))
                for g in data["grids"]
            ]
        )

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
    wrong = with_attrs(located("10"), source=(50000.0, 50000.0, 0.0))
    two = Spool([*located("00"), *wrong])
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
    other = Spool([*located("10"), *located("20")])
    with pytest.raises(
        ValueError, match="is for XX_S00_10, the first station XX_S00_00"
    ):
        relocate(data["catalog"], stations, differential_times=data["dts"], grids=other)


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
    them) read memory-mapped, in NonLinLoc's own frame."""
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    nll = Projection.from_trans("TRANS_MERC WGS-84 36 -117 20")
    files = []
    for g in with_attrs(data["grids"], projection=nll):
        root = tmp_path / f"gc.{g.attrs['phase']}.{g.attrs['station']}.time"
        sio.write_grid(g, root, file_format="nonlinloc.grid")
        files += sio.read_grid(root, file_format="nonlinloc.grid")
    g = files[0]
    # (mapped read-only from the file, not read into memory)
    assert not g.data.flags.writeable and not g.data.flags.owndata
    assert g.attrs["grid_type"] == "TIME"
    np.testing.assert_array_equal(g.data, data["grids"][0].data)
    # The binding reads the mapped file in place.
    seen = _gc.relocate_3d(
        *raw_args(n_stations=1),
        grids=[(g.data, "volume", (0, 0, 0), (1, 1, 1))],
        p_grid=np.array([0]),
        s_grid=np.array([-1]),
        projection=nll,
        _debug_input_addresses=True,
    )["_input_addresses"]
    assert seen["grids[0]"] == g.data.ctypes.data

    def run(grids):
        _, r = with_arrays(
            relocate, *args, differential_times=dts, grids=grids, n_bootstrap=3
        )
        ev = r["events"]
        cols = ("latitude", "longitude", "depth", "time_offset", "mad_h")
        return np.column_stack([ev[c] for c in cols]), r["bootstrap"]["latitude"]

    # GrowClust3D's reading of the WGS-84 header, PROJ's WGS84, given to the
    # grids by hand: the frame of the in-memory grids, so the results are
    # those, bit for bit.
    proj_frame = run(data["grids"])
    theirs = run(with_attrs(files, projection=data["projection"]))
    for a, b in zip(theirs, proj_frame, strict=True):
        np.testing.assert_array_equal(a, b)
    # NonLinLoc's own WGS-84 (1/f = 298.254 instead of 298.257223563)
    # moves the events of this dataset (within 3000 m of the projection
    # origin) by 0.04 mm (PORTING.md, deviation 41).
    default = run(files)[0]
    x0, y0 = data["projection"].to_xy(proj_frame[0][:, 0], proj_frame[0][:, 1])
    x1, y1 = data["projection"].to_xy(default[:, 0], default[:, 1])
    shift = np.hypot(x1 - x0, y1 - y0)
    assert 0 < shift.max() < 1e-3, shift.max()
    # A UTM-style header: false easting and scale factor are honoured.
    utm_stem = tmp_path / "utm.P.S00.time"
    write_nll(
        utm_stem,
        data["grids"][0].data,
        "TIME",
        "TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 36.0  LongOrig -117.0  "
        "RotCW 0.0  UseFalseEasting 1  FalseEasting 500000  ScaleFactor 0.9996",
    )
    [grid] = sio.read_grid(utm_stem, file_format="nonlinloc.grid")
    utm = Projection.from_string(grid.attrs["projection"])
    assert (utm.scale, utm.false_easting, utm.ellipsoid) == (0.9996, 500000.0, "WGS-84")
    # PROJ 9.5.1 (+proj=tmerc +lat_0=36 +lon_0=-117 +k_0=0.9996
    # +x_0=500000 +ellps=WGS84), within what the ellipsoids differ by (m).
    x, y = utm.to_xy(36.5, -117.5)
    assert (x, y) == pytest.approx((455222.2001952508, 55575.84742478494), abs=0.01)


@pytest.mark.parametrize(
    "transform, kind",
    [
        ("TRANS AZIMUTHAL_EQUIDIST WGS-84 36 -117 20", "aeqd_sphere"),
        ("TRANS SIMPLE 36 -117 20", "simple"),
        ("TRANSFORM  SDC LatOrig 36  LongOrig -117  RotCW 20", "sdc"),
    ],
)
def test_nonlinloc_frames_are_accepted(tmp_path, data, transform, kind):
    """NonLinLoc's AZIMUTHAL_EQUIDIST, SIMPLE and SDC grids relocate in
    NonLinLoc's own formulas; GrowClust3D reads AZIMUTHAL_EQUIDIST as PROJ's
    aeqd and refuses the others (PORTING.md, deviation 41)."""
    args, dts = (data["catalog"], data["stations"]), data["dts"]
    # Distance grids of a homogeneous medium: the frame changes only the
    # stations' and events' projected positions.
    # (axes in the file's km; VP in m/s)
    dist, depth = np.arange(161) * 0.5, np.arange(41) * 0.5
    times = (np.hypot(dist[:, None], depth[None, :]) * 1000.0 / VP)[np.newaxis]
    phase = {}
    for name, factor in (("P", 1.0), ("S", VPVS)):
        stem = tmp_path / f"frame.{name}.S00.time"
        grid = (times * factor, "TIME2D", transform, (0.0, 0.0, 0.0), (0.5, 0.5, 0.5))
        write_nll(stem, *grid)
        [phase[name]] = sio.read_grid(stem, file_format="nonlinloc.grid")
    p = Projection.from_string(phase["P"].attrs["projection"])
    assert p.kind == kind
    grids = [
        phase[x.attrs["phase"]].update_attrs(station=x.attrs["station"])
        for x in data["grids"]
    ]
    _, res = with_arrays(relocate, *args, differential_times=dts, grids=grids)
    assert res["summary"]["n_relocated"] >= 6
    if kind == "aeqd_sphere":
        proj = Projection.from_proj("aeqd", "WGS84", 36.0, -117.0, 20.0)
        theirs = with_attrs(grids, projection=proj)
        _, old = with_arrays(relocate, *args, differential_times=dts, grids=theirs)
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
    ok = [(vol, "volume", (0, 0, 0), (1, 1, 1))]
    none = np.array([-1, -1])
    good = dict(projection=proj, grids=ok, p_grid=np.array([0, -1]), s_grid=none)
    out = _gc.relocate_3d(*raw_args(), **good)
    assert len(out["events"]["latitude"]) == 3

    def bad(match, **kw):
        with pytest.raises((ValueError, TypeError), match=match):
            _gc.relocate_3d(*raw_args(), **(good | kw))

    bad("Projection", projection="tmerc")
    bad("NONE", projection=Projection.from_trans("NONE"))
    bad("expected", grids=[vol])
    bad("expected", grids=[(vol, "volume")])
    bad("3-D float64 or float32", grids=[(vol[0], "volume", (0, 0, 0), (1, 1, 1))])
    bad(
        "3-D float64 or float32",
        grids=[(vol.astype(int), "volume", (0, 0, 0), (1, 1, 1))],
    )
    bad("kind", grids=[(vol, "cube", (0, 0, 0), (1, 1, 1))])
    bad("origin", grids=[(vol, "volume", (0, 0), (1, 1, 1))])
    bad("spacing", grids=[(vol, "volume", (0, 0, 0), "x")])
    bad("spacing", grids=[(vol, "volume", (0, 0, 0), (1, 0, 1))])
    bad(
        r"p_grid\[1\]: must be -1 \(none\), or at least 0 and below",
        p_grid=np.array([0, 1]),
    )
    bad(r"s_grid\[0\]: must be -1", s_grid=np.array([-2, 0]))
    bad("p_grid: must have length 2, got 1", p_grid=np.array([0]))
    bad("maxlink", maxlink=0)
    bad("maxlink", maxlink=True)
    bad("nbeststa", nbeststa="many")
    bad("torgdifmax", torgdifmax="x")
    bad("torgdifmax", torgdifmax=-1.0)
    bad("shallowmode", shallowmode="deep")
    bad("shallowmode", shallowmode=1)
    bad("unknown parameter", bogus=1)
    # Strides that are not a multiple of the item size.
    odd = np.lib.stride_tricks.as_strided(np.ones(16), (2, 2, 2), (36, 12, 4))
    bad("ascontiguousarray", grids=[(odd, "volume", (0, 0, 0), (1, 1, 1))])


@pytest.mark.filterwarnings("ignore::seis.warnings.LocationFailedWarning")
def test_grid_inputs_are_not_copied(data):
    proj = Projection.from_proj("tmerc", "WGS84", 36.0, -117.0)
    g64 = np.ones((2, 3, 4))
    g32 = np.ones((1, 3, 4), np.float32)[:, :, ::-1]
    args = raw_args()
    seen = _gc.relocate_3d(
        *args,
        projection=proj,
        grids=[
            (g64, "volume", (0, 0, 0), (1, 1, 1)),
            (g32, "distance", (0, 0, 0), (1, 1, 1)),
        ],
        p_grid=np.array([0, -1]),
        s_grid=np.array([1, -1]),
        _debug_input_addresses=True,
    )["_input_addresses"]
    assert seen["grids[0]"] == g64.ctypes.data
    assert seen["grids[1]"] == g32.ctypes.data
    assert seen["time"] == args[0].ctypes.data
    assert seen["cc"] == args[11].ctypes.data
    # A grid's values through relocate, strided ones included, a 2D grid as a
    # view with a leading axis of one node.
    volume = data["grids"][0]
    flat = make_grid(
        np.ones((60, 40))[:, ::-1],
        origin=(0, 0),
        grid_spacing=(1000.0, 1000.0),
        grid_type="TIME2D",
        **{k: volume.attrs[k] for k in ("station", "source", "projection")},
        phase="S",
    )
    dts = data["dts"]
    _, out = spy_arrays(
        "seis._seis.growclust.relocate_3d",
        relocate,
        data["catalog"],
        data["stations"],
        differential_times=dts[dts["station"] == "S00"],
        grids=[volume, flat],
        also={"_debug_input_addresses": True},
    )
    seen = out["_input_addresses"]
    assert seen["grids[0]"] == volume.data.ctypes.data
    assert seen["grids[1]"] == flat.data.ctypes.data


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
    grid = (values, kind, origin, spacing)
    p_grid, s_grid = np.zeros((2, ns), np.int64)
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
        grid = (*grid[:3], (0.0, 1000.0, 1000.0))
    frame = d.choice(sorted(FRAMES))
    params = d.options(
        {
            "n_bootstrap": lambda d: d.choice([0, 3]),
            "shallowmode": lambda d: d.choice(["flat", "reflect", "linear", "throw"]),
            "maxlink": lambda d: d.integer(1, 3),
            "irelonorm": lambda d: d.integer(1, 3),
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
    more than input checks. Measured: 65 of 150 (43 %; the others are the
    perturbed cases and grids too small for the stations); checked against
    30 % (45)."""
    outcomes = Counter(
        relocate_3d_outcome(c) for c in seeded_cases(build_grid_case, 150)
    )
    print(dict(outcomes))
    assert outcomes["ok"] >= 45, dict(outcomes)


def build_lookup_case(d: Draws):
    """Grids with labels of random networks, stations and locations
    (some the dataset's), with random phases, some without a projection:
    the station lookup either relocates or raises ValueError."""
    data = _small()
    names = [f"S{k:02d}" for k in range(4)]
    base = data["grids"][:1]
    grids = {}
    broken = d.choice([*[{}] * 8, {"phase": "Sn"}, {"projection": None}])
    for n in range(d.integer(0, 8)):
        net = d.choice(["XX", "XX", "YY", "X_X"])
        sta = d.choice([*names, "ZZ"])
        loc = d.choice(["", "00", "10"])
        attrs = dict(station=station_label(net, sta, loc), phase=d.choice("PPPS"))
        [grid] = with_attrs(base, **(attrs | ({} if n else broken)))
        grids[attrs["station"], attrs["phase"]] = grid
    return data, Spool(grids.values())


_SMALL = {}


def _small():
    if not _SMALL:
        _SMALL.update(heterogeneous_dataset(n_events=4, n_stations=4))
    return _SMALL


def lookup_outcome(case) -> str:
    data, grids = case
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            relocate(
                data["catalog"],
                data["stations"],
                differential_times=data["dts"][data["dts"]["phase"] == "P"],
                grids=grids,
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
    """Seeded, as above. Measured: 25 of 60; checked against 15."""
    outcomes = Counter(lookup_outcome(c) for c in seeded_cases(build_lookup_case, 60))
    print(dict(outcomes))
    assert outcomes["ok"] >= 15, dict(outcomes)
