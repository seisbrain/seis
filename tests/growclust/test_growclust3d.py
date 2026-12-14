"""GrowClust3D through ``aseis.growclust``: 3-D travel-time grids in a
laterally heterogeneous medium against a 1-D approximation, NonLinLoc
grids, the grid adapter, the projection and the ``relocate_3d`` binding."""

from __future__ import annotations

import warnings
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
from aseis._aseis import growclust as _gc
from growclust_helpers import (
    VP,
    VPVS,
    Draws,
    heterogeneous_dataset,
    relative_error,
    seeded_cases,
    small_tables,
)
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from aseis.core.velocity import VelocityModel
from aseis.growclust import (
    MissingStationWarning,
    Projection,
    TravelTimeGrid,
    as_travel_time_grid,
    read_nll_grid,
    relocate,
    relocate_arrays,
)


@pytest.fixture(scope="module")
def data():
    return heterogeneous_dataset()


def positions(cat, proj):
    o = [e.preferred_origin() for e in cat]
    x, y = proj.forward(
        np.array([v.latitude for v in o]), np.array([v.longitude for v in o])
    )
    return np.column_stack([x, y, [v.depth / 1000.0 for v in o]])


def test_three_d_grids_beat_a_one_d_model(data):
    proj = data["projection"]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cat3, res3 = relocate(
            data["catalog"],
            data["stations"],
            data["dts"],
            grids=data["grids"],
            vpvs_factor=VPVS,
            return_results=True,
        )
    model = VelocityModel(depth=[0.0], vp=[VP], vs=[VP / VPVS])
    cat1, res1 = relocate(
        data["catalog"],
        data["stations"],
        data["dts"],
        model,
        projection=proj,
        return_results=True,
    )
    before = relative_error(positions(data["catalog"], proj), data["true_xyz"])
    err3 = relative_error(positions(cat3, proj), data["true_xyz"])
    err1 = relative_error(positions(cat1, proj), data["true_xyz"])
    assert before > 0.4
    assert err3 < 0.06, err3
    assert err1 > 2.5 * err3, (err1, err3)
    for res in (res3, res1):
        assert (res["events"]["cluster_size"] == 12).all()
        assert res["datum_km"] == 0.0
    assert res3["summary"]["rms_p"] < 0.006
    assert res1["summary"]["rms_p"] > 2 * res3["summary"]["rms_p"]
    # Origins carry the depth in m and the cluster comment.
    o = cat3[0].preferred_origin()
    assert o.depth == pytest.approx(res3["events"]["depth"][0] * 1000.0)
    assert "GrowClust cluster 1 with 12 events" in o.comments[0].text


def test_bootstrap_and_options(data):
    cat, res = relocate(
        data["catalog"],
        data["stations"],
        data["dts"],
        grids=data["grids"],
        n_bootstrap=4,
        seed=2,
        maxlink=6,
        nbeststa=10,
        shallow="reflect",
        return_results=True,
    )
    assert res["bootstrap"]["latitude"].shape == (4, 12)
    assert np.isfinite(res["events"]["mad_h"]).all()
    h = cat[0].preferred_origin().origin_uncertainty.horizontal_uncertainty
    assert 0 < h < 200.0


def test_missing_grids_and_projection_checks(data):
    grids = dict(data["grids"])
    del grids[("XX.S03", "P")]
    only = r"^1 station\(s\) without travel-time grids.*: XX.S03$"
    with pytest.warns(MissingStationWarning, match=only):
        relocate(data["catalog"], data["stations"], data["dts"], grids=grids)
    # An S grid alone serves P as well (scaled by 1/vpvs).
    s_only = {(k[0], "S"): v for k, v in data["grids"].items()}
    relocate(data["catalog"], data["stations"], data["dts"], grids=s_only)

    bare = {
        k: TravelTimeGrid(data=v.data, origin=v.origin, spacing=v.spacing)
        for k, v in data["grids"].items()
    }
    with pytest.raises(ValueError, match="give the projection"):
        relocate(data["catalog"], data["stations"], data["dts"], grids=bare)
    relocate(
        data["catalog"],
        data["stations"],
        data["dts"],
        grids=bare,
        projection=data["projection"],
    )
    other = Projection("tmerc", "WGS84", 36.0, -117.0, 0.0)
    with pytest.raises(ValueError, match="differs from the relocation projection"):
        relocate(
            data["catalog"],
            data["stations"],
            data["dts"],
            grids=data["grids"],
            projection=other,
        )
    mixed = dict(bare)
    mixed[("XX.S00", "P")] = TravelTimeGrid(
        data=bare[("XX.S00", "P")].data,
        origin=(-6.0, -6.0, 0.0),
        spacing=(0.25, 0.25, 0.5),
        projection=other,
    )
    mixed[("XX.S01", "P")] = data["grids"][("XX.S01", "P")]
    with pytest.raises(ValueError, match="different projections"):
        relocate(data["catalog"], data["stations"], data["dts"], grids=mixed)
    with pytest.raises(ValueError, match="need a projection"):
        relocate_arrays(*([np.zeros(0)] * 13), grids=[])
    # min_ray_parameter shapes the tables of a velocity model only: with
    # grids it is refused (before: silently ignored), in both APIs and
    # before any work, also when the grids map is empty.
    from aseis.growclust import events_table, relocate_tables

    only = r"\['min_ray_parameter'\] apply only to the travel-time tables"
    for grid_map in (data["grids"], {}):
        with pytest.raises(ValueError, match=only):
            relocate(
                data["catalog"],
                data["stations"],
                data["dts"],
                grids=grid_map,
                min_ray_parameter=0.1,
            )
    with pytest.raises(ValueError, match=only):
        relocate_tables(
            events_table(data["catalog"]),
            data["stations"],
            data["dts"],
            grids=data["grids"],
            min_ray_parameter=0.1,
        )
    # With a velocity model it applies, with or without a projection.
    model = VelocityModel(depth=[0.0], vp=[VP], vs=[VP / VPVS])
    for proj in (None, data["projection"]):
        relocate(
            data["catalog"],
            data["stations"],
            data["dts"],
            model,
            projection=proj,
            min_ray_parameter=0.1,
        )


def write_nll(stem, data, kind, transform):
    nx, ny, nz = data.shape
    head = (
        f"{nx} {ny} {nz}  -6.0 -6.0 0.0  0.25 0.25 0.5 {kind} FLOAT\n"
        f"S00 1.0 2.0 0.0\n{transform}\n"
    )
    with open(f"{stem}.hdr", "w") as f:
        f.write(head)
    data.astype("<f4").tofile(f"{stem}.buf")


def test_nonlinloc_grids_are_memory_mapped(tmp_path, data):
    g = data["grids"][("XX.S00", "P")]
    stem = tmp_path / "model.P.S00.time"
    write_nll(
        stem,
        g.data,
        "TIME",
        "TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 36.0  LongOrig -117.0  "
        "RotCW 20.0",
    )
    # A UTM-style header: false easting and scale factor are honoured.
    utm_stem = tmp_path / "utm.P.S00.time"
    write_nll(
        utm_stem,
        g.data,
        "TIME",
        "TRANSFORM  TRANS_MERC RefEllipsoid WGS-84  LatOrig 36.0  LongOrig -117.0  "
        "RotCW 0.0  UseFalseEasting 1  FalseEasting 500000  ScaleFactor 0.9996",
    )
    utm = read_nll_grid(utm_stem).projection
    assert (utm.scale, utm.false_easting) == (0.9996, 500.0)
    x, y = utm.forward(np.array([36.5]), np.array([-117.5]))
    assert (x[0], y[0]) == pytest.approx((455.2222001952508, 55.57584742478494))
    for path in (stem, f"{stem}.hdr", f"{stem}.buf"):
        r = read_nll_grid(path)
        assert isinstance(r.data, np.memmap)
        assert r.kind == "volume" and r.origin == (-6.0, -6.0, 0.0)
        np.testing.assert_array_equal(r.data, g.data)
        assert repr(r.projection) == repr(data["projection"])
    # The binding reads the mapped file in place.
    seen = relocate_arrays(
        *([np.zeros(1)] * 7),
        *([np.zeros(0, np.int64)] * 4),
        np.zeros(0),
        np.zeros(0),
        grids=[r],
        p_grid=[0],
        s_grid=[-1],
        projection=data["projection"],
        _debug_input_addresses=True,
    )["_input_addresses"]
    assert seen["grids[0]"] == r.data.ctypes.data
    # A distance grid without a transform, and unsupported headers.
    stem2 = tmp_path / "flat"
    write_nll(stem2, np.ones((1, 5, 4), np.float32), "TIME2D", "TRANS NONE")
    flat = read_nll_grid(stem2)
    assert flat.kind == "distance" and flat.projection is None
    # Grids in frames without an equivalent (as aseis.nonlinloc writes) are
    # refused, and the error names the workaround for 2-D grids, which
    # works: their times depend only on the distance. Each grid has its own
    # file: a file that a live grid maps (``flat`` above) cannot be
    # rewritten on Windows.
    for k, transform in enumerate(
        (
            "TRANS AZIMUTHAL_EQUIDIST RefEllipsoid WGS-84 LatOrig 36 LongOrig -117 "
            "RotCW 0",
            "TRANS SIMPLE LatOrig 36 LongOrig -117 RotCW 0",
        )
    ):
        refused = tmp_path / f"refused{k}"
        write_nll(refused, np.ones((1, 5, 4), np.float32), "TIME2D", transform)
        with pytest.raises(ValueError) as err:
            read_nll_grid(refused)
        message = str(err.value)
        assert 'kind="distance"' in message and "projection=" in message
        assert "3-D (TIME) grids in these frames cannot" in message
        # The header is checked before mapping: the traceback (alive in
        # ``err``, as sys.last_value would be) holds no map of the file.
        frames = [entry.frame.f_locals for entry in err.traceback]
        assert not any(isinstance(v, np.memmap) for f in frames for v in f.values()), (
            frames
        )
    # The workaround: a TIME2D grid's values (here a homogeneous medium)
    # wrapped as a distance grid without a projection, and relocate given
    # the projection. The refused file can be rewritten while ``err`` is
    # alive, since the failed read mapped nothing.
    dist, depth = np.arange(121) * 0.5, np.arange(41) * 0.5
    times = (np.hypot(dist[:, None], depth[None, :]) / VP)[np.newaxis]
    write_nll(refused, times, "TIME2D", transform)
    wrapped = TravelTimeGrid(
        data=np.fromfile(f"{refused}.buf", "<f4").reshape(times.shape),
        origin=(0.0, 0.0, 0.0),
        spacing=(0.5, 0.5, 0.5),
        kind="distance",
    )
    assert wrapped.projection is None
    _, res = relocate(
        data["catalog"],
        data["stations"],
        data["dts"],
        grids={key: wrapped for key in data["grids"] if key[1] == "P"},
        projection=data["projection"],
        vpvs_factor=VPVS,
        return_results=True,
    )
    assert res["summary"]["n_relocated"] >= 6
    # A transform with an equivalent names no workaround.
    with pytest.raises(ValueError) as err:
        Projection.from_nll("GLOBAL", "WGS-84", 0, 0)
    assert "TIME2D" not in str(err.value)
    for kind, dtype in (("VELOCITY", "FLOAT"), ("TIME", "SHORT")):
        (tmp_path / "bad.hdr").write_text(f"1 1 1 0 0 0 1 1 1 {kind} {dtype}\n")
        with pytest.raises(ValueError, match=r"travel-time grid|data type"):
            read_nll_grid(tmp_path / "bad")


def test_grid_adapter():
    values = np.arange(24.0).reshape(1, 4, 6)
    duck = SimpleNamespace(
        values=values.astype(np.int32),
        origin=[0, 0, 0],
        spacing=[1, 0.5, 0.5],
        grid_type="time2d",
        transform={
            "projection": "LAMBERT",
            "ellipsoid": "Clarke-1866",
            "latitude": 30.0,
            "longitude": -100.0,
            "rotation": 0.0,
            "parallels": (25.0, 35.0),
        },
    )
    g = as_travel_time_grid(duck)
    assert g.kind == "distance" and g.data.dtype == np.float64
    assert g.projection.kind == "lcc" and g.projection.parallels == (25.0, 35.0)
    assert as_travel_time_grid(g) is g
    two_d = TravelTimeGrid(
        data=values[0], origin=(0, 0, 0), spacing=(1, 1, 1), kind="distance"
    )
    assert two_d.data.shape == (1, 4, 6)
    with pytest.raises(TypeError, match="cannot use"):
        as_travel_time_grid(SimpleNamespace(data=values))
    with pytest.raises(ValueError, match="3-D"):
        TravelTimeGrid(data=values[0], origin=(0, 0, 0), spacing=(1, 1, 1))
    with pytest.raises(ValueError, match="kind"):
        TravelTimeGrid(data=values, origin=(0, 0, 0), spacing=(1, 1, 1), kind="cube")
    # NonLinLoc transforms without a PROJ equivalent are refused, not
    # silently treated as "no projection".
    for kind, match in (
        ("SIMPLE", "flat-Earth"),
        ("SDC", "flat-Earth"),
        ("AZIMUTHAL_EQUIDIST", "spherical azimuthal"),
        ("GLOBAL", "no GrowClust3D"),
    ):
        duck = SimpleNamespace(
            data=values,
            origin=(0, 0, 0),
            spacing=(1, 1, 1),
            kind="volume",
            transform={"projection": kind, "ellipsoid": None},
        )
        with pytest.raises(ValueError, match=match):
            as_travel_time_grid(duck)
    # A transform without an origin fails the checks, not with a KeyError.
    duck.transform = {"projection": "TRANS_MERC", "ellipsoid": "WGS-84"}
    with pytest.raises(ValueError, match="lat0"):
        as_travel_time_grid(duck)


def test_projection():
    p = Projection("tmerc", "WGS84", 39.665, -119.69, 0.0)
    # PROJ 9 via GrowClust3D's Proj.jl (see the crate's projection tests).
    x, y = p.forward(np.array([38.1]), np.array([-118.2]))
    assert x[0] == pytest.approx(130.69600657286443, abs=1e-9)
    assert y[0] == pytest.approx(-172.68701954157729, abs=1e-9)
    lat, lon = p.inverse(x, y)
    assert (lat[0], lon[0]) == pytest.approx((38.1, -118.2), abs=1e-9)
    assert (p.kind, p.ellipsoid, p.latitude, p.longitude, p.rotation) == (
        "tmerc",
        "WGS84",
        39.665,
        -119.69,
        0.0,
    )
    assert p.parallels is None and "tmerc" in repr(p)
    nll = Projection.from_nll("LAMBERT", "WGS-84", 39.0, -119.0, 5.0, (38.0, 40.0))
    assert (nll.kind, nll.ellipsoid, nll.parallels) == ("lcc", "WGS84", (38.0, 40.0))
    for args in (
        ("utm", "WGS84", 0, 0),
        ("tmerc", "mars", 0, 0),
        ("lcc", "WGS84", 0, 0),
        ("tmerc", "WGS84", 95.0, 0),
    ):
        with pytest.raises(ValueError):
            Projection(*args)
    for kind, match in (
        ("SIMPLE", "flat-Earth transform with no PROJ equivalent"),
        ("SDC", "flat-Earth transform with no PROJ equivalent"),
        ("AZIMUTHAL_EQUIDIST", "spherical azimuthal equidistant"),
        ("GLOBAL", "no GrowClust3D equivalent"),
    ):
        with pytest.raises(ValueError, match=match):
            Projection.from_nll(kind, "WGS-84", 0, 0)
    # UTM-style transverse Mercator (PROJ 9.5.1: +proj=tmerc +lat_0=36
    # +lon_0=-117 +k_0=0.9996 +x_0=500000).
    utm = Projection("tmerc", "WGS84", 36.0, -117.0, scale=0.9996, false_easting=500.0)
    assert (utm.scale, utm.false_easting) == (0.9996, 500.0)
    assert "scale=0.9996" in repr(utm) and "false_easting=500" in repr(utm)
    x, y = utm.forward(np.array([36.5, 35.4]), np.array([-117.5, -116.2]))
    np.testing.assert_allclose(x, [455.2222001952508, 572.6450758234498], atol=1e-9)
    np.testing.assert_allclose(y, [55.57584742478494, -66.2516442119232], atol=1e-9)
    assert (p.scale, p.false_easting) == (1.0, 0.0)
    with pytest.raises(ValueError, match="ScaleFactor"):
        Projection("tmerc", "WGS84", 0, 0, scale=0.0)
    with pytest.raises(ValueError):
        Projection("merc", "WGS84", 0, 0, false_easting=500.0)
    # Outside the transverse Mercator's domain, PROJ and the port give
    # infinity (and relocation refuses such events).
    x, _ = Projection("tmerc", "WGS84", 0.0, 0.0).forward(
        np.array([0.0, 0.0]), np.array([80.0, 85.0])
    )
    assert np.isfinite(x[0]) and np.isinf(x[1])
    with pytest.raises(ValueError, match="ellipsoid"):
        Projection.from_nll("MERC", "Mars", 0, 0)
    with pytest.raises(ValueError, match="elements but"):
        p.forward(np.zeros(2), np.zeros(3))
    rec = np.zeros(3, dtype=[("a", "i1"), ("b", "f8")])
    with pytest.raises(ValueError, match="ascontiguousarray"):
        p.inverse(rec["b"], np.zeros(3))


def test_parse_nll_header():
    h = _gc.parse_nll_header(
        "2 3 4 0 1 2 0.5 0.5 0.5 TIME DOUBLE\nSTA 1 2 3\n"
        "TRANS AZIMUTHAL_EQUIDIST RefEllipsoid GRS-80 LatOrig 10 LongOrig 20 RotCW 0\n"
    )
    assert h["n"] == (2, 3, 4) and h["data_type"] == "DOUBLE"
    assert h["station"] == ("STA", 1.0, 2.0, 3.0)
    assert h["transform"]["projection"] == "AZIMUTHAL_EQUIDIST"
    assert _gc.parse_nll_header("1 1 1 0 0 0 1 1 1 TIME FLOAT\n")["transform"] is None
    with pytest.raises(ValueError):
        _gc.parse_nll_header("garbage")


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
    proj = Projection("aeqd", "WGS84", 36.0, -117.0)
    vol = np.ones((2, 2, 2))
    ok = [(vol, "volume", (0, 0, 0), (1, 1, 1), 1.0)]
    out = _gc.relocate_3d(
        *raw_args(), projection=proj, grids=ok, p_grid=np.array([0, -1])
    )
    assert len(out["events"]["latitude"]) == 3
    # GrowClust3D with 1-D tables.
    out = _gc.relocate_3d(*raw_args(), projection=proj, tables=small_tables())
    assert out["events"]["cluster_size"].tolist() == [1, 1, 1]

    def bad(match, **kw):
        kw.setdefault("projection", proj)
        with pytest.raises((ValueError, TypeError), match=match):
            _gc.relocate_3d(*raw_args(), **kw)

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
    bad("out of range", grids=ok, p_grid=np.array([0, 1]))
    bad("out of range", grids=ok, s_grid=np.array([-2, 0]))
    bad("p_grid: has 1 entries for 2 stations", grids=ok, p_grid=np.array([0]))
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
    proj = Projection("tmerc", "WGS84", 36.0, -117.0)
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
    assert seen["rxcor"] == args[12].ctypes.data


def build_grid_case(d: Draws):
    """A small valid GrowClust3D problem, then at most one aspect broken."""
    nq = d.integer(1, 5)
    ns = d.integer(1, 3)
    nd = d.integer(0, 30)
    args = [
        d.reals(nq, 0, 1e6),
        36.0 + d.reals(nq, -0.01, 0.01),
        -117.0 + d.reals(nq, -0.01, 0.01),
        d.reals(nq, 0.0, 10.0),
        36.0 + d.reals(ns, -0.1, 0.1),
        -117.0 + d.reals(ns, -0.1, 0.1),
        d.reals(ns, 0, 100),
        d.integers(nd, 0, nq - 1),
        d.integers(nd, 0, nq - 1),
        d.integers(nd, 0, ns - 1),
        d.integers(nd, 1, 2),
        d.reals(nd, -0.5, 0.5),
        d.reals(nd, 0.0, 1.0),
    ]
    shape = (d.integer(1, 4), d.integer(1, 4), d.integer(1, 4))
    kind = d.choice(["volume", "distance"])
    if kind == "distance":
        shape = (1, *shape[1:])
    dtype = d.choice([np.float32, np.float64])
    values = d.reals(shape, 0, 30, dtype=dtype)
    spacing = tuple(d.real(0.1, 20) for _ in range(3))
    origin = tuple(d.real(-20, 0) for _ in range(3))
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
        grid = (*grid[:3], (0.0, 1.0, 1.0), grid[4])
    proj = d.choice(["tmerc", "aeqd", "merc", "lcc"])
    params = d.options(
        {
            "nboot": lambda d: d.integer(0, 3),
            "shallow": lambda d: d.choice(["flat", "reflect", "linear", "throw"]),
            "maxlink": lambda d: d.integer(1, 3),
            "norm": lambda d: d.integer(1, 3),
        }
    )
    return args, grid, p_grid, s_grid, proj, params, what


@st.composite
def grid_inputs(draw):
    return build_grid_case(Draws(draw=draw))


def relocate_3d_outcome(case) -> str:
    """Run one fuzz case: "ok" or "error" (ValueError); anything else
    fails."""
    args, grid, p_grid, s_grid, kind, params, what = case
    proj = Projection(
        kind, "WGS84", 36.0, -117.0, 10.0, (35.0, 37.0) if kind == "lcc" else None
    )
    try:
        out = _gc.relocate_3d(
            *args, projection=proj, grids=[grid], p_grid=p_grid, s_grid=s_grid, **params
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
