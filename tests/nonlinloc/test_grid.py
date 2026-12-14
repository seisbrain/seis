"""Grids, grid files, projections and interpolation."""

from __future__ import annotations

import math
import subprocess
import sys

import numpy as np
import pytest
from aseis._aseis import nonlinloc as _nll
from hypothesis import given, settings
from hypothesis import strategies as st
from nll_helpers import PROJECTION, is_mapped, small_grids

from aseis import nonlinloc as nll
from aseis.nonlinloc._grid import MAX_POINTS, _replace, _replace_files


def linear_grid(dtype=np.float64):
    """Values ``x + 2 y + 3 z`` on a 4 x 5 x 6 grid."""
    origin, spacing = (-1.0, 2.0, 0.5), (0.5, 1.0, 0.25)
    i, j, k = np.meshgrid(np.arange(4), np.arange(5), np.arange(6), indexing="ij")
    x, y, z = (origin[a] + spacing[a] * n for a, n in enumerate((i, j, k)))
    return nll.Grid(
        (x + 2 * y + 3 * z).astype(dtype),
        origin,
        spacing,
        "VELOCITY",
        projection=PROJECTION,
    )


def test_geometry_is_plain_attributes():
    """Other modules use a grid through numpy and tuples only."""
    g = linear_grid()
    assert isinstance(g.data, np.ndarray) and g.data.shape == (4, 5, 6)
    assert g.origin == (-1.0, 2.0, 0.5) and g.spacing == (0.5, 1.0, 0.25)
    assert g.shape == (4, 5, 6) and not g.is_2d and g.float_type == "DOUBLE"
    assert g.projection.trans.startswith("AZIMUTHAL_EQUIDIST")
    assert isinstance(g.projection.origin, tuple) and g.projection.rotation == 0.0
    np.testing.assert_allclose(g.coordinates(2), 0.5 + 0.25 * np.arange(6))
    assert "VELOCITY" in repr(g) and "source" not in repr(g)


def test_index_position_and_interpolation():
    g = linear_grid()
    p = g.position([1, 2.5], [0, 4], [5, 0.5])
    np.testing.assert_allclose(p, [[-0.5, 2.0, 1.75], [0.25, 6.0, 0.625]])
    np.testing.assert_allclose(g.index(*p.T), [[1, 0, 5], [2.5, 4, 0.5]])
    x = np.array([-1.0, 0.3, 0.5, 0.6, np.nan])
    y = np.array([2.0, 3.7, 6.0, 2.5, 3.0])
    z = np.array([0.5, 1.2, 1.75, 2.0, 1.0])
    v = g.interpolate(x, y, z)
    np.testing.assert_allclose(v[:3], x[:3] + 2 * y[:3] + 3 * z[:3], rtol=1e-12)
    assert np.isnan(v[3:]).all()  # outside, NaN
    # scalars, float32 data, geographic points
    assert g.interpolate(0.0, 3.0, 1.0)[0] == pytest.approx(9.0)
    g32 = linear_grid(np.float32)
    assert g32.float_type == "FLOAT"
    assert g32.interpolate(0.0, 3.0, 1.0)[0] == pytest.approx(9.0, rel=1e-6)
    lat, lon = PROJECTION.to_latlon(0.0, 3.0)
    assert g.interpolate_latlon(lat, lon, 1.0)[0] == pytest.approx(9.0, rel=1e-9)
    with pytest.raises(ValueError, match="no projection"):
        nll.Grid(g.data, g.origin, g.spacing).interpolate_latlon(0, 0, 0)


def test_interpolation_hypothesis():
    """Random points: inside, the trilinear value of a linear field is
    exact; outside, NaN."""
    g = linear_grid()

    @settings(max_examples=200, deadline=None)
    @given(st.floats(-2, 2), st.floats(1, 7), st.floats(0, 2.5))
    def check(x, y, z):
        v = g.interpolate(x, y, z)[0]
        inside = -1 <= x <= 0.5 and 2 <= y <= 6 and 0.5 <= z <= 1.75
        if inside:
            assert v == pytest.approx(x + 2 * y + 3 * z, abs=1e-9)
        else:
            assert math.isnan(v)

    check()


def test_validation():
    data = np.zeros((2, 3, 4))
    with pytest.raises(ValueError, match="3-dimensional"):
        nll.Grid(np.zeros((2, 3)), (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="float32 or float64"):
        nll.Grid(data.astype(int), (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="unknown grid type"):
        nll.Grid(data, (0, 0, 0), (1, 1, 1), "BANANA")
    with pytest.raises(ValueError, match="packed float32"):
        nll.Grid(data, (0, 0, 0), (1, 1, 1), "ANGLE")
    with pytest.raises(ValueError, match="3 values"):
        nll.Grid(data, (0, 0), (1, 1, 1))
    g = nll.Grid(data, (0, 0, 0), (1, 1, 1))
    with pytest.raises(ValueError, match="TIME or TIME2D"):
        g.travel_time(0, 0, 0)
    with pytest.raises(ValueError, match="ANGLE"):
        g.angle_values()
    angles = nll.Grid(np.zeros((2, 3, 4), np.float32), (0, 0, 0), (1, 1, 1), "ANGLE")
    with pytest.raises(ValueError, match="packed"):
        angles.interpolate(0, 0, 0)
    with pytest.raises(ValueError, match="shape of the time grid"):
        nll.Grid(
            data,
            (0, 0, 0),
            (1, 1, 1),
            "TIME",
            angles=nll.Grid(
                np.zeros((1, 1, 1), np.float32), (0, 0, 0), (1, 1, 1), "ANGLE"
            ),
        )
    t = nll.Grid(data, (0, 0, 0), (1, 1, 1), "TIME", source=("A", 0.0, 0.0, 0.0))
    with pytest.raises(ValueError, match="no angle grid"):
        t.travel_time(0, 0, 0, with_angles=True)


def test_travel_times_and_angles_of_computed_grids():
    """2D grids are read by distance from the station; angles come with
    them. A homogeneous top layer (5 km/s): t = r / 5 near the station."""
    grids = small_grids()
    g = next(g for g in grids if g.phase == "P" and g.source.label == "XX_S01_--")
    assert g.is_2d and g.shape[0] == 1 and g.angles.grid_type == "ANGLE2D"
    sx, sy = g.source.x, g.source.y
    t = g.travel_time(
        sx + np.array([1.0, 0.0, -2.0]), sy + np.array([0.0, 2.0, 0.0]), [1.0, 2.0, 3.0]
    )
    np.testing.assert_allclose(
        t, np.hypot([1.0, 2.0, 2.0], [1.0, 2.0, 3.0]) / 5.0, rtol=0.02
    )
    out = g.travel_time([sx + 3.0], [sy], [3.0], with_angles=True)
    np.testing.assert_allclose(out["time"], out["time"])
    # the angle at the event (3 km down, 3 km away) of the ray to the
    # station: 45 degrees from the upward vertical
    assert out["takeoff_angle"][0] == pytest.approx(135.0, abs=3.0)
    # 2D angle grids store a flag; travel_time resolves it from the
    # geometry: the ray at the event heads toward the station (rectangular
    # frame, clockwise from y)
    around = g.travel_time(
        sx + np.array([3.0, 0.0, -3.0, 0.0]),
        sy + np.array([0.0, 3.0, 0.0, -3.0]),
        np.full(4, 3.0),
        with_angles=True,
    )
    np.testing.assert_allclose(around["ray_azimuth"], [270.0, 180.0, 90.0, 0.0])
    az, _dip, q = g.angles.angle_values()
    assert az.shape == g.shape and q.dtype == np.int64
    assert np.isnan(g.travel_time(sx + 500.0, sy, 3.0)[0])


def test_angle_packing_round_trip():
    rng = np.random.default_rng(1)
    az = np.round(rng.uniform(0, 360, (2, 3, 4)), 1)
    dip = np.round(rng.uniform(0, 180, (2, 3, 4)), 1)
    q = rng.integers(0, 11, (2, 3, 4))
    g = nll.Grid.from_angles(az, dip, q, (0, 0, 0), (1, 1, 1))
    assert g.grid_type == "ANGLE" and g.data.dtype == np.float32
    a2, d2, q2 = g.angle_values()
    np.testing.assert_allclose(a2, az, atol=0.051)
    np.testing.assert_allclose(d2, dip, atol=0.051)
    np.testing.assert_array_equal(q2, q)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("mmap", [True, False])
def test_grid_files_round_trip(tmp_path, dtype, mmap):
    g = linear_grid(dtype)
    root = g.write(tmp_path / "model.P.mod.hdr")
    assert root == tmp_path / "model.P.mod"
    assert (tmp_path / "model.P.mod.buf").stat().st_size == g.data.size * np.dtype(
        dtype
    ).itemsize
    back = nll.read_grid(tmp_path / "model.P.mod.buf", mmap=mmap)
    assert is_mapped(back.data) == mmap
    assert back.data.dtype == dtype and back.shape == g.shape
    np.testing.assert_array_equal(back.data, g.data)
    assert back.origin == g.origin and back.spacing == g.spacing
    assert back.projection == g.projection and back.source is None
    assert back.phase is None  # not a travel-time grid
    if mmap:
        assert not back.data.flags.writeable
        with pytest.raises(ValueError):
            back.data[0, 0, 0] = 1


def test_time_grids_with_angles_round_trip(tmp_path):
    """Grid2Time file names: phase from the name, angle grid attached."""
    (g,) = [
        g for g in small_grids() if g.phase == "S" and g.source.label == "XX_S02_--"
    ]
    nll.write_grid(tmp_path / "m.S.XX_S02_--.time", g)
    nll.write_grid(tmp_path / "m.S.XX_S02_--.angle", g.angles)
    back = nll.read_grid(tmp_path / "m.S.XX_S02_--.time")
    assert back.phase == "S" and back.grid_type == "TIME2D"
    assert back.source.label == g.source.label
    np.testing.assert_allclose(
        back.source[1:], g.source[1:], atol=1e-6
    )  # %f in the header
    assert back.angles is not None and back.angles.grid_type == "ANGLE2D"
    np.testing.assert_array_equal(back.angles.data, g.angles.data)
    pts = (np.array([0.0, 3.0]), np.array([1.0, -2.0]), np.array([4.0, 6.0]))
    a = back.travel_time(*pts, with_angles=True)
    b = g.travel_time(*pts, with_angles=True)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-5)
    # without the angle file
    (tmp_path / "m.S.XX_S02_--.angle.hdr").unlink()
    assert nll.read_grid(tmp_path / "m.S.XX_S02_--.time", phase="P").angles is None
    # a short buffer is refused; release the map before truncating the
    # file in place, which Windows refuses for a mapped file
    del back
    (tmp_path / "m.S.XX_S02_--.time.buf").write_bytes(b"\0" * 8)
    with pytest.raises(ValueError, match="bytes"):
        nll.read_grid(tmp_path / "m.S.XX_S02_--.time")


def test_header_functions():
    text = nll.format_grid_header(
        [1, 3, 4],
        [0, 0, -1],
        [0.5, 0.5, 0.5],
        "TIME2D",
        source=("STA", 1.0, 2.0, -0.5),
        projection="SIMPLE 40 -120 0",
    )
    h = nll.parse_grid_header(text=text)
    assert list(h["shape"]) == [1, 3, 4] and h["float_type"] == "FLOAT"
    assert h["source"] == ("STA", 1.0, 2.0, -0.5)
    assert nll.Projection(h["projection"]).name == "SIMPLE"
    with pytest.raises(ValueError):
        nll.parse_grid_header(text="1 2")
    assert tuple(_nll.GRID_TYPES) == nll.GRID_TYPES and "PROB_DENSITY" in nll.GRID_TYPES


@pytest.mark.parametrize(
    "trans",
    [
        "AZIMUTHAL_EQUIDIST WGS-84 40 -120 15",
        "SDC 40 -120 -10",
        "SIMPLE 40 -120 30",
        "NONE",
    ],
)
def test_projections_round_trip(trans):
    p = nll.Projection(trans)
    lat = np.array([39.5, 40.0, 40.3])
    lon = np.array([-120.4, -120.0, -119.8])
    x, y = p.to_xy(lat, lon)
    lat2, lon2 = p.to_latlon(x, y)
    np.testing.assert_allclose(lat2, lat, atol=1e-9)
    np.testing.assert_allclose(lon2, lon, atol=1e-9)
    assert nll.Projection(p.transform) == p
    if p.name != "NONE":
        assert p.origin == (40.0, -120.0)
        # 0.1 degree of latitude is about 11.1 km
        x0, y0 = p.to_xy(40.0, -120.0)
        x1, y1 = p.to_xy(40.1, -120.0)
        assert math.hypot(x1[0] - x0[0], y1[0] - y0[0]) == pytest.approx(
            11.12, rel=0.01
        )
    with pytest.raises(ValueError):
        nll.Projection("LAMBERT 1 2 3")


def test_projection_helpers():
    p = nll.Projection.azimuthal_equidistant(
        10.0, 20.0, rotation=5.0, ellipsoid="GRS-80"
    )
    assert (
        p.ellipsoid == "GRS-80" and p.rotation == 5.0 and p.name == "AZIMUTHAL_EQUIDIST"
    )
    assert nll.core.as_projection(None) is None
    assert nll.core.as_projection(p) is p
    assert nll.core.as_projection(p.trans) == p
    assert nll.Projection("NONE").ellipsoid is None


def test_point_counts_are_bounded_before_allocating():
    """Inputs that are all broadcast cost no memory, so their length is
    bounded before the outputs are allocated: by the bindings (``MAX_ROWS``)
    and, before broadcasting into real arrays, by the Python layer
    (``MAX_POINTS``)."""
    big = np.broadcast_to(np.float64(0.0), (MAX_POINTS + 1,))
    g = linear_grid()
    (t,) = [g for g in small_grids() if g.phase == "P"][:1]
    raw = (
        lambda: _nll.interpolate(
            g.data, list(g.origin), list(g.spacing), big, big, big
        ),
        lambda: _nll.travel_times(
            t.data, list(t.origin), list(t.spacing), [0, 0, 0], big, big, big, mode="2D"
        ),
        lambda: _nll.project(PROJECTION.trans, big, big),
        lambda: _nll.unproject(PROJECTION.trans, big, big),
    )
    wrapped = (
        lambda: g.interpolate(big, 0.0, 0.0),
        lambda: t.travel_time(0.0, big, 0.0),
        lambda: PROJECTION.to_xy(big, 0.0),
        lambda: PROJECTION.to_latlon(0.0, big),
    )
    for calls, match in (
        (raw, "broadcast inputs is .* more than the limit"),
        (wrapped, "points is more than"),
    ):
        for call in calls:
            with pytest.raises(ValueError, match=match):
                call()
    # the bindings' limit, exactly: MAX_ROWS broadcast rows pass and one
    # more is refused, for every element-wise binding
    from aseis._aseis.common import MAX_ROWS

    over = np.broadcast_to(np.float64(0.0), (MAX_ROWS + 1,))
    for call in (
        lambda a: _nll.interpolate(g.data, list(g.origin), list(g.spacing), a, a, a),
        lambda a: _nll.travel_times(
            t.data, list(t.origin), list(t.spacing), [0, 0, 0], a, a, a, mode="2D"
        ),
        lambda a: _nll.project(PROJECTION.trans, a, a),
        lambda a: _nll.unproject(PROJECTION.trans, a, a),
    ):
        with pytest.raises(ValueError, match=f"is {MAX_ROWS + 1}, more than"):
            call(over)
    at = np.broadcast_to(np.float64(0.0), (MAX_ROWS,))
    v = _nll.interpolate(g.data, list(g.origin), list(g.spacing), at, at, at)
    assert v.shape == (MAX_ROWS,)
    del v
    # real arrays are not limited: their rows already take memory
    real = np.zeros(MAX_ROWS + 1)
    v = _nll.interpolate(g.data, list(g.origin), list(g.spacing), real, over, over)
    assert v.shape == (MAX_ROWS + 1,)
    del v, real
    # broadcasting scalars still works
    x, _ = PROJECTION.to_xy(40.0, [-120.0, -119.0])
    assert x.shape == (2,) and x[0] == pytest.approx(0.0, abs=1e-9)


@pytest.mark.parametrize("same_root", [True, False])
def test_writing_a_mapped_grid(tmp_path, same_root):
    """A memory-mapped grid written to its own root does not truncate the
    file it is mapped from (files are replaced, not overwritten)."""
    g = linear_grid(np.float32)
    root = g.write(tmp_path / "v")
    mapped = nll.read_grid(root)
    assert is_mapped(mapped.data)
    target = root if same_root else tmp_path / "w"
    out = mapped.write(target)
    np.testing.assert_array_equal(mapped.data, g.data)  # the map is intact
    back = nll.read_grid(out, mmap=False)
    np.testing.assert_array_equal(back.data, g.data)
    assert back.header() == g.header()
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        {"v.hdr", "v.buf", f"{target.name}.hdr", f"{target.name}.buf"}
    )


def test_replacing_a_mapped_file_keeps_the_old_map(tmp_path):
    """Writing new values over files that live grids and views map works on
    every OS (Windows included: the rename has POSIX semantics); the maps
    keep the old values and a new read gets the new ones."""
    g = linear_grid(np.float32)
    root = g.write(tmp_path / "v")
    row = nll.read_grid(root).data[1]  # a view alone holds this map
    other = nll.read_grid(root)
    new = nll.Grid(g.data * 2 + 1, g.origin, g.spacing, g.grid_type)
    assert new.write(root) == root
    np.testing.assert_array_equal(row, g.data[1])
    np.testing.assert_array_equal(other.data, g.data)
    np.testing.assert_array_equal(nll.read_grid(root).data, new.data)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.buf", "v.hdr"]
    with pytest.raises(FileNotFoundError):
        _nll.replace_files([(str(tmp_path / "v.buf"), str(tmp_path / "missing"))])
    np.testing.assert_array_equal(nll.read_grid(root).data, new.data)


def test_failed_write_leaves_no_temporary_file(tmp_path):
    path = tmp_path / "v.buf"
    path.write_bytes(b"old")

    def fail(f):
        f.write(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError, match="disk full"):
        _replace(path, fail)
    assert [p.name for p in tmp_path.iterdir()] == ["v.buf"]
    assert path.read_bytes() == b"old"
    # each write has its own temporary file (threads never share one)
    names = []
    for _ in range(2):
        _replace(path, lambda f: names.append(f.name))
    assert len(set(names)) == 2 and str(path) not in names


@pytest.mark.parametrize("failing", ["buf", "hdr"])
def test_a_failed_write_keeps_the_old_pair(tmp_path, failing):
    """A write that fails part way (its .buf or .hdr cannot be written, or
    a directory stands at one of the paths) keeps the old pair and leaves
    no other file; a later write succeeds. (Rust tests the rollback of a
    rename that fails after others succeeded.)"""
    old = linear_grid(np.float32)
    root = old.write(tmp_path / "v")
    new = nll.Grid(np.zeros((1, 2, 3), np.float64), (0, 0, 0), (1, 1, 1))

    def check_old_pair():
        assert sorted(p.name for p in tmp_path.iterdir()) == ["v.buf", "v.hdr"]
        back = nll.read_grid(root, mmap=False)
        assert back.header() == old.header()
        np.testing.assert_array_equal(back.data, old.data)

    contents = {"buf": b"new values", "hdr": b"new header", failing: _fail}
    files = [(tmp_path / f"v.{k}", contents[k]) for k in ("buf", "hdr")]
    with pytest.raises(OSError, match="disk full"):
        _replace_files(files)
    check_old_pair()
    # a directory at the .hdr (or .buf) path fails before anything moves
    blocked = tmp_path / f"v.{failing}"
    blocked.rename(tmp_path / "keep")
    blocked.mkdir()
    with pytest.raises(OSError, match="is a directory"):
        new.write(root)
    blocked.rmdir()
    (tmp_path / "keep").rename(blocked)
    check_old_pair()
    new.write(root)
    np.testing.assert_array_equal(nll.read_grid(root, mmap=False).data, new.data)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.buf", "v.hdr"]


def _fail(f):
    f.write(b"partial")
    raise OSError("disk full")


def test_null_angles_are_nan():
    """Edge nodes have NonLinLoc's null angles; every reader reports NaN."""
    (t,) = [
        g for g in small_grids() if g.phase == "P" and g.source.label == "XX_S01_--"
    ]
    az, dip, q = t.angles.angle_values()
    null = np.isnan(dip)
    assert null[:, 0, :].all() and null[:, -1, :].all() and null[:, :, -1].all()
    assert np.isnan(az[null]).all() and (q[null] == 0).all()
    assert not null[:, 1:-1, 1:-1].any()
    # round trip: NaN packs to the null word
    back = nll.Grid.from_angles(az, dip, q, t.origin, t.spacing, grid_type="ANGLE2D")
    np.testing.assert_array_equal(
        back.data.view(np.uint32), t.angles.data.view(np.uint32)
    )
    # take-off angles at an edge node and outside the grid
    s = t.source
    reach = (t.shape[1] - 1) * t.spacing[1]
    out = t.travel_time(
        [s.x + reach, s.x + 2 * reach, s.x + 3.0],
        [s.y, s.y, s.y],
        [5.0, 5.0, 5.0],
        with_angles=True,
    )
    assert np.isfinite(out["time"][0]) and np.isnan(out["time"][1])
    assert (
        np.isnan(out["takeoff_angle"][:2]).all()
        and np.isnan(out["ray_azimuth"][:2]).all()
    )
    assert (out["ray_quality"][:2] == 0).all()
    assert np.isfinite(out["takeoff_angle"][2]) and out["ray_quality"][2] > 0


@pytest.mark.skipif(
    sys.platform == "win32",
    reason="POSIX only: on Windows each map holds a file handle, of which "
    "there is no small limit (and no resource module to set one)",
)
def test_many_mapped_grids_hold_no_file_descriptors(tmp_path):
    """300 grids stay usable with a limit of 64 open files."""
    g = linear_grid(np.float32)
    for i in range(300):
        g.write(tmp_path / f"g{i}")
    code = f"""
import resource
from aseis import nonlinloc as nll
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
grids = [nll.read_grid({str(tmp_path)!r} + f"/g{{i}}") for i in range(300)]
assert sum(float(g.data.sum()) for g in grids) == 300 * float(grids[0].data.sum())
print("ok")
"""
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_map_grid_errors(tmp_path):
    path = tmp_path / "x.buf"
    path.write_bytes(b"\0" * 16)
    assert _nll.map_grid(str(path), [1, 2, 2], "FLOAT").shape == (1, 2, 2)
    assert _nll.map_grid(str(path), [1, 1, 2], "DOUBLE").dtype == np.float64
    with pytest.raises(ValueError, match="bytes"):
        _nll.map_grid(str(path), [1, 2, 3], "FLOAT")
    with pytest.raises(ValueError, match="FLOAT or DOUBLE"):
        _nll.map_grid(str(path), [1, 2, 2], "INT")
    with pytest.raises(ValueError, match="negative"):
        _nll.map_grid(str(path), [1, -2, 2], "FLOAT")
    # an empty axis does not let the others exceed the node limit
    for shape in ([0, 2**63 - 1, 2], [0, 2**40, 1], [2**40, 0, 0]):
        with pytest.raises(ValueError, match="more than"):
            _nll.map_grid(str(path), shape, "FLOAT")
    assert _nll.map_grid(str(path), [0, 2, 2], "FLOAT").shape == (0, 2, 2)
    with pytest.raises(FileNotFoundError):
        _nll.map_grid(str(tmp_path / "missing.buf"), [1, 1, 1], "FLOAT")
    a = _nll.map_grid(str(path), [1, 2, 2], "FLOAT")
    assert type(a.base).__name__ == "MappedBuffer" and not a.flags.writeable
    with pytest.raises(ValueError, match="read-only"):
        a[0, 0, 0] = 1.0
