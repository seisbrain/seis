"""NonLinLoc's travel-time grids as patches (:mod:`seis.core.grid`);
grid files, projections and interpolation themselves are tested in
``tests/core``."""

from __future__ import annotations

import numpy as np
import pytest
from nll_helpers import PROJECTION, small_grids
from seis._seis import common as _common
from shared import assert_mapped

from seis import Patch, Spool
from seis.core import grid as G
from seis.core.proj import Projection
from seis.locate import nonlinloc as nll


def of(grids: Spool, station: str, phase: str) -> Spool:
    """The travel-time grid of a station and phase, and its angles."""
    return grids.select(station=f"XX_{station}_--", phase=phase)


def test_computed_grids_follow_the_grid_convention():
    """A grid of times and one of angles per station and phase: 2D grids
    by distance and depth with the header's x axis kept, angles packed,
    the projection and source in the attrs."""
    grids = small_grids()
    assert len(grids) == 32
    t, a = of(grids, "S01", "P")
    G.check_grid(t)
    assert t.dims == ("distance", "depth") and t.attrs["grid_type"] == "TIME2D"
    assert a.attrs["grid_type"] == "ANGLE2D" and a.dtype == np.float32
    assert t.attrs["station"] == "XX_S01_--" and t.attrs["phase"] == "P"
    assert (t.attrs["x0"], t.attrs["dx"]) == (0.0, 500.0)
    assert G.projection_of(t) == PROJECTION
    assert t.attrs["nll_transform"] == PROJECTION.transform
    assert {**t.attrs, "grid_type": "ANGLE2D"} == {**a.attrs, "data_units": "s"}
    sx, sy = PROJECTION.to_xy(*_station_latlon(1))
    np.testing.assert_allclose(t.attrs["source"][:2], [sx, sy], atol=1e-9)
    # Rust's arrays are moved into numpy, not copied
    for v in (t.data, a.data):
        assert not v.flags.owndata and v.base is not None
    three = small_grids("3D", grid_spacing=1000.0, angles=False)
    [t3] = of(three, "S01", "S")  # no angles
    assert t3.dims == ("x", "y", "depth")
    assert "x0" not in t3.attrs and t3.attrs["grid_type"] == "TIME"


def _station_latlon(i: int):
    from nll_helpers import stations

    s = stations().iloc[i]
    return s["latitude"], s["longitude"]


def test_travel_times_and_angles_of_computed_grids():
    """2D grids are read by distance from the station; angles come with
    them. A homogeneous top layer (5000 m/s): t = r / 5000 near the
    station."""
    g = of(small_grids(), "S01", "P")
    sx, sy, _ = g[0].attrs["source"]
    t = G.travel_time(
        g,
        sx + np.array([1000.0, 0.0, -2000.0]),
        sy + np.array([0.0, 2000.0, 0.0]),
        [1000.0, 2000.0, 3000.0],
    )
    np.testing.assert_allclose(
        t,
        np.hypot([1000.0, 2000.0, 2000.0], [1000.0, 2000.0, 3000.0]) / 5000.0,
        rtol=0.02,
    )
    out = G.travel_time_and_angles(g, [sx + 3000.0], [sy], [3000.0])
    # the angle at the event (3 km down, 3 km away) of the ray to the
    # station: 45 degrees from the upward vertical
    assert out["takeoff_angle"][0] == pytest.approx(135.0, abs=3.0)
    # 2D angle grids store a flag; travel_time resolves it from the
    # geometry: the ray at the event heads toward the station (rectangular
    # frame, clockwise from y)
    around = G.travel_time_and_angles(
        g,
        sx + np.array([3000.0, 0.0, -3000.0, 0.0]),
        sy + np.array([0.0, 3000.0, 0.0, -3000.0]),
        np.full(4, 3000.0),
    )
    np.testing.assert_allclose(around["ray_azimuth"], [270.0, 180.0, 90.0, 0.0])
    assert np.isnan(G.travel_time(g, sx + 500000.0, sy, 3000.0))


def test_time_grids_with_angles_round_trip(tmp_path):
    """Grid2Time file names: phase from the name, angle grid attached."""
    g = of(small_grids(), "S02", "S")
    root = tmp_path / "m.S.XX_S02_--.time"
    G._write_grid(g, root)
    back = G._read_grid(root)
    t, a = back
    assert (t.attrs["grid_type"], a.attrs["grid_type"]) == ("TIME2D", "ANGLE2D")
    for grid in back:
        assert grid.attrs["phase"] == "S" and grid.attrs["station"] == "XX_S02_--"
        # %f in the header
        np.testing.assert_allclose(
            grid.attrs["source"], g[0].attrs["source"], atol=1e-3
        )
        assert_mapped(grid.data)
    np.testing.assert_array_equal(a.data.view(np.uint32), g[1].data.view(np.uint32))
    pts = (
        np.array([0.0, 3000.0]),
        np.array([1000.0, -2000.0]),
        np.array([4000.0, 6000.0]),
    )
    a = G.travel_time_and_angles(back, *pts)
    b = G.travel_time_and_angles(g, *pts)
    for k in a:
        np.testing.assert_allclose(a[k], b[k], atol=1e-5)
    # without the angle file
    (tmp_path / "m.S.XX_S02_--.angle.hdr").unlink()
    [alone] = G._read_grid(root, phase="P")
    assert alone.attrs["phase"] == "P"


def test_header_functions():
    """read_grid_header reads what the header writer writes (the grids' own
    writer, `seis.io.write_grid`, writes headers through it)."""
    projection = Projection.from_trans("SIMPLE 40 -120 0")
    text = _common.format_grid_header(
        [1, 3, 4],
        [0, 0, -1000],
        [500.0, 500.0, 500.0],
        "TIME2D",
        source=("STA", 1000.0, 2000.0, -500.0),
        projection=projection,
    )
    h = nll.io.read_grid_header(text=text)
    assert list(h["shape"]) == [1, 3, 4] and h["float_type"] == "FLOAT"
    assert h["source"] == ("STA", 1000.0, 2000.0, -500.0)
    assert h["projection"].kind == "simple"
    assert h["transform"].startswith("TRANSFORM  SIMPLE")
    assert (
        nll.io.read_grid_header(text=text.replace(h["transform"], "TRANSFORM  NONE"))[
            "projection"
        ]
        is None
    )
    with pytest.raises(ValueError):
        nll.io.read_grid_header(text="1 2")
    with pytest.raises(ValueError, match="NonLinLoc"):
        _common.format_grid_header(
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            "VELOCITY",
            projection=Projection.from_proj("tmerc", "WGS84", 40, -120),
        )


def test_null_angles_are_nan():
    """Edge nodes have NonLinLoc's null angles; every reader reports NaN."""
    grids = of(small_grids(), "S01", "P")
    t, a = grids
    u = G.unpack_angles(a)
    az, dip, q = (u[k] for k in ("azimuth_flag", "dip", "quality"))
    null = np.isnan(dip)
    assert null[0, :].all() and null[-1, :].all() and null[:, -1].all()
    assert np.isnan(az[null]).all() and (q[null] == 0).all()
    assert not null[1:-1, 1:-1].any()
    # round trip: NaN packs to the null word
    back = G.pack_angles(az, dip, q)
    np.testing.assert_array_equal(back.view(np.uint32), a.data.view(np.uint32))
    # take-off angles at an edge node and outside the grid
    sx, sy, _ = t.attrs["source"]
    reach = float(t.get_array("distance")[-1])
    out = G.travel_time_and_angles(
        grids,
        [sx + reach, sx + 2 * reach, sx + 3000.0],
        [sy, sy, sy],
        [5000.0, 5000.0, 5000.0],
    )
    time = out["travel_time"]
    assert np.isfinite(time[0]) and np.isnan(time[1])
    assert (
        np.isnan(out["takeoff_angle"][:2]).all()
        and np.isnan(out["ray_azimuth"][:2]).all()
    )
    assert (out["ray_quality"][:2] == 0).all()
    assert np.isfinite(out["takeoff_angle"][2]) and out["ray_quality"][2] > 0


def _velocity(scale: float = 1.0, shape=(4, 5, 6)) -> Patch:
    i, j, k = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    return G.make_grid(
        ((i + 2 * j + 3 * k) * scale + 1).astype(np.float32),
        origin=(-1.0, 2.0, 0.5),
        grid_spacing=(0.5, 1.0, 0.25),
        grid_type="VELOCITY_METERS",
        projection=PROJECTION,
    )


@pytest.mark.parametrize("same_root", [True, False])
def test_writing_a_mapped_grid(tmp_path, same_root):
    """A memory-mapped grid written to its own root does not truncate the
    file it is mapped from (files are replaced, not overwritten)."""
    g = _velocity()
    root = G._write_grid(g, tmp_path / "v")
    [mapped] = G._read_grid(root)
    assert_mapped(mapped.data)
    target = root if same_root else tmp_path / "w"
    out = G._write_grid(mapped, target)
    np.testing.assert_array_equal(mapped.data, g.data)  # the map is intact
    [back] = G._read_grid(out, mmap=False)
    np.testing.assert_array_equal(back.data, g.data)
    assert G.geometry(back) == G.geometry(g)
    assert back.attrs["projection"] == g.attrs["projection"]
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        {"v.hdr", "v.buf", f"{target.name}.hdr", f"{target.name}.buf"}
    )


def test_replacing_a_mapped_file_keeps_the_old_map(tmp_path):
    """Writing new values over files that live grids and views map works on
    every OS (Windows included: the rename has POSIX semantics); the maps
    keep the old values and a new read gets the new ones."""
    g = _velocity()
    root = G._write_grid(g, tmp_path / "v")
    row = G._read_grid(root)[0].data[1]  # a view alone holds this map
    [other] = G._read_grid(root)
    new = _velocity(2.0)
    assert G._write_grid(new, root) == root
    np.testing.assert_array_equal(row, g.data[1])
    np.testing.assert_array_equal(other.data, g.data)
    np.testing.assert_array_equal(G._read_grid(root)[0].data, new.data)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.buf", "v.hdr"]


@pytest.mark.parametrize("failing", ["buf", "hdr"])
def test_a_failed_write_keeps_the_old_pair(tmp_path, failing):
    """A write that fails part way (a directory stands at its .buf or .hdr
    path) keeps the old pair and leaves no other file; a later write
    succeeds. (Rust tests the rollback of a rename that fails after others
    succeeded: ``seis_core::grid::buf::tests``.)"""
    old = _velocity()
    root = G._write_grid(old, tmp_path / "v")
    new = _velocity(2.0, shape=(1, 2, 3))

    def check_old_pair():
        assert sorted(p.name for p in tmp_path.iterdir()) == ["v.buf", "v.hdr"]
        [back] = G._read_grid(root, mmap=False)
        assert G.geometry(back) == G.geometry(old)
        np.testing.assert_array_equal(back.data, old.data)

    blocked = tmp_path / f"v.{failing}"
    blocked.rename(tmp_path / "keep")
    blocked.mkdir()
    with pytest.raises(OSError, match="is a directory"):
        G._write_grid(new, root)
    blocked.rmdir()
    (tmp_path / "keep").rename(blocked)
    check_old_pair()
    G._write_grid(new, root)
    [back] = G._read_grid(root, mmap=False)
    np.testing.assert_array_equal(back.data, new.data)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.buf", "v.hdr"]
