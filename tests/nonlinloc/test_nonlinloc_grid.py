"""NonLinLoc's travel-time grids as xarray grids (:mod:`seis.core.grid`);
grid files, projections and interpolation themselves are tested in
``tests/core``."""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr
from nll_helpers import PROJECTION, is_mapped, small_grids

from seis.core import grid as G
from seis.core.proj import Projection
from seis.locate import nonlinloc as nll


def test_computed_grids_follow_the_grid_convention():
    """One Dataset per station and phase, keyed ``(label, phase)``: 2D grids
    by distance and depth with the header's x axis kept, angles packed,
    the projection and source in the attrs."""
    grids = small_grids()
    assert len(grids) == 16 and all(isinstance(k, tuple) for k in grids)
    ds = grids["XX_S01_--", "P"]
    assert isinstance(ds, xr.Dataset) and set(ds.data_vars) == {"time", "angles"}
    G.check_grid(ds)
    t, a = ds["time"], ds["angles"]
    assert t.dims == ("distance", "depth") and t.attrs["grid_type"] == "TIME2D"
    assert a.attrs["grid_type"] == "ANGLE2D" and a.dtype == np.float32
    assert t.attrs["station"] == "XX_S01_--" and t.attrs["phase"] == "P"
    assert (t.attrs["x0"], t.attrs["dx"]) == (0.0, 500.0)
    assert G.projection_of(ds) == PROJECTION
    assert ds.attrs["nll_transform"] == PROJECTION.transform
    sx, sy = PROJECTION.to_xy(*_station_latlon(1))
    np.testing.assert_allclose(t.attrs["source"][:2], [sx, sy], atol=1e-9)
    # Rust's arrays are moved into numpy, not copied
    for v in (t.values, a.values):
        assert not v.flags.owndata and v.base is not None
    three = small_grids("3D", grid_spacing=1000.0, angles=False)
    t3 = three["XX_S01_--", "S"]
    assert isinstance(t3, xr.DataArray) and t3.dims == ("x", "y", "depth")
    assert "x0" not in t3.attrs and t3.attrs["grid_type"] == "TIME"


def _station_latlon(i: int):
    from nll_helpers import stations

    s = stations().iloc[i]
    return s["latitude"], s["longitude"]


def test_travel_times_and_angles_of_computed_grids():
    """2D grids are read by distance from the station; angles come with
    them. A homogeneous top layer (5000 m/s): t = r / 5000 near the
    station."""
    g = small_grids()["XX_S01_--", "P"]
    sx, sy, _ = g.attrs["source"]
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
    g = small_grids()["XX_S02_--", "S"]
    root = tmp_path / "m.S.XX_S02_--.time"
    G._write_grid(g, root)
    back = G._read_grid(root)
    assert back.attrs["phase"] == "S" and back["time"].attrs["grid_type"] == "TIME2D"
    assert back.attrs["station"] == "XX_S02_--"
    # %f in the header
    np.testing.assert_allclose(back.attrs["source"], g.attrs["source"], atol=1e-3)
    assert is_mapped(back["time"].values) and is_mapped(back["angles"].values)
    np.testing.assert_array_equal(
        back["angles"].values.view(np.uint32), g["angles"].values.view(np.uint32)
    )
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
    alone = G._read_grid(root, phase="P")
    assert isinstance(alone, xr.DataArray) and alone.attrs["phase"] == "P"


def test_header_functions():
    text = nll.format_grid_header(
        [1, 3, 4],
        [0, 0, -1000],
        [500.0, 500.0, 500.0],
        "TIME2D",
        source=("STA", 1000.0, 2000.0, -500.0),
        projection="SIMPLE 40 -120 0",
    )
    assert text == nll.format_grid_header(
        [1, 3, 4],
        [0, 0, -1000],
        [500.0, 500.0, 500.0],
        "TIME2D",
        source=("STA", 1000.0, 2000.0, -500.0),
        projection=Projection.from_trans("SIMPLE 40 -120 0"),
    )
    h = nll.parse_grid_header(text=text)
    assert list(h["shape"]) == [1, 3, 4] and h["float_type"] == "FLOAT"
    assert h["source"] == ("STA", 1000.0, 2000.0, -500.0)
    assert h["projection"].kind == "simple"
    assert h["transform"].startswith("TRANSFORM  SIMPLE")
    assert (
        nll.parse_grid_header(text=text.replace(h["transform"], "TRANSFORM  NONE"))[
            "projection"
        ]
        is None
    )
    # the parsed dict formats back to the same header, also from the
    # TRANSFORM line alone
    assert nll.format_grid_header(**h) == text
    assert nll.format_grid_header(**{**h, "projection": None}) == text
    none = text.replace(h["transform"], "TRANSFORM  NONE")
    assert nll.format_grid_header(**nll.parse_grid_header(text=none)) == none
    with pytest.raises(ValueError):
        nll.parse_grid_header(text="1 2")
    with pytest.raises(ValueError, match="NonLinLoc"):
        nll.format_grid_header(
            [1, 1, 1],
            [0, 0, 0],
            [1, 1, 1],
            "VELOCITY",
            projection=Projection.from_proj("tmerc", "WGS84", 40, -120),
        )


def test_null_angles_are_nan():
    """Edge nodes have NonLinLoc's null angles; every reader reports NaN."""
    t = small_grids()["XX_S01_--", "P"]
    u = G.unpack_angles(t)
    az, dip, q = (u[k].values for k in ("azimuth_flag", "dip", "quality"))
    null = np.isnan(dip)
    assert null[0, :].all() and null[-1, :].all() and null[:, -1].all()
    assert np.isnan(az[null]).all() and (q[null] == 0).all()
    assert not null[1:-1, 1:-1].any()
    # round trip: NaN packs to the null word
    back = G.pack_angles(az, dip, q)
    np.testing.assert_array_equal(
        back.view(np.uint32), t["angles"].values.view(np.uint32)
    )
    # take-off angles at an edge node and outside the grid
    sx, sy, _ = t.attrs["source"]
    reach = float(t["distance"].values[-1])
    out = G.travel_time_and_angles(
        t,
        [sx + reach, sx + 2 * reach, sx + 3000.0],
        [sy, sy, sy],
        [5000.0, 5000.0, 5000.0],
    )
    assert np.isfinite(out["time"][0]) and np.isnan(out["time"][1])
    assert (
        np.isnan(out["takeoff_angle"][:2]).all()
        and np.isnan(out["ray_azimuth"][:2]).all()
    )
    assert (out["ray_quality"][:2] == 0).all()
    assert np.isfinite(out["takeoff_angle"][2]) and out["ray_quality"][2] > 0


def _velocity(scale: float = 1.0, shape=(4, 5, 6)) -> xr.DataArray:
    i, j, k = np.meshgrid(*(np.arange(n) for n in shape), indexing="ij")
    return G.make_grid(
        ((i + 2 * j + 3 * k) * scale + 1).astype(np.float32),
        origin=(-1.0, 2.0, 0.5),
        spacing=(0.5, 1.0, 0.25),
        grid_type="VELOCITY",
        projection=PROJECTION,
    )


@pytest.mark.parametrize("same_root", [True, False])
def test_writing_a_mapped_grid(tmp_path, same_root):
    """A memory-mapped grid written to its own root does not truncate the
    file it is mapped from (files are replaced, not overwritten)."""
    g = _velocity()
    root = G._write_grid(g, tmp_path / "v")
    mapped = G._read_grid(root)
    assert is_mapped(mapped.values)
    target = root if same_root else tmp_path / "w"
    out = G._write_grid(mapped, target)
    np.testing.assert_array_equal(mapped.values, g.values)  # the map is intact
    back = G._read_grid(out, mmap=False)
    np.testing.assert_array_equal(back.values, g.values)
    assert G.grid_header(back) == G.grid_header(g)
    assert sorted(p.name for p in tmp_path.iterdir()) == sorted(
        {"v.hdr", "v.buf", f"{target.name}.hdr", f"{target.name}.buf"}
    )


def test_replacing_a_mapped_file_keeps_the_old_map(tmp_path):
    """Writing new values over files that live grids and views map works on
    every OS (Windows included: the rename has POSIX semantics); the maps
    keep the old values and a new read gets the new ones."""
    g = _velocity()
    root = G._write_grid(g, tmp_path / "v")
    row = G._read_grid(root).values[1]  # a view alone holds this map
    other = G._read_grid(root)
    new = _velocity(2.0)
    assert G._write_grid(new, root) == root
    np.testing.assert_array_equal(row, g.values[1])
    np.testing.assert_array_equal(other.values, g.values)
    np.testing.assert_array_equal(G._read_grid(root).values, new.values)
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
        back = G._read_grid(root, mmap=False)
        assert G.grid_header(back) == G.grid_header(old)
        np.testing.assert_array_equal(back.values, old.values)

    blocked = tmp_path / f"v.{failing}"
    blocked.rename(tmp_path / "keep")
    blocked.mkdir()
    with pytest.raises(OSError, match="is a directory"):
        G._write_grid(new, root)
    blocked.rmdir()
    (tmp_path / "keep").rename(blocked)
    check_old_pair()
    G._write_grid(new, root)
    np.testing.assert_array_equal(G._read_grid(root, mmap=False).values, new.values)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["v.buf", "v.hdr"]
