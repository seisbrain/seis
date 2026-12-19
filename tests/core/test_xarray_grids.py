"""Grids as xarray DataArrays (``seis.core.grid``)."""

from __future__ import annotations

import contextlib
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import xarray as xr
from hypothesis import given, settings
from hypothesis import strategies as st
from seis._seis import common as _common

import seis.io as sio
import seis.locate.nonlinloc as nll
from seis.core import grid as G
from seis.core.proj import Projection
from seis.examples import DEFAULT_MODEL

FRAME = "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
ORIGIN, SPACING = (-1.0, 2.0, 0.5), (0.5, 1.0, 0.25)


def linear(dtype=np.float64, grid_type="VELOCITY", **attrs):
    """Values ``x + 2 y + 3 z`` on a 4 x 5 x 6 grid."""
    i, j, k = np.meshgrid(np.arange(4), np.arange(5), np.arange(6), indexing="ij")
    x, y, z = (ORIGIN[a] + SPACING[a] * n for a, n in enumerate((i, j, k)))
    return G.make_grid(
        (x + 2 * y + 3 * z).astype(dtype),
        origin=ORIGIN,
        spacing=SPACING,
        grid_type=grid_type,
        projection=FRAME,
        **attrs,
    )


def base_of(a):
    while isinstance(a, np.ndarray) and a.base is not None:
        a = a.base
    return a


def is_mapped(a) -> bool:
    return type(base_of(a)).__name__ == "MappedBuffer"


@pytest.fixture(scope="module")
def nll_grids():
    """NonLinLoc's own travel-time grids (2D and 3D) with angles."""
    rng = np.random.default_rng(0)
    from obspy.core.inventory import Channel, Inventory, Network, Station

    stations = [
        Station(
            f"S{k}",
            40 + d[0],
            -120 + d[1],
            0.0,
            channels=[Channel("HHZ", "", 40 + d[0], -120 + d[1], 0.0, 0.0)],
        )
        for k, d in enumerate(rng.uniform(-0.05, 0.05, (2, 2)))
    ]
    inv = Inventory(networks=[Network("XX", stations=stations)], source="t")
    out = {}
    for mode in ("2D", "3D"):
        out[mode] = list(
            nll.travel_time_angle_grids(
                inv,
                DEFAULT_MODEL,
                projection=FRAME,
                mode=mode,
                grid_spacing=500.0,
                max_depth=8000.0,
                margin=4000.0,
            ).values()
        )
    return out


def decode_angles(packed: np.ndarray):
    """NonLinLoc's angle words decoded bit by bit (``GetTakeOffAngles``):
    azimuth (65535: -1), dip and quality."""
    bits = packed.view(np.uint32)
    hi, lo = bits >> 16, bits & 0xFFFF
    az = np.where(hi == 65535, -1.0, hi / 10.0)
    dip = (lo // 16) / 10.0
    # NonLinLoc's null angles (azimuth 400, dip 200) of edge nodes: NaN
    null = bits == (4000 << 16) | (2000 * 16)
    az[null] = dip[null] = np.nan
    return az, dip, (lo % 16).astype(np.int64)


class TestMakeAndCheck:
    def test_layout_and_zero_copy(self):
        data = np.zeros((4, 5, 6), dtype=np.float32)
        da = G.make_grid(data, origin=ORIGIN, spacing=SPACING, grid_type="VELOCITY")
        assert da.dims == ("x", "y", "depth") and np.shares_memory(da.data, data)
        assert not da.data.flags.writeable and data.flags.writeable
        assert da.attrs["spacing"] == SPACING and da.attrs["units"] == "m/s"
        assert da["depth"].attrs == {"units": "m", "positive": "down"}
        assert da["x"].attrs == {"units": "m"}
        np.testing.assert_array_equal(da["y"].values, 2.0 + np.arange(5))
        assert G.geometry(da) == (ORIGIN, SPACING, (4, 5, 6))
        assert G.projection_of(da) is None and "projection" not in da.attrs

    def test_projection_attrs(self):
        da = linear()
        p = Projection.from_trans(FRAME)
        assert da.attrs["projection"] == p.to_string()
        assert da.attrs["nll_transform"] == p.transform
        assert G.projection_of(da) == p
        proj = Projection.from_proj("aeqd", "WGS84", 40, -120)
        da = G.make_grid(
            np.zeros((1, 1, 1)),
            origin=(0,) * 3,
            spacing=(1,) * 3,
            grid_type="VELOCITY",
            projection=proj,
        )
        assert G.projection_of(da) == proj and "nll_transform" not in da.attrs

    def test_two_d_layout(self):
        da = G.make_grid(
            np.zeros((3, 4), np.float32),
            origin=(0, -1),
            spacing=(1, 1),
            grid_type="TIME2D",
            station="XX_A_--",
            source=(1, 2, 0),
            phase="P",
            x0=5.0,
        )
        assert da.dims == ("distance", "depth") and da.name == "time"
        assert da.attrs["source"] == (1.0, 2.0, 0.0)
        with pytest.raises(ValueError, match="dims"):
            G.make_grid(
                np.zeros((3, 4)),
                origin=(0, 0),
                spacing=(1, 1),
                grid_type="TIME2D",
                dims=("x", "depth"),
            )
        with pytest.raises(ValueError, match="2 dimensions"):
            G.make_grid(
                np.zeros((1, 3, 4)),
                origin=(0,) * 3,
                spacing=(1,) * 3,
                grid_type="TIME2D",
            )

    @pytest.mark.parametrize(
        "change, match",
        [
            (lambda d: d.astype(np.int32), "float32 or float64"),
            (lambda d: d.astype(">f8"), "native"),
            (lambda d: d.assign_attrs(grid_type="NOPE"), "grid_type"),
            (lambda d: d.assign_attrs(spacing=(1.0, 2.0)), "spacing"),
            (lambda d: d.assign_attrs(spacing=(0.5, 1.0, -1.0)), "positive"),
            (lambda d: d.assign_attrs(spacing="abc"), "spacing"),
            (lambda d: d.assign_attrs(projection=3), "projection"),
            (lambda d: d.assign_attrs(projection="bogus"), "bogus"),
            (lambda d: d.transpose("y", "x", "depth"), "dims"),
            (lambda d: d.isel(x=slice(None, None, 2)), "make_grid"),
            (lambda d: d.isel(x=slice(0, 0)), "no nodes"),
            (lambda d: d.drop_vars("y"), "no 'y' coordinate"),
            (lambda d: d.assign_coords(x=[0, 1, np.nan, 3]), "non-finite"),
            (lambda d: d.assign_coords(x=["a", "b", "c", "d"]), "numbers"),
            (lambda d: d.assign_coords(x=[0.0, 1.0, 2.0, 3.5]), "make_grid"),
            (lambda d: d.assign_attrs(grid_type="TIME"), "station"),
            (lambda d: d.assign_attrs(x0=np.nan), "x0"),
            (lambda d: d.expand_dims("w"), "dims"),
            (lambda d: d.values, "DataArray"),
            (lambda d: xr.Dataset(), "no grids"),
        ],
    )
    def test_check_grid_refuses(self, change, match):
        with pytest.raises(ValueError, match=match):
            G.check_grid(change(linear()))

    def test_angle_grids_are_float32(self):
        with pytest.raises(ValueError, match="float32"):
            G.make_grid(
                np.zeros((1, 1, 1)),
                origin=(0,) * 3,
                spacing=(1,) * 3,
                grid_type="ANGLE",
                station="A",
                source=(0, 0, 0),
            )
        with pytest.raises(ValueError, match="unknown grid type"):
            G.make_grid(
                np.zeros((1, 1, 1)),
                origin=(0,) * 3,
                spacing=(1,) * 3,
                grid_type="ANGEL",
            )

    def test_unit_step_selections_pass_strided_fail(self):
        """R2: unit-step isel/sel keep the stored spacing; strides do not."""
        da = linear()
        crop = da.isel(x=slice(1, 3), depth=slice(2, None))
        G.check_grid(crop)
        assert G.geometry(crop)[0] == (-0.5, 2.0, 1.0)
        assert np.shares_memory(crop.data, da.data)
        G.check_grid(da.sel(y=slice(3.0, 5.0)))
        with pytest.raises(ValueError, match="rebuild the grid with"):
            G.check_grid(da.isel(depth=slice(None, None, 2)))
        with pytest.raises(ValueError, match="make_grid"):
            G.check_grid(da.interp(x=[-1.0, -0.8, -0.6]))

    def test_tolerance_is_relative_to_the_spacing(self):
        """Codex F3: far from the origin a coordinate off by 5e-7 of a 1 km
        spacing is refused (interpolating there would give NaN), and so is
        a strided selection at a small spacing."""
        da = G.make_grid(np.zeros((2, 1, 1)), origin=(1000, 0, 0), spacing=(1, 1, 1),
                         grid_type="VELOCITY")  # fmt: skip
        with pytest.raises(ValueError, match="make_grid"):
            G.check_grid(da.assign_coords(x=[1000.0, 1001.0000005]))
        assert G.interpolate(da, 1001.0, 0.0, 0.0) == 0.0
        fine = G.make_grid(np.zeros((5, 1, 1)), origin=(5000, 0, 0),
                           spacing=(1e-6, 1, 1), grid_type="VELOCITY")  # fmt: skip
        G.check_grid(fine.isel(x=slice(1, None)))
        with pytest.raises(ValueError, match="make_grid"):
            G.check_grid(fine.isel(x=slice(None, None, 2)))

    def test_coordinates_off_the_float_lattice(self):
        """R2 (Codex's regression): with coordinates ``0.1 * arange(4)`` the
        node at x = 0.1 gives its own value, not NaN from the invalid
        (negative) time at the node before it. Recomputing the spacing from
        the coordinates puts 0.1 just below a cell boundary."""
        x = 0.1 * np.arange(4)
        assert (x[-1] - x[0]) / 3 != 0.1
        t = np.full((4, 1, 1), 5.0)
        t[0] = -1.0
        da = G.make_grid(
            t,
            origin=(0, 0, 0),
            spacing=(0.1, 1, 1),
            grid_type="TIME",
            station="A",
            source=(0, 0, 0),
        )
        da = da.assign_coords(x=x)
        assert G.travel_time(da, 0.1, 0.0, 0.0) == 5.0
        crop = da.isel(x=slice(1, None))
        assert G.geometry(crop)[0][0] == 0.1
        assert G.travel_time(crop, 0.1, 0.0, 0.0) == 5.0

    def test_check_grid_fuzz_never_crashes(self):
        @settings(max_examples=300, deadline=None)
        @given(
            shape=st.lists(st.integers(0, 3), min_size=1, max_size=4),
            dtype=st.sampled_from(["f4", "f8", "i4", ">f8", "c16", "O"]),
            grid_type=st.sampled_from([*G.GRID_TYPES, "X", None]),
            spacing=st.one_of(
                st.none(),
                st.lists(st.floats(), max_size=4),
                st.text(max_size=3),
            ),
            coords=st.lists(st.floats(), max_size=4),
            projection=st.one_of(st.none(), st.text(max_size=20), st.integers()),
        )
        def run(shape, dtype, grid_type, spacing, coords, projection):
            dims = ("x", "y", "depth", "w")[: len(shape)]
            da = xr.DataArray(np.zeros(shape, dtype=dtype), dims=dims)
            if len(coords) == shape[0]:
                da = da.assign_coords(x=coords)
            attrs = dict(grid_type=grid_type, spacing=spacing, projection=projection)
            da.attrs.update({k: v for k, v in attrs.items() if v is not None})
            with contextlib.suppress(ValueError):
                assert G.check_grid(da) is da

        run()

    def test_built_grids_always_pass(self):
        """Seeded statistics: every grid make_grid builds passes check_grid,
        and a unit-step crop of it passes too."""
        rng = np.random.default_rng(11)
        for _ in range(500):
            shape = tuple(rng.integers(1, 6, 3))
            origin = rng.uniform(-1e4, 1e4, 3) * rng.choice([1e-6, 1, 1], 3)
            spacing = 10 ** rng.uniform(-4, 2, 3)
            da = G.make_grid(
                np.zeros(shape, np.float32),
                origin=origin,
                spacing=spacing,
                grid_type="SLOW_LEN",
            )
            G.check_grid(da.isel(x=slice(int(rng.integers(0, shape[0])), None)))


class TestInterpolate:
    def test_values_and_nan_outside(self):
        da = linear()
        x, y, z = np.array([-0.6, 0.0]), np.array([2.5, 5.5]), np.array([0.7, 1.6])
        np.testing.assert_allclose(G.interpolate(da, x, y, z), x + 2 * y + 3 * z)
        assert np.isnan(G.interpolate(da, 10.0, 2.0, 1.0))
        out = G.interpolate(da, [[-1.0], [0.0]], 2.0, [0.5, 1.0, 1.5])
        assert out.shape == (2, 3)
        np.testing.assert_allclose(out[1], 0.0 + 4.0 + 3 * np.array([0.5, 1.0, 1.5]))
        with pytest.raises(ValueError, match="3 coordinates"):
            G.interpolate(da, 0.0, 0.0)
        with pytest.raises(ValueError, match="different shapes"):
            G.interpolate(da, [0.0, 1.0], [0.0, 1.0, 2.0], 0.0)

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    def test_zero_copy_of_values_and_points(self, dtype):
        da = linear(dtype)
        x, y, z = np.zeros(3), np.full(3, 3.0), np.ones(3)
        out, addresses = G._interpolate_addresses(da, x, y, z)
        assert addresses == {
            "data": da.data.ctypes.data,
            "x": x.ctypes.data,
            "y": y.ctypes.data,
            "z": z.ctypes.data,
        }
        assert out.flags.owndata is False and out.base is not None

    def test_strided_crop_keeps_the_data_pointer(self):
        """R7: an isel crop is read in place (any strides)."""
        da = linear()
        crop = da.isel(x=slice(1, 3), y=slice(1, 4))
        _, addresses = G._interpolate_addresses(crop, 0.0, 4.0, 1.0)
        assert addresses["data"] == crop.data.ctypes.data
        assert addresses["data"] != da.data.ctypes.data
        assert G.interpolate(crop, 0.0, 4.0, 1.0) == pytest.approx(11.0)

    def test_two_d_grids_by_distance(self):
        d, z = np.meshgrid(np.arange(5.0), np.arange(4.0), indexing="ij")
        da = G.make_grid(
            d + z,
            origin=(0, 0),
            spacing=(1, 1),
            grid_type="TIME2D",
            station="A",
            source=(0, 0, 0),
        )
        assert G.interpolate(da, 2.5, 1.5) == 4.0
        with pytest.raises(ValueError, match="2 coordinates"):
            G.interpolate(da, 1.0, 1.0, 1.0)

    def test_angle_grids_are_refused(self):
        da = G.make_grid(
            np.zeros((1, 1, 1), np.float32),
            origin=(0,) * 3,
            spacing=(1,) * 3,
            grid_type="ANGLE",
            station="A",
            source=(0, 0, 0),
        )
        with pytest.raises(ValueError, match="packed"):
            G.interpolate(da, 0.0, 0.0, 0.0)

    def test_latlon(self):
        da = linear()
        p = Projection.from_trans(FRAME)
        lat, lon = p.to_latlon(np.array([0.0]), np.array([3.0]))
        np.testing.assert_allclose(
            G.interpolate_latlon(da, lat, lon, 1.0), [6.0 + 3.0], atol=1e-9
        )
        with pytest.raises(ValueError, match="no projection"):
            G.interpolate_latlon(
                G.make_grid(
                    np.zeros((2, 2, 2)),
                    origin=(0,) * 3,
                    spacing=(1,) * 3,
                    grid_type="VELOCITY",
                ),
                lat,
                lon,
                1.0,
            )
        flat = G.make_grid(
            np.zeros((2, 2)),
            origin=(0, 0),
            spacing=(1, 1),
            grid_type="TIME2D",
            station="A",
            source=(0, 0, 0),
        )
        with pytest.raises(ValueError, match="3D"):
            G.interpolate_latlon(flat, lat, lon, 1.0)

    def test_point_limit(self):
        big = np.zeros(G.MAX_POINTS + 1)
        with pytest.raises(ValueError, match="split"):
            G.interpolate(linear(), big.reshape(-1, 1), np.zeros((1, 2)), 0.0)


class TestTravelTime:
    @pytest.mark.parametrize("mode", ["2D", "3D"])
    def test_matches_nonlinloc_grids(self, nll_grids, mode):
        """NonLinLoc's grids: node values at nodes, the same times with and
        without angles."""
        rng = np.random.default_rng(3)
        for ds in nll_grids[mode]:
            sx, sy, _ = ds.attrs["source"]
            x, y = sx + rng.uniform(-5, 5, 50), sy + rng.uniform(-5, 5, 50)
            z = rng.uniform(-0.5, 8, 50)
            out = G.travel_time_and_angles(ds, x, y, z)
            assert set(out) == {"time", "ray_azimuth", "takeoff_angle", "ray_quality"}
            assert np.isfinite(out["time"]).mean() > 0.5
            np.testing.assert_array_equal(
                G.travel_time(ds["time"], x, y, z), out["time"]
            )
            np.testing.assert_array_equal(G.travel_time(ds, x, y, z), out["time"])
            t = ds["time"]
            if mode == "3D":
                i, j, k = 3, 5, 4
                node = (t["x"].values[i], t["y"].values[j], t["depth"].values[k])
                assert G.travel_time(ds, *node) == t.values[i, j, k]
            else:
                j, k = 5, 4
                node = (sx + t["distance"].values[j], sy, t["depth"].values[k])
                assert G.travel_time(ds, *node) == t.values[j, k]

    def test_errors(self, nll_grids):
        ds = nll_grids["3D"][0]
        with pytest.raises(ValueError, match="no angles"):
            G.travel_time_and_angles(ds["time"], 0.0, 0.0, 0.0)
        with pytest.raises(ValueError, match="TIME or TIME2D"):
            G.travel_time(linear(), 0.0, 0.0, 0.0)

    def test_dataset_projection(self, nll_grids):
        ds = nll_grids["3D"][0]
        assert G.projection_of(ds) == Projection.from_trans(FRAME)
        assert G.projection_of(ds.drop_attrs()) is None
        assert G.projection_of(xr.Dataset({"time": ds["time"]})) == G.projection_of(ds)
        assert G.geometry(ds) == G.geometry(ds["time"])

    def test_unpack_angles(self, nll_grids):
        for mode in ("2D", "3D"):
            ds = nll_grids[mode][0]
            out = G.unpack_angles(ds)
            name = "azimuth_flag" if mode == "2D" else "azimuth"
            assert set(out.data_vars) == {name, "dip", "quality"}
            az, dip, q = decode_angles(ds["angles"].values)
            assert (q > 0).any()
            np.testing.assert_array_equal(out["dip"].values, dip)
            if mode == "2D":
                assert set(np.unique(out[name].values[q > 0])) <= {-1.0, 1.0}
            np.testing.assert_array_equal(out[name].values, az)
            np.testing.assert_array_equal(out["quality"].values, q)
            assert out["dip"].dims == ds["angles"].dims
            assert out["quality"].dtype == np.int64
            # the memory the docstring states (finding 32: 24 bytes, not 20)
            stated = int(
                re.search(r"allocates (\d+) bytes", G.unpack_angles.__doc__)[1]
            )
            nbytes = sum(v.nbytes for v in out.data_vars.values())
            assert nbytes == stated * ds["angles"].size
            # packing round trip (0.1 degree words)
            packed = G.pack_angles(out[name].values, out["dip"].values, q)
            np.testing.assert_array_equal(
                packed.view(np.uint32), ds["angles"].values.view(np.uint32)
            )
        with pytest.raises(ValueError, match="ANGLE"):
            G.unpack_angles(ds["time"])


def test_time_dataset_checks_its_angles():
    """``time_dataset`` pairs a time grid with its own angle grid only."""
    src = dict(station="S", source=(0.0, 0.0, 0.0), phase="P")
    time = linear(np.float32, "TIME", **src)
    angles = linear(np.float32, "ANGLE", **src)
    ds = G.time_dataset(time, angles)
    assert list(ds.data_vars) == ["time", "angles"] and ds.attrs["station"] == "S"
    assert ds.attrs["phase"] == "P" and ds["time"].shape == time.shape
    shifted = angles.assign_coords(x=angles["x"] + SPACING[0])
    other = linear(np.float32, "ANGLE", **{**src, "station": "T"})
    for bad in (shifted, other, linear(np.float32, "TIME", **src)):
        with pytest.raises(ValueError, match="not on the time grid's nodes"):
            G.time_dataset(time, bad)
    with pytest.raises(ValueError, match="TIME or TIME2D"):
        G.time_dataset(angles, angles)


class TestFiles:
    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize(
        ("grid_type", "power"),
        [
            ("VELOCITY", 1),
            ("SLOWNESS", -1),
            ("VEL2", 2),
            ("SLOW2", -2),
            ("DEPTH", 1),
            ("LENGTH", 1),
        ],
    )
    def test_km_files_are_si_in_memory(self, tmp_path, dtype, grid_type, power):
        """Grid types whose files are in km hold SI values: converted as
        they are written and read (a copy in the file's float type, never
        mapped), a round trip within its two roundings."""
        si = linear(dtype, grid_type=grid_type) + 1.0  # (no zeros)
        si = si.assign_attrs(linear(dtype, grid_type=grid_type).attrs)
        root = G._write_grid(si, tmp_path / "g.P.mod")
        raw = np.fromfile(root.with_name("g.P.mod.buf"), dtype=dtype)
        f = 1000.0 ** abs(power)
        exact = si.values.astype(np.float64).ravel()
        want = (exact * f if power < 0 else exact / f).astype(dtype)
        np.testing.assert_array_equal(raw, want)  # the file's km units
        for mmap in (True, False):
            back = G._read_grid(root, mmap=mmap)
            assert not is_mapped(back.data) and back.dtype == dtype
            assert not back.data.flags.writeable
            assert back.attrs["units"] == si.attrs["units"]
            np.testing.assert_array_max_ulp(back.values, si.values, maxulp=2)
        assert G.grid_header(back) == root.with_name("g.P.mod.hdr").read_text()

    def test_km_velocities_read_exactly(self, tmp_path):
        """A float32 km/s file reads as the float32 nearest each value times
        1000; `seis.io.read_velocity_model` converts the file's values in
        float64, as before."""
        # (tenths: no float32 holds them, so that rounding the product to
        # float32 first would show in the model)
        km_s = linear(np.float32, grid_type="VELOCITY_METERS") * np.float32(0.1) + 3.0
        km_s = km_s.assign_attrs(linear(grid_type="VELOCITY_METERS").attrs)
        assert km_s.dtype == np.float32
        root = G._write_grid(km_s, tmp_path / "m.P.mod")
        hdr = root.with_name("m.P.mod.hdr")
        hdr.write_text(hdr.read_text().replace("VELOCITY_METERS", "VELOCITY"))
        back = G._read_grid(root)
        assert back.attrs["grid_type"] == "VELOCITY" and back.dtype == np.float32
        exact = km_s.values.astype(np.float64) * 1000.0
        np.testing.assert_array_equal(back.values, exact.astype(np.float32))
        model = sio.read_velocity_model(root)
        np.testing.assert_array_equal(model["vp"].values, exact)
        assert (exact != exact.astype(np.float32)).any()

    @pytest.mark.parametrize(
        ("grid_type", "old"),
        [
            ("VELOCITY", "km/s"),
            ("SLOWNESS", "s/km"),
            ("VEL2", "km²/s²"),
            ("SLOW2", "s²/km²"),
            ("DEPTH", "km"),
            ("LENGTH", "km"),
        ],
    )
    def test_km_grids_of_another_unit_are_refused(self, tmp_path, grid_type, old):
        """A grid in the files' units, as earlier versions gave and saved
        them, is refused: written as SI it would be wrong by 1000."""
        si = linear(grid_type=grid_type) + 1.0
        si = si.assign_attrs(linear(grid_type=grid_type).attrs)
        km = si.assign_attrs(units=old)
        with pytest.raises(ValueError, match=f"{grid_type} grids are in .*{old}"):
            G.check_grid(km)
        with pytest.raises(ValueError, match="convert the values"):
            sio.write_grid(km, tmp_path / "g.P.mod", format="nonlinloc.grid")
        assert not list(tmp_path.iterdir())
        # without the attr, the grid convention's SI holds
        bare = si.copy()
        del bare.attrs["units"]
        assert G.check_grid(bare) is bare

    def test_km_grids_saved_to_netcdf_are_refused(self, tmp_path):
        """The way an old grid arrives: NetCDF of an earlier version."""
        km = linear(grid_type="VELOCITY") + 1.0
        km = km.assign_attrs(linear(grid_type="VELOCITY").attrs)
        sio.write_grid(km, tmp_path / "old.nc")
        old = xr.load_dataset(tmp_path / "old.nc")
        (name,) = old.data_vars
        old[name].attrs["units"] = "km/s"
        old.to_netcdf(tmp_path / "km.nc")
        km = sio.read_grid(tmp_path / "km.nc").load()
        with pytest.raises(ValueError, match="VELOCITY grids are in m/s"):
            sio.write_grid(km, tmp_path / "g.P.mod", format="nonlinloc.grid")

    @pytest.mark.parametrize("dtype", [np.float32, np.float64])
    @pytest.mark.parametrize("mmap", [True, False])
    def test_model_files_round_trip(self, tmp_path, dtype, mmap):
        """R8: model grids are 3D, also with nx = 2 (NonLinLoc's 2D mode)."""
        model = linear(dtype, grid_type="VELOCITY_METERS")
        for da in (model, model.isel(x=slice(0, 2))):
            root = G._write_grid(da, tmp_path / "model.P.mod.hdr")
            assert root == tmp_path / "model.P.mod"
            back = G._read_grid(tmp_path / "model.P.mod.buf", mmap=mmap)
            assert is_mapped(back.data) == mmap and back.dtype == dtype
            assert back.dims == ("x", "y", "depth") and back.shape == da.shape
            np.testing.assert_array_equal(back.values, da.values)
            assert G.geometry(back) == G.geometry(da)
            assert back.attrs["projection"] == da.attrs["projection"]
            assert "phase" not in back.attrs and "station" not in back.attrs
            hdr = (tmp_path / "model.P.mod.hdr").read_text()
            assert G.grid_header(back) == hdr == G.grid_header(da)
            if mmap:
                with pytest.raises(ValueError):
                    back.values[0, 0, 0] = 1
            del back

    def test_time_files_with_angles_round_trip(self, tmp_path, nll_grids):
        """R8: TIME2D/ANGLE2D keep the header's x origin in ``x0``; the
        header text round-trips exactly."""
        for mode in ("2D", "3D"):
            g = nll_grids[mode][0]
            label, phase = g.attrs["station"], g.attrs["phase"]
            root = tmp_path / f"m.{phase}.{label}.time"
            G._write_grid(g, root)
            ds = G._read_grid(root)
            assert isinstance(ds, xr.Dataset) and set(ds.data_vars) == {
                "time",
                "angles",
            }
            assert is_mapped(ds["time"].data) and is_mapped(ds["angles"].data)
            assert ds.attrs["phase"] == phase and ds.attrs["station"] == label
            if mode == "2D":
                assert ds["time"].dims == ("distance", "depth")
                assert ds.attrs["x0"] == g.attrs["x0"] == 0.0
            hdr = root.with_name(root.name + ".hdr").read_text()
            assert G.grid_header(ds["time"]) == hdr
            ahdr = root.with_name(f"m.{phase}.{label}.angle.hdr").read_text()
            assert G.grid_header(ds["angles"]) == ahdr
            np.testing.assert_array_equal(
                ds["angles"].values.view(np.uint32),
                g["angles"].values.view(np.uint32),
            )
            np.testing.assert_array_equal(ds["time"].values, g["time"].values)
            # written back through the xarray API, byte for byte
            out = tmp_path / "copy" / root.name
            out.parent.mkdir(exist_ok=True)
            assert G._write_grid(ds, out) == out
            for suffix in (".time.buf", ".time.hdr", ".angle.buf", ".angle.hdr"):
                a = root.with_name(root.name.removesuffix(".time") + suffix)
                b = out.with_name(out.name.removesuffix(".time") + suffix)
                assert a.read_bytes() == b.read_bytes(), suffix
            # without the angle file: the time grid alone, phase given
            root.with_suffix(".angle.hdr").unlink()
            da = G._read_grid(root, phase="S")
            assert isinstance(da, xr.DataArray) and da.attrs["phase"] == "S"

    def test_write_refuses_and_reads_check(self, tmp_path, nll_grids):
        proj = Projection.from_proj("tmerc", "WGS84", 40, -120)
        da = linear().assign_attrs(projection=proj.to_string())
        with pytest.raises(ValueError, match="NonLinLoc header"):
            G._write_grid(da, tmp_path / "a")
        with pytest.raises(ValueError, match="NonLinLoc header"):
            G.grid_header(da)
        ds = nll_grids["3D"][0]
        with pytest.raises(ValueError, match=r"\.time"):
            G._write_grid(ds, tmp_path / "b")
        # a Dataset without angles is written as its grid
        G._write_grid(ds[["time"]], tmp_path / "c")
        assert G._read_grid(tmp_path / "c").name == "time"
        G._write_grid(linear(), tmp_path / "short")
        (tmp_path / "short.buf").write_bytes(b"\0" * 8)
        with pytest.raises(ValueError, match="bytes"):
            G._read_grid(tmp_path / "short")

    def test_strided_data_is_streamed(self, tmp_path):
        """R7: a strided grid is written without a whole-grid copy."""
        base = np.arange(4 * 10 * 6, dtype=np.float64).reshape(4, 10, 6)
        view = base[:, ::2, :]
        da = G.make_grid(view, origin=ORIGIN, spacing=SPACING, grid_type="SLOW_LEN")
        assert not view.flags.c_contiguous and np.shares_memory(da.data, view)
        assert not da.data.flags.c_contiguous
        G._write_grid(da, tmp_path / "s")
        np.testing.assert_array_equal(G._read_grid(tmp_path / "s").values, view)

    def test_netcdf_round_trip(self, tmp_path):
        """attrs survive netCDF (scipy engine): tuples come back as arrays,
        which check_grid reads."""
        da = linear(
            np.float32,
            grid_type="TIME",
            station="XX_A_--",
            source=(0.0, 3.0, 0.0),
            phase="P",
        )
        path = tmp_path / "g.nc"
        da.to_netcdf(path, engine="scipy")
        back = xr.load_dataarray(path, engine="scipy")
        G.check_grid(back)
        assert G.geometry(back) == G.geometry(da)
        assert G.projection_of(back) == G.projection_of(da)
        assert back.attrs["station"] == "XX_A_--" and back.attrs["phase"] == "P"
        np.testing.assert_array_equal(
            G.travel_time(back, 0.0, 3.0, 1.0), G.travel_time(da, 0.0, 3.0, 1.0)
        )

    def test_odd_files(self, tmp_path):
        def write(root, shape, kind, ftype="FLOAT", data=None):
            hdr = _common.format_grid_header(
                list(shape),
                [0.0] * 3,
                [1.0] * 3,
                kind,
                float_type=ftype,
                source=("XX_A_--", 0.0, 0.0, 0.0),
            )
            root.with_name(root.name + ".hdr").write_text(hdr)
            dtype = np.float32 if ftype == "FLOAT" else np.float64
            if data is None:
                data = np.zeros(shape, dtype)
            data.astype(dtype).tofile(root.with_name(root.name + ".buf"))

        # DOUBLE angle files hold the packed words as doubles
        words = G.pack_angles(
            np.full((1, 2, 2), 30.0), np.full((1, 2, 2), 90.0), np.full((1, 2, 2), 9)
        )
        write(tmp_path / "a.P.X.angle", (1, 2, 2), "ANGLE", "DOUBLE", words)
        da = G._read_grid(tmp_path / "a.P.X.angle")
        assert da.dtype == np.float32 and da.attrs["phase"] == "P"
        assert G.unpack_angles(da)["quality"].values.min() == 9
        write(tmp_path / "b.time", (2, 2, 2), "TIME2D")
        with pytest.raises(ValueError, match="one x node"):
            G._read_grid(tmp_path / "b.time")
        write(tmp_path / "c.time", (2, 2, 2), "TIME")
        write(tmp_path / "c.angle", (2, 2, 3), "ANGLE")
        with pytest.raises(ValueError, match="not on the nodes"):
            G._read_grid(tmp_path / "c.time")

    @pytest.mark.parametrize(
        "change",
        [
            {"origin": [1.0, 0.0, 0.0]},
            {"spacing": [1.0, 1.0, 2.0]},
            {"kind": "ANGLE2D", "shape": [1, 2, 2]},
            {"source": ("XX_B_--", 0.0, 0.0, 0.0)},
        ],
    )
    def test_companion_angles_must_be_on_the_same_nodes(self, tmp_path, change):
        """Codex F2: an angle file at origin 1 next to times at origin 0 is
        refused, not aligned by xarray into a larger NaN-filled copy."""

        def write(
            root,
            kind,
            shape=(2, 2, 2),
            origin=(0.0,) * 3,
            spacing=(1.0,) * 3,
            source=("XX_A_--", 0.0, 0.0, 0.0),
        ):
            hdr = _common.format_grid_header(
                list(shape), list(origin), list(spacing), kind, source=source
            )
            root.with_name(root.name + ".hdr").write_text(hdr)
            np.zeros(shape, np.float32).tofile(root.with_name(root.name + ".buf"))
            return root  # fmt: skip

        write(tmp_path / "m.P.XX_A_--.time", "TIME")
        write(tmp_path / "m.P.XX_A_--.angle", change.pop("kind", "ANGLE"), **change)
        with pytest.raises(ValueError, match="not on the nodes"):
            G._read_grid(tmp_path / "m.P.XX_A_--.time")

    def test_writing_times_alone_removes_old_angles(self, tmp_path, nll_grids):
        """Codex F1: times written without angles over a root that has angle
        files from an earlier calculation are not read with those angles."""
        ds = nll_grids["3D"][0]
        root = tmp_path / "m.P.XX_S0_--.time"
        G._write_grid(ds, root)
        assert isinstance(G._read_grid(root), xr.Dataset)
        G._write_grid(ds["time"], root)
        back = G._read_grid(root)
        assert isinstance(back, xr.DataArray) and back.name == "time"
        assert not root.with_suffix(".angle.hdr").exists()
        assert not root.with_suffix(".angle.buf").exists()
        # other roots and grid types leave angle files alone
        G._write_grid(ds, root)
        G._write_grid(linear(), tmp_path / "m.P.XX_S0_--.mod")
        assert isinstance(G._read_grid(root), xr.Dataset)

    def test_two_d_header_x_spacing_round_trips(self, tmp_path):
        """Codex F4: the x spacing of a 2D header, which 2D grids do not
        use, is kept (attrs['dx']) so the header round-trips exactly."""
        hdr = _common.format_grid_header(
            [1, 2, 2],
            [3.0, 0.0, 0.0],
            [0.5, 1.0, 2.0],
            "TIME2D",
            source=("XX_A_--", 0.0, 0.0, 0.0),
        )
        (tmp_path / "t.time.hdr").write_text(hdr)
        np.zeros(4, np.float32).tofile(tmp_path / "t.time.buf")  # fmt: skip
        da = G._read_grid(tmp_path / "t.time")
        assert da.attrs["x0"] == 3.0 and da.attrs["dx"] == 0.5
        assert G.geometry(da)[1] == (1.0, 2.0)
        assert G.grid_header(da) == hdr
        G._write_grid(da, tmp_path / "u.time")
        assert (tmp_path / "u.time.hdr").read_text() == hdr
        with pytest.raises(ValueError, match="dx"):
            G.check_grid(da.assign_attrs(dx=0.0))

    def test_lazy_values_must_be_loaded(self, tmp_path):
        da = linear()
        da.to_netcdf(tmp_path / "g.nc", engine="scipy")
        with xr.open_dataarray(tmp_path / "g.nc", engine="scipy") as lazy:
            with pytest.raises(ValueError, match="load"):
                G.check_grid(lazy)
            G.check_grid(lazy.load())

    def test_large_mapped_grid_is_not_copied(self, tmp_path):
        """A 10^8-node time grid with angles is mapped, not read: sparse
        files of 400 MB each."""
        shape = (500, 500, 400)
        root = tmp_path / "big.P.XX_A_--.time"
        for r, kind in ((root, "TIME"), (root.with_suffix(".angle"), "ANGLE")):
            hdr = _common.format_grid_header(
                list(shape),
                [0.0] * 3,
                [1.0] * 3,
                kind,
                source=("XX_A_--", 0.0, 0.0, 0.0),
            )
            r.with_name(r.name + ".hdr").write_text(hdr)
            with open(r.with_name(r.name + ".buf"), "wb") as f:
                f.truncate(4 * 500 * 500 * 400)
        ds = G._read_grid(root)
        assert ds["time"].size == 10**8
        assert is_mapped(ds["time"].data) and is_mapped(ds["angles"].data)
        out = G.travel_time_and_angles(ds, 10.0, 10.0, 10.0)
        assert out["time"] == 0.0 and out["ray_quality"] == 0

    @pytest.mark.skipif(sys.platform == "win32", reason="needs resource limits")
    def test_many_mapped_grids_hold_no_file_descriptors(self, tmp_path, nll_grids):
        """300 time grids with angle files stay usable with a limit of 64
        open files."""
        ds = nll_grids["3D"][0]
        for i in range(300):
            G._write_grid(ds, tmp_path / f"g{i}.time")
        code = f"""
import resource
from seis.core import grid as G
resource.setrlimit(resource.RLIMIT_NOFILE, (64, 64))
grids = [G._read_grid({str(tmp_path)!r} + f"/g{{i}}.time") for i in range(300)]
def total(g):
    return float(g["time"].values.sum()) + float(g["angles"].values.view("u4").sum())
assert sum(map(total, grids)) == 300 * total(grids[0])
print("ok")
"""
        out = subprocess.run(
            [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
        )
        assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_interpolate_is_the_same_for_any_thread_count():
    code = """
import hashlib, numpy as np
from seis.core import grid as G
rng = np.random.default_rng(5)
data = rng.uniform(0, 10, (40, 50, 60))
data[rng.uniform(size=data.shape) < 0.01] = np.nan
da = G.make_grid(data, origin=(0, 0, 0), spacing=(0.5, 0.5, 0.5), grid_type="VELOCITY")
x, y, z = (rng.uniform(-1, 31, 200_000) for _ in range(3))
print(hashlib.sha256(G.interpolate(da, x, y, z).tobytes()).hexdigest())
"""
    digests = {
        subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "RAYON_NUM_THREADS": str(n)},
            check=True,
        ).stdout
        for n in (1, 4)
    }
    assert len(digests) == 1


def test_station_label():
    assert G.station_label("XX", "S01") == "XX_S01_--"
    assert G.station_label("XX", "S01", "00") == "XX_S01_00"
    assert G.station_label("XX", "S01") == G.station_label("XX", "S01", "")


arrays = st.builds(
    lambda shape, dtype, fill: np.full(shape, fill, dtype=dtype),
    st.tuples(*(st.integers(0, 3),) * 3),
    st.sampled_from([np.float32, np.float64, np.int64]),
    st.floats(allow_nan=True, allow_infinity=True, width=32),
)
triples = st.lists(st.floats(), min_size=2, max_size=4)
points = st.lists(st.floats(), max_size=4).map(np.array)


@settings(max_examples=300, deadline=None)
@given(
    data=arrays,
    origin=triples,
    spacing=triples,
    source=triples,
    x=points,
    mode=st.sampled_from(["2D", "3D", "4D"]),
    with_angles=st.booleans(),
)
def test_bindings_never_crash(data, origin, spacing, source, x, mode, with_angles):
    """Raw bindings: any shapes, NaN, infinities and empty inputs give a
    result or ValueError."""
    calls = [
        lambda: _common.grid_interpolate(data, origin, spacing, x, x, x),
        lambda: _common.grid_contains(list(data.shape), origin, spacing, x, x, x),
        lambda: _common.grid_travel_times(
            data, origin, spacing, source, x, x, x, mode=mode,
            angles=data.astype(np.float32) if with_angles else None,
        ),
        lambda: _common.format_grid_header(
            list(data.shape), origin, spacing, "TIME", source=("A", *source[:3])
        ),
        lambda: _common.pack_angles(data, data, data.astype(np.int64)),
        lambda: _common.unpack_angles(data),
    ]  # fmt: skip
    for call in calls:
        with contextlib.suppress(ValueError):
            call()


@settings(max_examples=300, deadline=None)
@given(text=st.text(max_size=200))
def test_header_text_never_crashes(text):
    try:
        h = _common.parse_grid_header(text)
    except ValueError:
        return
    again = _common.format_grid_header(
        list(h["shape"]),
        list(h["origin"]),
        list(h["spacing"]),
        h["grid_type"],
        float_type=h["float_type"],
        source=h["source"],
        projection=h["projection"]
        if h["projection"] and h["projection"].transform
        else None,
    )
    assert _common.parse_grid_header(again)["shape"] == h["shape"]


@pytest.mark.parametrize(
    ("grid_type", "units"),
    [
        ("VELOCITY", "m/s"),
        ("SLOWNESS", "s/m"),
        ("VEL2", "m²/s²"),
        ("SLOW2", "s²/m²"),
        ("SLOW2_METERS", "s²/m²"),
        ("MISFIT", "s"),
        ("SSST_TIMECORR", "s"),
        ("DEPTH", "m"),
        ("LENGTH", "m"),
    ],
)
def test_grid_types_name_their_units(grid_type, units):
    """Every grid type with a physical unit names the SI units of its values
    (docs/about/conventions.qmd, Units), whatever its file holds."""
    data = np.zeros((2, 2, 2), dtype=np.float32)
    da = G.make_grid(data, origin=ORIGIN, spacing=SPACING, grid_type=grid_type)
    assert da.attrs["units"] == units
