"""The Python API of :mod:`seis.associate.octo` against synthetic truth."""

from __future__ import annotations

import math
import struct
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from obspy import Catalog, UTCDateTime
from obspy.core.inventory import Channel, Inventory, Network, Station
from octo_helpers import (
    PYOCTO_SMALL,
    SMALL,
    VP,
    VP_M,
    VS,
    VS_M,
    grid_stations,
    in_metres,
    limits,
    limits_m,
    match,
    synthetic_picks,
)
from shared import layers_dataset, load, make_synthetic

import seis
import seis.associate.octo as po
from seis.associate.octo import compat
from seis.associate.octo import core as core_module
from seis.core import tables as T
from seis.core import velocity
from seis.core.proj import Projection
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.exceptions import FormatError
from seis.warnings import CompatWarning, MissingStationWarning, PickSkippedWarning


@pytest.fixture(scope="module")
def case():
    stations = grid_stations()
    picks, truth = synthetic_picks(stations)
    return stations, picks, truth


@pytest.fixture(scope="module")
def case_m(case):
    """`case` in m, for the native API (`case` is PyOcto's km)."""
    stations, picks, truth = case
    return in_metres(stations), picks, in_metres(truth)


#: A finer location search for the shallow events of `_above_sea_level`.
ABOVE = {"min_node_size_location": 500.0}


def _above_sea_level_tables():
    """`_above_sea_level` as a pick table and a channel table (with its
    projection, the time of pick time 0 and the true events)."""
    stations, pk, truth = _above_sea_level()
    proj = Projection.from_proj("tmerc", "WGS84", 40.5, -112.1)
    lat, lon = proj.to_latlon(stations["x"], stations["y"])
    channels = pd.DataFrame(
        {
            "network": "XX",
            "station": stations["id"].str.split(".").str[1],
            "location": "",
            "channel": "HHZ",
            "latitude": lat,
            "longitude": lon,
            "elevation": -stations["depth"],
            "depth": 0.0,
        }
    )
    t0 = np.datetime64("2013-04-11T05:00:00", "ns")
    picks = pd.DataFrame(
        {
            "network": "XX",
            "station": pk["station"].str.split(".").str[1],
            "location": "",
            "channel": "HHZ",
            "phase_hint": pk["phase"],
            "time": t0 + (pk["time"].to_numpy() * 1e9).astype("timedelta64[ns]"),
        }
    )
    return picks, channels, proj, t0, truth


def _above_sea_level():
    """Stations 2000 m above sea level 5000 m apart and events 1800 to 800 m
    above sea level, with 0.01 s pick noise (stations and events in m)."""
    stations = grid_stations(6, 5.0, elevation=2000.0)
    picks, truth = synthetic_picks(stations, 6, depth=(-1.8, -0.8), noise=0.01, seed=4)
    return in_metres(stations), picks, in_metres(truth)


# ------------------------------------------------------------------ models


class TestTables:
    def test_layered_model_half_space(self):
        model = layered_model(depth=[0.0], vp=[6000.0], vs=[3500.0])
        t = po.travel_time_table(model, max_distance=60000.0, max_depth=30000.0)
        assert t.grid_spacing == 1000.0  # the default
        x = np.arange(t.nx)[:, None] * 1000.0
        z = np.arange(t.nz)[None, :] * 1000.0
        np.testing.assert_allclose(t.p_times, np.hypot(x, z) / 6000.0, atol=1e-3)

    @pytest.mark.parametrize("solver", ["plfd", "fmm"])
    def test_two_layers_head_wave(self, solver):
        """Surface-to-surface times of a layer over a half-space: the
        direct wave, then the head wave beyond the crossover distance."""
        h, v1, v2 = 10000.0, 5000.0, 8000.0
        model = layered_model(depth=[0.0, h], vp=[v1, v2], vs=[3000.0, 4600.0])
        t = po.travel_time_table(
            model,
            grid_spacing=500.0,
            max_distance=150000.0,
            max_depth=20000.0,
            solver=solver,
        )
        x = np.arange(t.nx) * 500.0
        head = x / v2 + 2 * h * np.sqrt(1 / v1**2 - 1 / v2**2)
        analytic = np.minimum(x / v1, head)
        # first-order accurate near the interface: within 0.5% beyond 20 km
        far = x > 20000.0
        np.testing.assert_allclose(t.p_times[far, 0], analytic[far], rtol=5e-3)

    def test_rows_are_constant_layers(self, tmp_path):
        """A table's rows are layers, as `layered_model()`'s are, not PyOcto's
        points of velocities linear between them (which compat reads)."""
        df = pd.DataFrame(
            {"depth": [0.0, 10000.0], "vp": [5000.0, 7000.0], "vs": [3000.0, 4000.0]}
        )
        t = po.travel_time_table(df, max_distance=20000.0, max_depth=15000.0)
        assert (t.nx, t.nz) == (22, 17)
        same = po.travel_time_table(
            layered_model(**df), max_distance=20000.0, max_depth=15000.0
        )
        np.testing.assert_array_equal(t.p_times, same.p_times)
        assert t.p_times[0, 1] == pytest.approx(1000.0 / 5000.0, rel=1e-4)
        assert t.p_times[0, 12] == pytest.approx(2.0 + 2000.0 / 7000.0, rel=1e-3)
        compat.VelocityModel1D.create_model(df / 1000, 1.0, 21.0, 16.0, tmp_path / "t")
        linear = po.TravelTimeTable.read(tmp_path / "t")
        # a 1000 m step down from the surface at 5100 m/s (harmonic mean)
        want = 1000.0 / (2 / (1 / 5000.0 + 1 / 5200.0))
        assert linear.p_times[0, 1] == pytest.approx(want, rel=1e-4)
        assert linear.p_times[0, 12] < t.p_times[0, 12] - 0.2

    def test_a_model_of_pyocto_is_checked(self, tmp_path):
        """compat reads the rows as points, which may repeat a depth."""
        good = pd.DataFrame({"depth": [0.0, 10.0], "vp": [5.0, 7.0], "vs": [3.0, 4.0]})
        create = compat.VelocityModel1D.create_model
        with pytest.raises(ValueError, match=r"missing columns \['vs'\]"):
            create(good.drop(columns="vs"), 1.0, 20.0, 15.0, tmp_path / "t")
        for bad in (good[::-1], good[:0]):
            with pytest.raises(ValueError, match="must be given and not decrease"):
                create(bad, 1.0, 20.0, 15.0, tmp_path / "t")

    @pytest.mark.parametrize(
        "model, err",
        [
            (pd.DataFrame({"depth": [0.0], "vp": [6.0]}), ValueError),
            (pd.DataFrame({"depth": [], "vp": [], "vs": []}), ValueError),
            (
                pd.DataFrame({"depth": [5.0, 0.0], "vp": [6.0, 6.0], "vs": [3.0, 3.0]}),
                ValueError,
            ),
            (3.0, TypeError),
            (layers_dataset(layered_model([0.0], [6000.0], [3500.0])), TypeError),
        ],
    )
    def test_bad_models(self, model, err):
        with pytest.raises(err):
            po.travel_time_table(
                model, grid_spacing=1.0, max_distance=5.0, max_depth=5.0
            )

    def test_bad_extent(self):
        frame = pd.DataFrame({"depth": [0.0], "vp": [6000.0], "vs": [3500.0]})
        with pytest.raises(ValueError, match="grid_spacing"):
            po.travel_time_table(
                frame, grid_spacing=0.0, max_distance=5.0, max_depth=5.0
            )

    @pytest.mark.parametrize("extent", [10000.0, 10500.0])
    def test_tables_serve_their_whole_extent(self, extent):
        """Finding 25: a table serves the distance and depth it was built
        for, both included: it ends a node past them (the interpolation
        serves no point at or beyond the last node)."""
        model = layered_model(depth=[0.0], vp=[6000.0], vs=[3500.0])
        t = po.travel_time_table(model, max_distance=extent, max_depth=extent)
        assert (t.nx, t.nz) == (12, 12)
        far = np.array([extent])
        for phase in "PS":
            assert np.isfinite(t.interpolate(far, far, phase)).all()
        corner = np.array([11000.0])
        assert np.isnan(t.interpolate(corner, corner * 0, "P")).all()

    @pytest.mark.parametrize(
        ("extent", "grid_spacing"),
        [(2333.1, 333.3), (3000.0, 100.0 / 3), (300.0, 100.0)],
    )
    def test_tables_serve_extents_of_whole_spacings(self, extent, grid_spacing):
        """An extent of a whole number of nodes is served whatever the
        rounding of extent / grid_spacing and of the binding's km (2333.1 m of
        333.3 m was not)."""
        frame = pd.DataFrame({"depth": [0.0], "vp": [6000.0], "vs": [3500.0]})
        t = po.travel_time_table(
            frame, grid_spacing=grid_spacing, max_distance=extent, max_depth=extent
        )
        far = np.array([extent])
        assert np.isfinite(t.interpolate(far, far, "P")).all()

    def test_profile_nodes_are_pyoctos(self):
        """create_model's node sampling, quirks included: node 2 (2 km)
        takes the next interval's first velocity, the last fills below."""
        nodes = compat._node_velocities(
            np.array([0.0, 2.5, 5.0]), np.array([5.0, 6.0, 6.0]), 1.0, 7, 6.0
        )
        np.testing.assert_array_equal(nodes, [5.0, 5.5, 6.0, 6.0, 6.0, 6.0, 6.0])
        # a deeper first row fills above; a step has no slope; clipped
        # profiles end at max_depth's velocity
        nodes = compat._node_velocities(
            np.array([2.0, 4.0, 4.0, 20.0]), np.array([5.0, 6.0, 7.0, 9.0]), 1.0, 7, 6.0
        )
        np.testing.assert_allclose(nodes, [5.0, 5.0, 5.0, 5.5, 7.0, 7.125, 7.25])
        assert (
            compat._node_velocities(
                np.array([3.0]), np.array([4.0]), 1.0, 3, 2.0
            ).tolist()
            == [4.0] * 3
        )

    def test_adjust_depth_velocity_is_pyoctos(self):
        assert compat._adjust_depth_velocity(-10.0, 10.0, 4.0, 6.0, 2.0, 3.0, 5.0) == (
            0.0,
            5.0,
            5.0,
            5.5,
            2.5,
            2.75,
        )
        original = compat.VelocityModel1D._adjust_depth_velocity
        assert original is compat._adjust_depth_velocity


class TestModelClasses:
    """PyOcto's model classes (`seis.associate.octo.compat`), in km."""

    def test_0d(self):
        m = compat.VelocityModel0D(6.0, 3.5, 1.0, 100.0).to_model()
        assert m.kind == "homogeneous"
        # PyOcto's km and km/s: 3 and 4 km at 5 km/s is 1 s
        m = compat.VelocityModel0D(5.0, 3.0, 1.0).to_model()
        one = np.array([1.0])
        assert m.travel_time(3000.0 * one, 4000.0 * one, 0 * one, "P", 0, 0, 0)[0] == (
            pytest.approx(1.0)
        )

    def test_1d_create_and_read(self, tmp_path):
        model = pd.DataFrame({"depth": [0.0, 20.0], "vp": [6.0, 7.0], "vs": [3.5, 4.0]})
        path = tmp_path / "m"
        compat.VelocityModel1D.create_model(model, 1.0, 50.0, 30.0, path, solver="fmm")
        table = po.TravelTimeTable.read(path)
        # PyOcto's sizes: int(extent / delta) + 1 nodes
        assert (table.nx, table.nz) == (51, 31) and table.grid_spacing == 1000.0
        # the file holds PyOcto's km
        assert struct.unpack("<d", path.read_bytes()[8:16]) == (1.0,)
        # 20 km along the surface at 6 to 7 km/s
        assert 20 / 7.0 < table.p_times[20, 0] <= 20 / 6.0 * (1 + 1e-3)
        m = compat.VelocityModel1D(path, 1.0, 40.0, surface_p_velocity=5.0)
        assert m.to_model().kind == "table"
        assert m.to_model().max_station_distance == pytest.approx(40000.0)
        # PyOcto's extent is not served (finding 25 is native only)
        compat.VelocityModel1D.create_model(model, 1.0, 10.5, 10.5, path)
        short = po.TravelTimeTable.read(path)
        assert short.nx == 11
        assert np.isnan(short.interpolate(np.array([10000.0]), np.zeros(1), "P")).all()

    def test_create_model_takes_pyoctos_frames_only(self, tmp_path):
        """A seis model (m) is no PyOcto model (km): both are tables, so its
        velocities tell."""
        layered = layered_model(depth=[0.0], vp=[6000.0], vs=[3500.0])
        stations = pd.DataFrame({"id": ["A"], "elevation": [0.0]})
        for model, error in ((layered, ValueError), ("model.csv", TypeError)):
            with pytest.raises(error, match="travel_time_table"):
                compat.VelocityModel1D.create_model(
                    model, 1.0, 50.0, 30.0, tmp_path / "m"
                )
            with pytest.raises(error, match="station_tables"):
                compat.StationSpecificVelocityModel1D.create_model(
                    model, 1.0, 50.0, 30.0, 1.0, stations, tmp_path
                )

    def test_station_specific(self, tmp_path):
        stations = pd.DataFrame({"id": ["A", "B"], "elevation": [0.0, 1500.0]})
        df = pd.DataFrame({"depth": [0.0, 20.0], "vp": [6.0, 7.0], "vs": [3.5, 4.0]})
        compat.StationSpecificVelocityModel1D.create_model(
            df, 1.0, 40.0, 20.0, 2.0, stations, tmp_path
        )
        assert struct.unpack("<i", (tmp_path / "n_padding").read_bytes()) == (2,)
        a = po.TravelTimeTable.read(tmp_path / "A.pyocto")
        b = po.TravelTimeTable.read(tmp_path / "B.pyocto")
        assert (a.nx, a.nz) == (41, 23)
        # the higher station sees slower rock below it
        assert b.p_times[10, 2] > a.p_times[10, 2]
        m = compat.StationSpecificVelocityModel1D(tmp_path, 1.0, 50.0)
        assert m.to_model(["B", "A"]).kind == "station_tables"
        # PyOcto's cutoff in km
        cut = m.to_model(["A"]).max_station_distance
        assert cut == pytest.approx(50000.0)
        with pytest.raises(ValueError, match="station ids"):
            m.to_model()
        with pytest.raises(ValueError, match="'C'"):
            m.to_model(["C"])

    def test_sizes_are_pyoctos_in_km(self, tmp_path):
        """PyOcto counts nodes in km: int(4.1 / 0.1) + 1 = 41 (the same
        extent in m, 4100 / 100, would give 42), plus the padding nodes."""
        model = pd.DataFrame({"depth": [0.0], "vp": [6.0], "vs": [3.5]})
        compat.VelocityModel1D.create_model(model, 0.1, 4.1, 4.1, tmp_path / "m")
        t = po.TravelTimeTable.read(tmp_path / "m")
        assert (t.nx, t.nz) == (41, 41)
        stations = pd.DataFrame({"id": ["A"], "elevation": [0.0]})
        compat.StationSpecificVelocityModel1D.create_model(
            model, 0.1, 4.1, 4.1, 0.25, stations, tmp_path / "s"
        )
        a = po.TravelTimeTable.read(tmp_path / "s" / "A.pyocto")
        # n_padding = ceil(0.25 / 0.1) = 3
        assert (a.nx, a.nz) == (41, 41 + 3)

    def test_station_specific_reads_its_stations_only(self, tmp_path):
        """A model reads the tables of its stations, not every table of the
        directory (one unreadable here)."""
        stations = pd.DataFrame({"id": ["A", "B"], "elevation": [0.0, 0.0]})
        df = pd.DataFrame({"depth": [0.0], "vp": [6.0], "vs": [3.5]})
        compat.StationSpecificVelocityModel1D.create_model(
            df, 1.0, 10.0, 5.0, 1.0, stations, tmp_path
        )
        (tmp_path / "B.pyocto").write_bytes(b"not a table")
        m = compat.StationSpecificVelocityModel1D(tmp_path, 1.0)
        assert m.to_model(["A"]).kind == "station_tables"
        assert sorted(po.StationTables.read(tmp_path, ["A", "C"]).tables) == ["A"]
        with pytest.raises(ValueError, match="'C'"):
            m.to_model(["A", "C"])

    def test_station_specific_bad_directories(self, tmp_path):
        m = compat.StationSpecificVelocityModel1D(tmp_path / "nope", 1.0)
        with pytest.raises(ValueError, match="directory"):
            m.to_model(["A"])
        m = compat.StationSpecificVelocityModel1D(tmp_path, 1.0)
        with pytest.raises(ValueError, match="n_padding"):
            m.to_model(["A"])
        (tmp_path / "n_padding").write_bytes(b"\x01")
        with pytest.raises(ValueError, match="4-byte"):
            m.to_model(["A"])
        (tmp_path / "n_padding").write_bytes(struct.pack("<i", -1))
        with pytest.raises(ValueError, match="negative"):
            m.to_model(["A"])


class TestStationTables:
    """One table per station, in m (`station_tables`, `StationTables`)."""

    def test_tables_serve_the_depth_range_at_every_station(self, tmp_path):
        channels = pd.DataFrame(
            {
                "network": "XX",
                "station": ["A", "B", "B"],
                "location": "",
                "channel": ["HHZ", "HHZ", "HHN"],
                "latitude": 40.0,
                "longitude": -112.0,
                "elevation": [2000.0, 500.0, 500.0],
                "depth": [0.0, 100.0, 100.0],
            }
        )
        model = layered_model(
            depth=[-2500.0, 5000.0], vp=[4000.0, 6000.0], vs=[2300.0, 3500.0]
        )
        tables = po.station_tables(
            model,
            channels,
            max_distance=20000.0,
            depth_range=(-2500.0, 8000.0),
            grid_spacing=500.0,
        )
        assert sorted(tables.tables) == ["XX.A", "XX.B"]
        # the deepest receiver (400 m above sea level) needs 2100 m above it
        assert tables.n_padding == 5
        resolved = po.resolve_model(tables, ["XX.B", "XX.A"], tolerance=1.0)
        assert resolved.kind == "station_tables"
        np.testing.assert_array_equal(resolved.z_padding_thickness, 2500.0)
        # every depth of depth_range at every station, within max_distance
        z = np.array([-2500.0, 0.0, 8000.0])
        for i, sz in enumerate((-400.0, -2000.0)):
            for x in (0.0, 20000.0):
                tt = resolved.travel_time(
                    z * 0 + x, z * 0, z, "S", 0.0, 0.0, sz, station=i
                )
                assert np.isfinite(tt).all()
        # a direct path in the top layer: B's receiver 400 m up
        tt = resolved.travel_time(
            np.zeros(1),
            np.zeros(1),
            np.array([2000.0]),
            "P",
            0.0,
            0.0,
            -400.0,
            station=0,
        )
        assert tt[0] == pytest.approx(2400.0 / 4000.0, rel=1e-3)
        # a directory round trip (PyOcto's layout)
        tables.write(tmp_path / "t")
        assert sorted(p.name for p in (tmp_path / "t").iterdir()) == [
            "XX.A.pyocto",
            "XX.B.pyocto",
            "n_padding",
        ]
        back = po.StationTables.read(tmp_path / "t")
        assert back.n_padding == 5 and sorted(back.tables) == ["XX.A", "XX.B"]
        assert "2 stations" in repr(back)
        # with an id column it is still a channel table: its depth is the
        # burial depth, not the receiver's
        same = po.station_tables(
            model,
            channels.assign(id="X"),
            max_distance=20000.0,
            depth_range=(-2500.0, 8000.0),
            grid_spacing=500.0,
        )
        assert same.n_padding == 5 and sorted(same.tables) == ["XX.A", "XX.B"]

    def test_top_of_depth_range_at_a_whole_number_of_nodes(self):
        """A station 800 m down and depth_range[0] 1000 m (one node) above
        it: the top of depth_range is served whatever the rounding of the km
        conversion."""
        frame = pd.DataFrame({"depth": [0.0], "vp": [6000.0], "vs": [3500.0]})
        stations = pd.DataFrame({"id": ["A"], "depth": [800.0]})
        tables = po.station_tables(
            frame, stations, max_distance=5000.0, depth_range=(-200.0, 5000.0)
        )
        model = tables.model(["A"], 1.0)
        x = np.array([0.0, 5000.0])
        for depth in (-200.0, 5000.0):
            z = np.full(2, depth)
            tt = model.travel_time(x, x * 0, z, "P", 0.0, 0.0, 800.0)
            assert np.isfinite(tt).all()

    def test_writing_replaces_the_tables_there(self, tmp_path):
        """Tables written over others leave none of the old stations, which
        would be read with the new padding."""
        frame = pd.DataFrame({"depth": [0.0], "vp": [6000.0], "vs": [3500.0]})
        two = pd.DataFrame({"id": ["A", "B"], "depth": [0.0, 0.0]})
        kw = dict(max_distance=5000.0, depth_range=(0.0, 5000.0))
        po.station_tables(frame, two, **kw).write(tmp_path)
        (tmp_path / "notes.txt").write_text("kept")
        po.station_tables(
            frame, two[:1], **kw | {"depth_range": (-2000.0, 5000.0)}
        ).write(tmp_path)
        back = po.StationTables.read(tmp_path)
        assert sorted(back.tables) == ["A"] and back.n_padding == 3
        assert (tmp_path / "notes.txt").read_text() == "kept"

    def test_projected_stations(self):
        """The stations of associate_tables (id, depth) give the same tables."""
        model = layered_model(depth=[-1000.0], vp=[6000.0], vs=[3500.0])
        stations = pd.DataFrame(
            {"id": ["A", "B"], "x": 0.0, "y": 0.0, "depth": [-800.0, 200.0]}
        )
        tables = po.station_tables(
            model, stations, max_distance=5000.0, depth_range=(-1000.0, 3000.0)
        )
        assert tables.n_padding == 2  # 1200 m above the deepest, in 1000 m nodes
        assert (tables.tables["A"].nz, tables.tables["B"].nz) == (7, 6)

    def test_errors(self):
        model = layered_model(depth=[0.0], vp=[6000.0], vs=[3500.0])
        stations = pd.DataFrame({"id": ["A", "A"], "depth": [0.0, 0.0]})
        with pytest.raises(ValueError, match="unique"):
            po.station_tables(
                model, stations, max_distance=5000.0, depth_range=(0.0, 3000.0)
            )
        one = stations.iloc[:1]
        with pytest.raises(ValueError, match="increasing"):
            po.station_tables(
                model, one, max_distance=5000.0, depth_range=(3000.0, 0.0)
            )
        with pytest.raises(ValueError, match="deepest station"):
            po.station_tables(
                model,
                one.assign(depth=4000.0),
                max_distance=5000.0,
                depth_range=(0.0, 3000.0),
            )
        with pytest.raises(ValueError, match="every station needs a depth"):
            po.station_tables(
                model,
                one.assign(depth=np.nan),
                max_distance=5000.0,
                depth_range=(0.0, 3000.0),
            )
        with pytest.raises(ValueError, match="max_distance"):
            po.station_tables(model, one, max_distance=0.0, depth_range=(0.0, 3000.0))
        with pytest.raises(TypeError, match=r"layered_model\(\) makes it, not float"):
            po.station_tables(3.0, one, max_distance=5000.0, depth_range=(0.0, 3000.0))
        with pytest.raises(ValueError, match="negative"):
            po.StationTables({}, -1)
        tables = po.station_tables(
            model, one, max_distance=5000.0, depth_range=(0.0, 3000.0)
        )
        with pytest.raises(ValueError, match="station ids"):
            po.resolve_model(tables)
        with pytest.raises(ValueError, match=r"\['B'\]"):
            po.resolve_model(tables, ["A", "B"])
        with pytest.raises(ValueError, match="max_station_distance only"):
            po.resolve_model(tables, ["A"], max_location_station_distance=1000.0)
        cut = po.resolve_model(tables, ["A"], max_station_distance=1000.0)
        assert cut.max_station_distance == pytest.approx(1000.0)


class TestResolveModel:
    def test_forms(self, tmp_path):
        table = po.TravelTimeTable.homogeneous(6000.0, 3500.0, 1000.0, 10, 10)
        table.write(tmp_path / "t")
        layered = layered_model(depth=[0.0], vp=[6000.0], vs=[3500.0])
        frame = pd.DataFrame({"depth": [0.0], "vp": [6000.0], "vs": [3500.0]})
        model = po.TravelTimeModel.homogeneous(6000.0, 3500.0, 1.0)
        assert po.resolve_model(model) is model
        assert po.resolve_model((6000.0, 3500.0)).kind == "homogeneous"
        cut = po.resolve_model(table, max_station_distance=5000.0)
        assert cut.kind == "table"
        read = po.TravelTimeTable.read(tmp_path / "t")
        assert po.resolve_model(read).kind == "table"
        # a path is a velocity model file, never a table (file or directory,
        # one without a name too)
        for path in (tmp_path / "t", str(tmp_path / "t"), tmp_path, Path(".")):
            with pytest.raises(FormatError, match=r"TravelTimeTable\.read"):
                po.resolve_model(path)
        kw = dict(max_distance=20000.0, max_depth=10000.0)
        assert po.resolve_model(layered, **kw).kind == "table"
        # a column is no model method
        tagged = layered.assign(to_model="v1")
        assert po.resolve_model(tagged, **kw).kind == "table"
        assert po.resolve_model(frame, **kw).kind == "table"
        # PyOcto's classes (km) belong to compat's associator only
        with pytest.raises(TypeError, match="compat"):
            po.resolve_model(compat.VelocityModel0D(6, 3.5, 1))
        for key in ("max_station_distance", "max_location_station_distance"):
            for limit in (10000.0, math.inf):
                with pytest.raises(ValueError, match=f"^{key}: a TravelTimeModel car"):
                    po.resolve_model(model, **{key: limit})

    def test_table_starts_at_the_model_top(self):
        """A model whose top is above sea level (Bingham Canyon, story 8)
        has travel times from sources above sea level down to its top."""
        vp = np.array([3400.0, 5900.0, 6400.0, 7500.0, 7900.0])
        model = velocity.layered_model(
            np.array([0.0, 1400.0, 15500.0, 25400.0, 42000.0]) - 1500.0, vp, vp / 1.74
        )
        z = np.array([-1500.0, -1000.0, -500.0, 0.0, 500.0, -1600.0])
        x, y = np.full_like(z, 5000.0), np.zeros_like(z)
        # the same profile moved down to start at sea level, with sources
        # and the station moved alike, has the same table
        moved = layered_model(model["depth"].values + 1500.0, model.vp, model.vs)
        table = po.resolve_model(
            model, ["UU.CFS.01"], max_distance=100e3, max_depth=60e3
        )
        assert table.datum == -1500.0
        tt = table.travel_time(x, y, z, "P", 0.0, 0.0, -1654.0)
        assert np.all(np.isfinite(tt[:-1])) and np.isnan(tt[-1])
        ref = po.resolve_model(moved, max_distance=100e3, max_depth=61.5e3)
        assert ref.datum == 0.0
        want = ref.travel_time(x, y, z + 1500.0, "P", 0.0, 0.0, -1654.0 + 1500.0)
        np.testing.assert_allclose(tt[:-1], want[:-1], rtol=1e-12)
        # stations go to the model's top at its top velocity (3400 m/s)
        table = po.resolve_model(model, max_distance=100e3, max_depth=60e3)
        top = table.travel_time(x[:1], y[:1], z[:1], "P", 0.0, 0.0, -1500.0)
        high = table.travel_time(x[:1], y[:1], z[:1], "P", 0.0, 0.0, -1654.0)
        np.testing.assert_allclose(high - top, 154.0 / 3400.0, rtol=1e-12)

    @pytest.mark.parametrize("top", [0.0, 2000.0])
    def test_tables_of_models_below_sea_level_are_unchanged(self, top):
        """A model starting at or below sea level gives the table of
        `travel_time_table()` with the stations moved to sea level, as
        before tables started at the model's top."""
        model = layered_model(
            depth=[top, 10000.0], vp=[5000.0, 6500.0], vs=[2900.0, 3700.0]
        )
        table = po.resolve_model(model, max_distance=60e3, max_depth=30e3)
        assert table.datum == 0.0
        expected = po.TravelTimeModel.table(
            po.travel_time_table(model, max_distance=60e3, max_depth=30e3),
            2.0,
            surface_p_velocity=5000.0,
            surface_s_velocity=2900.0,
        )
        rng = np.random.default_rng(0)
        x = rng.uniform(-1e3, 59e3, 200)
        y = rng.uniform(-5e3, 5e3, 200)
        z = rng.uniform(-1e3, 29e3, 200)
        for phase in "PS":
            np.testing.assert_array_equal(
                table.travel_time(x, y, z, phase, 0.0, 0.0, -1200.0),
                expected.travel_time(x, y, z, phase, 0.0, 0.0, -1200.0),
            )

    def test_errors(self):
        with pytest.raises(ValueError, match="max_distance"):
            po.resolve_model(layered_model(depth=[0.0], vp=[6000.0], vs=[3500.0]))
        with pytest.raises(TypeError, match="model: must be"):
            po.resolve_model(3.0)
        grid = velocity.layered_to_grid(
            layered_model(depth=[0.0], vp=[6000.0], vs=[3500.0]),
            [0.0, 1000.0],
            [0.0, 1000.0],
            [0.0, 1000.0],
            "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0",
        )
        with pytest.raises(ValueError, match="Octo supports 1D velocity models"):
            po.resolve_model(grid, max_distance=20e3, max_depth=10e3)
        with pytest.raises(ValueError, match="Octo supports 1D velocity models"):
            po.travel_time_table(grid, max_distance=20e3, max_depth=10e3)


# ------------------------------------------------------------ arrays / df


class TestArraysAndFrames:
    def test_associate_tables_with_a_layered_model(self, case_m):
        stations, picks, truth = case_m
        layered = layered_model(depth=[0.0], vp=[VP_M], vs=[VS_M])
        events, _ = po.associate_tables(
            picks,
            stations,
            layered,
            location_model=layered,
            tolerance=1.0,
            **limits_m(stations),
            **SMALL,
        )
        assert (match(events, truth) >= 0).all() and len(events) == len(truth)

    def test_table_extent(self):
        """From every station to the farthest corner, plus the margin."""
        max_distance, max_depth = po.core._table_extent(
            [0.0, 5.0], [0.0, 0.0], (100.0, 110.0), (100.0, 110.0), (0.0, 30.0), 5.0
        )
        assert max_distance == pytest.approx(np.hypot(110.0, 110.0) + 5.0)
        assert max_depth == 35.0

    def test_associate_tables(self, case_m):
        stations, picks, truth = case_m
        events, assignments = po.associate_tables(
            picks, stations, (VP_M, VS_M), tolerance=1.0, **limits_m(stations), **SMALL
        )
        assert list(events.columns) == ["idx", "time", "x", "y", "depth", "n_picks"]
        assert events["time"].dtype == "datetime64[ns]"
        assert len(events) == len(truth)
        rows = match(events, truth)
        assert (rows >= 0).all()
        # in m
        found = events.iloc[rows]
        np.testing.assert_allclose(found["x"], truth["x"], atol=4000.0)
        np.testing.assert_allclose(found["y"], truth["y"], atol=4000.0)
        assert list(assignments.columns[:3]) == ["event_idx", "pick_idx", "residual"]
        assert {"station", "phase", "time", "event"} <= set(assignments.columns)
        np.testing.assert_array_equal(
            assignments["time"], picks["time"].to_numpy()[assignments["pick_idx"]]
        )

    def test_unknown_stations_and_phases_warn(self, case_m):
        stations, picks, _ = case_m
        picks = picks.copy()
        picks.loc[0, "station"] = "XX.NOPE."
        picks.loc[1, "phase"] = "X"
        with (
            pytest.warns(MissingStationWarning, match="NOPE"),
            pytest.warns(PickSkippedWarning, match="X"),
        ):
            _, a = po.associate_tables(
                picks, stations, (VP_M, VS_M), **limits_m(stations), **SMALL
            )
        assert not {0, 1} & set(a["pick_idx"])

    def test_phases_and_times_as_associate(self, case_m):
        """Finding 24: the table layer classifies phases and reads times as
        `associate` does: lowercase first arrivals count, PKP does not, and
        datetimes are times, not nanosecond counts."""
        stations, picks, _ = case_m
        kw = limits_m(stations) | SMALL
        want, a = po.associate_tables(picks, stations, (VP_M, VS_M), **kw)
        lower = picks.assign(phase=picks["phase"].str.lower())
        got, _ = po.associate_tables(lower, stations, (VP_M, VS_M), **kw)
        pd.testing.assert_frame_equal(got, want)
        # (pandas rounds float seconds to ns its own way: 1 ns apart)
        dated = picks.assign(time=pd.to_datetime(picks["time"], unit="s"))
        got, c = po.associate_tables(dated, stations, (VP_M, VS_M), **kw)
        pd.testing.assert_frame_equal(
            got.drop(columns="time"), want.drop(columns="time")
        )
        lag = (got["time"] - want["time"]).abs().max()
        assert lag <= pd.Timedelta(1, "us")
        pd.testing.assert_frame_equal(c.drop(columns="time"), a.drop(columns="time"))
        core = picks.assign(phase=np.where(picks.index < 10, "PKP", picks["phase"]))
        with pytest.warns(PickSkippedWarning, match="PKP"):
            _, d = po.associate_tables(core, stations, (VP_M, VS_M), **kw)
        assert not set(range(10)) & set(d["pick_idx"])
        untimed = picks.assign(time=np.where(picks.index < 3, np.nan, picks["time"]))
        with pytest.warns(PickSkippedWarning, match="without a time"):
            _, e = po.associate_tables(untimed, stations, (VP_M, VS_M), **kw)
        assert not {0, 1, 2} & set(e["pick_idx"])
        status = np.where(picks.index < 3, "rejected", "")
        with pytest.warns(PickSkippedWarning, match=r"^3 pick\(s\) with the eval"):
            _, f = po.associate_tables(
                picks.assign(evaluation_status=status), stations, (VP_M, VS_M), **kw
            )
        assert len(f) and not {0, 1, 2} & set(f["pick_idx"])

    def test_residual_columns(self, case_m):
        stations, picks, _ = case_m
        stations = stations.assign(p_delay=np.nan, s_delay=0.0)
        events, _ = po.associate_tables(
            picks, stations, (VP_M, VS_M), **limits_m(stations), **SMALL
        )
        assert len(events)

    def test_sources_above_sea_level(self):
        """Stations 2000 m up, events between 1800 and 800 m above sea level,
        a model from the stations' height: every event is found there."""
        stations, picks, truth = _above_sea_level()
        model = layered_model(depth=[-2000.0], vp=[VP_M], vs=[VS_M])
        config = limits_m(stations, depth_range=(-2000.0, 10000.0)) | SMALL | ABOVE
        events, _ = po.associate_tables(picks, stations, model, **config)
        rows = match(events, truth)
        assert np.all(rows >= 0) and len(events) == len(truth)
        found = events.iloc[rows]
        assert np.all(found["depth"] < 0)
        np.testing.assert_allclose(found["depth"], truth["depth"], atol=750.0)
        # a model from sea level has no times up there
        low = layered_model(depth=[0.0], vp=[VP_M], vs=[VS_M])
        with pytest.raises(
            ValueError, match=r"depth_range\[0\] = -2000.0 m is above the top"
        ):
            po.associate_tables(picks, stations, low, **config)
        # a station below the table's top with sources above it: refused
        # above sea level, PyOcto's approximation kept below (boreholes)
        valley = stations.assign(
            depth=np.where(stations.index == 0, -1000.0, stations["depth"])
        )
        with pytest.raises(ValueError, match=r"reaches above 1 station\(s\) below"):
            po.associate_tables(picks, valley, model, **config)
        lower = config | {"depth_range": (-1000.0, 10000.0)}
        assert len(po.associate_tables(picks, valley, model, **lower)[0]) > 0
        # ... unless that station has no picks
        unpicked = picks[picks["station"] != stations["id"][0]]
        assert len(po.associate_tables(unpicked, valley, model, **config)[0]) > 0
        borehole = stations.assign(depth=np.where(stations.index == 0, 200.0, 0.0))
        sea = limits_m(stations, depth_range=(0.0, 10000.0)) | SMALL
        assert len(po.associate_tables(picks, borehole, low, **sea)[0]) > 0
        with pytest.raises(ValueError, match="location model's travel-time table"):
            po.associate_tables(picks, stations, model, location_model=low, **config)

    def test_station_tables_cover_the_search(self):
        """Station tables 2000 m up for searches from 3000 m above sea level:
        1000 m is a whole number of nodes, so they get one node more (1500 m
        of padding) and start 3500 m up. A search reaching above that is
        refused (PyOcto searches it with NaN travel times), one below it
        runs."""
        stations, picks, _ = _above_sea_level()
        frame = pd.DataFrame({"depth": [0.0], "vp": [VP_M], "vs": [VS_M]})
        model = po.station_tables(
            frame,
            stations,
            max_distance=60000.0,
            depth_range=(-3000.0, 13000.0),
            grid_spacing=500.0,
        )
        tables = po.resolve_model(model, stations["id"].tolist())
        np.testing.assert_array_equal(tables.z_padding_thickness, 1500.0)
        config = limits_m(stations, depth_range=(-3000.0, 10000.0)) | SMALL | ABOVE
        assert len(po.associate_tables(picks, stations, model, **config)[0]) > 0
        high = config | {"depth_range": (-3600.0, 10000.0)}
        msg = (
            r"depth_range\[0\] = -3600.0 m is above the top of the velocity model's "
            r"travel-time tables of 36 station\(s\).*deepest top is -3500.0 m.*"
            r"station_tables\(\.\.\., depth_range=\(-3600.0"
        )
        with pytest.raises(ValueError, match=msg):
            po.associate_tables(picks, stations, model, **high)
        with pytest.raises(ValueError, match="location model's travel-time tables"):
            po.associate_tables(
                picks, stations, (VP_M, VS_M), location_model=model, **high
            )
        # one station lower: only its table falls short
        low = stations.assign(
            depth=np.where(stations.index == 0, -1000.0, stations["depth"])
        )
        with pytest.raises(ValueError, match=r"of 1 station\(s\).*top is -2500.0 m"):
            po.associate_tables(picks, low, model, **config)
        # a model without a table per station: the associator's error
        with pytest.raises(ValueError, match="one table per station"):
            po.associate_tables(picks, stations, model.model(["XX.S000."], 1.0), **high)
        # a station without picks needs no travel times: the same events
        extra = pd.DataFrame(
            {"id": ["XX.SEA."], "x": [0.0], "y": [0.0], "depth": [0.0]}
        )
        more_stations = pd.concat([stations, extra], ignore_index=True)
        more_model = po.station_tables(
            frame,
            more_stations,
            max_distance=60000.0,
            depth_range=(-3000.0, 13000.0),
            grid_spacing=500.0,
        )
        events, _ = po.associate_tables(picks, stations, model, **config)
        more, _ = po.associate_tables(picks, more_stations, more_model, **config)
        pd.testing.assert_frame_equal(events, more)

    def test_errors(self, case_m):
        stations, picks, _ = case_m
        lim, model = limits_m(stations), (VP_M, VS_M)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            po.associate_tables(picks, stations, model, **lim, bogus=1)
        with pytest.raises(TypeError, match="'zlim': use depth_range"):
            po.associate_tables(picks, stations, model, **lim, zlim=(0.0, 1e4))
        with pytest.raises(ValueError, match="unique"):
            po.associate_tables(picks, pd.concat([stations, stations]), model, **lim)
        with pytest.raises(ValueError, match="missing columns"):
            po.associate_tables(picks, stations.drop(columns="x"), model, **lim)

    @pytest.mark.parametrize("function", ["associate_tables", "station_tables"])
    def test_stations_in_the_columns_of_pyocto_are_refused(self, case_m, function):
        """A projected station table with PyOcto's z, alone or beside a
        depth, which is then another one (a channel table's burial depth)."""
        stations, picks, _ = case_m
        lim, model = limits_m(stations), (VP_M, VS_M)
        for table in (
            stations.rename(columns={"depth": "z"}),
            stations.assign(z=-1000.0, depth=0.0),
        ):
            with pytest.raises(ValueError, match="the column 'depth', not 'z'"):
                if function == "associate_tables":
                    po.associate_tables(picks, table, model, **lim)
                else:
                    layers = layered_model([0.0], [VP_M], [VS_M])
                    kw = dict(max_distance=1e4, depth_range=(0.0, 1e4))
                    po.station_tables(layers, table, **kw)

    def test_channel_tables_are_refused(self, case_m):
        """A channel table's depth is the burial depth, not the receiver's
        depth below sea level: a table that looks like one is refused, with
        the column to build."""
        stations, picks, _ = case_m
        lim, model = limits_m(stations), (VP_M, VS_M)
        msg = r"looks like a channel table.*-seis\.core\.stations\.receiver_elevation"
        geographic = stations.assign(latitude=40.0, longitude=-112.0, elevation=0.0)
        undepthed = stations.drop(columns="depth").assign(elevation=0.0)
        for table in (geographic, undepthed, stations.assign(longitude=-112.0)):
            with pytest.raises(ValueError, match=msg):
                po.associate_tables(picks, table, model, **lim)
        # an elevation beside the depth is not a channel table's
        both = stations.assign(elevation=-stations["depth"])
        assert len(po.associate_tables(picks, both, model, **lim, **SMALL)[0]) > 0
        # anything but a DataFrame is a TypeError, as before
        with pytest.raises(TypeError, match="stations: must be a pandas DataFrame"):
            po.associate_tables(picks, dict(stations), model, **lim)

    def test_errors_state_si_units(self):
        """Model errors give values in m and m/s; setting errors about
        lengths give none (the compatibility layer passes km)."""
        for make, expected in (
            (
                lambda: po.TravelTimeModel.homogeneous(-6000.0, 3500.0, 1.0),
                "p_velocity: must be finite and positive, got -6000 m/s",
            ),
            (
                lambda: po.TravelTimeModel.homogeneous(
                    6000.0, 3500.0, 1.0, max_location_station_distance=-2000.0
                ),
                "max_location_station_distance: must not be negative or NaN, got -2000",
            ),
            (
                lambda: po.TravelTimeTable.homogeneous(6000.0, -3500.0, 1000.0, 3, 3),
                "vs: must be finite and positive, got -3500 m/s",
            ),
            (
                lambda: po.TravelTimeTable.homogeneous(6000.0, 3500.0, -1000.0, 3, 3),
                "grid_spacing: must be finite and positive$",
            ),
        ):
            with pytest.raises(ValueError, match=expected):
                make()
        args = ([0.0], [0.0], [0.0], [], [], [])
        limits = dict(
            xlim=(0, 1000), ylim=(0, 1000), depth_range=(0, 1000), time_before=1.0
        )
        model = po.TravelTimeModel.homogeneous(6000.0, 3500.0, 1.0)
        for kw, expected in (
            (
                dict(xlim=(1000, -1000)),
                "xlim: must be finite with the lower limit first$",
            ),
            (
                dict(depth_range=(1000, -1000)),
                "depth_range: must be finite with the lower limit first$",
            ),
            (
                dict(min_node_size=-1000.0),
                "min_node_size: must be finite and positive$",
            ),
            (
                dict(time_before=-1.0),
                "time_before: must be finite and not negative, got -1",
            ),
        ):
            with pytest.raises(ValueError, match=expected):
                po.associate_arrays(*args, model=model, **{**limits, **kw})

    def test_private_settings_are_unknown(self):
        """``_km`` (compat's own) is no setting of the native API."""
        with pytest.raises(TypeError, match="_km"):
            po.associate_arrays(
                [0.0],
                [0.0],
                [0.0],
                [],
                [],
                [],
                model=po.TravelTimeModel.homogeneous(6000.0, 3500.0, 1.0),
                xlim=(0, 1000),
                ylim=(0, 1000),
                depth_range=(0, 1000),
                time_before=1.0,
                _km=True,
            )

    def test_associate_arrays_checks_dimensions(self):
        with pytest.raises(ValueError, match="one-dimensional"):
            po.associate_arrays(
                np.zeros((2, 2)),
                [0.0],
                [0.0],
                [],
                [],
                [],
                model=po.TravelTimeModel.homogeneous(6000.0, 3500.0, 1.0),
                xlim=(0, 1000),
                ylim=(0, 1000),
                depth_range=(0, 1000),
                time_before=1.0,
            )

    def test_associate_arrays_addresses(self, case_m):
        stations, picks, _ = case_m
        ids = {s: i for i, s in enumerate(stations["id"])}
        args = [
            stations["x"].to_numpy(),
            stations["y"].to_numpy(),
            stations["depth"].to_numpy(),
            picks["time"].to_numpy(),
            picks["station"].map(ids).to_numpy(np.int64),
            (picks["phase"] == "S").to_numpy(np.int64),
        ]
        out = po.associate_arrays(
            *args,
            model=po.TravelTimeModel.homogeneous(VP_M, VS_M, 1.0),
            **limits_m(stations),
            **SMALL,
            _debug_input_addresses=True,
        )
        names = ["station_x", "station_y", "station_depth", "pick_time", "pick_station"]
        for name, arr in zip(names, args, strict=False):
            assert out["_input_addresses"][name] == arr.ctypes.data


# ------------------------------------------------------------------ catalog


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic(n_events=6, n_stations=16, pick_noise=0.02)


def _unassociated(ds, n_false: int = 30, seed: int = 0) -> pd.DataFrame:
    picks = T.to_tables(ds.catalog).picks.drop(columns="event_id")
    rng = np.random.default_rng(seed)
    false = picks.sample(n_false, random_state=seed).copy()
    false["time"] += pd.to_timedelta(rng.uniform(-3000, 3000, n_false), unit="s")
    false["resource_id"] = [f"smi:local/false/{i}" for i in range(n_false)]
    return pd.concat([picks, false], ignore_index=True).sample(frac=1, random_state=1)


STRICT = {"min_p_picks": 4, "min_s_picks": 4, "min_p_and_s_picks": 4}


class TestCatalog:
    def test_picks_without_a_channel_take_their_location(self, dataset):
        """SeisBench picks name no channel: their location's receiver is
        used, not the first channel of the station (finding 4), here a
        location 10 listed first, 1 degree away."""
        picks = T.to_tables(dataset.catalog).picks.drop(columns="event_id")
        table = channel_table(dataset.inventory)
        decoy = table.assign(location="10", latitude=table["latitude"] + 1.0)
        stations = pd.concat([decoy, table], ignore_index=True)
        kw = dict(depth_range=(0, 30000.0))
        want = po.associate(picks, dataset.inventory, dataset.model, **kw)
        got = po.associate(picks.assign(channel=""), stations, dataset.model, **kw)
        columns = ["time", "latitude", "longitude", "depth"]
        pd.testing.assert_frame_equal(got.origins[columns], want.origins[columns])

    def test_recovers_sources_above_sea_level(self):
        """A network 2000 m up with events between 1800 and 800 m above sea
        level, from a pick table and a channel table: the events are found
        above sea level (negative depths), and searching above the model's
        top is refused."""
        picks, channels, proj, t0, truth = _above_sea_level_tables()
        model = layered_model(depth=[-2000.0], vp=[VP_M], vs=[VS_M])
        kw = dict(projection=proj, depth_range=(-2000.0, 10000.0)) | SMALL | ABOVE
        tables = po.associate(picks, channels, model, **kw)
        origins = tables.origins
        seconds = (origins["time"].to_numpy() - t0) / np.timedelta64(1, "s")
        rows = match(pd.DataFrame({"time": seconds}), truth)
        assert np.all(rows >= 0) and len(origins) == len(truth)
        depth = origins["depth"].to_numpy()[rows]
        assert np.all(depth < 0)
        np.testing.assert_allclose(depth, truth["depth"], atol=750.0)
        with pytest.raises(
            ValueError, match=r"depth_range\[0\] = -3000.0 m is above the top"
        ):
            po.associate(
                picks, channels, model, **(kw | {"depth_range": (-3000.0, 10000.0)})
            )

    def test_station_tables_of_picks_whose_location_falls_back(self):
        """Picks without a location code at stations listed with location
        00 resolve to those channels and take the tables of NET.STA."""
        picks, channels, proj, _, truth = _above_sea_level_tables()
        channels = channels.assign(location="00")
        frame = pd.DataFrame({"depth": [0.0], "vp": [VP_M], "vs": [VS_M]})
        model = po.station_tables(
            frame,
            channels,
            max_distance=60000.0,
            depth_range=(-3500.0, 13000.0),
            grid_spacing=500.0,
        )
        assert list(model.tables) == ("XX." + channels["station"]).tolist()
        kw = dict(projection=proj, depth_range=(-3500.0, 10000.0)) | SMALL | ABOVE
        got = po.associate(picks, channels, model, **kw)
        want = po.associate(picks.assign(location="00"), channels, model, **kw)
        columns = ["time", "latitude", "longitude", "depth"]
        assert len(got.origins) == len(truth)
        pd.testing.assert_frame_equal(got.origins[columns], want.origins[columns])

    @pytest.mark.parametrize("top", [-2900.0, -3500.0])
    def test_station_tables_serve_searches_above_the_stations(self, top):
        """Round 8b, B2: station tables of a network 2 km up searched from
        3.5 km above sea level. Tables reaching up to 3 km (built for 2.9 km
        and rounded up to whole nodes) are refused;
        tables reaching 3.5 km find every event. The half-space is the
        same above the stations, so its times cannot tell a source from
        its mirror image about the station plane: only the distance from
        that plane is checked."""
        picks, channels, proj, t0, truth = _above_sea_level_tables()
        frame = pd.DataFrame({"depth": [0.0], "vp": [VP_M], "vs": [VS_M]})
        model = po.station_tables(
            frame,
            channels,
            max_distance=60000.0,
            depth_range=(top, 13000.0),
            grid_spacing=500.0,
        )
        kw = dict(projection=proj, depth_range=(-3500.0, 10000.0)) | SMALL | ABOVE
        if top > -3500.0:
            with pytest.raises(
                ValueError, match=r"depth_range\[0\] = -3500.0 m is above"
            ):
                po.associate(picks, channels, model, **kw)
            return
        origins = po.associate(picks, channels, model, **kw).origins
        seconds = (origins["time"].to_numpy() - t0) / np.timedelta64(1, "s")
        rows = match(pd.DataFrame({"time": seconds}), truth)
        assert np.all(rows >= 0) and len(origins) == len(truth)
        above_stations = np.abs(origins["depth"].to_numpy()[rows] + 2000.0)
        expected = np.abs(truth["depth"].to_numpy() + 2000.0)
        np.testing.assert_allclose(above_stations, expected, atol=750.0)

    def test_tables_reach_past_the_search_volume(self, monkeypatch):
        """Without padding, a table still has a node beyond the bottom of
        the search volume (its last node is not reached)."""
        picks, channels, proj, _, _ = _above_sea_level_tables()
        built = []

        def spy(*args, **kwargs):
            built.append(resolve(*args, **kwargs))
            return built[-1]

        resolve = core_module.resolve_model
        monkeypatch.setattr(core_module, "resolve_model", spy)
        model = layered_model(depth=[-2000.0], vp=[VP_M], vs=[VS_M])
        kw = dict(projection=proj, depth_range=(-2000.0, 9600.0), margin=0.0)
        po.associate(picks, channels, model, **kw, **SMALL, **ABOVE)
        z = np.array([9600.0])
        tt = built[0].travel_time(z * 0, z * 0, z, "P", 0.0, 0.0, -2000.0)
        assert np.isfinite(tt)

    def test_recovers_events(self, dataset):
        picks = _unassociated(dataset)
        tables = po.associate(
            picks, dataset.inventory, dataset.model, depth_range=(0, 30000.0), **STRICT
        )
        assert isinstance(tables, T.EventTables)
        cat = T.to_obspy(tables)
        assert isinstance(cat, Catalog)
        assert len(cat) == len(dataset.truth)
        true_ids = set(T.to_tables(dataset.catalog).picks["resource_id"])
        for event in cat:
            origin = event.preferred_origin()
            assert origin.method_id.id.endswith("octo")
            assert len(origin.arrivals) == len(event.picks) == 32
            assert {p.resource_id.id for p in event.picks} <= true_ids
            truth = dataset.truth.iloc[
                np.argmin(np.abs([origin.time - t for t in dataset.truth["time"]]))
            ]
            assert abs(origin.time - truth["time"]) < 0.3
            assert abs(origin.latitude - truth["latitude"]) * 111 < 1.5
            assert abs(origin.depth - truth["depth"]) < 3000.0
            arr = origin.arrivals[0]
            assert abs(arr.time_residual) < 0.5 and 0 <= arr.azimuth < 360
            assert 0 < arr.distance < 1

    def test_feeds_the_locators(self, dataset):
        import seis.locate.hypoinverse as hi
        import seis.locate.nonlinloc as nll

        picks = _unassociated(dataset)
        tables = po.associate(
            picks, dataset.inventory, dataset.model, depth_range=(0, 30000.0), **STRICT
        )
        for located in (
            T.to_obspy(hi.locate(tables, dataset.inventory, dataset.model)),
            T.to_obspy(nll.locate(tables, dataset.inventory, dataset.model)),
        ):
            assert len(located) == len(dataset.truth)
            for event in located:
                o = event.preferred_origin()
                t = dataset.truth.iloc[
                    np.argmin(np.abs([o.time - x for x in dataset.truth["time"]]))
                ]
                assert abs(o.time - t["time"]) < 0.1
                assert abs(o.latitude - t["latitude"]) * 111 < 0.5
                assert abs(o.depth - t["depth"]) < 1500.0

    def test_tables_and_options(self, dataset):
        picks = T.to_tables(dataset.catalog).picks.drop(columns=["event_id"])
        picks.loc[picks.index[:5], "resource_id"] = ""
        picks["time"] = [UTCDateTime(t.value / 1e9) for t in picks["time"]]
        proj = Projection.from_proj("tmerc", "WGS84", 40.0, -120.0)
        tables = po.associate(
            picks,
            dataset.inventory,
            (6000.0, 3500.0),
            projection=proj,
            depth_range=(0, 30000.0),
            time_before=30.0,
            tolerance=1.5,
            **STRICT,
        )
        assert isinstance(tables, T.EventTables)
        assert len(tables.events) == len(dataset.truth)
        ids = tables.picks["resource_id"]
        assert (ids != "").all() and ids.str.contains("octo").sum() == 5
        pyd = T.to_pydantic(
            po.associate(
                picks, dataset.inventory, (6000.0, 3500.0), depth_range=(0, 30000.0)
            )
        )
        assert len(pyd.events) == len(dataset.truth)

    def test_location_model(self, dataset):
        picks = _unassociated(dataset, 0)
        cat = po.associate(
            picks,
            dataset.inventory,
            (6000.0, 3500.0),
            location_model=dataset.model,
            depth_range=(0, 30000.0),
            **STRICT,
        )
        assert len(cat.events) == len(dataset.truth)

    def test_automatic_overlap_within_cutoffs(self):
        """Every corner of the volume is beyond the location cutoff; the
        overlap comes from points inside it."""
        model = po.TravelTimeModel.homogeneous(
            6000.0, 3500.0, 1.0, max_location_station_distance=20000.0
        )
        zero = np.zeros(1)
        lim = (-30000.0, 30000.0)
        overlap = po.core._time_before(model, zero, zero, zero, lim, lim, (0.0, 1e4))
        assert 10 / 3.5 < overlap <= 20 / 3.5

    def test_skips_and_warns(self, dataset):
        picks = _unassociated(dataset, 0)
        picks = picks.reset_index(drop=True)
        picks.loc[0, "phase_hint"] = "pP"
        picks.loc[1, "station"] = "NOPE"
        picks.loc[2, "time"] = pd.NaT
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cat = po.associate(
                picks, dataset.inventory, (6000.0, 3500.0), depth_range=(0, 30000.0)
            )
        kinds = {type(x.message) for x in w}
        assert {PickSkippedWarning, MissingStationWarning} <= kinds
        assert len(cat.events) == len(dataset.truth)

    def test_nothing_to_associate(self, dataset):
        picks = _unassociated(dataset, 0).iloc[:0]
        out = po.associate(picks, dataset.inventory, (6000.0, 3500.0))
        assert isinstance(out, T.EventTables) and len(out.events) == 0

    def test_errors(self, dataset):
        picks = _unassociated(dataset, 0)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            po.associate(picks, dataset.inventory, (6000.0, 3500.0), bogus=1)
        with pytest.raises(ValueError, match="missing columns"):
            po.associate(
                picks.drop(columns="channel"), dataset.inventory, (6000.0, 3500.0)
            )
        far = po.TravelTimeModel.table(
            po.TravelTimeTable.homogeneous(6000.0, 3500.0, 1000.0, 3, 3), 1.0
        )
        with pytest.raises(ValueError, match="time_before"):
            po.associate(picks, dataset.inventory, far, depth_range=(10000.0, 30000.0))

    def test_station_projection_antimeridian(self):
        p = po.station_projection([0.0, 2.0], [179.0, -179.0])
        assert p.longitude == pytest.approx(180.0) or p.longitude == pytest.approx(
            -180.0
        )
        assert p.latitude == pytest.approx(1.0)


# ------------------------------------------------------------------- compat


def _assoc(**kw):
    stations = grid_stations()
    return compat.OctoAssociator(
        velocity_model=compat.VelocityModel0D(VP, VS, 1.0),
        **(limits(stations) | PYOCTO_SMALL | kw),
    )


class TestOctoAssociator:
    def test_associate(self, case):
        stations, picks, truth = case
        events, assignments = _assoc().associate(picks, stations)
        assert len(events) == len(truth)
        assert "idx" not in assignments.columns
        assert list(assignments.columns) == [
            "event_idx",
            "pick_idx",
            "residual",
            "station",
            "phase",
            "time",
            "event",
        ]

    def test_pick_columns_as_pyoctos_merge(self, case):
        """Pick rows are gathered by pick_idx; with an idx column or a
        column named as an assignment column, PyOcto's merge (and its
        suffixes) is used; both give the merge's table."""
        stations, picks, _ = case
        picks = picks.iloc[::-1].reset_index(drop=True)
        _, plain = _assoc().associate(picks, stations)

        def merged(picks):
            rows = picks.assign(_row=np.arange(len(picks)))
            out = pd.merge(
                plain[["event_idx", "pick_idx", "residual"]],
                rows,
                left_on="pick_idx",
                right_on="_row",
                validate="m:1",
            )
            return out.drop(columns="_row")

        pd.testing.assert_frame_equal(plain, merged(picks))
        for extra in ("idx", "residual"):
            other = picks.assign(**{extra: np.arange(len(picks)) * 2.0})
            _, out = _assoc().associate(other, stations)
            expected = merged(other)
            if extra == "idx":
                expected = expected.drop(columns="idx")
            pd.testing.assert_frame_equal(out, expected)

    @staticmethod
    def _shared_pick():
        """One pick that two overlapping slices both make an event of."""
        stations = pd.DataFrame({"id": ["A"], "x": [0.0], "y": [0.0], "z": [0.0]})
        picks = pd.DataFrame({"station": ["A"], "phase": ["P"], "time": [0.0]})
        assoc = compat.OctoAssociator(
            velocity_model=compat.VelocityModel0D(VP, VS, 1.0),
            xlim=(0.0, 0.0),
            ylim=(0.0, 0.0),
            zlim=(0.0, 0.0),
            time_before=2.0,
            time_slicing=1.0,
            min_interevent_time=-1.0,
            n_picks=1,
            n_p_picks=1,
            n_s_picks=0,
            n_p_and_s_picks=0,
        )
        return assoc, picks, stations

    def test_shared_pick_without_duplicate_labels(self):
        """Two events of one pick, from picks that forbid duplicate index
        labels: PyOcto's merge gives both assignments."""
        assoc, picks, stations = self._shared_pick()
        _, plain = assoc.associate(picks, stations)
        assert plain["pick_idx"].tolist() == [0, 0]
        strict = picks.set_flags(allows_duplicate_labels=False)
        _, out = assoc.associate(strict, stations)
        expected = pd.merge(
            plain[["event_idx", "pick_idx", "residual"]],
            strict.assign(idx=np.arange(len(strict))),
            left_on="pick_idx",
            right_on="idx",
            validate="m:1",
        ).drop(columns="idx")
        pd.testing.assert_frame_equal(out, expected)

    def test_index_named_idx_raises_as_pyocto(self):
        """An index level named idx makes PyOcto's merge key ambiguous."""
        assoc, picks, stations = self._shared_pick()
        picks.index.name = "idx"
        with pytest.raises(ValueError, match="ambiguous"):
            assoc.associate(picks, stations)

    def test_shared_pick_in_associate_tables(self):
        """associate_tables gives a pick of two events twice, also from picks
        that forbid duplicate index labels."""
        assoc, picks, stations = self._shared_pick()
        settings = {
            k: getattr(assoc, k)
            for k in ("xlim", "ylim", "time_before", "time_slicing")
        }
        settings |= {"depth_range": assoc.zlim, "min_interevent_time": -1.0}
        settings |= {"min_picks": 1, "min_p_picks": 1}
        settings |= {"min_s_picks": 0, "min_p_and_s_picks": 0}
        strict = picks.set_flags(allows_duplicate_labels=False)
        stations = stations.rename(columns={"z": "depth"})
        _, out = po.associate_tables(strict, stations, (VP_M, VS_M), **settings)
        assert out["pick_idx"].tolist() == [0, 0]
        assert out["station"].tolist() == ["A", "A"]

    def test_needs_coordinates(self, case):
        stations, picks, _ = case
        with pytest.raises(ValueError, match="local coordinate"):
            _assoc().associate(picks, stations.drop(columns="x"))
        with pytest.raises(ValueError, match="unique"):
            _assoc().associate(picks, pd.concat([stations, stations]))

    def test_limit_errors_name_the_callers_limits(self, case):
        """The same check names PyOcto's zlim in compat (depth_range in the
        native API: `TestArraysAndFrames::test_errors_state_si_units`)."""
        stations, picks, _ = case
        with pytest.raises(ValueError, match=r"^zlim: must be finite with the lower"):
            _assoc(zlim=(40.0, 0.0)).associate(picks, stations)

    def test_second_pass(self, case):
        """Even events lack 12 of their 50 picks: the first pass, asking for
        45, finds the odd ones, the second the rest, the third nothing."""
        stations, picks, truth = case
        lost = (picks["event"] % 2 == 0) & picks["station"].isin(stations["id"][:6])
        picks = picks[~lost].reset_index(drop=True)
        strict = {"n_picks": 45, "n_p_picks": 20, "n_s_picks": 20}
        first, _ = _assoc(**strict).associate(picks, stations)
        assert len(first) == len(truth) // 2
        two_pass = _assoc(
            **strict,
            second_pass_overwrites={
                "iterations": 3,
                "n_picks": 8,
                "n_p_picks": 4,
                "n_s_picks": 4,
                "n_threads": 1,
            },
        )
        with pytest.warns(CompatWarning, match="after 2 second pass"):
            events, assignments = two_pass.associate(picks, stations)
        assert len(events) == len(truth)
        assert events["time"].is_monotonic_increasing
        assert sorted(events["idx"]) == list(range(len(truth)))
        np.testing.assert_array_equal(
            assignments["time"], picks["time"].to_numpy()[assignments["pick_idx"]]
        )
        limits_too = _assoc(
            **strict,
            second_pass_overwrites={"time_before": 50.0, "xlim": (-20.0, 100.0)}
            | PYOCTO_SMALL,
        )
        assert len(limits_too.associate(picks, stations)[0]) == len(truth)
        with pytest.raises(KeyError, match="overwrite"):
            _assoc(second_pass_overwrites={"bogus": 1}).associate(picks, stations)

    def test_pick_count_warnings(self):
        with pytest.warns(CompatWarning) as w:
            _assoc(n_picks=2, n_p_picks=2, n_s_picks=2, n_p_and_s_picks=3)
        assert len(w) == 4

    def test_crs_helpers(self, case):
        stations = pd.DataFrame(
            {
                "id": ["A", "B"],
                "latitude": [-21.0, -20.0],
                "longitude": [-69.0, -68.0],
                "elevation": [1000.0, 0.0],
            }
        )
        across = compat.OctoAssociator.from_area(
            (-1, 1), (179, -179), (0, 30), None, 60
        )
        np.testing.assert_allclose(across.xlim, (-111.3, 111.3), atol=0.5)
        assoc = compat.OctoAssociator.from_area(
            (-22.0, -20.0),
            (-70.0, -68.0),
            (0, 50),
            compat.VelocityModel0D(6, 3.5, 1),
            60,
        )
        assert assoc.xlim[0] < 0 < assoc.xlim[1]
        before = stations.copy()
        st = assoc.transform_stations(stations)
        pd.testing.assert_frame_equal(stations, before)  # a new table
        assert st["z"].tolist() == [-1.0, 0.0]
        ev0 = pd.DataFrame({"x": st["x"], "y": st["y"], "z": [5.0, 6.0]})
        ev = assoc.transform_events(ev0)
        assert list(ev0.columns) == ["x", "y", "z"]
        np.testing.assert_allclose(ev["latitude"], stations["latitude"], atol=1e-9)
        np.testing.assert_allclose(ev["longitude"], stations["longitude"], atol=1e-9)
        empty = ev.iloc[:0]
        assert assoc.transform_events(empty).empty
        assert assoc.transform_events(empty) is not empty
        bare = _assoc()
        with pytest.raises(ValueError, match="CRS is not set"):
            bare.transform_stations(stations)
        with pytest.raises(ValueError, match="CRS is not set"):
            bare.transform_events(ev)
        with pytest.warns(CompatWarning):
            compat.OctoAssociator.get_crs(
                pd.DataFrame({"latitude": [0.0, 30.0], "longitude": [170.0, -150.0]})
            )

    @pytest.mark.parametrize(
        "crs, x0",
        [
            ("+proj=tmerc +lat_0=-21 +lon_0=-69 +units=km", 0.0),
            ("+proj=utm +zone=19 +south +ellps=GRS80 +units=m", 500.0),
            ("EPSG:32719", 500.0),
            (
                {
                    "proj": "tmerc",
                    "lat_0": -21,
                    "lon_0": -69,
                    "x_0": 1000,
                    "units": "m",
                },
                1.0,
            ),
            (Projection.from_proj("tmerc", "WGS84", -21.0, -69.0), 0.0),
            (
                "tmerc proj:WGS84 lat0=-21 lon0=-69 rotation=0 scale=1 false_easting=0",
                0.0,
            ),
        ],
    )
    def test_crs_forms(self, crs, x0):
        local = compat.as_crs(crs)
        x, _ = local.to_xy(-21.0, -69.0)
        assert float(x) == pytest.approx(x0, abs=1e-6)
        assert compat.as_crs(local) is local
        assert local == compat.as_crs(crs)
        assert "LocalCRS" in repr(local)

    class _FakeCRS:
        def to_dict(self):
            return {"proj": "utm", "zone": 19, "south": None, "ellps": "GRS80"}

    def test_crs_objects_and_errors(self):
        assert compat.as_crs(self._FakeCRS()).y0 == 10000.0
        assert compat.as_crs(None) is None
        with pytest.raises(TypeError):
            compat.as_crs(3)
        with pytest.raises(ValueError, match="units"):
            compat.as_crs("+proj=tmerc +units=ft")
        with pytest.raises(ValueError, match="zone"):
            compat.as_crs({"proj": "utm", "zone": 61})
        with pytest.raises(ValueError, match="transverse Mercator"):
            compat.as_crs("+proj=lcc")

    def test_inventory_to_df(self, dataset):
        assoc = _assoc(crs="+proj=tmerc +lat_0=40 +lon_0=-120 +units=km")
        df = assoc.inventory_to_df(dataset.inventory)
        assert set(df.columns) >= {"id", "x", "y", "z"}
        assert df["id"].iloc[0] == "XX.S000."
        assert len(df) == 16
        # as PyOcto 0.2.2, which projects through transform_stations
        with pytest.raises(ValueError, match="CRS is not set"):
            _assoc().inventory_to_df(dataset.inventory)

    def test_inventory_to_df_of_both_kinds(self):
        """The same rows of seis's inventory and of ObsPy's, of a station
        without channels, too."""

        def channel(code, location):
            return Channel(code, location, 40.0, -120.0, 10.0, 0.0)

        channels = [channel("HHZ", "00"), channel("HHZ", "10"), channel("HHN", "00")]
        stations = [
            Station("BBB", 40.0, -120.0, 10.0, channels=channels),
            Station("AAA", 40.1, -120.1, 20.0),
            Station("BBB", 40.2, -120.2, 30.0, channels=[channel("BHZ", "")]),
        ]
        theirs = Inventory([Network("XX", stations=stations)], source="")
        assoc = _assoc(crs="+proj=tmerc +lat_0=40 +lon_0=-120 +units=km")
        df = assoc.inventory_to_df(theirs)
        ids = ["XX.BBB.00", "XX.BBB.10", "XX.BBB.", "XX.AAA.", "XX.BBB."]
        assert df["id"].tolist() == ids
        ours = seis.Inventory.from_obspy(theirs)
        pd.testing.assert_frame_equal(assoc.inventory_to_df(ours), df)
        part = assoc.inventory_to_df(ours.select(channel="BHZ"))
        assert part["id"].tolist() == ["XX.AAA.", "XX.BBB."]  # (AAA had none)

    @pytest.mark.parametrize("form", ["model", "file", "pair"])
    def test_models_are_pyoctos(self, case, form, tmp_path):
        """seis's own models (in m) are refused: the associator is PyOcto's,
        in km, and takes PyOcto's model classes only (finding 23)."""
        stations, picks, _ = case
        model = layered_model(depth=[0.0], vp=[VP_M], vs=[VS_M])
        if form == "file":
            model.to_csv(tmp_path / "model.csv", index=False)
            model = tmp_path / "model.csv"
        elif form == "pair":
            model = (VP, VS)
        config = limits(stations) | PYOCTO_SMALL
        with pytest.raises(TypeError, match="PyOcto's model classes"):
            compat.OctoAssociator(velocity_model=model, **config).associate(
                picks, stations
            )
        location = compat.OctoAssociator(
            velocity_model=compat.VelocityModel0D(VP, VS, 1.0),
            velocity_model_location=model,
            **config,
        )
        with pytest.raises(TypeError, match=r"seis\.associate\.octo\.associate"):
            location.associate(picks, stations)

    def test_empty_inputs(self, case):
        """No stations and no picks give empty frames, as PyOcto."""
        stations, picks, _ = case
        events, assignments = _assoc().associate(picks.iloc[:0], stations.iloc[:0])
        assert len(events) == 0 and len(assignments) == 0

    def test_second_pass_without_iterations_is_unused(self, case):
        """With 0 iterations the overwrites are not read (as PyOcto): they
        need no valid names."""
        stations, picks, truth = case
        model = compat.VelocityModel0D(VP, VS, 1.0)
        unused = {"iterations": 0, "zlim": (-3.0, 4.0), "bogus": 1}
        events, _ = compat.OctoAssociator(
            velocity_model=model,
            second_pass_overwrites=unused,
            **(limits(stations) | PYOCTO_SMALL),
        ).associate(picks, stations)
        assert len(events) == len(truth)

    def test_search_above_the_table(self, case, tmp_path):
        """PyOcto's own table searches above its top as PyOcto does (no
        travel times there), unlike the native layers."""
        stations, picks, _ = case
        frame = pd.DataFrame({"depth": [0.0], "vp": [VP], "vs": [VS]})
        compat.VelocityModel1D.create_model(frame, 1.0, 200.0, 60.0, tmp_path / "t")
        config = limits(stations, zlim=(-2.0, 40.0)) | PYOCTO_SMALL
        events, _ = compat.OctoAssociator(
            velocity_model=compat.VelocityModel1D(tmp_path / "t", 1.0), **config
        ).associate(picks, stations)
        assert len(events) > 0 and np.all(events["z"] >= 0)

    def test_associate_gamma(self, case):
        stations, picks, truth = case
        g_st = stations.rename(columns={"x": "x(km)", "y": "y(km)", "z": "z(km)"})
        g_st["z(km)"] = -g_st["z(km)"]
        g_pk = picks.rename(
            columns={"time": "timestamp", "phase": "type", "station": "id"}
        )
        g_pk["timestamp"] = pd.to_datetime(g_pk["timestamp"], unit="s", utc=True)
        g_pk["type"] = g_pk["type"].str.lower()
        events, _ = _assoc().associate_gamma(g_pk, g_st)
        assert len(events) == len(truth)

    def test_associate_seisbench(self, case):
        stations, picks, truth = case

        class Pick:
            def __init__(self, row):
                self.trace_id = row.station
                self.peak_time = UTCDateTime(row.time)
                self.peak_value = 0.9
                self.phase = row.phase

        events, a = _assoc().associate_seisbench(
            [Pick(r) for r in picks.itertuples()], stations
        )
        assert len(events) == len(truth)
        assert "probability" in a.columns

    def test_associate_real(self, case, tmp_path):
        stations, picks, truth = case
        assoc = _assoc(crs="+proj=tmerc +lat_0=0 +lon_0=0 +units=km")
        lat, lon = assoc.crs.to_latlon(stations["x"], stations["y"])
        rows = [
            f"{lo} {la} XX {sid.split('.')[1]} HHZ 0.0"
            for la, lo, sid in zip(lat, lon, stations["id"], strict=True)
        ]
        (tmp_path / "stations.dat").write_text("\n".join(rows) + "\n")
        pick_dir = tmp_path / "picks"
        pick_dir.mkdir()
        (pick_dir / "README").write_text("not a pick file")
        (pick_dir / "a.b.txt").write_text("")
        for (sid, phase), group in picks.groupby(["station", "phase"]):
            sta = sid.split(".")[1]
            lines = [f"{t} 0.9 1.0" for t in group["time"]]
            (pick_dir / f"XX.{sta}.{phase}.txt").write_text("\n".join(lines) + "\n")
        events, _ = assoc.associate_real(pick_dir, tmp_path / "stations.dat")
        assert len(events) == len(truth)
        empty = tmp_path / "empty"
        empty.mkdir()
        with pytest.raises(ValueError, match="REAL"):
            assoc.associate_real(empty, tmp_path / "stations.dat")

    def test_to_nonlinloc(self, case, tmp_path):
        stations, picks, _ = case
        _, assignments = _assoc().associate(picks, stations)
        assignments = assignments[assignments["event_idx"] < 2]
        path = tmp_path / "obs"
        compat.OctoAssociator.to_nonlinloc(assignments, path)
        text = path.read_text().splitlines()
        assert text[0] == "PUBLIC_ID E00000000"
        assert "GAU  5.00e-02" in text[1]
        dated = assignments.assign(
            time=[UTCDateTime(t).datetime for t in assignments["time"]]
        )
        compat.OctoAssociator.to_nonlinloc(dated, tmp_path / "obs2")
        assert (tmp_path / "obs2").read_text() == path.read_text()


def test_negative_counts_are_value_errors():
    """Unsigned settings refuse negative values with a ValueError (not an
    OverflowError), before the picks are read."""
    with pytest.raises(ValueError, match="min_picks: must not be negative"):
        po.associate(pd.DataFrame(), None, (VP_M, VS_M), min_picks=-1)


def test_event_ids_come_from_the_picks():
    """The same picks give the same event ids on every run, whatever the
    picks' own ids."""
    ex = load()
    picks = T.to_tables(ex.catalog).picks.drop(columns="event_id")
    out = po.associate(picks, ex.inventory, ex.model)
    first = out.events["event_id"]
    assert len(first) == 12
    assert first.str.fullmatch(r"smi:local/seis/octo/event/[0-9a-f]{16}").all()
    # Each id is the digest of the event's own picks (its random stream).
    streams = T.stream_ids(out)
    digests = [int(x).to_bytes(8, "little", signed=True).hex() for x in streams]
    assert [e.rsplit("/", 1)[1] for e in first] == digests
    renamed = picks.assign(resource_id=[f"smi:x/{i}" for i in range(len(picks))])
    again = po.associate(renamed, ex.inventory, ex.model).events["event_id"]
    assert again.tolist() == first.tolist()
    # Moving one pick by 1 ms renames its event only.
    pick_id = out.picks["resource_id"].iloc[0]
    row = picks.index[picks["resource_id"] == pick_id][0]
    moved = picks.copy()
    moved.loc[row, "time"] += np.timedelta64(1, "ms")
    shifted = po.associate(moved, ex.inventory, ex.model).events["event_id"]
    changed = set(shifted) ^ set(first)
    assert out.picks["event_id"].iloc[0] in changed and len(changed) == 2
