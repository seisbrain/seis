"""PyOcto's interface (:mod:`seis.associate.octo.compat`), in its km."""

from __future__ import annotations

import struct

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core.inventory import Channel, Inventory, Network, Station
from octo_helpers import (
    PYOCTO_SMALL,
    VP,
    VP_M,
    VS,
    VS_M,
    grid_stations,
    limits,
    synthetic_picks,
)
from shared import make_synthetic

import seis
from seis import LayeredModel
from seis.associate.octo import compat
from seis.associate.octo import models as po
from seis.core.proj import Projection
from seis.warnings import QualityWarning


@pytest.fixture(scope="module")
def case():
    stations = grid_stations()
    picks, truth = synthetic_picks(stations)
    return stations, picks, truth


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic(n_events=6, n_stations=16, pick_noise=0.02)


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
        # PyOcto's extent is not served (finding 25 is native only)
        compat.VelocityModel1D.create_model(model, 1.0, 10.5, 10.5, path)
        short = po.TravelTimeTable.read(path)
        assert short.nx == 11
        assert np.isnan(short.interpolate(np.array([10000.0]), np.zeros(1), "P")).all()

    def test_create_model_takes_pyoctos_frames_only(self, tmp_path):
        """A seis model (m) is no PyOcto model (km): of a table its velocities tell."""
        layered = LayeredModel(depth_min=[0.0], vp=[6000.0], vs=[3500.0])
        metres = layered.to_frame().rename(columns={"depth_min": "depth"})
        stations = pd.DataFrame({"id": ["A"], "elevation": [0.0]})
        for model, error in (
            (metres, ValueError),
            (layered, TypeError),
            ("model.csv", TypeError),
        ):
            with pytest.raises(error, match=r"octo\.associate"):
                compat.VelocityModel1D.create_model(
                    model, 1.0, 50.0, 30.0, tmp_path / "m"
                )
            with pytest.raises(error, match=r"octo\.associate"):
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

    def test_a_model_of_pyocto_is_checked(self, tmp_path):
        """compat reads the rows as points, which may repeat a depth."""
        good = pd.DataFrame({"depth": [0.0, 10.0], "vp": [5.0, 7.0], "vs": [3.0, 4.0]})
        create = compat.VelocityModel1D.create_model
        with pytest.raises(ValueError, match=r"missing columns \['vs'\]"):
            create(good.drop(columns="vs"), 1.0, 20.0, 15.0, tmp_path / "t")
        for bad in (good[::-1], good[:0]):
            with pytest.raises(ValueError, match="must be given and not decrease"):
                create(bad, 1.0, 20.0, 15.0, tmp_path / "t")

    def test_profile_nodes_are_pyoctos(self):
        """create_model's node sampling, quirks included: node 2 (2 km)
        takes the next interval's first velocity, the last fills below."""
        nodes = compat._node_velocities(
            np.array([0.0, 2.5, 5.0]), np.array([5.0, 6.0, 6.0]), 1.0, 7, 6.0
        )
        np.testing.assert_array_equal(nodes, [5.0, 5.5, 6.0, 6.0, 6.0, 6.0, 6.0])
        # a deeper first row fills above; a step has no slope; clipped
        # profiles end at depth_max's velocity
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


def _assoc(**kw):
    stations = grid_stations()
    return compat.OctoAssociator(
        **{"velocity_model": compat.VelocityModel0D(VP, VS, 1.0)}
        | limits(stations)
        | PYOCTO_SMALL
        | kw,
    )


class TestOctoAssociator:
    @pytest.mark.parametrize("kind", ["0d", "1d", "stations"])
    def test_cutoffs_are_km(self, case, tmp_path, kind):
        """1000 km leave out no station of a network 80 km wide, 1 km all."""
        stations, picks, truth = case
        frame = pd.DataFrame({"depth": [0.0], "vp": [VP], "vs": [VS]})
        table = compat.VelocityModel1D, compat.StationSpecificVelocityModel1D
        if kind == "1d":
            table[0].create_model(frame, 1.0, 150.0, 45.0, tmp_path / "m")
        elif kind == "stations":
            places = stations.assign(elevation=0.0)
            table[1].create_model(frame, 1.0, 150.0, 45.0, 1.0, places, tmp_path / "m")
        for cutoff, found in ((None, len(truth)), (1000.0, len(truth)), (1.0, 0)):
            if kind == "0d":
                model = compat.VelocityModel0D(VP, VS, 1.0, cutoff)
            else:
                model = table[kind == "stations"](tmp_path / "m", 1.0, cutoff)
            events, _ = _assoc(velocity_model=model).associate(picks, stations)
            assert len(events) == found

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

    def test_needs_coordinates(self, case):
        stations, picks, _ = case
        with pytest.raises(ValueError, match="local coordinate"):
            _assoc().associate(picks, stations.drop(columns="x"))
        with pytest.raises(ValueError, match="unique"):
            _assoc().associate(picks, pd.concat([stations, stations]))

    def test_limit_errors_name_the_callers_limits(self, case):
        """The same check names PyOcto's zlim here, depth_min and depth_max in
        `seis.associate.octo.associate()`."""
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
        with pytest.warns(QualityWarning, match="after 2 second pass"):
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
        with pytest.warns(QualityWarning) as w:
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
        with pytest.warns(QualityWarning):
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
        model = LayeredModel(depth_min=[0.0], vp=[VP_M], vs=[VS_M])
        if form == "file":
            model.to_frame().to_csv(tmp_path / "model.csv", index=False)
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
