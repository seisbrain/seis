"""The Python API of :mod:`aseis.pyocto` against synthetic truth."""

from __future__ import annotations

import struct
import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import Catalog, UTCDateTime
from pyocto_helpers import SMALL, VP, VS, grid_stations, limits, match, synthetic_picks

import aseis.pyocto as po
from aseis.core import tables as T
from aseis.core import velocity
from aseis.core.proj import Projection
from aseis.core.velocity import layered_model
from aseis.pyocto import compat
from aseis.pyocto.models import _adjust_depth_velocity, _node_velocities, table_of
from aseis.testing import make_synthetic_dataset


@pytest.fixture(scope="module")
def case():
    stations = grid_stations()
    picks, truth = synthetic_picks(stations)
    return stations, picks, truth


# ------------------------------------------------------------------ models


class TestTables:
    def test_layered_model_half_space(self):
        model = layered_model(depth=[0.0], vp=[6.0], vs=[3.5])
        t = po.travel_time_table(model, delta=1.0, xdist=60.0, zdist=30.0)
        x = np.arange(61)[:, None]
        z = np.arange(31)[None, :]
        np.testing.assert_allclose(t.p_times, np.hypot(x, z) / 6.0, atol=1e-3)

    @pytest.mark.parametrize("solver", ["plfd", "fmm"])
    def test_two_layers_head_wave(self, solver):
        """Surface-to-surface times of a layer over a half-space: the
        direct wave, then the head wave beyond the crossover distance."""
        h, v1, v2 = 10.0, 5.0, 8.0
        model = layered_model(depth=[0.0, h], vp=[v1, v2], vs=[3.0, 4.6])
        t = po.travel_time_table(
            model, delta=0.5, xdist=150.0, zdist=20.0, solver=solver
        )
        x = np.arange(t.nx) * 0.5
        head = x / v2 + 2 * h * np.sqrt(1 / v1**2 - 1 / v2**2)
        analytic = np.minimum(x / v1, head)
        # first-order accurate near the interface: within 0.5% beyond 20 km
        far = x > 20
        np.testing.assert_allclose(t.p_times[far, 0], analytic[far], rtol=5e-3)

    def test_dataframe_profile(self):
        df = pd.DataFrame({"depth": [0.0, 10.0], "vp": [5.0, 7.0], "vs": [3.0, 4.0]})
        t = table_of(df, 1.0, 20.0, 15.0)
        assert (t.nx, t.nz) == (21, 16)
        # a 1 km step down from the surface at 5.1 km/s (harmonic mean)
        assert t.p_times[0, 1] == pytest.approx(1 / (2 / (1 / 5.0 + 1 / 5.2)), rel=1e-4)
        # constant below the last row
        layered = table_of(
            pd.DataFrame({"depth": [0.0], "vp": [6.0], "vs": [3.5]}), 1.0, 5.0, 5.0
        )
        assert layered.p_times[0, 5] == pytest.approx(5 / 6.0, rel=1e-4)

    @pytest.mark.parametrize(
        "model, err",
        [
            (pd.DataFrame({"depth": [0.0], "vp": [6.0]}), ValueError),
            (pd.DataFrame({"depth": [], "vp": [], "vs": []}), ValueError),
            (
                pd.DataFrame({"depth": [5.0, 0.0], "vp": [6.0, 6.0], "vs": [3.0, 3.0]}),
                ValueError,
            ),
            ("not a model", TypeError),
        ],
    )
    def test_bad_profiles(self, model, err):
        with pytest.raises(err):
            table_of(model, 1.0, 5.0, 5.0)

    def test_bad_extent(self):
        with pytest.raises(ValueError, match="delta"):
            table_of(pd.DataFrame({"depth": [0.0], "vp": [6.0], "vs": [3.5]}), 0, 5, 5)

    def test_profile_nodes_are_pyoctos(self):
        """create_model's node sampling, quirks included: node 2 (2 km)
        takes the next interval's first velocity, the last fills below."""
        nodes = _node_velocities(
            np.array([0.0, 2.5, 5.0]), np.array([5.0, 6.0, 6.0]), 1.0, 7, 6.0
        )
        np.testing.assert_array_equal(nodes, [5.0, 5.5, 6.0, 6.0, 6.0, 6.0, 6.0])
        # a deeper first row fills above; a step has no slope; clipped
        # profiles end at zdist's velocity
        nodes = _node_velocities(
            np.array([2.0, 4.0, 4.0, 20.0]), np.array([5.0, 6.0, 7.0, 9.0]), 1.0, 7, 6.0
        )
        np.testing.assert_allclose(nodes, [5.0, 5.0, 5.0, 5.5, 7.0, 7.125, 7.25])
        assert (
            _node_velocities(np.array([3.0]), np.array([4.0]), 1.0, 3, 2.0).tolist()
            == [4.0] * 3
        )

    def test_adjust_depth_velocity_is_pyoctos(self):
        assert _adjust_depth_velocity(-10.0, 10.0, 4.0, 6.0, 2.0, 3.0, 5.0) == (
            0.0,
            5.0,
            5.0,
            5.5,
            2.5,
            2.75,
        )
        assert po.VelocityModel1D._adjust_depth_velocity is _adjust_depth_velocity


class TestModelClasses:
    def test_0d(self):
        m = po.VelocityModel0D(6.0, 3.5, 1.0, 100.0).to_model()
        assert m.kind == "homogeneous"

    @pytest.mark.parametrize("velocity", ["frame", "layers"])
    def test_1d_create_and_read(self, tmp_path, velocity):
        model = (
            pd.DataFrame({"depth": [0.0, 20.0], "vp": [6.0, 7.0], "vs": [3.5, 4.0]})
            if velocity == "frame"
            else layered_model(depth=[0.0, 20.0], vp=[6.0, 7.0], vs=[3.5, 4.0])
        )
        path = tmp_path / "m"
        po.VelocityModel1D.create_model(model, 1.0, 50.0, 30.0, path, solver="fmm")
        m = po.VelocityModel1D(path, 1.0, 40.0, surface_p_velocity=5.0)
        assert m.table().nx == 51
        assert m.to_model().kind == "table"
        assert po.VelocityModel1D(m.table(), 1.0).to_model().kind == "table"

    def test_station_specific(self, tmp_path):
        stations = pd.DataFrame({"id": ["A", "B"], "elevation": [0.0, 1500.0]})
        df = pd.DataFrame({"depth": [0.0, 20.0], "vp": [6.0, 7.0], "vs": [3.5, 4.0]})
        po.StationSpecificVelocityModel1D.create_model(
            df, 1.0, 40.0, 20.0, 2.0, stations, tmp_path
        )
        assert struct.unpack("<i", (tmp_path / "n_padding").read_bytes()) == (2,)
        a = po.TravelTimeTable.read(tmp_path / "A.pyocto")
        b = po.TravelTimeTable.read(tmp_path / "B.pyocto")
        assert (a.nx, a.nz) == (41, 23)
        # the higher station sees slower rock below it
        assert b.p_times[10, 2] > a.p_times[10, 2]
        m = po.StationSpecificVelocityModel1D(tmp_path, 1.0, 50.0)
        assert m.to_model(["B", "A"]).kind == "station_tables"
        with pytest.raises(ValueError, match="station ids"):
            m.to_model()
        with pytest.raises(ValueError, match="'C'"):
            m.to_model(["C"])

    def test_station_specific_bad_directories(self, tmp_path):
        m = po.StationSpecificVelocityModel1D(tmp_path / "nope", 1.0)
        with pytest.raises(ValueError, match="directory"):
            m.to_model(["A"])
        m = po.StationSpecificVelocityModel1D(tmp_path, 1.0)
        with pytest.raises(ValueError, match="n_padding"):
            m.to_model(["A"])
        (tmp_path / "n_padding").write_bytes(b"\x01")
        with pytest.raises(ValueError, match="4-byte"):
            m.to_model(["A"])
        (tmp_path / "n_padding").write_bytes(struct.pack("<i", -1))
        with pytest.raises(ValueError, match="negative"):
            m.to_model(["A"])


class TestResolveModel:
    def test_forms(self, tmp_path):
        table = po.TravelTimeTable.homogeneous(6.0, 3.5, 1.0, 10, 10)
        table.write(tmp_path / "t")
        layered = layered_model(depth=[0.0], vp=[6.0], vs=[3.5])
        frame = pd.DataFrame({"depth": [0.0], "vp": [6.0], "vs": [3.5]})
        model = po.TravelTimeModel.homogeneous(6.0, 3.5, 1.0)
        assert po.resolve_model(model) is model
        assert po.resolve_model((6.0, 3.5)).kind == "homogeneous"
        assert po.resolve_model(table, association_cutoff_distance=5.0).kind == "table"
        assert po.resolve_model(tmp_path / "t").kind == "table"
        assert po.resolve_model(str(tmp_path / "t")).kind == "table"
        kw = dict(xdist=20.0, zdist=10.0)
        assert po.resolve_model(layered, **kw).kind == "table"
        # an attr is no PyOcto model method
        tagged = layered.assign_attrs(to_model="v1")
        assert po.resolve_model(tagged, **kw).kind == "table"
        assert po.resolve_model(frame, **kw).kind == "table"
        assert po.resolve_model(po.VelocityModel0D(6, 3.5, 1)).kind == "homogeneous"

    def test_station_table_directory(self, tmp_path):
        stations = pd.DataFrame({"id": ["A"], "elevation": [0.0]})
        df = pd.DataFrame({"depth": [0.0], "vp": [6.0], "vs": [3.5]})
        po.StationSpecificVelocityModel1D.create_model(
            df, 1.0, 10.0, 10.0, 1.0, stations, tmp_path
        )
        assert po.resolve_model(tmp_path, ["A"]).kind == "station_tables"

    def test_errors(self):
        with pytest.raises(ValueError, match="xdist"):
            po.resolve_model(layered_model(depth=[0.0], vp=[6.0], vs=[3.5]))
        with pytest.raises(TypeError, match="model must be"):
            po.resolve_model(3.0)
        grid = velocity.layered_to_grid(
            layered_model(depth=[0.0], vp=[6.0], vs=[3.5]),
            [0.0, 1.0],
            [0.0, 1.0],
            [0.0, 1.0],
            "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0",
        )
        with pytest.raises(ValueError, match="PyOcto supports 1D velocity models"):
            po.resolve_model(grid, xdist=20.0, zdist=10.0)
        with pytest.raises(ValueError, match="PyOcto supports 1D velocity models"):
            po.travel_time_table(grid, xdist=20.0, zdist=10.0)


# ------------------------------------------------------------ arrays / df


class TestArraysAndFrames:
    def test_associate_tables_with_a_layered_model(self, case):
        stations, picks, truth = case
        layered = layered_model(depth=[0.0], vp=[VP], vs=[VS])
        events, _ = po.associate_tables(
            picks,
            stations,
            layered,
            location_model=layered,
            tolerance=1.0,
            **limits(stations),
            **SMALL,
        )
        assert (match(events, truth) >= 0).all() and len(events) == len(truth)

    def test_table_extent(self):
        """From every station to the farthest corner, plus the margin."""
        xdist, zdist = po.core.table_extent(
            [0.0, 5.0], [0.0, 0.0], (100.0, 110.0), (100.0, 110.0), (0.0, 30.0), 5.0
        )
        assert xdist == pytest.approx(np.hypot(110.0, 110.0) + 5.0)
        assert zdist == 35.0

    def test_associate_tables(self, case):
        stations, picks, truth = case
        events, assignments = po.associate_tables(
            picks, stations, (VP, VS), tolerance=1.0, **limits(stations), **SMALL
        )
        assert list(events.columns) == ["idx", "time", "x", "y", "z", "picks"]
        assert len(events) == len(truth)
        assert (match(events, truth) >= 0).all()
        assert list(assignments.columns[:3]) == ["event_idx", "pick_idx", "residual"]
        assert {"station", "phase", "time", "event"} <= set(assignments.columns)
        np.testing.assert_array_equal(
            assignments["time"], picks["time"].to_numpy()[assignments["pick_idx"]]
        )
        (ev, asg), arrays = po.associate_tables(
            picks,
            stations,
            (VP, VS),
            tolerance=1.0,
            return_arrays=True,
            **limits(stations),
            **SMALL,
        )
        pd.testing.assert_frame_equal(ev, events)
        pd.testing.assert_frame_equal(asg, assignments)
        np.testing.assert_array_equal(arrays["assignment_pick"], asg["pick_idx"])

    def test_unknown_stations_and_phases_warn(self, case):
        stations, picks, _ = case
        picks = picks.copy()
        picks.loc[0, "station"] = "XX.NOPE."
        picks.loc[1, "phase"] = "X"
        with (
            pytest.warns(po.MissingStationWarning, match="NOPE"),
            pytest.warns(po.PickSkippedWarning, match="X"),
        ):
            _, a = po.associate_tables(
                picks, stations, (VP, VS), **limits(stations), **SMALL
            )
        assert not {0, 1} & set(a["pick_idx"])

    def test_residual_columns(self, case):
        stations, picks, _ = case
        stations = stations.assign(p_residual=np.nan, s_residual=0.0)
        events, _ = po.associate_tables(
            picks, stations, (VP, VS), **limits(stations), **SMALL
        )
        assert len(events)

    def test_errors(self, case):
        stations, picks, _ = case
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            po.associate_tables(picks, stations, (VP, VS), **limits(stations), bogus=1)
        with pytest.raises(ValueError, match="unique"):
            po.associate_tables(
                picks, pd.concat([stations, stations]), (VP, VS), **limits(stations)
            )
        with pytest.raises(ValueError, match="missing columns"):
            po.associate_tables(
                picks, stations.drop(columns="x"), (VP, VS), **limits(stations)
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
                model=po.TravelTimeModel.homogeneous(6.0, 3.5, 1.0),
                xlim=(0, 1),
                ylim=(0, 1),
                zlim=(0, 1),
                time_before=1.0,
            )

    def test_associate_arrays_addresses(self, case):
        stations, picks, _ = case
        ids = {s: i for i, s in enumerate(stations["id"])}
        args = [
            stations["x"].to_numpy(),
            stations["y"].to_numpy(),
            stations["z"].to_numpy(),
            picks["time"].to_numpy(),
            picks["station"].map(ids).to_numpy(np.int64),
            (picks["phase"] == "S").to_numpy(np.int64),
        ]
        out = po.associate_arrays(
            *args,
            model=po.TravelTimeModel.homogeneous(VP, VS, 1.0),
            **limits(stations),
            **SMALL,
            _debug_input_addresses=True,
        )
        names = ["station_x", "station_y", "station_z", "pick_time", "pick_station"]
        for name, arr in zip(names, args, strict=False):
            assert out["_input_addresses"][name] == arr.ctypes.data


# ------------------------------------------------------------------ catalog


@pytest.fixture(scope="module")
def dataset():
    return make_synthetic_dataset(n_events=6, n_stations=16, pick_noise=0.02)


def _unassociated(ds, n_false: int = 30, seed: int = 0) -> pd.DataFrame:
    picks = T.to_tables(ds.catalog).picks.drop(columns="event_id")
    rng = np.random.default_rng(seed)
    false = picks.sample(n_false, random_state=seed).copy()
    false["time"] += pd.to_timedelta(rng.uniform(-3000, 3000, n_false), unit="s")
    false["resource_id"] = [f"smi:local/false/{i}" for i in range(n_false)]
    return pd.concat([picks, false], ignore_index=True).sample(frac=1, random_state=1)


STRICT = {"n_p_picks": 4, "n_s_picks": 4, "n_p_and_s_picks": 4}


class TestCatalog:
    def test_recovers_events(self, dataset):
        picks = _unassociated(dataset)
        cat = po.associate(
            picks, dataset.inventory, dataset.model, zlim=(0, 30), **STRICT
        )
        assert isinstance(cat, Catalog)
        assert len(cat) == len(dataset.truth)
        true_ids = set(T.to_tables(dataset.catalog).picks["resource_id"])
        for event in cat:
            origin = event.preferred_origin()
            assert origin.method_id.id.endswith("pyocto")
            assert len(origin.arrivals) == len(event.picks) == 32
            assert {p.resource_id.id for p in event.picks} <= true_ids
            truth = dataset.truth.iloc[
                np.argmin(np.abs([origin.time - t for t in dataset.truth["time"]]))
            ]
            assert abs(origin.time - truth["time"]) < 0.3
            assert abs(origin.latitude - truth["latitude"]) * 111 < 1.5
            assert abs(origin.depth / 1000 - truth["depth_km"]) < 3
            arr = origin.arrivals[0]
            assert abs(arr.time_residual) < 0.5 and 0 <= arr.azimuth < 360
            assert 0 < arr.distance < 1

    def test_feeds_the_locators(self, dataset):
        import aseis.hypoinverse as hi
        import aseis.nonlinloc as nll

        picks = _unassociated(dataset)
        cat = po.associate(
            picks, dataset.inventory, dataset.model, zlim=(0, 30), **STRICT
        )
        for located in (
            hi.locate(cat, dataset.inventory, dataset.model),
            nll.locate(cat, dataset.inventory, dataset.model),
        ):
            assert len(located) == len(dataset.truth)
            for event in located:
                o = event.preferred_origin()
                t = dataset.truth.iloc[
                    np.argmin(np.abs([o.time - x for x in dataset.truth["time"]]))
                ]
                assert abs(o.time - t["time"]) < 0.1
                assert abs(o.latitude - t["latitude"]) * 111 < 0.5
                assert abs(o.depth / 1000 - t["depth_km"]) < 1.5

    def test_outputs_and_options(self, dataset):
        picks = T.to_tables(dataset.catalog).picks.drop(columns=["event_id"])
        picks.loc[picks.index[:5], "resource_id"] = ""
        picks["time"] = [UTCDateTime(t.value / 1e9) for t in picks["time"]]
        proj = Projection.from_proj("tmerc", "WGS84", 40.0, -120.0)
        tables = po.associate(
            picks,
            dataset.inventory,
            (6.0, 3.5),
            projection=proj,
            zlim=(0, 30),
            time_before=30.0,
            tolerance=1.5,
            output="tables",
            **STRICT,
        )
        assert isinstance(tables, T.EventTables)
        assert len(tables.events) == len(dataset.truth)
        ids = tables.picks["resource_id"]
        assert (ids != "").all() and ids.str.contains("pyocto").sum() == 5
        pyd = po.associate(
            picks, dataset.inventory, (6.0, 3.5), zlim=(0, 30), output="pydantic"
        )
        assert len(pyd.events) == len(dataset.truth)

    def test_location_model(self, dataset):
        picks = _unassociated(dataset, 0)
        cat = po.associate(
            picks,
            dataset.inventory,
            (6.0, 3.5),
            location_model=dataset.model,
            zlim=(0, 30),
            **STRICT,
        )
        assert len(cat) == len(dataset.truth)

    def test_automatic_overlap_within_cutoffs(self):
        """Every corner of the volume is beyond the location cutoff; the
        overlap comes from points inside it."""
        model = po.TravelTimeModel.homogeneous(
            6.0, 3.5, 1.0, location_cutoff_distance=20.0
        )
        zero = np.zeros(1)
        lim = (-30.0, 30.0)
        overlap = po.core._time_before(model, zero, zero, zero, lim, lim, (0.0, 10.0))
        assert 10 / 3.5 < overlap <= 20 / 3.5

    def test_skips_and_warns(self, dataset):
        picks = _unassociated(dataset, 0)
        picks = picks.reset_index(drop=True)
        picks.loc[0, "phase_hint"] = "pP"
        picks.loc[1, "station"] = "NOPE"
        picks.loc[2, "time"] = pd.NaT
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            cat = po.associate(picks, dataset.inventory, (6.0, 3.5), zlim=(0, 30))
        kinds = {type(x.message) for x in w}
        assert {po.PickSkippedWarning, po.MissingStationWarning} <= kinds
        assert len(cat) == len(dataset.truth)

    def test_nothing_to_associate(self, dataset):
        picks = _unassociated(dataset, 0).iloc[:0]
        assert len(po.associate(picks, dataset.inventory, (6.0, 3.5))) == 0

    def test_errors(self, dataset):
        picks = _unassociated(dataset, 0)
        with pytest.raises(TypeError, match="unexpected keyword argument"):
            po.associate(picks, dataset.inventory, (6.0, 3.5), bogus=1)
        with pytest.raises(ValueError, match="output"):
            po.associate(picks, dataset.inventory, (6.0, 3.5), output="csv")
        with pytest.raises(ValueError, match="missing columns"):
            po.associate(picks.drop(columns="channel"), dataset.inventory, (6.0, 3.5))
        far = po.TravelTimeModel.table(
            po.TravelTimeTable.homogeneous(6.0, 3.5, 1.0, 3, 3), 1.0
        )
        with pytest.raises(ValueError, match="time_before"):
            po.associate(picks, dataset.inventory, far, zlim=(10, 30))

    def test_station_projection_antimeridian(self):
        p = po.station_projection([0.0, 2.0], [179.0, -179.0])
        assert p.longitude == pytest.approx(180.0) or p.longitude == pytest.approx(
            -180.0
        )
        assert p.latitude == pytest.approx(1.0)


# ------------------------------------------------------------------- compat


def _assoc(**kw):
    stations = grid_stations()
    return po.OctoAssociator(
        velocity_model=po.VelocityModel0D(VP, VS, 1.0),
        **(limits(stations) | SMALL | kw),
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
        assoc = po.OctoAssociator(
            velocity_model=po.VelocityModel0D(VP, VS, 1.0),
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
            for k in ("xlim", "ylim", "zlim", "time_before", "time_slicing")
        }
        settings |= {"min_interevent_time": -1.0, "n_picks": 1, "n_p_picks": 1}
        settings |= {"n_s_picks": 0, "n_p_and_s_picks": 0}
        model = po.VelocityModel0D(VP, VS, 1.0)
        strict = picks.set_flags(allows_duplicate_labels=False)
        _, out = po.associate_tables(strict, stations, model, **settings)
        assert out["pick_idx"].tolist() == [0, 0]
        assert out["station"].tolist() == ["A", "A"]

    def test_needs_coordinates(self, case):
        stations, picks, _ = case
        with pytest.raises(ValueError, match="local coordinate"):
            _assoc().associate(picks, stations.drop(columns="x"))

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
        with pytest.warns(compat.PyOctoCompatWarning, match="after 2 second pass"):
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
            | SMALL,
        )
        assert len(limits_too.associate(picks, stations)[0]) == len(truth)
        with pytest.raises(KeyError, match="overwrite"):
            _assoc(second_pass_overwrites={"bogus": 1}).associate(picks, stations)

    def test_pick_count_warnings(self):
        with pytest.warns(compat.PyOctoCompatWarning) as w:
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
        across = po.OctoAssociator.from_area((-1, 1), (179, -179), (0, 30), None, 60)
        np.testing.assert_allclose(across.xlim, (-111.3, 111.3), atol=0.5)
        assoc = po.OctoAssociator.from_area(
            (-22.0, -20.0), (-70.0, -68.0), (0, 50), po.VelocityModel0D(6, 3.5, 1), 60
        )
        assert assoc.xlim[0] < 0 < assoc.xlim[1]
        st = assoc.transform_stations(stations)
        assert st["z"].tolist() == [-1.0, 0.0]
        ev = pd.DataFrame({"x": st["x"], "y": st["y"], "z": [5.0, 6.0]})
        ev = assoc.transform_events(ev)
        np.testing.assert_allclose(ev["latitude"], stations["latitude"], atol=1e-9)
        np.testing.assert_allclose(ev["longitude"], stations["longitude"], atol=1e-9)
        assert assoc.transform_events(ev.iloc[:0]).empty
        bare = _assoc()
        with pytest.raises(ValueError, match="CRS is not set"):
            bare.transform_stations(stations)
        with pytest.raises(ValueError, match="CRS is not set"):
            bare.transform_events(ev)
        with pytest.warns(compat.PyOctoCompatWarning):
            po.OctoAssociator.get_crs(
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
        po.OctoAssociator.to_nonlinloc(assignments, path)
        text = path.read_text().splitlines()
        assert text[0] == "PUBLIC_ID E00000000"
        assert "GAU  5.00e-02" in text[1]
        dated = assignments.assign(
            time=[UTCDateTime(t).datetime for t in assignments["time"]]
        )
        po.OctoAssociator.to_nonlinloc(dated, tmp_path / "obs2")
        assert (tmp_path / "obs2").read_text() == path.read_text()


def test_negative_counts_are_value_errors():
    """Unsigned settings refuse negative values with a ValueError (not an
    OverflowError), before the picks are read."""
    with pytest.raises(ValueError, match="n_picks must not be negative"):
        po.associate(pd.DataFrame(), None, (VP, VS), n_picks=-1)
