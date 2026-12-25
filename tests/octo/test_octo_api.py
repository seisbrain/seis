"""`seis.associate.octo` against synthetic truth."""

from __future__ import annotations

import math
import warnings

import numpy as np
import pandas as pd
import pytest
from octo_helpers import (
    SMALL,
    VP_M,
    VS_M,
    geographic,
    grid_stations,
    match,
    synthetic_picks,
)
from shared import Unreadable, layers_dataset, load, make_synthetic

import seis.associate.octo as octo
from seis import LayeredModel
from seis.associate.octo import core as octo_core
from seis.associate.octo import models
from seis.core import tables as T
from seis.core.geo import gps2dist_azimuth
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.warnings import (
    AdjustedWarning,
    MissingStationWarning,
    PickSkippedWarning,
    SearchEdgeWarning,
)

V = (6000.0, 3500.0)
HALF_SPACE = layered_model([0.0], [6000.0], [3500.0])
ORIGIN = ["event_id", "time", "latitude", "longitude", "depth"]


def seconds(origins: pd.DataFrame) -> pd.DataFrame:
    """The origins with their times in s after `geographic()`'s time 0."""
    since = origins["time"] - pd.Timestamp("2013-04-11T05:00:00")
    return origins.assign(time=since.dt.total_seconds())


# ------------------------------------------------------------------ travel times


class TestTables:
    def test_half_space(self):
        t = models.eikonal_table(HALF_SPACE, 1000.0, 60000.0, 30000.0)
        x = np.arange(t.nx)[:, None] * 1000.0
        z = np.arange(t.nz)[None, :] * 1000.0
        np.testing.assert_allclose(t.p_times, np.hypot(x, z) / 6000.0, atol=1e-3)

    def test_two_layers_head_wave(self):
        """Surface-to-surface times of a layer over a half-space: the
        direct wave, then the head wave beyond the crossover distance."""
        h, v1, v2 = 10000.0, 5000.0, 8000.0
        model = layered_model(depth=[0.0, h], vp=[v1, v2], vs=[3000.0, 4600.0])
        t = models.eikonal_table(model, 500.0, 150000.0, 20000.0)
        x = np.arange(t.nx) * 500.0
        head = x / v2 + 2 * h * np.sqrt(1 / v1**2 - 1 / v2**2)
        analytic = np.minimum(x / v1, head)
        # first-order accurate near the interface: within 0.5% beyond 20 km
        far = x > 20000.0
        np.testing.assert_allclose(t.p_times[far, 0], analytic[far], rtol=5e-3)

    def test_rows_are_constant_layers(self):
        """Not PyOcto's points of velocities linear between them."""
        model = layered_model([0.0, 10000.0], [5000.0, 7000.0], [3000.0, 4000.0])
        t = models.eikonal_table(model, 1000.0, 20000.0, 15000.0)
        assert (t.nx, t.nz) == (22, 17)
        assert t.p_times[0, 1] == pytest.approx(1000.0 / 5000.0, rel=1e-4)
        assert t.p_times[0, 12] == pytest.approx(2.0 + 2000.0 / 7000.0, rel=1e-3)

    @pytest.mark.parametrize(
        ("extent", "spacing"),
        [
            (10000.0, 1000.0),
            (10500.0, 1000.0),
            (2333.1, 333.3),
            (3000.0, 100.0 / 3),
            (300.0, 100.0),
        ],
    )
    def test_tables_serve_their_whole_extent(self, extent, spacing):
        """Both included, whatever the rounding of extent / spacing and of the
        binding's km (2333.1 m of 333.3 m was not): the interpolation serves no
        point at the last node."""
        t = models.eikonal_table(HALF_SPACE, spacing, extent, extent)
        far = np.array([extent])
        for phase in "PS":
            assert np.isfinite(t.interpolate(far, far, phase)).all()
        beyond = far + 2 * spacing
        assert np.isnan(t.interpolate(beyond, beyond * 0, "P")).all()


def _table(model, deepest=60e3):
    return octo_core._table_model(model, 100e3, deepest, 1000.0, {"tolerance": 1.0})


class TestTableModel:
    def test_it_starts_at_the_model_top(self):
        """A model whose top is above sea level (Bingham Canyon) has travel
        times from sources above sea level."""
        vp = np.array([3400.0, 5900.0, 6400.0, 7500.0, 7900.0])
        tops = np.array([0.0, 1400.0, 15500.0, 25400.0, 42000.0])
        model = layered_model(tops - 1500.0, vp, vp / 1.74)
        z = np.array([-1500.0, -1000.0, -500.0, 0.0, 500.0, -1600.0])
        x, y = np.full_like(z, 5000.0), np.zeros_like(z)
        table = _table(model)
        assert table.datum == -1500.0
        tt = table.travel_time(x, y, z, "P", 0.0, 0.0, -1654.0)
        assert np.all(np.isfinite(tt[:-1])) and np.isnan(tt[-1])
        # the same model, sources and station, all 1500 m lower
        moved = _table(layered_model(tops, vp, vp / 1.74), 61.5e3)
        assert moved.datum == 0.0
        want = moved.travel_time(x, y, z + 1500.0, "P", 0.0, 0.0, -154.0)
        np.testing.assert_allclose(tt[:-1], want[:-1], rtol=1e-12)
        # stations go to the model's top at its top velocity (3400 m/s)
        top, high = (
            table.travel_time(x[:1], y[:1], z[:1], "P", 0.0, 0.0, station)
            for station in (-1500.0, -1654.0)
        )
        np.testing.assert_allclose(high - top, 154.0 / 3400.0, rtol=1e-12)

    def test_models_from_below_sea_level_start_there(self):
        model = layered_model([2000.0, 10000.0], [5000.0, 6500.0], [2900.0, 3700.0])
        table = _table(model)
        assert table.datum == 0.0
        one = np.ones(1)
        tt = table.travel_time(0 * one, 0 * one, 1000.0 * one, "P", 0.0, 0.0, 0.0)
        assert tt[0] == pytest.approx(0.2, rel=1e-6)


class TestStationTables:
    """One table per station."""

    def test_they_serve_the_search_at_every_station(self):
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
        model = layered_model([-2500.0, 5000.0], [4000.0, 6000.0], [2300.0, 3500.0])
        tables = octo.station_tables(
            model,
            channels,
            depth_min=-2500.0,
            depth_max=8000.0,
            margin=5000.0,
            grid_spacing=500.0,
        )
        assert sorted(tables.tables) == ["XX.A", "XX.B"]
        # the deepest receiver (400 m above sea level) needs 2100 m above it
        assert tables.n_padding == 5
        made = tables.model(["XX.B", "XX.A"], 1.0)
        assert made.kind == "station_tables"
        z = np.array([-2500.0, 0.0, 8000.0])
        for i, sz in enumerate((-400.0, -2000.0)):
            for x in (0.0, 5000.0 * math.sqrt(2)):
                tt = made.travel_time(z * 0 + x, z * 0, z, "S", 0.0, 0.0, sz, station=i)
                assert np.isfinite(tt).all()
        # a direct path in the top layer: B's receiver 400 m up
        one = np.ones(1)
        tt = made.travel_time(0 * one, 0 * one, 2000.0 * one, "P", 0.0, 0.0, -400.0)
        assert tt[0] == pytest.approx(2400.0 / 4000.0, rel=1e-3)
        assert "2 stations" in repr(tables)

    def test_min_depth_at_a_whole_number_of_nodes(self):
        """A station 800 m down and the top of the search 1000 m (one node)
        above it: it is served whatever the rounding of the km conversion."""
        tables = octo.station_tables(
            HALF_SPACE, _places(-800.0), depth_min=-200.0, depth_max=5000.0
        )
        x = np.array([0.0, 20000.0])
        for depth in (-200.0, 5000.0):
            z = np.full(2, depth)
            tt = tables.model(["XX.S0"], 1.0).travel_time(x, x * 0, z, "P", 0, 0, 800.0)
            assert np.isfinite(tt).all()

    def test_errors(self):
        make, one = octo.station_tables, _places(0.0)
        with pytest.raises(ValueError, match=r"in this order, got 3000\.0 and 0\.0"):
            make(HALF_SPACE, one, depth_min=3000.0, depth_max=0.0)
        with pytest.raises(ValueError, match="deepest station"):
            make(HALF_SPACE, _places(-4000.0), depth_min=0.0, depth_max=3000.0)
        with pytest.raises(ValueError, match="margin"):
            make(HALF_SPACE, one, depth_min=0.0, margin=-1.0)
        with pytest.raises(ValueError, match="grid_spacing"):
            make(HALF_SPACE, one, depth_min=0.0, grid_spacing=0.0)
        with pytest.raises(ValueError, match="stations: none has coordinates"):
            make(HALF_SPACE, one.iloc[:0], depth_min=0.0)
        with pytest.raises(TypeError, match=r"layered_model\(\) makes it, not float"):
            make(3.0, one, depth_min=0.0)
        with pytest.raises(ValueError, match="negative"):
            models.StationTables({}, -1)
        with pytest.raises(ValueError, match=r"\['B'\]"):
            models.StationTables({}, 0).model(["B"], 1.0)


def _places(*elevations: float) -> pd.DataFrame:
    """Stations 0.01 degrees apart."""
    n = len(elevations)
    return pd.DataFrame(
        {
            "network": "XX",
            "station": [f"S{i}" for i in range(n)],
            "latitude": 40.0,
            "longitude": -112.0 + 0.01 * np.arange(n),
            "elevation": elevations,
        }
    )


# --------------------------------------------------------------- where it searches


class TestSearchArea:
    def test_it_reaches_beyond_the_network(self):
        places = _places(0.0, 0.0, 0.0)
        _, x, y, xlim, ylim, reach = models.search_area(places, 5000.0)
        assert xlim == (x.min() - 5000.0, x.max() + 5000.0)
        assert ylim == (y.min() - 5000.0, y.max() + 5000.0)
        corner = np.hypot(np.ptp(x) + 5000.0, np.ptp(y) + 5000.0)
        assert reach == pytest.approx(corner + 10000.0)

    def test_across_the_antimeridian(self):
        places = _places(0.0, 0.0).assign(latitude=[0.0, 2.0], longitude=[179.0, -179])
        projection, x, *_ = models.search_area(places, 0.0)
        assert abs(projection.longitude) == pytest.approx(180.0)
        assert projection.latitude == pytest.approx(1.0)
        assert np.ptp(x) == pytest.approx(222.5e3, rel=1e-2)

    @pytest.mark.parametrize("shape", ["hole", "line"])
    def test_networks_of_any_shape(self, shape):
        """Events in the middle of a ring of stations 100 km wide, and beside a
        line of them 200 km long: `margin` is the distance from the
        network, so its default finds them."""
        n = 24
        if shape == "hole":
            angle = 2 * np.pi * np.arange(n) / n
            x, y = 50.0 * np.cos(angle), 50.0 * np.sin(angle)
            ex, ey = np.array([0.0, 8.0, -5.0]), np.array([0.0, 5.0, -9.0])
        else:
            x, y = np.linspace(-100.0, 100.0, n), np.zeros(n)
            ex, ey = np.array([-60.0, 0.0, 55.0]), np.array([12.0, -15.0, 6.0])
        stations = grid_stations(5).iloc[:n].assign(x=x, y=y)
        depth, time = np.array([8.0, 10.0, 12.0]), 100.0 + 100.0 * np.arange(3)
        rows = []
        for e in range(3):
            r = np.sqrt((x - ex[e]) ** 2 + (y - ey[e]) ** 2 + depth[e] ** 2)
            for phase, v in (("P", 6.0), ("S", 3.5)):
                rows.append(
                    pd.DataFrame(
                        {
                            "station": stations["id"],
                            "phase": phase,
                            "time": time[e] + r / v,
                        }
                    )
                )
        picks, channels, project = geographic(pd.concat(rows), stations)
        out = octo.associate(picks, channels, V)
        assert len(out.events) == 3 and (out.origins["used_phase_count"] == 48).all()
        fx, fy = project.to_xy(out.origins["latitude"], out.origins["longitude"])
        if shape == "line":  # (the picks tell only the distance from it)
            fy, ey = np.hypot(fy, out.origins["depth"]), np.hypot(ey, depth)
        assert np.hypot(fx - ex * 1e3, fy - ey * 1e3).max() < 2500.0

    def test_events_outside_the_network(self):
        """A larger `margin` finds those that the default can't place."""
        model = LayeredModel(depth_min=[0.0], vp=6000.0, vs=3500.0)
        ds = make_synthetic(n_events=1, n_stations=16, velocity_model=model)
        picks = _unassociated(ds, 0)
        far = channel_table(ds.inventory)
        west = far["longitude"] < far["longitude"].median()
        near = picks[picks["station"].isin(far["station"][west])]
        found = octo.associate(near, ds.inventory, V, margin=60_000.0)
        assert len(found.events) == 1
        truth, o = ds.truth.iloc[0], found.origins.iloc[0]
        away = gps2dist_azimuth(
            o.latitude, o.longitude, truth.latitude, truth.longitude
        )
        assert away[0] < 5000.0


# ------------------------------------------------------------------ association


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


class TestAssociate:
    @pytest.mark.parametrize("phases", ["PS", "P"])
    def test_recovers_events(self, dataset, phases):
        """With the defaults, from P picks alone too."""
        picks = _unassociated(dataset)
        picks = picks[picks["phase_hint"].isin(list(phases))]
        out = octo.associate(picks, dataset.inventory, dataset.model)
        assert isinstance(out, T.EventTables)
        cat = T.to_catalog(out)
        assert len(cat) == len(dataset.truth)
        true_ids = set(T.to_tables(dataset.catalog).picks["resource_id"])
        for event in cat:
            origin = event.preferred_origin()
            assert origin.method_id.id.endswith("octo")
            assert len(origin.arrivals) == len(event.picks) == 16 * len(phases)
            assert {p.resource_id.id for p in event.picks} <= true_ids
            truth = dataset.truth.iloc[
                np.argmin(np.abs([origin.time - t for t in dataset.truth["time"]]))
            ]
            assert abs(origin.time - truth["time"]) < (0.3 if phases == "PS" else 1.5)
            assert abs(origin.latitude - truth["latitude"]) * 111 < 2.0
            arr = origin.arrivals[0]
            assert abs(arr.time_residual) < 1.5 and 0 <= arr.azimuth < 360
            assert 0 < arr.distance < 1
            residuals = [a.time_residual for a in origin.arrivals]
            rms = np.sqrt(np.mean(np.square(residuals)))
            assert origin.quality.standard_error == pytest.approx(rms)
            azimuths = np.unique([a.azimuth for a in origin.arrivals])
            gap = np.diff(np.append(azimuths, azimuths[0] + 360.0)).max()
            assert origin.quality.azimuthal_gap == pytest.approx(gap)
            assert origin.quality.used_station_count == 16

    def test_feeds_the_locators(self, dataset):
        import seis.locate.hypoinverse as hypo
        import seis.locate.nonlinloc as nll

        out = octo.associate(_unassociated(dataset), dataset.inventory, dataset.model)
        for program in (hypo, nll):
            located = T.to_catalog(
                program.locate(out, dataset.inventory, dataset.model)
            )
            assert len(located) == len(dataset.truth)
            for event in located:
                o = event.preferred_origin()
                t = dataset.truth.iloc[
                    np.argmin(np.abs([o.time - x for x in dataset.truth["time"]]))
                ]
                assert abs(o.time - t["time"]) < 0.1
                assert abs(o.latitude - t["latitude"]) * 111 < 0.5
                assert abs(o.depth - t["depth"]) < 1500.0

    def test_velocity_models(self, dataset, tmp_path):
        """A table, a file of it and a pair of velocities."""
        picks = _unassociated(dataset, 0)
        layers = HALF_SPACE.rename(columns={"depth": "depth_min"})
        layers.to_csv(tmp_path / "model.csv", index=False)
        table = octo.associate(picks, dataset.inventory, HALF_SPACE)
        file = octo.associate(picks, dataset.inventory, tmp_path / "model.csv")
        pair = octo.associate(picks, dataset.inventory, V)
        assert len(table.events) == len(pair.events) == len(dataset.truth)
        pd.testing.assert_frame_equal(file.origins[ORIGIN], table.origins[ORIGIN])

    def test_options(self, dataset):
        picks, inv = _unassociated(dataset, 0), dataset.inventory
        n = len(dataset.truth)
        for options, found in (
            ({"min_picks": 32}, n),
            ({"min_picks": 33}, 0),
            ({"min_p_picks": 17}, 0),
            ({"min_s_picks": 16}, n),
            ({"min_s_picks": 17}, 0),
            ({"settings": {"time_before": 30.0, "tolerance": 1.5}}, n),
            ({"settings": {"min_interevent_time": 1e5}}, 1),
        ):
            assert len(octo.associate(picks, inv, V, **options).events) == found
        # (0.02 s of noise, and origins on nodes of 1500 m: 0.1 s)
        strict = octo.associate(picks, inv, V, max_residual=0.1)
        assert 0 < len(strict.picks) < 32 * n

    def test_a_pick_table_of_four_columns(self, dataset):
        """``location``, ``channel`` and ids are optional, times may be ObsPy's."""
        picks = _unassociated(dataset, 0)
        few = picks[["network", "station", "phase_hint", "time"]]
        want = octo.associate(picks, dataset.inventory, V)
        got = octo.associate(few, dataset.inventory, V)
        pd.testing.assert_frame_equal(got.origins[ORIGIN[1:]], want.origins[ORIGIN[1:]])
        assert (got.picks["resource_id"] != "").all()
        with pytest.raises(ValueError, match="picks: there is no column phase_hint"):
            octo.associate(few.drop(columns="phase_hint"), dataset.inventory, V)

    def test_skips_and_warns(self, dataset):
        picks = _unassociated(dataset, 0).reset_index(drop=True)
        picks.loc[0, "phase_hint"] = "pP"
        picks.loc[1, "station"] = "NOPE"
        picks.loc[2, "time"] = pd.NaT
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            out = octo.associate(picks, dataset.inventory, V)
        kinds = [x.category for x in w]
        assert sorted(k.__name__ for k in kinds) == [
            MissingStationWarning.__name__,
            PickSkippedWarning.__name__,
        ]
        assert "2 pick(s) not P or S, or without a time" in str(w[0].message)
        assert len(out.events) == len(dataset.truth)

    def test_nothing_to_associate(self, dataset):
        picks = _unassociated(dataset, 0).iloc[:0]
        out = octo.associate(picks, dataset.inventory, V)
        assert isinstance(out, T.EventTables) and len(out.events) == 0

    def test_models_it_cannot_use(self):
        for bad in (3.0, layers_dataset(HALF_SPACE)):
            with pytest.raises(TypeError, match=r"layered_model\(\)"):
                octo.associate(Unreadable(), None, bad)
        with pytest.raises(ValueError, match="at least one layer"):
            octo.associate(Unreadable(), None, HALF_SPACE.iloc[:0])

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({"depth_min": 5e3, "depth_max": 1e3}, "^depth_min, depth_max: must be"),
            ({"max_residual": -1.0}, "^max_residual: must be"),
            ({"min_picks": -1}, "^min_picks: must not be negative"),
            ({"margin": -1.0}, "^margin"),
            ({"max_residual": 0.0}, "^max_residual: must be finite and positive"),
            ({"max_residual": np.inf}, "^max_residual: must be finite"),
            ({"settings": {"min_pick_fraction": 1.1}}, "min_pick_fraction.* at most 1"),
            ({"settings": {"edt_pick_std": 2.0}}, "edt_pick_std.*exponential_edt"),
            ({"settings": {"min_node_size": -1.0}}, "^min_node_size: must be"),
            ({"settings": {"time_before": -1.0}}, "^time_before: must be"),
            ({"settings": {"delta": 500.0}}, "delta.*constant velocities"),
        ],
    )
    def test_bad_values_fail_before_the_picks_are_read(self, options, match):
        with pytest.raises(ValueError, match=match):
            octo.associate(Unreadable(), Unreadable(), V, **options)

    def test_a_setting_as_a_keyword(self):
        for associate in (octo.associate, octo.legacy.associate):
            with pytest.raises(TypeError, match=r"tolerance is no option.*settings"):
                associate(None, None, V, tolerance=1.0)
            with pytest.raises(TypeError, match=r"unexpected keyword.*'search_radius'"):
                associate(None, None, V, search_radius=1.0)

    def test_no_travel_time_to_any_station(self, dataset):
        settings = {"location_cutoff_distance": 1.0}
        picks = _unassociated(dataset, 0)
        with pytest.raises(ValueError, match="give time_before in settings"):
            octo.associate(picks, dataset.inventory, V, settings=settings)

    def test_the_time_before_within_the_cutoffs(self):
        """Every corner of the volume is beyond the location cutoff; the
        overlap comes from points inside it."""
        model = models.TravelTimeModel.homogeneous(
            *V, 1.0, location_cutoff_distance=20000.0
        )
        zero, lim = np.zeros(1), (-30000.0, 30000.0)
        before = octo_core._time_before(model, zero, zero, zero, lim, lim, (0.0, 1e4))
        assert 10 / 3.5 < before <= 20 / 3.5

    def test_legacy(self, dataset):
        """PyOcto's errors don't touch these picks."""
        picks = _unassociated(dataset)
        want = octo.associate(picks, dataset.inventory, V)
        got = octo.legacy.associate(picks, dataset.inventory, V)
        pd.testing.assert_frame_equal(got.origins[ORIGIN], want.origins[ORIGIN])
        columns = ["event_id", "pick_id", "time_residual"]
        pd.testing.assert_frame_equal(got.arrivals[columns], want.arrivals[columns])

    def test_event_ids_come_from_the_picks(self):
        """The same picks give the same event ids on every run, whatever the
        picks' own ids."""
        ex = load()
        picks = T.to_tables(ex.catalog).picks.drop(columns="event_id")
        out = octo.associate(picks, ex.inventory, ex.model)
        first = out.events["event_id"]
        assert len(first) == 12
        assert first.str.fullmatch(r"smi:local/seis/octo/event/[0-9a-f]{16}").all()
        # Each id is the digest of the event's own picks (its random stream).
        streams = T.stream_ids(out)
        digests = [int(x).to_bytes(8, "little", signed=True).hex() for x in streams]
        assert [e.rsplit("/", 1)[1] for e in first] == digests
        renamed = picks.assign(resource_id=[f"smi:x/{i}" for i in range(len(picks))])
        again = octo.associate(renamed, ex.inventory, ex.model).events["event_id"]
        assert again.tolist() == first.tolist()
        # Moving one pick by 1 ms renames its event only.
        pick_id = out.picks["resource_id"].iloc[0]
        row = picks.index[picks["resource_id"] == pick_id][0]
        moved = picks.copy()
        moved.loc[row, "time"] += np.timedelta64(1, "ms")
        shifted = octo.associate(moved, ex.inventory, ex.model).events["event_id"]
        changed = set(shifted) ^ set(first)
        assert out.picks["event_id"].iloc[0] in changed and len(changed) == 2


# --------------------------------------------------------------- above sea level


@pytest.fixture(scope="module")
def mountain():
    """Stations 2000 m above sea level 5000 m apart and events 1800 to 800 m
    above sea level, with 0.01 s pick noise: picks, channels and the truth."""
    stations = grid_stations(6, 5.0, elevation=2000.0)
    picks, truth = synthetic_picks(stations, 6, depth=(-1.8, -0.8), noise=0.01, seed=4)
    picks, channels, _ = geographic(picks, stations)
    return picks, channels, truth


#: A finer location search for the shallow events of `mountain`.
ABOVE = SMALL | {"depth_max": 10e3, "settings": {"min_node_size_location": 500.0}}


class TestAboveSeaLevel:
    def test_a_model_from_the_stations_height(self, mountain):
        picks, channels, truth = mountain
        model = layered_model([-2000.0], [VP_M], [VS_M])
        out = octo.associate(picks, channels, model, depth_min=-2000.0, **ABOVE)
        rows = match(seconds(out.origins), truth)
        assert np.all(rows >= 0) and len(out.origins) == len(truth)
        depth = out.origins["depth"].to_numpy()[rows]
        assert np.all(depth < 0)
        np.testing.assert_allclose(depth, truth["z"] * 1000.0, atol=750.0)
        with pytest.raises(ValueError, match="depth_min = -3000 m is above the top"):
            octo.associate(picks, channels, model, depth_min=-3000.0, **ABOVE)

    def test_stations_below_the_table(self, mountain):
        """A station below the model's top with sources above it is refused
        above sea level; PyOcto's approximation is kept below (boreholes)."""
        picks, channels, _ = mountain
        model = layered_model([-2000.0], [VP_M], [VS_M])
        first = channels["station"] == channels["station"].iloc[0]
        valley = channels.assign(elevation=channels["elevation"].mask(first, 1000.0))
        with pytest.raises(ValueError, match=r"above 1 station.*station_tables\(\)"):
            octo.associate(picks, valley, model, depth_min=-2000.0, **ABOVE)
        out = octo.associate(picks, valley, model, depth_min=-1000.0, **ABOVE)
        assert len(out.events)
        # ... unless that station has no picks
        unpicked = picks[picks["station"] != channels["station"].iloc[0]]
        out = octo.associate(unpicked, valley, model, depth_min=-2000.0, **ABOVE)
        assert len(out.events)
        borehole = channels.assign(elevation=np.where(first, -200.0, 0.0))
        assert len(octo.associate(picks, borehole, HALF_SPACE, **ABOVE).events)

    def test_station_tables(self, mountain):
        """A search from 3500 m above sea level, over stations 2 km up, finds
        every event. The half-space is the same above the stations, so its
        times cannot tell a source from its mirror image about the station
        plane: only the distance from that plane is checked."""
        picks, channels, truth = mountain
        search = {"depth_min": -3500.0, "depth_max": 10e3}
        tables = octo.station_tables(HALF_SPACE, channels, grid_spacing=500.0, **search)
        out = octo.associate(picks, channels, tables, **ABOVE | search)
        rows = match(seconds(out.origins), truth)
        assert np.all(rows >= 0) and len(out.origins) == len(truth)
        above = np.abs(out.origins["depth"].to_numpy()[rows] + 2000.0)
        np.testing.assert_allclose(above, np.abs(truth["z"] * 1000 + 2000), atol=750.0)
        # a station without picks needs no table
        extra = channels.iloc[:1].assign(station="QUIET")
        more = pd.concat([channels, extra], ignore_index=True)
        same = octo.associate(picks, more, tables, **ABOVE | search)
        pd.testing.assert_frame_equal(same.origins[ORIGIN], out.origins[ORIGIN])
        # and picks whose location code the stations don't have find theirs
        coded = octo.associate(
            picks, channels.assign(location="00"), tables, **ABOVE | search
        )
        pd.testing.assert_frame_equal(coded.origins[ORIGIN], out.origins[ORIGIN])

    @pytest.mark.parametrize(
        "other", [{"depth_min": -3600.0}, {"depth_max": 11e3}, {"margin": 3e4}]
    )
    def test_station_tables_of_another_search(self, mountain, other):
        """They have no travel times there: events would be lost in silence."""
        picks, channels, _ = mountain
        search = {"depth_min": -3500.0, "depth_max": 10e3}
        tables = octo.station_tables(HALF_SPACE, channels, **search)
        with pytest.raises(ValueError, match="station tables are for another search"):
            octo.associate(picks, channels, tables, **SMALL, **search | other)
        smaller = search | {"depth_min": -3000.0, "margin": 10e3}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SearchEdgeWarning)
            assert len(
                octo.associate(picks, channels, tables, **SMALL, **smaller).events
            )

    def test_station_tables_of_other_depths(self, mountain):
        """Their layers are at depths from their stations."""
        picks, channels, _ = mountain
        search = {"depth_min": -3500.0, "depth_max": 10e3}
        tables = octo.station_tables(HALF_SPACE, channels, **search)
        first = channels["station"] == channels["station"].iloc[0]
        moved = channels.assign(elevation=channels["elevation"] - 1000.0 * first)
        with pytest.raises(ValueError, match=r"\(-2000 m, now -1000 m\)"):
            octo.associate(picks, moved, tables, **SMALL, **search)

    def test_station_tables_of_nearly_the_same_depths(self, mountain):
        """As far as positions of one station may differ."""
        picks, channels, _ = mountain
        search = {"depth_min": -3000.0, "depth_max": 20_000.0}
        tables = octo.station_tables(HALF_SPACE, channels, **search)
        moved = channels.assign(elevation=channels["elevation"] + 0.5)
        assert len(octo.associate(picks, moved, tables, **search).events)

    def test_settings_that_station_tables_do_not_use(self, mountain):
        picks, channels, _ = mountain
        tables = octo.station_tables(HALF_SPACE, channels, depth_min=-3000.0)
        for name in ("delta", "location_cutoff_distance"):
            with pytest.raises(ValueError, match=f"{name}.*station tables"):
                octo.associate(picks, channels, tables, settings={name: 500.0})

    def test_missing_elevations_are_sea_level(self, dataset):
        picks = _unassociated(dataset, 0)
        table = channel_table(dataset.inventory).assign(elevation=np.nan)
        with pytest.warns(AdjustedWarning, match="16 station"):
            out = octo.associate(picks, table, V)
        assert len(out.events) == len(dataset.truth)
