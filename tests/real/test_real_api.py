"""`seis.associate.real` against synthetic truth."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from real_helpers import (
    FAST,
    M_PER_DEGREE,
    VP,
    VS,
    WIDE,
    arc,
    arrays,
    associate,
    constant_table,
    named_stations,
    pick_table,
    picks,
    stations,
)
from seis._seis import real as _real
from shared import Unreadable, layers_dataset, make_synthetic, node_grid, station_table

import seis.associate.real as real
from seis import LayeredModel, core, taup
from seis.associate.real import core as real_core
from seis.core.geo import gps2dist_azimuth
from seis.core.velocity import layered_model, old_form
from seis.warnings import MissingStationWarning, PickSkippedWarning

V = (VP, VS)
MODEL = LayeredModel(depth_min=[0.0], vp=VP, vs=VS)
LAYERS = LayeredModel(
    depth_min=[0.0, 6e3, 16e3], vp=[5e3, 6e3, 6.8e3], vs=[2.9e3, 3.5e3, 3.9e3]
)
ORIGIN = ["time", "latitude", "longitude", "depth", "standard_error"]


def unassociated(ds) -> pd.DataFrame:
    return core.to_tables(ds.catalog).picks.drop(columns="event_id")


@pytest.fixture(scope="module")
def synthetic():
    ds = make_synthetic(n_events=6, n_stations=16, velocity_model=MODEL)
    return ds, unassociated(ds)


@pytest.fixture(scope="module")
def layered():
    ds = make_synthetic(n_events=6, n_stations=16, velocity_model=LAYERS)
    return ds, unassociated(ds)


@pytest.fixture(scope="module")
def table_case():
    st = stations()
    pk, _ = picks(st, 6, false_picks=30)
    return st, pk


def _events_at(st: pd.DataFrame, rows: list[int]) -> pd.DataFrame:
    """Noise-free P and S picks of events 0.001 degrees north of the
    stations ``rows`` (5 km deep, 30 s apart)."""
    out = []
    for i, k in enumerate(rows):
        lat, lon = st["latitude"][k] + 0.001, st["longitude"][k]
        d = arc(lat, lon, st["latitude"], st["longitude"]) * M_PER_DEGREE
        r = np.hypot(d, 5_000.0)
        for phase, v in (("P", VP), ("S", VS)):
            t = 100.0 + 30.0 * i + r / v
            out.append(pd.DataFrame({"station": st["id"], "phase": phase, "time": t}))
    return pd.concat(out, ignore_index=True)


def _errors(origins, truth):
    """Epicentral (m), depth (m) and time (s) errors per event."""
    o, t = origins.reset_index(drop=True), truth.reset_index(drop=True)
    d, _, _ = gps2dist_azimuth(
        o.latitude.to_numpy(), o.longitude.to_numpy(),
        t.latitude.to_numpy(), t.longitude.to_numpy(),
    )  # fmt: skip
    truth_time = np.array([np.datetime64(x.ns, "ns") for x in t.time])
    dt = (o.time.to_numpy() - truth_time) / np.timedelta64(1, "s")
    return np.asarray(d), np.abs(o.depth.to_numpy() - t.depth.to_numpy()), dt


class TestAssociate:
    @pytest.mark.parametrize("phases", ["PS", "P"])
    def test_recovers_the_events(self, synthetic, phases):
        """With the defaults, from P picks alone too."""
        ds, pk = synthetic
        pk = pk[pk["phase_hint"].isin(list(phases))]
        ev = real.associate(pk, ds.inventory, V, **WIDE).catalog
        assert len(ev.events) == 6
        assert len(ev.arrivals) == len(pk)
        epi, dep, dt = _errors(ev.origins, ds.truth)
        if phases == "PS":
            assert epi.max() < 500 and dep.max() < 1_000 and np.abs(dt).max() < 0.05
        else:
            assert epi.max() < 1_000 and np.abs(dt).max() < 0.5
        o = ev.origins
        assert (o["evaluation_mode"] == "automatic").all()
        assert (o["associated_phase_count"] == 16 * len(phases)).all()
        assert (o["associated_station_count"] == 16).all()
        assert (o["standard_error"] < 0.05).all()
        assert ev.events["event_id"].str.startswith("smi:local/seis/real/").all()
        a = ev.arrivals
        assert set(a["phase"]) == set(phases)
        assert (a["distance"] > 0).all() and a["azimuth"].between(0, 360).all()
        assert np.abs(a["time_residual"]).max() < 0.1
        cat = core.to_catalog(ev)
        assert len(cat) == 6 and len(cat[0].picks) == 16 * len(phases)

    def test_same_ids_every_run(self, synthetic):
        ds, pk = synthetic
        a = real.associate(pk, ds.inventory, V, **WIDE).catalog
        b = real.associate(
            pk.sample(frac=1, random_state=3), ds.inventory, V, **WIDE
        ).catalog
        assert list(a.events["event_id"]) == list(b.events["event_id"])

    def test_options(self, synthetic):
        ds, pk = synthetic
        for options, found in (
            ({"min_picks": 32}, 6),
            ({"min_picks": 33}, 0),
            ({"min_p_picks": 17}, 0),
            ({"min_s_picks": 17}, 0),
            ({"settings": {"SAnum": 0}}, 6),
            ({"settings": {"tint": 1e5}}, 1),
        ):
            out = real.associate(pk, ds.inventory, V, **WIDE, **options).catalog
            assert len(out.events) == found, options
        near = real.associate(
            pk, ds.inventory, V, max_station_distance=20e3, min_picks=5, **WIDE
        ).catalog
        assert 0 < len(near.picks) < len(pk)

    @pytest.mark.parametrize(
        ("options", "match"),
        [
            ({"max_rms": -1.0}, "max_rms"),
            ({"max_rms": 0.0}, "^max_rms: must be finite and positive"),
            ({"max_rms": np.inf}, "^max_rms: must be finite"),
            ({"settings": {"SAnum": 0, "seed": 1}}, "seed.*SAnum 0"),
            ({"settings": {"ielev": False, "s_vp0": 5e3}}, "s_vp0.*ielev False"),
            ({"horizontal_spacing": 0.0}, "horizontal_spacing"),
            ({"settings": {"gap": -1.0}}, "^gap: "),
            ({"settings": {"latref0": 42.0}}, "latref0.*lonref0"),
        ],
    )
    def test_bad_values_fail_before_the_picks_are_read(self, options, match):
        with pytest.raises(ValueError, match=match):
            real.associate(Unreadable(), Unreadable(), V, **WIDE, **options)

    def test_errors_name_the_option(self, synthetic):
        ds, pk = synthetic
        with pytest.raises(TypeError, match=r"tint is no option.*settings"):
            real.associate(pk, ds.inventory, V, tint=10.0, **WIDE)
        with pytest.raises(ValueError, match=r"a pair \(vp, vs\), got \(6000"):
            real.associate(pk, ds.inventory, (6000.0,), **WIDE)
        with pytest.raises(ValueError, match="velocity_model: vs: must be finite"):
            real.associate(pk, ds.inventory, (6000.0, -1.0), **WIDE)
        with pytest.raises(ValueError, match=r"^horizontal_spacing, depth_sp"):
            real.associate(pk, ds.inventory, LAYERS, depth_spacing=1.0, **WIDE)

    def test_skipped_and_missing(self, synthetic):
        ds, pk = synthetic
        extra = pk.iloc[:2].copy()
        extra["phase_hint"] = ["Pg", "AMP"]
        lost = pk.iloc[:1].copy()
        lost["station"] = "NOPE"
        both = pd.concat([pk, extra, lost], ignore_index=True)
        with (
            pytest.warns(PickSkippedWarning, match="AMP"),
            pytest.warns(MissingStationWarning, match="NOPE"),
        ):
            ev = real.associate(both, ds.inventory, V, **WIDE).catalog
        assert len(ev.events) == 6

    def test_no_usable_picks(self, synthetic):
        ds, pk = synthetic
        for model in (V, LAYERS):
            ev = real.associate(pk.iloc[:0], ds.inventory, model, **WIDE).catalog
            assert len(ev.events) == 0
        with pytest.warns(MissingStationWarning):
            ev = real.associate(
                pk.assign(station="NOPE"), ds.inventory, V, **WIDE
            ).catalog
        assert len(ev.events) == 0

    def test_a_pick_table_of_four_columns(self, synthetic):
        ds, pk = synthetic
        few = pk[["network", "station", "phase_hint", "time"]]
        want, got = (
            real.associate(p, ds.inventory, V, **WIDE).catalog for p in (pk, few)
        )
        pd.testing.assert_frame_equal(got.origins[ORIGIN], want.origins[ORIGIN])
        with pytest.raises(ValueError, match="phase_hint"):
            real.associate(pk.drop(columns="phase_hint"), ds.inventory, V, **WIDE)

    def test_probability_weights(self, synthetic):
        ds, pk = synthetic
        w = pk.assign(probability=np.where(np.arange(len(pk)) % 2, 0.5, np.nan))
        ev = real.associate(w, ds.inventory, V, **WIDE).catalog
        assert len(ev.events) == 6
        for bad, says in (("high", "must be numbers"), (np.inf, r"\[1\]: must be fin")):
            values = [None, bad, *[0.5] * (len(pk) - 2)]
            with pytest.raises(ValueError, match=f"^picks.probability.*{says}"):
                real.associate(pk.assign(probability=values), ds.inventory, V, **WIDE)

    def test_only_the_probabilities_used_are_read(self, synthetic):
        ds, pk = synthetic
        want = real.associate(pk, ds.inventory, V, **WIDE).catalog
        extra = pk.iloc[[0]].assign(probability="?", evaluation_status="rejected")
        got = real.associate(pd.concat([pk, extra]), ds.inventory, V, **WIDE).catalog
        pd.testing.assert_frame_equal(got.origins[ORIGIN], want.origins[ORIGIN])

    def test_quiet_for_clean_input(self, synthetic):
        ds, pk = synthetic
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            real.associate(pk, ds.inventory, V, **WIDE)

    def test_quiet_stations_change_nothing(self, synthetic):
        """Only the stations with picks count, for the extent of the network and
        the mean latitude."""
        ds, pk = synthetic
        st = station_table(ds.inventory)
        far = st.iloc[:1].assign(station="FAR", latitude=st["latitude"].max() + 1.0)
        want = real.associate(pk, st, V, **WIDE).catalog
        got = real.associate(
            pk, pd.concat([st, far], ignore_index=True), V, **WIDE
        ).catalog
        pd.testing.assert_frame_equal(got.origins[ORIGIN], want.origins[ORIGIN])

    def test_distances_and_gaps(self, synthetic):
        """The distances of the arrivals are QuakeML's degrees, and the gap of
        an origin that of its own arrivals."""
        ds, pk = synthetic
        ev = real.associate(pk, ds.inventory, V, **WIDE).catalog
        origin, a = ev.origins.iloc[0], ev.arrivals
        a = a[a["origin_id"] == origin["resource_id"]].merge(
            ev.picks, left_on="pick_id", right_on="resource_id"
        )
        st = station_table(ds.inventory).set_index("station").loc[a["station"]]
        d, _, _ = gps2dist_azimuth(
            origin["latitude"],
            origin["longitude"],
            st["latitude"].to_numpy(),
            st["longitude"].to_numpy(),
        )
        np.testing.assert_allclose(a["distance"] * M_PER_DEGREE, d, rtol=0.01)
        az = np.sort(a["azimuth"].to_numpy())
        gap = np.diff(np.append(az, az[0] + 360.0)).max()
        assert origin["azimuthal_gap"] == pytest.approx(gap)
        assert origin["used_station_count"] == a["station"].nunique()


class TestVelocityModels:
    def test_constant_model(self, synthetic, tmp_path):
        """A pair, a model of one velocity and a file of it are straight rays."""
        ds, pk = synthetic
        two = layered_model([0.0, 1e4], [VP, VP], [VS, VS])
        MODEL.to_frame().to_csv(tmp_path / "model.csv", index=False)
        want = real.associate(pk, ds.inventory, V, **WIDE).catalog
        for model in (MODEL, two, tmp_path / "model.csv", list(V)):
            got = real.associate(pk, ds.inventory, model, **WIDE).catalog
            pd.testing.assert_frame_equal(got.origins[ORIGIN], want.origins[ORIGIN])

    def test_layered_model(self, layered):
        ds, pk = layered
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            ev = real.associate(pk, ds.inventory, LAYERS, **WIDE).catalog
        assert len(ev.events) == 6 and len(ev.picks) == len(pk)
        epi, dep, dt = _errors(ev.origins, ds.truth)
        assert epi.max() < 1_000 and dep.max() < 2_000 and np.abs(dt).max() < 0.2

    def test_its_table_is_the_one_made_by_hand(self, layered):
        """The events are those of `taup.travel_time_table()` and REAL's binding
        with the same nodes and velocities."""
        ds, pk = layered
        ev = real.associate(pk, ds.inventory, LAYERS, **WIDE).catalog
        t = taup.travel_time_table(LAYERS, distance_max=400e3, depth_max=50e3)
        t = t.assign(
            vertical_slowness=np.concatenate(
                [real_core._vertical_slowness(t[t["phase"] == p]) for p in "PS"]
            )
        )
        st = station_table(ds.inventory)
        st = st.assign(id=st["network"] + "." + st["station"])
        day = pk["time"].min().floor("D")
        by_hand = pd.DataFrame(
            {
                "station": pk["network"] + "." + pk["station"],
                "phase": pk["phase_hint"],
                "time": (pk["time"] - day).dt.total_seconds(),
            }
        )
        speeds = real_core._windows(old_form(LAYERS), 40e3)
        out = associate(
            st,
            by_hand,
            t,
            **speeds,
            **WIDE,
            SAnum=None,
            horizontal_spacing=4000.0,
            max_depth=40e3,
        )
        assert len(out["time"]) == 6
        for name, atol in (("latitude", 1e-9), ("longitude", 1e-9), ("depth", 1e-3)):
            np.testing.assert_allclose(ev.origins[name], out[name], rtol=0, atol=atol)

    def test_events_between_far_stations(self):
        """The default grid finds what one of 10 km, a fifth of the radius, loses to
        ``max_rms``."""
        ds = make_synthetic(
            n_events=6,
            n_stations=20,
            station_radius=120e3,
            event_radius=80e3,
            seed=1,
            velocity_model=MODEL,
        )
        given = unassociated(ds), ds.inventory, V
        ev = real.associate(*given, search_radius=50e3).catalog
        assert len(ev.events) == 6
        epi, _, dt = _errors(ev.origins, ds.truth)
        assert epi.max() < 1_000 and np.abs(dt).max() < 0.2
        coarse = real.associate(
            *given, search_radius=50e3, horizontal_spacing=10e3
        ).catalog
        assert len(coarse.events) == 5

    def test_window_velocities(self):
        """Those of a vertical ray from ``depth_max``: here 6 km at 5000 m/s,
        10 km at 6000 and 4 km at 6800."""
        got = real_core._windows(old_form(LAYERS), 20e3)
        assert got["vp0"] == pytest.approx(20e3 / (6 / 5 + 10 / 6 + 4 / 6.8))
        assert got["vs0"] == pytest.approx(20e3 / (6 / 2.9 + 10 / 3.5 + 4 / 3.9))
        shallow = {"vp0": pytest.approx(5e3), "vs0": pytest.approx(2.9e3)}
        assert real_core._windows(old_form(LAYERS), 5e3) == shallow
        assert real_core._windows(old_form(LAYERS), 0.0) == shallow
        # what the model has above sea level doesn't count
        high = layered_model([-2e3, 0.0], [3e3, 5e3], [1.7e3, 2.9e3])
        assert real_core._windows(high, 5e3) == shallow

    def test_a_model_from_above_sea_level(self, layered):
        """Its layers above sea level are left out: REAL moves the stations to
        sea level at ``s_vp0`` and ``s_vs0``."""
        ds, pk = layered
        above = layered_model(
            [-3e3, -1e3, 6e3, 16e3],
            [4e3, 5e3, 6e3, 6.8e3],
            [2.3e3, 2.9e3, 3.5e3, 3.9e3],
        )
        want = real.associate(pk, ds.inventory, LAYERS, **WIDE).catalog
        got = real.associate(pk, ds.inventory, above, **WIDE).catalog
        pd.testing.assert_frame_equal(got.origins[ORIGIN], want.origins[ORIGIN])

    def test_the_farthest_station_is_within_the_table(self, layered):
        """Whatever `max_station_distance`."""
        ds, pk = layered
        want = real.associate(pk, ds.inventory, LAYERS, **WIDE).catalog
        for far in (1e6, np.inf):
            got = real.associate(
                pk, ds.inventory, LAYERS, max_station_distance=far, **WIDE
            ).catalog
            assert len(got.picks) == len(want.picks)

    def test_the_cutoff_is_as_given(self, layered, monkeypatch):
        """However far the table reaches: the weights follow from it."""
        ds, pk = layered
        cutoffs = []
        binding = _real.associate

        def spy(*args, **kwargs):
            out = binding(*args, **kwargs)
            cutoffs.append(kwargs["max_station_distance"])
            return out

        monkeypatch.setattr(_real, "associate", spy)
        for far in (None, 1e6, np.inf):
            real.associate(pk, ds.inventory, LAYERS, max_station_distance=far, **WIDE)
        assert cutoffs == [None, 1e6, np.inf]

    @pytest.mark.parametrize("far", [None, 300e3, np.inf])
    def test_the_order_of_the_stations_changes_nothing(self, layered, far):
        ds, pk = layered
        st = station_table(ds.inventory)
        options = WIDE | {"max_station_distance": far, "settings": {"rweig": 0.95}}
        want = real.associate(pk, st, LAYERS, **options).catalog
        for order in (st.iloc[::-1], st.sort_values("longitude")):
            got = real.associate(
                pk, order.reset_index(drop=True), LAYERS, **options
            ).catalog
            pd.testing.assert_frame_equal(got.origins[ORIGIN], want.origins[ORIGIN])

    def test_a_fixed_centre_far_from_the_stations(self):
        """90 km from a network of 5 km: the table reaches both."""
        size = {"station_radius": 5e3, "event_radius": 2e3}
        ds = make_synthetic(n_events=4, n_stations=12, velocity_model=LAYERS, **size)
        st = station_table(ds.inventory).assign(elevation=0.0)
        centre = {"latref0": st["latitude"].mean(), "lonref0": st["longitude"].mean()}
        away = st.assign(longitude=st["longitude"] + 1.0)
        times = taup.travel_times(ds.catalog, away, LAYERS)
        times["phase_hint"] = times["phase"].str[0].str.upper()
        pk = times.groupby(
            ["event_id", "station", "phase_hint"], as_index=False
        ).first()
        pk = pk.sample(frac=1.0, random_state=0).drop(columns=["event_id", "phase"])
        out = real.associate(
            pk,
            away,
            LAYERS,
            search_radius=10e3,
            max_station_distance=150e3,
            settings=centre,
        ).catalog
        assert len(out.events) == 4 and len(out.picks) == len(pk)

    @pytest.mark.parametrize("centre", [None, 63.5])
    @pytest.mark.parametrize("latitude", [0.0, 63.5, 80.0])
    def test_the_table_reaches_the_edge_of_the_search(self, latitude, centre):
        """In REAL's metric, between geocentric latitudes, which is longer at high
        latitudes than the ellipsoid's."""
        lat = np.array([latitude, latitude + 0.02, latitude + 3.0])
        st = pd.DataFrame({"latitude": lat, "longitude": [20.0, 20.1, 20.0]})
        given = {"search_radius": 300.0, "horizontal_spacing": 60.0}
        if centre is not None:
            given |= {"latref0": centre, "lonref0": 20.0}
        south = (centre or latitude) - 300.0 / M_PER_DEGREE
        geocentric = np.degrees(np.arctan(0.993277 * np.tan(np.radians([*lat, south]))))
        far = arc(geocentric[:-1], st["longitude"], geocentric[-1], 20.0).max()
        reach = real_core._reach(st, given)
        assert far * M_PER_DEGREE < reach < 1.02 * far * M_PER_DEGREE + 1000

    def test_one_station_far_from_the_others(self):
        """The table reaches as far as two stations are apart, not twice as far as
        one is from the middle, which is too much for its size."""
        lon = [*(np.arange(-4, 5) / 100), 0.9]
        st = pd.DataFrame(
            {
                "network": "XX",
                "station": [f"S{i}" for i in range(10)],
                "latitude": 0.0,
                "longitude": lon,
                "elevation": 0.0,
            }
        )
        pk = st.assign(phase_hint="P", time=pd.Timestamp("2024-01-01T01:00:00"))
        out = real.associate(
            pk, st, LAYERS, search_radius=500.0, depth_max=20e3
        ).catalog
        assert len(out.events) == 1 and len(out.picks) == 9
        # So fine a grid of 100 km does not go to 40 km.
        with pytest.raises(ValueError, match="too small for travel times out to"):
            real.associate(pk, st, LAYERS, search_radius=500.0)

    def test_other_models(self):
        for bad in (6000.0, layers_dataset(MODEL.to_frame())):
            with pytest.raises(TypeError, match=r"layered_model\(\)"):
                real.associate(Unreadable(), None, bad, **WIDE)


class TestTables:
    """Travel-time tables in the binding."""

    def test_taups_angles_give_the_vertical_slownesses(self):
        """REAL's table script derives them from the takeoff angles; those of
        vertical rays (distance 0) come from the nearest ray."""
        own = constant_table()
        for phase in "PS":
            rows = own[own["phase"] == phase]
            # (horizontal rays: -p / tan(90 degrees), about 1e-20 s/m)
            np.testing.assert_allclose(
                real_core._vertical_slowness(rows),
                rows["vertical_slowness"],
                rtol=1e-12,
                atol=1e-18,
            )

    def test_vertical_rays_take_a_ray_with_an_arrival(self):
        """The node next to a vertical ray has none here (and a zero ray
        parameter), so the one after it gives the slowness."""
        t = constant_table(10_000.0, 10_000.0)
        node = (t["distance"] == 1_000.0) & (t["depth"] == 5_000.0)
        t = t.assign(
            travel_time=t["travel_time"].mask(node),
            ray_parameter=t["ray_parameter"].mask(node, 0.0),
        )
        for phase, v in (("P", VP), ("S", VS)):
            rows = t[t["phase"] == phase]
            at = (rows["distance"] == 0.0) & (rows["depth"] == 5_000.0)
            [slowness] = real_core._vertical_slowness(rows)[at]
            assert slowness == pytest.approx(1 / v)

    def test_taups_table_finds_the_events_of_straight_rays(self, table_case):
        """At the same nodes; the refined origins differ by the sphere's few ms
        (well within a grid step of 2.5 km), with an RMS within 0.01 s. The
        source slowness of a vertical ray on TauP's sphere is (r / R) / v: the
        factor that REAL's -p / tan i carries at every other node."""
        t = taup.travel_time_table(MODEL, distance_max=150_000.0, depth_max=30_000.0)
        slowness = []
        for phase, v in (("P", VP), ("S", VS)):
            rows = t[t["phase"] == phase]
            slowness.append(real_core._vertical_slowness(rows))
            zero = (rows["distance"] == 0.0) & (rows["depth"] > 0.0)
            assert zero.sum() == 30
            r = 6_371_000.0 - rows["depth"][zero]
            np.testing.assert_allclose(
                slowness[-1][zero], r / 6_371_000.0 / v, rtol=1e-9
            )
        t = t.assign(vertical_slowness=np.concatenate(slowness))
        own, st = constant_table(), stations()
        near = _events_at(st, [3, 12, 21])
        for s, p, n in ((*table_case, 6), (st, near, 3)):
            a, b = associate(s, p, own), associate(s, p, t)
            assert len(a["time"]) == len(b["time"]) == n
            for k in ("grid_latitude", "grid_longitude", "grid_depth"):
                np.testing.assert_array_equal(a[k], b[k], err_msg=k)
            for k, tol in (
                ("grid_time", 0.01),
                ("latitude", 0.005),
                ("longitude", 0.005),
                ("depth", 1000.0),
                ("time", 0.1),
            ):
                np.testing.assert_allclose(a[k], b[k], rtol=0, atol=tol, err_msg=k)
            assert (b["rms"] <= a["rms"] + 0.01).all()

    def test_missing_arrivals_inside_the_network(self, table_case):
        """S arrives only within 20 km: stations farther have no S pick,
        and every residual of the refined origins is that of a predicted
        time (the relocation never takes a trial that loses a pick)."""
        st, pk = table_case
        t = constant_table()
        near = (t["phase"] == "P") | (t["distance"] <= 20_000.0)
        gap = t.assign(travel_time=t["travel_time"].where(near))
        full, out = associate(st, pk, t), associate(st, pk, gap)
        assert len(out["time"]) == 6
        s = out["pick_phase"] == 1
        assert 0 < s.sum() < (full["pick_phase"] == 1).sum()
        assert out["pick_distance"][s].max() < 25_000.0
        assert np.isfinite(out["pick_residual"]).all() and np.isfinite(out["rms"]).all()
        # P arrives only within 20 km, S everywhere: an S pick needs its P
        # time (REAL's S window follows it), so neither phase comes from
        # farther stations
        p_near = (t["phase"] == "S") | (t["distance"] <= 20_000.0)
        no_p = associate(
            st,
            pk,
            t.assign(travel_time=t["travel_time"].where(p_near)),
            min_s_picks=2,
            min_p_and_s_picks=2,
        )
        assert len(no_p["time"]) == 6
        s = no_p["pick_phase"] == 1
        assert 0 < s.sum() < (full["pick_phase"] == 1).sum()
        assert no_p["pick_distance"].max() < 25_000.0
        # no arrival above 6 km but P within 3.5 km: the event's grid node
        # is deep; its relocation stays where every pick has a time (the
        # nearest node at 6 km or deeper: the table is read at its
        # nearest node)
        one, _ = picks(stations(), 1)
        deep = t.assign(
            travel_time=t["travel_time"].where(
                (t["depth"] >= 6_000.0)
                | ((t["distance"] <= 3_500.0) & (t["phase"] == "P"))
            )
        )
        out = associate(stations(), one, deep)
        assert len(out["time"]) == 1
        assert np.isfinite(out["pick_residual"]).all()
        assert out["depth"][0] >= 5_500.0
        with pytest.raises(ValueError, match="nodes without an arrival"):
            associate(st, pk, gap, legacy_real=True)

    def test_relocation_starts_where_the_picks_were_selected(self):
        """The spacing puts a station's distance from the grid node on the
        midpoint of nodes 23 and 24 (found by review), and node 24 has no S:
        the relocation must start from the node's own longitude (a wrap
        that rounds it moved the station to node 24, and the event came
        back with a NaN residual)."""
        st = stations()
        pk, _ = picks(st, 1)
        dx = 969.7779151499745
        t = constant_table(103 * dx, 20 * dx, dx)
        gap = t.assign(
            travel_time=t["travel_time"].where(
                (t["distance"].round() != round(24 * dx)) | (t["phase"] == "P")
            )
        )
        for number in (0, 1, 2):
            out = associate(
                st, pk, gap, search_radius=1.0, max_depth=19_000.0,
                latref0=42.0, lonref0=13.1, latitude_center=42.0, SAnum=number,
            )  # fmt: skip
            assert len(out["pick_row"]) == 47
            assert np.isfinite(out["pick_residual"]).all()
            assert np.isfinite(out["rms"]).all()

    def test_beyond_the_table(self, table_case):
        """The cutoff stays as given: a table that ends before it has no times
        for the stations beyond, which take no part."""
        t = constant_table()
        same = associate(*table_case, t, max_station_distance=150_000.0)
        out = associate(*table_case, t, max_station_distance=151_000.0)
        assert out["resolved"]["max_station_distance"] == pytest.approx(151_000.0)
        assert len(out["time"]) == len(same["time"])

    def test_times_on_any_scale(self):
        """S picks at stations without a P pick count on any time scale
        (REAL's -100 s sentinel bound them to times after midnight)."""
        st = stations()
        pk, _ = picks(st, 1)
        keep = pk[pk["phase"].eq("S") | pk["station"].isin(st["id"][:10])]
        for offset in (0.0, -1000.0, 1.7e9):
            moved = keep.assign(time=keep["time"] + offset)
            out = associate(st, moved, constant_table())
            assert (int(out["n_p"].sum()), int(out["n_s"].sum())) == (10, 25)


class TestLegacy:
    def test_finds_the_events(self, synthetic, layered):
        """REAL's own limit on the nearest station, and its way of reading a
        table, included."""
        for (ds, pk), model in ((synthetic, V), (layered, LAYERS)):
            ev = real.legacy.associate(pk, ds.inventory, model, **WIDE).catalog
            assert len(ev.events) == 6
            epi, _, dt = _errors(ev.origins, ds.truth)
            assert epi.max() < 2_000 and np.abs(dt).max() < 0.3

    def test_late_picks_are_left_out_with_a_warning(self, table_case):
        st, pk = table_case
        late = pk["time"] > pk["time"].median()
        moved = pk.assign(time=pk["time"].where(~late, pk["time"] + 32 * 86_400.0))
        given = pick_table(moved), named_stations(st), V
        assert len(real.associate(*given, **WIDE).catalog.events) == 6
        with pytest.warns(PickSkippedWarning, match="2,700,000 s"):
            ev = real.legacy.associate(*given, **WIDE).catalog
        assert 0 < len(ev.events) < 6


def test_the_grid_of_a_search_is_what_the_table_covers(monkeypatch, layered):
    """Its nodes are at half the finer spacing, its bottom at ``depth_max``, and
    no station is farther from a source than it reaches."""
    ds, pk = layered
    made = []

    def spy(*args, **kwargs):
        made.append((kwargs, taup.travel_time_table(*args, **kwargs)))
        return made[-1][1]

    monkeypatch.setattr(real_core, "travel_time_table", spy)
    for options, spacing in (
        ({}, 1000.0),
        ({"horizontal_spacing": 1500.0, "min_picks": 30}, 750.0),
        ({"depth_max": 0.0, "depth_spacing": 500.0}, 250.0),
    ):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            real.associate(pk, ds.inventory, LAYERS, **WIDE, **options)
        kwargs, table = made.pop()
        assert kwargs["grid_spacing"] == spacing
        assert table["depth"].max() >= options.get("depth_max", 40e3)
        st = station_table(ds.inventory)
        apart = [
            gps2dist_azimuth(a.latitude, a.longitude, st["latitude"], st["longitude"])[
                0
            ].max()
            for a in st.itertuples()
        ]
        reach = max(apart) + np.sqrt(2) * WIDE["search_radius"]
        assert table["distance"].max() >= reach
        assert np.isfinite(node_grid(table, "P").to_numpy()).all()


def test_constant_table_is_the_bindings_rays(table_case):
    """The tests' own table."""
    a = associate(*table_case, constant_table())
    b = _real.associate(**arrays(*table_case), model=V, **FAST)
    assert len(a["time"]) == len(b["time"]) == 6
    np.testing.assert_allclose(a["latitude"], b["latitude"], atol=0.01)
