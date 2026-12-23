"""The Python API of :mod:`seis.associate.real` against synthetic truth."""

from __future__ import annotations

import io
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from real_helpers import FAST, M_PER_DEGREE, VP, VS, WIDE, arc, arrays, picks, stations
from shared import layers_dataset, make_synthetic, node_grid

import seis.associate.real as real
from seis import core, taup
from seis.associate.real import core as real_core
from seis.associate.real import io as rio
from seis.core.geo import gps2dist_azimuth
from seis.core.velocity import layered_model
from seis.warnings import (
    MissingElevationWarning,
    MissingStationWarning,
    PickSkippedWarning,
)

MODEL = layered_model([0.0], [VP], [VS])


@pytest.fixture(scope="module")
def synthetic():
    ds = make_synthetic(n_events=6, n_stations=16, model=MODEL)
    pk = core.to_tables(ds.catalog).picks.drop(columns="event_id")
    return ds, pk


@pytest.fixture(scope="module")
def table_case():
    st = stations()
    pk, ev = picks(st, 6, false_picks=30)
    return st, pk, ev


def _at(table: pd.DataFrame, node: dict) -> pd.Series:
    """Where ``table`` has the labels of ``node`` (phase, distance, depth)."""
    return (table[list(node)] == pd.Series(node)).all(axis=1)


def _without_attrs(table: pd.DataFrame) -> pd.DataFrame:
    table = table.copy()
    table.attrs = {}
    return table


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
    def test_recovers_the_events(self, synthetic):
        ds, pk = synthetic
        ev = real.associate(pk, ds.inventory, (VP, VS), **WIDE)
        assert len(ev.events) == 6
        assert len(ev.arrivals) == len(pk)
        epi, dep, dt = _errors(ev.origins, ds.truth)
        assert epi.max() < 500 and dep.max() < 1_000 and np.abs(dt).max() < 0.05
        o = ev.origins
        assert (o["evaluation_mode"] == "automatic").all()
        assert (o["associated_phase_count"] == 32).all()
        assert (o["associated_station_count"] == 16).all()
        assert (o["standard_error"] < 0.05).all()
        assert ev.events["event_id"].str.startswith("smi:local/seis/real/").all()
        a = ev.arrivals
        assert set(a["phase"]) == {"P", "S"}
        assert (a["distance"] > 0).all() and a["azimuth"].between(0, 360).all()
        assert np.abs(a["time_residual"]).max() < 0.1

    def test_same_ids_every_run(self, synthetic):
        ds, pk = synthetic
        a = real.associate(pk, ds.inventory, (VP, VS), **WIDE)
        b = real.associate(
            pk.sample(frac=1, random_state=3), ds.inventory, (VP, VS), **WIDE
        )
        assert list(a.events["event_id"]) == list(b.events["event_id"])

    def test_constant_model(self, synthetic):
        ds, pk = synthetic
        a = real.associate(pk, ds.inventory, MODEL, **WIDE)
        b = real.associate(pk, ds.inventory, (VP, VS), **WIDE)
        cols = ["time", "latitude", "longitude", "depth", "standard_error"]
        pd.testing.assert_frame_equal(a.origins[cols], b.origins[cols])

    def test_travel_time_table(self, synthetic):
        ds, pk = synthetic
        table = real.travel_time_table(
            (VP, VS), max_distance=150_000.0, max_depth=30_000.0
        )
        ev = real.associate(pk, ds.inventory, table, **WIDE)
        assert len(ev.events) == 6
        epi, dep, _ = _errors(ev.origins, ds.truth)
        assert epi.max() < 1_000 and dep.max() < 2_000

    def test_layered_models_take_their_table(self, synthetic):
        ds, pk = synthetic
        layered = layered_model([0.0, 10_000.0], [5_000.0, 6_500.0], [2_900.0, 3_700.0])
        with pytest.raises(ValueError, match=r"seis\.taup\.travel_time_table"):
            real.associate(pk, ds.inventory, layered, **WIDE)
        with pytest.raises(ValueError, match=r"seis\.taup\.travel_time_table"):
            real.travel_time_table(layered, max_distance=1e5, max_depth=1e4)
        table = taup.travel_time_table(
            layered, max_distance=60_000.0, max_depth=20_000.0
        )
        out = real.associate(pk, ds.inventory, table, vp0=5_000.0, vs0=2_900.0, **FAST)
        assert len(out.events) > 0

    def test_rejects_other_models(self, synthetic):
        ds, pk = synthetic
        with pytest.raises(TypeError, match="velocity_model"):
            real.associate(pk, ds.inventory, 6000.0, **WIDE)
        with pytest.raises(TypeError, match="velocity_model"):
            real.travel_time_table(6000.0, max_distance=1e5, max_depth=1e4)
        old = layers_dataset(layered_model([0.0], [VP], [VS]))
        with pytest.raises(TypeError, match=r"seis\.core\.velocity\.layered_model"):
            real.associate(pk, ds.inventory, old, **WIDE)
        with pytest.raises(TypeError, match=r"seis\.core\.velocity\.layered_model"):
            real.travel_time_table(old, max_distance=1e5, max_depth=1e4)
        bad = pd.DataFrame({"time": [0.0, 1.0], "depth": [0.0, 1.0]})
        with pytest.raises(ValueError, match="travel-time table"):
            real.associate(pk, ds.inventory, bad, **WIDE)

    def test_unknown_and_bad_settings(self, synthetic):
        ds, pk = synthetic
        with pytest.raises(TypeError, match="nonsense"):
            real.associate(pk, ds.inventory, (VP, VS), nonsense=1, **WIDE)
        with pytest.raises(ValueError):
            real.associate(pk, ds.inventory, (VP, VS), std0=-1.0, **WIDE)

    def test_settings_pass_through(self, synthetic):
        ds, pk = synthetic
        ev = real.associate(pk, ds.inventory, (VP, VS), min_picks=40, **WIDE)
        assert len(ev.events) == 0
        ev = real.associate(
            pk, ds.inventory, (VP, VS), sanum=0, legacy_real=True, **WIDE
        )
        assert len(ev.events) == 6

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
            ev = real.associate(both, ds.inventory, (VP, VS), **WIDE)
        assert len(ev.events) == 6

    def test_no_usable_picks(self, synthetic):
        ds, pk = synthetic
        ev = real.associate(pk.iloc[:0], ds.inventory, (VP, VS), **WIDE)
        assert len(ev.events) == 0
        lost = pk.assign(station="NOPE")
        with pytest.warns(MissingStationWarning):
            ev = real.associate(lost, ds.inventory, (VP, VS), **WIDE)
        assert len(ev.events) == 0

    def test_requires_columns(self, synthetic):
        ds, pk = synthetic
        with pytest.raises(ValueError, match="phase_hint"):
            real.associate(
                pk.drop(columns="phase_hint"), ds.inventory, (VP, VS), **WIDE
            )

    def test_probability_weights(self, synthetic):
        ds, pk = synthetic
        w = pk.assign(probability=np.where(np.arange(len(pk)) % 2, 0.5, np.nan))
        ev = real.associate(w, ds.inventory, (VP, VS), **WIDE)
        assert len(ev.events) == 6

    def test_catalog_round_trip(self, synthetic):
        ds, pk = synthetic
        cat = core.to_catalog(real.associate(pk, ds.inventory, (VP, VS), **WIDE))
        assert len(cat) == 6 and len(cat[0].picks) == 32


class TestTables:
    def test_events_and_assignments(self, table_case):
        st, pk, truth = table_case
        events, assignments = real.associate_tables(pk, st, (VP, VS), **FAST)
        assert len(events) == 6
        assert list(events.columns[:5]) == [
            "idx",
            "time",
            "latitude",
            "longitude",
            "depth",
        ]
        assert events["time"].dtype == "datetime64[ns]"
        seconds = (events["time"] - events["time"].dt.floor("D")).dt.total_seconds()
        np.testing.assert_allclose(seconds, truth["time"], atol=0.05)
        assert set(assignments["event_idx"]) == set(range(6))
        assert {"station", "phase", "time", "residual", "distance"} <= set(
            assignments.columns
        )
        np.testing.assert_array_equal(
            assignments["time"].to_numpy(),
            pk["time"].to_numpy()[assignments["pick_idx"]],
        )

    def test_codes_and_probability(self, table_case):
        st, pk, _ = table_case
        a = real.associate_tables(
            pk, st.drop(columns=["network", "code"]), (VP, VS), **FAST
        )
        b = real.associate_tables(pk.assign(probability=1.0), st, (VP, VS), **FAST)
        pd.testing.assert_frame_equal(a[0], b[0])

    def test_rejected_picks_and_missing_elevations(self, table_case):
        """Rejected picks are left out, a station without an elevation is at
        sea level; a warning counts each."""
        st, pk, _ = table_case
        status = np.where(np.arange(len(pk)) < 3, "rejected", "")
        first = st["id"] == pk["station"].iloc[-1]
        sea = st.assign(elevation=st["elevation"].mask(first, 0.0))
        with pytest.warns(PickSkippedWarning, match=r"^3 pick\(s\) with the eval"):
            events, assignments = real.associate_tables(
                pk.assign(evaluation_status=status), sea, (VP, VS), **FAST
            )
        assert len(assignments) and not {0, 1, 2} & set(assignments["pick_idx"])
        nan = st.assign(elevation=st["elevation"].mask(first))
        with pytest.warns(MissingElevationWarning, match=r"^1 station"):
            same, _ = real.associate_tables(pk.iloc[3:], nan, (VP, VS), **FAST)
        pd.testing.assert_frame_equal(same, events)

    def test_rejects(self, table_case):
        st, pk, _ = table_case
        with pytest.raises(ValueError, match="unique"):
            real.associate_tables(pk, pd.concat([st, st.iloc[:1]]), (VP, VS), **WIDE)
        with pytest.raises(ValueError, match="elevation"):
            real.associate_tables(pk, st.drop(columns="elevation"), (VP, VS), **WIDE)
        with pytest.raises(TypeError, match="nonsense"):
            real.associate_tables(pk, st, (VP, VS), nonsense=1, **WIDE)

    def test_warnings(self, table_case):
        st, pk, _ = table_case
        bad = pd.concat(
            [
                pk,
                pd.DataFrame(
                    {
                        "station": ["NOPE", st["id"][0]],
                        "phase": ["P", "X"],
                        "time": [150.0, 150.0],
                    }
                ),
            ],
            ignore_index=True,
        )
        with (
            pytest.warns(MissingStationWarning),
            pytest.warns(PickSkippedWarning),
        ):
            events, _ = real.associate_tables(bad, st, (VP, VS), **FAST)
        assert len(events) == 6

    def test_no_picks(self, table_case):
        st, pk, _ = table_case
        events, assignments = real.associate_tables(pk.iloc[:0], st, (VP, VS), **WIDE)
        assert len(events) == 0 and len(assignments) == 0


class TestArrays:
    def test_dict(self, table_case):
        st, pk, _ = table_case
        out = real.associate_arrays(**arrays(st, pk), velocity_model=(VP, VS), **FAST)
        assert len(out["time"]) == 6 and "resolved" in out
        assert out["resolved"]["search_radius"] == FAST["search_radius"]

    def test_zero_copy(self, table_case):
        st, pk, _ = table_case
        a = arrays(st, pk)
        out = real.associate_arrays(
            **a, velocity_model=(VP, VS), **FAST, _debug_input_addresses=True
        )
        for name, arr in a.items():
            assert out["_input_addresses"][name] == arr.ctypes.data, name

    def test_table_attributes_give_window_velocities(self, table_case):
        st, pk, _ = table_case
        table = real.travel_time_table(
            (VP, VS), max_distance=150_000.0, max_depth=30_000.0
        )
        out = real.associate_arrays(**arrays(st, pk), velocity_model=table, **FAST)
        assert out["resolved"]["vp0"] == pytest.approx(VP)
        bare = _without_attrs(table)
        with pytest.raises(ValueError, match="vp0"):
            real.associate_arrays(**arrays(st, pk), velocity_model=bare, **FAST)
        out = real.associate_arrays(
            **arrays(st, pk), velocity_model=bare, vp0=VP, vs0=VS, **FAST
        )
        assert len(out["time"]) == 6


class TestTravelTimeTable:
    def test_straight_rays(self):
        t = real.travel_time_table(
            (VP, VS), max_distance=10_000.0, max_depth=5_000.0,
            distance_spacing=2_000.0, depth_spacing=2_500.0,
        )  # fmt: skip
        # phase by phase and depth by depth over the distances
        nodes = pd.MultiIndex.from_product(
            [["P", "S"], np.arange(3) * 2_500.0, np.arange(6) * 2_000.0]
        )
        t = t.set_index(["phase", "depth", "distance"])
        assert t.index.equals(nodes)
        assert t.time["P", 0.0, 10_000.0] == pytest.approx(10_000 / VP)
        assert t.ray_parameter["S", 0.0, 4_000.0] == pytest.approx(1 / VS)
        node = t.loc["P", 5_000.0, 0.0]
        assert node.vertical_slowness == pytest.approx(1 / VP)
        assert node.takeoff_angle == 180.0 and node.incidence_angle == 0.0
        assert t.ray_parameter["P", 0.0, 0.0] == 0.0
        node = t.loc["S", 5_000.0, 10_000.0]
        assert node.incidence_angle == pytest.approx(np.degrees(np.arctan2(10, 5)))
        assert t.attrs["vs0"] == VS

    def test_taup_layout(self):
        """A table of seis.taup's layout (time, ray_parameter and the angles,
        no vertical slowness) gives the same events and origins: REAL
        derives the vertical slownesses from the takeoff angles, and those
        of vertical rays (distance 0) from the nearest ray."""
        own = real.travel_time_table(
            (VP, VS), max_distance=150_000.0, max_depth=30_000.0
        )
        layout = _without_attrs(own.drop(columns="vertical_slowness"))
        # an extra phase, and the rows in another order
        extra = layout[layout["phase"] == "P"].assign(phase="Pn")
        layout = pd.concat([layout, extra]).sample(frac=1.0, random_state=0)
        derived = np.concatenate(
            [
                real_core._vertical_slowness(rows)
                for rows in real_core._table_rows(layout).values()
            ]
        )
        # (horizontal rays: -p / tan(90 degrees), about 1e-20 s/m)
        np.testing.assert_allclose(
            derived, own["vertical_slowness"], rtol=1e-12, atol=1e-18
        )
        at = node_grid(own, "P", "vertical_slowness")
        assert at.loc[0.0, 5_000.0] == 1 / VP
        # events within 100 m of stations, where the distance-0 nodes count
        st = stations()
        pk = _events_at(st, [3, 12, 21])
        kw = {**FAST, "vp0": VP, "vs0": VS}
        a = real.associate_arrays(**arrays(st, pk), velocity_model=own, **kw)
        b = real.associate_arrays(**arrays(st, pk), velocity_model=layout, **kw)
        assert len(a["time"]) == len(b["time"]) == 3
        for k in ("grid_depth", "grid_time", "latitude", "longitude", "depth", "rms"):
            np.testing.assert_allclose(a[k], b[k], rtol=1e-9, atol=1e-9, err_msg=k)

    def test_seis_taup_tables(self, table_case):
        """A table of `seis.taup.travel_time_table()` plugs in as it is. Its
        vertical rays (distance 0, no ray parameter) get the source slowness
        p / sin i of the nearest ray, which on TauP's sphere is (r / R) / v:
        the factor that REAL's -p / tan i carries at every other node. It
        finds the events of REAL's straight-ray table, at the same nodes; the
        refined origins differ by the sphere's few ms (well within a grid
        step of 2.5 km), with an RMS within 0.01 s."""
        t = taup.travel_time_table(MODEL, max_distance=150_000.0, max_depth=30_000.0)
        for phase, v in (("P", VP), ("S", VS)):
            rows = real_core._table_rows(t)[phase]
            zero = (rows["distance"] == 0.0) & (rows["depth"] > 0.0)
            at_zero = real_core._vertical_slowness(rows)[zero]
            r = 6_371_000.0 - rows["depth"][zero]
            assert len(at_zero) == 30
            np.testing.assert_allclose(at_zero, r / 6_371_000.0 / v, rtol=1e-9)
        own = real.travel_time_table(
            (VP, VS), max_distance=150_000.0, max_depth=30_000.0
        )
        kw = {**FAST, "vp0": VP, "vs0": VS}
        st, pk, _ = table_case
        near = _events_at(stations(), [3, 12, 21])
        for s, p, n in ((st, pk, 6), (stations(), near, 3)):
            a = real.associate_arrays(**arrays(s, p), velocity_model=own, **kw)
            b = real.associate_arrays(**arrays(s, p), velocity_model=t, **kw)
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

    def test_nodes_without_an_arrival(self, table_case):
        st, pk, _ = table_case
        t = real.travel_time_table((VP, VS), max_distance=150_000.0, max_depth=30_000.0)
        node = {"phase": "S", "distance": 150_000.0, "depth": 20_000.0}
        gap = t.assign(time=t["time"].mask(_at(t, node)))
        out = real.associate_arrays(**arrays(st, pk), velocity_model=gap, **FAST)
        assert len(out["time"]) == 6
        with pytest.raises(ValueError, match="S time is nan at distance 150000 m"):
            real.associate_arrays(
                **arrays(st, pk), velocity_model=gap, legacy_real=True, **FAST
            )
        with pytest.raises(ValueError, match="REAL has no node"):
            rio.write_travel_time_table(gap, io.BytesIO())
        bad = t.assign(ray_parameter=t["ray_parameter"].mask(_at(t, node), np.inf))
        with pytest.raises(ValueError, match="S ray_parameter is inf at distance"):
            real.associate_arrays(**arrays(st, pk), velocity_model=bad, **FAST)
        bad = t.assign(depth=t["depth"].where(t["depth"] < 30_000.0))
        with pytest.raises(ValueError, match="depth must be finite"):
            real.associate_arrays(**arrays(st, pk), velocity_model=bad, **FAST)

    def test_missing_arrivals_inside_the_network(self, table_case):
        """S arrives only within 20 km: stations farther have no S pick,
        and every residual of the refined origins is that of a predicted
        time (the relocation never takes a trial that loses a pick)."""
        st, pk, _ = table_case
        t = real.travel_time_table((VP, VS), max_distance=150_000.0, max_depth=30_000.0)
        near = (t["phase"] == "P") | (t["distance"] <= 20_000.0)
        gap = t.assign(time=t["time"].where(near))
        full = real.associate_arrays(**arrays(st, pk), velocity_model=t, **FAST)
        out = real.associate_arrays(**arrays(st, pk), velocity_model=gap, **FAST)
        assert len(out["time"]) == 6
        s = out["pick_phase"] == 1
        assert 0 < s.sum() < (full["pick_phase"] == 1).sum()
        assert out["pick_distance"][s].max() < 25_000.0
        assert np.isfinite(out["pick_residual"]).all() and np.isfinite(out["rms"]).all()
        # P arrives only within 20 km, S everywhere: an S pick needs its P
        # time (REAL's S window follows it), so neither phase comes from
        # farther stations
        p_near = (t["phase"] == "S") | (t["distance"] <= 20_000.0)
        no_p = real.associate_arrays(
            **arrays(st, pk), velocity_model=t.assign(time=t["time"].where(p_near)),
            **FAST,
        )  # fmt: skip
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
            time=t["time"].where(
                (t["depth"] >= 6_000.0)
                | ((t["distance"] <= 3_500.0) & (t["phase"] == "P"))
            )
        )
        out = real.associate_arrays(
            **arrays(stations(), one), velocity_model=deep, **FAST
        )
        assert len(out["time"]) == 1
        assert np.isfinite(out["pick_residual"]).all()
        assert out["depth"][0] >= 5_500.0

    def test_relocation_starts_where_the_picks_were_selected(self, monkeypatch):
        """The spacing puts a station's distance from the grid node on the
        midpoint of nodes 23 and 24 (found by review), and node 24 has no S:
        the relocation must start from the node's own longitude (a wrap
        that rounds it moved the station to node 24, and the event came
        back with a NaN residual)."""
        monkeypatch.setattr(real_core, "_SHORTEST_RADIUS", 1.0)  # (one node)
        st = stations()
        pk, _ = picks(st, 1)
        dx = 969.7779151499745
        t = real.travel_time_table(
            (VP, VS), max_distance=100_000.0, max_depth=20_000.0, distance_spacing=dx
        )
        gap = t.assign(
            time=t["time"].where((t["distance"] != 24 * dx) | (t["phase"] == "P"))
        )
        for sanum in (0, 1, 2):
            out = real.associate_arrays(
                **arrays(st, pk), velocity_model=gap, vp0=VP, vs0=VS,
                **{**FAST, "search_radius": 1.0, "search_center": (42.0, 13.1),
                   "latitude_center": 42.0, "sanum": sanum},
            )  # fmt: skip
            assert len(out["pick_row"]) == 47
            assert np.isfinite(out["pick_residual"]).all()
            assert np.isfinite(out["rms"]).all()

    def test_table_checks(self, table_case):
        st, pk, _ = table_case
        t = real.travel_time_table((VP, VS), max_distance=150_000.0, max_depth=30_000.0)
        taup = t.drop(columns="vertical_slowness")
        node = {"phase": "P", "distance": 1_000.0, "depth": 5_000.0}
        bad = taup.assign(
            takeoff_angle=taup["takeoff_angle"].mask(_at(t, node), np.inf)
        )
        with pytest.raises(
            ValueError, match="P takeoff_angle is inf at distance 1000 m"
        ):
            real.associate_arrays(**arrays(st, pk), velocity_model=bad, **FAST)
        for name in ("phase", "distance", "depth", "time", "ray_parameter"):
            with pytest.raises(ValueError, match=f"has no column {name}$"):
                real.associate_arrays(
                    **arrays(st, pk), velocity_model=t.drop(columns=name), **FAST
                )
        at = r"P at distance 1000 m and depth 5000 m"
        for bad, match in (
            (t[~_at(t, node)], f"not a full grid: it has no row of {at}"),
            (pd.concat([t, t[_at(t, node)]]), f"more than one row of {at}"),
            (pd.concat([t, t[t["phase"] == "P"].tail(1)]), "more than one row of P"),
            (pd.concat([t, t[t["phase"] == "S"].tail(1)]), "more than one row of S"),
            (t[(t["phase"] == "P") | (t["depth"] < 30_000.0)], "no row of S at dist"),
        ):
            with pytest.raises(ValueError, match=match):
                real.associate_arrays(**arrays(st, pk), velocity_model=bad, **FAST)
        # the cutoff at the table's own reach, rounded apart in degrees
        out = real.associate_arrays(
            **arrays(st, pk), velocity_model=t, max_station_distance=150_000.0,
            **FAST,
        )  # fmt: skip
        assert out["resolved"]["max_station_distance"] == pytest.approx(150_000.0)
        with pytest.raises(ValueError, match="beyond the travel-time table"):
            real.associate_arrays(
                **arrays(st, pk), velocity_model=t,
                max_station_distance=151_000.0, **FAST,
            )  # fmt: skip
        # a table too large is refused before it is read
        big = pd.DataFrame(
            {
                "phase": np.repeat(["P", "S"], 2048 * 1024),
                "distance": np.tile(np.arange(2048.0), 2 * 1024),
                "depth": np.tile(np.repeat(np.arange(1024.0), 2048), 2),
            }
        ).assign(time=1.0, ray_parameter=1.0, vertical_slowness=1.0)
        with pytest.raises(ValueError, match="nodes; at most"):
            real.associate_arrays(**arrays(st, pk), velocity_model=big, **FAST)

    def test_vertical_rays_take_a_ray_with_an_arrival(self):
        """The nearest ray of a vertical one must have an arrival: here the
        node next to it has none (and a zero ray parameter), so the one
        after it gives the slowness."""
        t = real.travel_time_table((VP, VS), max_distance=10_000.0, max_depth=10_000.0)
        node = (t["distance"] == 1_000.0) & (t["depth"] == 5_000.0)
        taup = t.drop(columns="vertical_slowness").assign(
            time=t["time"].mask(node), ray_parameter=t["ray_parameter"].mask(node, 0.0)
        )
        at = {"distance": 0.0, "depth": 5_000.0}
        for phase, v in (("P", VP), ("S", VS)):
            rows = real_core._table_rows(taup)[phase]
            [slowness] = real_core._vertical_slowness(rows)[_at(rows, at)]
            assert slowness == pytest.approx(1 / v)

    def test_from_model(self):
        t = real.travel_time_table(MODEL, max_distance=4_000.0, max_depth=2_000.0)
        assert t.attrs["vp0"] == VP

    @pytest.mark.parametrize(
        "kw",
        [
            {"max_distance": -1.0},
            {"max_depth": np.nan},
            {"distance_spacing": 0.0},
            {"max_distance": 1e9, "distance_spacing": 1.0},
        ],
    )
    def test_rejects(self, kw):
        base = {"max_distance": 1e4, "max_depth": 1e4}
        with pytest.raises(ValueError):
            real.travel_time_table((VP, VS), **{**base, **kw})
        with pytest.raises(ValueError, match="velocities"):
            real.travel_time_table((VP, -1.0), **base)


def test_defaults_are_read_only():
    with pytest.raises(TypeError):
        real.DEFAULTS["std0"] = 1.0
    assert real.DEFAULTS["std0"] == 0.5


def test_warnings_quiet_for_clean_input(synthetic):
    ds, pk = synthetic
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        real.associate(pk, ds.inventory, (VP, VS), **WIDE)


def test_limits_are_read_only():
    assert real.LIMITS["max_grid_nodes"] > 0
    with pytest.raises(TypeError):
        real.LIMITS["max_grid_nodes"] = 1


class TestReviewFixes:
    def test_time_translation(self):
        """S picks at stations without a P pick count on any time scale
        (REAL's -100 s sentinel bound them to times after midnight)."""
        st = stations()
        pk, _ = picks(st, 1)
        keep_p = pk["phase"].eq("S") | pk["station"].isin(st["id"][:10])
        a = arrays(st, pk[keep_p])
        counts = []
        for offset in (0.0, -1000.0, 1.7e9):
            out = real.associate_arrays(
                **{**a, "pick_time": a["pick_time"] + offset},
                velocity_model=(VP, VS),
                **FAST,
            )
            counts.append((int(out["n_p"].sum()), int(out["n_s"].sum())))
        assert counts == [(10, 25)] * 3

    def test_distances_in_metres_and_quakeml_degrees(self, table_case):
        st, pk, _ = table_case
        out = real.associate_arrays(**arrays(st, pk), velocity_model=(VP, VS), **FAST)
        _, assignments = real.associate_tables(pk, st, (VP, VS), **FAST)
        np.testing.assert_allclose(assignments["distance"], out["pick_distance"])
        # the same distance as seis computes it (m), within the sphere's
        e = out["pick_event"]
        d, _, _ = gps2dist_azimuth(
            out["latitude"][e], out["longitude"][e],
            st["latitude"].to_numpy()[out["pick_station"]],
            st["longitude"].to_numpy()[out["pick_station"]],
        )  # fmt: skip
        np.testing.assert_allclose(out["pick_distance"], d, rtol=0.01)
        ds = make_synthetic(n_events=2, n_stations=16, model=MODEL)
        tables = real.associate(
            core.to_tables(ds.catalog).picks.drop(columns="event_id"),
            ds.inventory,
            (VP, VS),
            **WIDE,
        )
        arr = tables.arrivals
        assert 0 < arr["distance"].max() < 1.0  # degrees
        # the origin's gap is that of its own arrivals
        az = np.sort(arr["azimuth"].to_numpy()[arr["origin_id"] == arr["origin_id"][0]])
        gap = np.diff(np.append(az, az[0] + 360.0)).max()
        assert tables.origins["azimuthal_gap"].iloc[0] == pytest.approx(gap)

    @pytest.mark.parametrize(
        ("name", "value"),
        [("pick_station", 0.9), ("pick_phase", 0.9), ("pick_station", 2**70)],
    )
    def test_index_arrays_are_integers(self, table_case, name, value):
        st, pk, _ = table_case
        a = arrays(st, pk)
        bad = a[name].astype(object if value == 2**70 else float)
        bad[0] = bad[0] + value
        with pytest.raises(ValueError, match="integers"):
            real.associate_arrays(**{**a, name: bad}, velocity_model=(VP, VS), **WIDE)

    def test_picks_checked_without_stations(self):
        empty = np.array([], float)
        with pytest.raises(ValueError, match="not finite"):
            real.associate_arrays(
                empty, empty, empty, [np.nan], [3], [1], velocity_model=(VP, VS), **WIDE
            )
        with pytest.raises(ValueError, match="station"):
            real.associate_arrays(
                empty, empty, empty, [1.0], [3], [1], velocity_model=(VP, VS), **WIDE
            )
        out = real.associate_arrays(
            empty, empty, empty, empty, [], [], velocity_model=(VP, VS), **WIDE
        )
        assert len(out["time"]) == 0

    def test_every_table_column_is_checked(self):
        t = real.travel_time_table((VP, VS), max_distance=1e4, max_depth=1e4)
        for bad, match in (
            (t.drop(columns=["vertical_slowness", "takeoff_angle"]), "takeoff_angle"),
            (t[t["phase"] == "P"], "no phase"),
            (t.drop(columns=["phase", "time"]), "no column phase, time$"),
        ):
            with pytest.raises(ValueError, match=match):
                real.associate_arrays(
                    [42.0], [13.0], [0.0], [], [], [], velocity_model=bad, **WIDE
                )


class TestSecondReview:
    def test_legacy_drops_late_picks_with_a_warning(self, table_case, synthetic):
        st, pk, _ = table_case
        late = pk["time"] > pk["time"].median()
        moved = pk.assign(time=pk["time"].where(~late, pk["time"] + 32 * 86_400.0))
        events, _ = real.associate_tables(moved, st, (VP, VS), **FAST)
        assert len(events) == 6
        with pytest.warns(PickSkippedWarning, match="2,700,000 s"):
            events, _ = real.associate_tables(
                moved, st, (VP, VS), legacy_real=True, **FAST
            )
        assert 0 < len(events) < 6
        ds, picks = synthetic
        shifted = picks.assign(time=picks["time"] + pd.Timedelta(days=32))
        both = pd.concat([picks, shifted], ignore_index=True)
        with pytest.warns(PickSkippedWarning, match="2,700,000 s"):
            real.associate(both, ds.inventory, (VP, VS), legacy_real=True, **WIDE)

    def test_tables_and_inventory_take_the_same_stations(self, synthetic):
        """`associate_tables` takes the stations with picks, as `associate`
        does, so that quiet stations leave the defaults alone."""
        ds, picks = synthetic
        st = core.station_table(ds.inventory)
        st["id"] = st["network"] + "." + st["station"]
        quiet = st.iloc[:3].assign(
            id=["XX.Q1", "XX.Q2", "XX.Q3"], latitude=st["latitude"].max() + 1.0
        )
        pk = picks.assign(
            station=picks["network"] + "." + picks["station"], phase=picks["phase_hint"]
        )
        tables = real.associate(picks, ds.inventory, (VP, VS), **WIDE)
        for stations_table in (st, pd.concat([st, quiet], ignore_index=True)):
            events, _ = real.associate_tables(pk, stations_table, (VP, VS), **WIDE)
            o = tables.origins.sort_values("time").reset_index(drop=True)
            np.testing.assert_allclose(events["latitude"], o["latitude"], atol=1e-9)
            np.testing.assert_allclose(events["longitude"], o["longitude"], atol=1e-9)
            np.testing.assert_allclose(events["depth"], o["depth"], atol=1e-6)

    def test_one_skipped_pick_warning_and_broadcast_limits(self, table_case):
        st, pk, _ = table_case
        bad = pk.copy()
        bad.loc[0, "phase"] = "AMP"
        bad.loc[1, "time"] = bad.loc[1, "time"] + 32 * 86_400.0
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            real.associate_tables(bad, st, (VP, VS), legacy_real=True, **FAST)
        skipped = [w for w in caught if issubclass(w.category, PickSkippedWarning)]
        assert len(skipped) == 1
        assert "1 not P or S" in str(skipped[0].message)
        assert "1 more than 2,700,000 s" in str(skipped[0].message)
        a = arrays(st, pk)
        # each input alone, as an array or wrapped (no memory of its own,
        # which a conversion would allocate), and one more dimension
        n = real.LIMITS["max_broadcast_rows"] + 1
        wide = np.broadcast_to(0.0, n)
        for name in [*a, "pick_weight"]:
            for x in (wide, memoryview(wide), xr.DataArray(wide)):
                with pytest.raises(ValueError, match=f"{name} repeats one value"):
                    real.associate_arrays(
                        **{**a, name: x}, velocity_model=(VP, VS), **WIDE
                    )
            with pytest.raises(ValueError, match=f"{name}: must be one-dim"):
                real.associate_arrays(
                    **{**a, name: np.broadcast_to(0.0, (2, n))},
                    velocity_model=(VP, VS),
                    **WIDE,
                )
        late = {**a, "pick_time": a["pick_time"] + 2_700_000.0}
        with pytest.warns(PickSkippedWarning, match="2,700,000 s"):
            real.associate_arrays(
                **late, velocity_model=(VP, VS), legacy_real=True, **WIDE
            )
