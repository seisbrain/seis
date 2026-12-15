"""
Tests of the core helpers of the programs' Python APIs: ObsPy pick tables
and result objects, differential times, velocity models, travel times.
"""

from __future__ import annotations

import copy
import itertools
import math
import re
import warnings

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from _timing import best_time
from obsplus.events import schema as sc
from obspy import UTCDateTime
from obspy.core import event as ev
from shared import env_flag, requires_reference

import aseis
from aseis.core import events, programs, relative, select, traveltime, velocity
from aseis.core import tables as T
from aseis.core import warnings as aw
from aseis.core.velocity import (
    layer_nodes,
    layered_model,
    layered_model_from_table,
    layered_model_from_vp_vs,
    velocity_at,
)


class TestEvents:
    def test_pick_table(self, small_synthetic):
        table = events.pick_table(small_synthetic.catalog)
        assert list(table.columns) == events.PICK_COLUMNS
        assert len(table) == sum(len(e.picks) for e in small_synthetic.catalog.events)
        assert set(table["phase"]) == {"P", "S"}
        assert (
            len(events.pick_table(small_synthetic.catalog.events[0], phases=("S",)))
            == 6
        )

    def test_pick_table_arrivals_and_errors(self):
        pick = ev.Pick(
            waveform_id=ev.WaveformStreamID("XX", "A", None, None),
            time=UTCDateTime(0),
            time_errors=ev.QuantityError(lower_uncertainty=0.1, upper_uncertainty=0.3),
        )
        skipped = [
            ev.Pick(),
            ev.Pick(waveform_id=ev.WaveformStreamID("XX", "B"), phase_hint="Lg"),
        ]
        arrival = ev.Arrival(pick_id=pick.resource_id, phase="Pn", time_weight=0.5)
        event = ev.Event(
            picks=[pick, *skipped], origins=[ev.Origin(arrivals=[arrival])]
        )
        table = events.pick_table(event)
        row = table.iloc[0]
        assert len(table) == 1 and row["phase"] == "P" and row["phase_hint"] == "Pn"
        assert row["uncertainty"] == pytest.approx(0.2) and row["time_weight"] == 0.5
        assert row["location"] == "" and row["channel"] == ""

    def test_pick_table_need_origin(self):
        pick = ev.Pick(
            waveform_id=ev.WaveformStreamID("XX", "A"),
            time=UTCDateTime(0),
            phase_hint="P",
        )
        event = ev.Event(
            picks=[pick], origins=[ev.Origin(time=UTCDateTime(1500, 1, 1))]
        )
        # The default: an unreadable reference origin leaves the event out.
        with pytest.warns(aw.EventSkippedWarning):
            assert len(events.pick_table(event)) == 0
        with warnings.catch_warnings():
            warnings.simplefilter("error", aw.EventSkippedWarning)
            with pytest.warns(aw.TimeOutOfRangeWarning):
                table = events.pick_table(event, need_origin=False)
        assert table["pick_id"].tolist() == [pick.resource_id.id]

    def test_reference_origin(self):
        assert events.reference_origin(ev.Event()) is None
        a, b = ev.Origin(), ev.Origin()
        assert events.reference_origin(ev.Event(origins=[a, b])) is b
        event = ev.Event(origins=[a, b], preferred_origin_id=a.resource_id)
        assert events.reference_origin(event) is a

    def test_results(self):
        origin = events.make_origin(
            "prog",
            time=UTCDateTime(0),
            latitude=1.0,
            longitude=2.0,
            depth_km=3.0,
            comments=["hello"],
            depth_type="from location",
        )
        assert origin.depth == 3000.0 and origin.comments[0].text == "hello"
        two = events.make_origin(
            "prog",
            time=UTCDateTime(0),
            latitude=0,
            longitude=0,
            depth_km=0,
            comments=["a", "b"],
        )
        assert [c.text for c in two.comments] == ["a", "b"]
        assert two.creation_info.version == aseis.__version__
        assert str(origin.method_id) == "smi:local/aseis/method/prog"
        assert origin.creation_info.author == "aseis/prog"
        assert events.creation_info("prog").author == "aseis/prog"
        assert str(events.new_id("prog", "pick")).startswith(
            "smi:local/aseis/prog/pick/"
        )
        assert str(origin.resource_id).startswith("smi:local/aseis/prog/origin")
        arrival = events.make_arrival(
            "prog",
            "smi:local/p",
            "P",
            time_residual=math.nan,
            distance=None,
            azimuth=1.0,
        )
        assert arrival.time_residual is None and arrival.azimuth == 1.0
        assert str(arrival.pick_id) == "smi:local/p"
        origin.arrivals.append(arrival)
        unused = events.make_arrival("prog", "smi:local/q", "S", time_weight=0.0)
        origin.arrivals.append(unused)
        quality = events.origin_quality(
            origin,
            {"smi:local/p": ("XX", "A"), "smi:local/q": ("XX", "B")},
            standard_error=0.1,
        )
        assert (quality.used_phase_count, quality.associated_phase_count) == (1, 2)
        assert (quality.used_station_count, quality.associated_station_count) == (1, 2)
        event = ev.Event()
        events.attach_origin(event, origin)
        assert event.preferred_origin() is origin
        other = events.make_origin(
            "prog", time=UTCDateTime(0), latitude=0, longitude=0, depth_km=0
        )
        events.attach_origin(event, other, preferred=False)
        assert event.preferred_origin() is origin and len(event.origins) == 2


class TestRelative:
    def test_station_codes(self):
        keys = [("XX", "ABC"), ("YY", "ABC"), ("XX", "LONGNAME"), ("ZZ", "Q")]
        codes = relative.station_codes(keys, 5)
        assert codes[("ZZ", "Q")] == "Q"
        assert codes[("XX", "ABC")] == "XXABC" and codes[("YY", "ABC")] == "YYABC"
        assert codes[("XX", "LONGNAME")] == "Z0001"
        assert len(set(codes.values())) == len(codes)
        crowded = relative.station_codes([("A", "S"), ("B", "S"), ("CC", "S")], 2)
        assert sorted(crowded.values()) == ["AS", "BS", "Z1"]

    def test_check_differential_times(self):
        dt = pd.DataFrame(
            {
                "event_id_1": [1],
                "event_id_2": [2],
                "network": ["XX"],
                "station": ["A"],
                "phase": ["p"],
                "dt": [0.1],
                "weight": [1.0],
            }
        )
        out = relative.check_differential_times(dt)
        assert out["phase"].tolist() == ["P"] and out["event_id_1"].tolist() == ["1"]
        assert list(out.columns) == relative.DT_ALL_COLUMNS and out["cc"].isna().all()
        spaced = relative.check_differential_times(dt.assign(phase=" s"))
        assert spaced["phase"].tolist() == ["S"]  # the one P/S rule
        kept = relative.check_differential_times(dt.assign(cc=0.8))
        assert kept["cc"].tolist() == [0.8] and kept["weight"].tolist() == [1.0]
        with pytest.raises(ValueError, match="missing columns"):
            relative.check_differential_times(dt.drop(columns="dt"))
        for depth in ("pP", "PKP", "pg"):
            match = rf"must be P or S first arrivals.*'{depth}'"
            with pytest.raises(ValueError, match=match):
                relative.check_differential_times(dt.assign(phase=depth))
        with pytest.raises(ValueError, match="P or S"):
            relative.check_differential_times(dt.assign(phase="L"))

    def test_depth_phases_are_not_first_arrivals(self, small_synthetic):
        # A pP pick is left out wherever picks are read for the programs:
        # phase_picks (HASH, Hypoinverse, NonLinLoc, HypoDD), pick_table and
        # catalog differential times (GrowClust, HypoDD).
        cat = small_synthetic.catalog.copy()
        pick = cat.events[0].picks[0]
        assert pick.phase_hint == "P"
        before = (
            len(select.phase_picks(T.to_tables(cat))),
            len(events.pick_table(cat)),
            relative.catalog_differential_times(cat, max_separation=1000.0),
        )
        pick.phase_hint = "pP"
        picks = select.phase_picks(T.to_tables(cat))
        assert len(picks) == before[0] - 1
        assert pick.resource_id.id not in set(picks["resource_id"])
        assert len(events.pick_table(cat)) == before[1] - 1
        dt = relative.catalog_differential_times(cat, max_separation=1000.0)
        station = pick.waveform_id.station_code
        lost = (
            (before[2]["event_id_1"] == cat.events[0].resource_id.id)
            & (before[2]["station"] == station)
            & (before[2]["phase"] == "P")
        )
        assert (
            lost.sum() == len(cat.events) - 1 and len(dt) == len(before[2]) - lost.sum()
        )

    def test_catalog_differential_times(self, small_synthetic):
        cat = small_synthetic.catalog
        dt = relative.catalog_differential_times(cat, max_separation=1000.0)
        assert list(dt.columns) == relative.DT_ALL_COLUMNS
        n_pairs = len(cat.events) * (len(cat.events) - 1) // 2
        assert len(dt) == n_pairs * 12
        row = dt.iloc[0]
        e1, e2 = cat.events[0], cat.events[1]
        t1 = next(p for p in e1.picks if p.waveform_id.station_code == row["station"])
        t2 = next(p for p in e2.picks if p.waveform_id.station_code == row["station"])
        expected = (t1.time - e1.preferred_origin().time) - (
            t2.time - e2.preferred_origin().time
        )
        assert row["dt"] == pytest.approx(expected, abs=1e-6)
        assert len(relative.catalog_differential_times(cat, 0.001)) == 0
        assert len(relative.catalog_differential_times(cat, 1000.0, min_links=100)) == 0
        no_origin = cat.copy()
        no_origin.events[0].origins = []
        no_origin.events[0].preferred_origin_id = None
        fewer = relative.catalog_differential_times(no_origin, 1000.0)
        assert len(fewer) == (n_pairs - (len(cat.events) - 1)) * 12
        one = relative.catalog_differential_times(cat.events[0], 1000.0)
        assert list(one.columns) == relative.DT_ALL_COLUMNS and len(one) == 0

    def test_catalog_differential_times_brute_force(self):
        from aseis.testing import make_synthetic_dataset

        cat = make_synthetic_dataset(n_events=8, n_stations=5, seed=7).catalog
        e = cat.events
        # Arrival weights, a repeated pick (the first one counts) and an
        # event without a reference origin.
        e[1].origins[0].arrivals = [
            ev.Arrival(pick_id=p.resource_id, phase=p.phase_hint, time_weight=0.5)
            for p in e[1].picks
        ]
        e[1].preferred_origin_id = e[1].origins[0].resource_id
        dup = e[2].picks[0].copy()
        dup.resource_id = ev.ResourceIdentifier("smi:local/dup")
        dup.time += 5.0
        e[2].picks.append(dup)
        e[3].origins, e[3].preferred_origin_id = [], None
        got = relative.catalog_differential_times(cat, max_separation=15.0)
        assert len(got) and got["cc"].isna().all()
        assert set(got["weight"]) == {1.0, 0.75}
        expected = _brute_force_dt(cat, 15.0)
        assert len(got) == len(expected)
        cols = ["event_id_1", "event_id_2", "network", "station", "phase"]
        assert got[cols].values.tolist() == [list(r[:5]) for r in expected]
        np.testing.assert_allclose(got["dt"], [r[5] for r in expected], atol=1e-6)
        np.testing.assert_allclose(got["weight"], [r[6] for r in expected])

    def test_numbers_and_distance(self, small_synthetic):
        cat = small_synthetic.catalog
        numbers = relative.event_numbers(cat)
        assert list(numbers.values()) == list(range(1, len(cat.events) + 1))
        coords = {
            s.code: (s.latitude, s.longitude) for s in small_synthetic.inventory[0]
        }
        far = relative.max_station_distance(cat, coords)
        assert 0 < far < 200
        empty = cat.copy()
        for e in empty:
            e.origins = []
            e.preferred_origin_id = None
        assert relative.max_station_distance(empty, coords) == 0.0


class TestVelocity:
    def test_model(self):
        m = layered_model_from_vp_vs([0, 5], [5.0, 6.0], 1.75, name="m")
        assert isinstance(m, xr.Dataset) and m.attrs["name"] == "m"
        assert m.sizes["depth"] == 2 and (m.vp / m.vs).values == pytest.approx(1.75)
        assert all(m[n].dtype == np.float64 for n in ("depth", "vp", "vs"))
        table = m.to_dataframe().reset_index()
        assert list(table.columns) == ["depth", "vp", "vs"]
        back = layered_model_from_table(table, name="m")
        assert back.identical(m)
        depth, vel = layer_nodes(m, 10.0, "S")
        assert depth.tolist() == [0, 5, 5, 10] and vel[0] == pytest.approx(5 / 1.75)
        assert velocity_at(m, [-1.0, 0.0, 4.9, 5.0, 100.0]).tolist() == [5, 5, 5, 6, 6]
        assert layered_model([0.0], [5.0], [3.0]).attrs["name"] == "aseis"
        with pytest.raises(ValueError, match="bottom"):
            layer_nodes(m, 5.0)
        with pytest.raises(ValueError, match="missing columns"):
            layered_model_from_table(pd.DataFrame({"depth": [0]}))
        with pytest.raises(TypeError, match="pandas DataFrame"):
            layered_model_from_table({"depth": [0], "vp": [5], "vs": [3]})

    def test_float64_arrays_are_used_without_a_copy(self):
        depth, vp = np.array([0.0, 4.0]), np.array([5.0, 6.0])
        vs = vp / 1.7
        m = layered_model(depth, vp, vs)
        assert m["vp"].values is vp and m["vs"].values is vs
        assert velocity.check_layered_model(m) is m
        # other dtypes and strides are converted, in a copy
        ints = xr.Dataset(
            {"vp": ("depth", [5, 6]), "vs": ("depth", [3, 4])}, coords={"depth": [0, 4]}
        )
        got = velocity.check_layered_model(ints)
        assert got is not ints and all(
            got[n].dtype == np.float64 for n in got.variables
        )
        assert got["vp"].values.tolist() == [5.0, 6.0] and ints["vp"].dtype == np.int64
        strided = layered_model(
            np.arange(6.0), np.arange(5.0, 11.0), np.arange(3.0, 9.0)
        )
        thin = strided.isel(depth=slice(None, None, 2))
        assert not thin["vp"].values.flags.c_contiguous
        assert velocity.check_layered_model(thin)["vp"].values.flags.c_contiguous

    @pytest.mark.parametrize(
        "depth, vp, vs, match",
        [
            ([], [], [], "non-empty"),
            ([0, 1], [5], [3], "equally long"),
            ([[0, 1]], [[5, 6]], [[3, 3]], "one-dimensional"),
            ([1, 0], [5, 6], [3, 3], "increasing"),
            ([0], [-5], [3], "positive"),
            ([0], [5], [6], "smaller"),
            ([0, np.inf], [5, 6], [3, 3], "finite"),
        ],
    )
    def test_validation(self, depth, vp, vs, match):
        with pytest.raises(ValueError, match=match):
            layered_model(depth, vp, vs)

    def test_check_layered_model(self):
        check = velocity.check_layered_model
        m = layered_model([0.0, 4.0], [5.0, 6.0], [3.0, 3.5])
        with pytest.raises(TypeError, match="1D velocity model is an xarray"):
            check(m.to_dataframe())
        with pytest.raises(ValueError, match="variables vp and vs"):
            check(m.drop_vars("vs"))
        with pytest.raises(ValueError, match="variables vp and vs"):
            check(m.assign(rho=m.vp))
        with pytest.raises(ValueError, match="single dim depth"):
            check(m.expand_dims(x=[0.0]))
        with pytest.raises(ValueError, match="single dim depth"):
            check(m.assign(vp=5.0))
        with pytest.raises(ValueError, match="depth coordinate"):
            check(m.drop_vars("depth"))
        with pytest.raises(ValueError, match="at least one layer"):
            check(m.isel(depth=slice(0, 0)))
        with pytest.raises(ValueError, match="vp must be real numbers, not <U1"):
            check(m.assign(vp=("depth", ["a", "b"])))
        with pytest.raises(ValueError, match="vs must be real numbers: "):
            check(m.assign(vs=("depth", np.array([3.0, "x"], dtype=object))))
        with pytest.raises(ValueError, match="depth must be real numbers"):
            layered_model(np.array(["2020", "NaT"], "datetime64[ns]"), [5, 6], [3, 3])
        with pytest.raises(ValueError, match="vp must be real numbers"):
            layered_model([0.0], [5.0 + 1j], [3.0])
        with pytest.raises(ValueError, match="vp_vs must be real numbers"):
            velocity.layered_model_from_vp_vs([0.0], [5.0], 1.7j)
        objects = check(m.assign(vs=("depth", np.array([3.0, 3.5], dtype=object))))
        assert objects["vs"].dtype == np.float64
        # converted variables keep their attrs, the rest their buffers
        given = m.assign(vs=m.vs.astype(np.float32).assign_attrs(units="km/s"))
        got = check(given)
        assert got["vs"].dtype == np.float64 and got["vs"].attrs == {"units": "km/s"}
        assert got["vp"].values is given["vp"].values
        assert got["depth"].values.ctypes.data == m["depth"].values.ctypes.data
        # a model without a name gets the default
        unnamed = m.copy()
        unnamed.attrs = {}
        assert check(unnamed).attrs["name"] == "aseis" and unnamed.attrs == {}

    def test_check_velocity_model(self):
        m = layered_model([0.0, 4.0], [5.0, 6.0], [3.0, 3.5])
        assert velocity.check_velocity_model(m) is m
        grid = velocity.layered_to_grid(
            m, [0.0, 1.0], [0.0, 1.0], [0.0, 1.0], "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0"
        )
        assert velocity.check_velocity_model(grid, cubic=True) is grid
        assert velocity.is_layered(m) and not velocity.is_layered(grid)
        assert not velocity.is_layered(m.to_dataframe())
        with pytest.raises(TypeError, match=r"1D .* or 3D"):
            velocity.check_velocity_model((5.0, 3.0))
        with pytest.raises(ValueError, match="projection"):
            velocity.check_velocity_model(m.expand_dims(x=[0.0]))

    def test_require_1d(self):
        m = layered_model([0.0], [5.0], [3.0])
        grid = velocity.layered_to_grid(
            m, [0.0], [0.0], [0.0], "AZIMUTHAL_EQUIDIST WGS-84 40 -120 0", spacing=1.0
        )
        velocity.require_1d(m, "P", "alt")
        velocity.require_1d("anything else", "P", "alt")
        with pytest.raises(
            ValueError, match=r"P supports 1D velocity models only; alt"
        ):
            velocity.require_1d(grid, "P", "alt")


class TestTravelTime:
    model = layered_model([0.0, 10.0], [5.0, 8.0], [3.0, 4.6])

    def test_direct_and_vertical(self):
        t, takeoff = traveltime.first_arrival(self.model, 5.0, 0.0)
        assert t == pytest.approx(1.0) and takeoff == 180.0
        t, takeoff = traveltime.first_arrival(self.model, 5.0, 5.0)
        assert t == pytest.approx(math.hypot(5, 5) / 5.0, rel=1e-6)
        assert takeoff == pytest.approx(135.0, abs=1e-4)
        t, takeoff = traveltime.first_arrival(self.model, 0.0, 10.0, "S")
        assert t == pytest.approx(10 / 3.0) and takeoff == 90.0

    def test_head_wave(self):
        t, takeoff = traveltime.first_arrival(self.model, 5.0, 200.0)
        # Head wave along the 8 km/s half-space: faster than the direct wave.
        assert t < 200.0 / 5.0
        assert takeoff == pytest.approx(math.degrees(math.asin(5.0 / 8.0)))

    def test_errors(self):
        with pytest.raises(ValueError, match="inside the model"):
            traveltime.first_arrival(self.model, -1.0, 1.0)
        with pytest.raises(ValueError, match="above the receiver"):
            traveltime.first_arrival(self.model, 1.0, 1.0, receiver_depth=2.0)

    def test_slow_layer_below_has_no_head_wave(self):
        slow = layered_model([0.0, 10.0], [6.0, 5.0], [3.5, 3.0])
        t, _ = traveltime.first_arrival(slow, 2.0, 100.0)
        assert t == pytest.approx(math.hypot(100.0, 2.0) / 6.0, rel=1e-6)


def _brute_force_dt(cat, max_km):
    """The old pair loop, with the documented hypocentre distance."""
    from aseis.core import geo

    located = []
    for e in cat.events:
        o = events.reference_origin(e)
        if o is not None and o.latitude is not None and o.time is not None:
            located.append((e, o))
    rows = []
    for (e1, o1), (e2, o2) in itertools.combinations(located, 2):
        a, b = geo.ecef_km(
            [o1.latitude, o2.latitude],
            [o1.longitude, o2.longitude],
            [(o1.depth or 0) / 1000, (o2.depth or 0) / 1000],
        )
        if np.linalg.norm(a - b) > max_km:
            continue
        t1, t2 = _travel(e1, o1), _travel(e2, o2)
        for key in sorted(t1.keys() & t2.keys()):
            (s1, w1), (s2, w2) = t1[key], t2[key]
            rows.append(
                (str(e1.resource_id), str(e2.resource_id), *key, s1 - s2, (w1 + w2) / 2)
            )
    return rows


def _travel(event, origin):
    weights = {str(a.pick_id): a.time_weight for a in origin.arrivals}
    out = {}
    for p in event.picks:
        key = (
            p.waveform_id.network_code,
            p.waveform_id.station_code,
            p.phase_hint[0].upper(),
        )
        w = weights.get(str(p.resource_id))
        out.setdefault(key, (p.time - origin.time, 1.0 if w is None else w))
    return out


class TestPickTableGuarantees:
    def test_rows_in_catalog_order(self, small_synthetic):
        # Hypoinverse relies on it: event_index never decreases and is never
        # -1, also with repeated event ids and an event left out.
        cat = small_synthetic.catalog.copy()
        bad = cat.events[1]
        # A reference origin time out of range: the event is left out.
        bad.origins[0].time = UTCDateTime(2500, 1, 1)
        doubled = cat + cat.copy()
        with pytest.warns(aw.EventSkippedWarning):
            table = events.pick_table(doubled)
        index = table["event_index"].to_numpy()
        assert (index >= 0).all() and (np.diff(index) >= 0).all()
        assert set(index) == set(range(len(doubled))) - {1, 5}
        for i, rows in table.groupby("event_index"):
            ids = [p.resource_id.id for p in doubled[i].picks]
            assert rows["pick_id"].tolist() == [
                p for p in ids if p in set(rows["pick_id"])
            ]

    def test_repeated_pick_keeps_the_event(self, small_synthetic):
        cat = small_synthetic.catalog.copy()
        bad = cat.events[1]
        bad.picks.append(copy.deepcopy(bad.picks[0]))  # the same id again
        with pytest.warns(aw.DuplicateWarning, match=re.escape(bad.resource_id.id)):
            table = events.pick_table(cat)
        assert set(table["event_index"]) == set(range(len(cat)))
        rows = table[table["event_index"] == 1]
        assert rows["pick_id"].tolist() == [p.resource_id.id for p in bad.picks[:-1]]

    def test_copied_origin_uses_preferred_arrivals(self):
        # A relocated origin made with Origin.copy() repeats every arrival id
        # of the first origin; the preferred origin's arrivals count.
        t0 = UTCDateTime(2024, 1, 1)
        picks = [
            ev.Pick(time=t0 + i, waveform_id=ev.WaveformStreamID("XX", f"S{i}"))
            for i in range(3)
        ]
        first = ev.Origin(
            time=t0,
            arrivals=[
                ev.Arrival(pick_id=p.resource_id, phase="P", time_weight=0.25)
                for p in picks
            ],
        )
        second = first.copy()
        second.resource_id = ev.ResourceIdentifier("smi:local/relocated")
        for arrival in second.arrivals:
            arrival.phase, arrival.time_weight = "S", 0.75
        for preferred, phase, weight in ((second, "S", 0.75), (first, "P", 0.25)):
            event = ev.Event(
                picks=picks,
                origins=[first, second],
                preferred_origin_id=preferred.resource_id,
            )
            table = events.pick_table(event)
            assert table["phase"].tolist() == [phase] * 3
            assert table["time_weight"].tolist() == [weight] * 3


class TestMakeObjects:
    def test_obspy_arguments(self):
        quality = ev.OriginQuality(standard_error=0.1)
        origin = events.make_origin(
            "p",
            time=UTCDateTime(0),
            latitude=1.0,
            longitude=2.0,
            depth_km=3.0,
            quality=quality,
            depth_type="from location",
        )
        assert origin.quality is quality and origin.depth_type == "from location"
        assert origin.method_id.id == "smi:local/aseis/method/p"
        rid = ev.ResourceIdentifier("smi:x/o")
        assert (
            events.make_origin(
                "p",
                time=UTCDateTime(0),
                latitude=0,
                longitude=0,
                depth_km=0,
                resource_id=rid,
            ).resource_id
            is rid
        )
        arrival = events.make_arrival(
            "p",
            "smi:x/pick",
            "P",
            time_weight=0.5,
            time_residual=math.nan,
            azimuth=None,
        )
        assert arrival.time_weight == 0.5 and arrival.time_residual is None
        assert arrival.azimuth is None and arrival.pick_id.id == "smi:x/pick"

    def test_speed(self):
        """
        Time per call (best of 5) against building the same ObsPy object
        directly, in the same process (so machine speed and load cancel):
        measured 1.0 times (41 and 60 us); building through the tables took
        4 to 5 times.
        """

        per_call = best_time

        def info():
            return ev.CreationInfo(author="a", creation_time=UTCDateTime(), version="0")

        arrival = per_call(
            lambda: events.make_arrival("p", "smi:x/pick", "P", time_weight=1.0)
        )
        bare_arrival = per_call(
            lambda: ev.Arrival(
                resource_id=ev.ResourceIdentifier(),
                pick_id=ev.ResourceIdentifier("smi:x/pick"),
                phase="P",
                time_weight=1.0,
                creation_info=info(),
            )
        )
        origin = per_call(
            lambda: events.make_origin(
                "p", time=UTCDateTime(0), latitude=1.0, longitude=2.0, depth_km=3.0
            )
        )
        bare_origin = per_call(
            lambda: ev.Origin(
                resource_id=ev.ResourceIdentifier(),
                time=UTCDateTime(0),
                latitude=1.0,
                longitude=2.0,
                depth=3000.0,
                method_id=ev.ResourceIdentifier("smi:x"),
                creation_info=info(),
            )
        )
        assert arrival < 2 * bare_arrival, (arrival, bare_arrival)
        assert origin < 2 * bare_origin, (origin, bare_origin)


def _ph2dt_weights(tmp_path, weights: list[list[float]]) -> dict:
    """
    The dt.ct weight that HypoDD's ph2dt (run as a black box) writes for
    each station of two events whose P picks have the given weights.
    """
    stations = [f"ST{k}" for k in range(len(weights[0]))]
    (tmp_path / "station.dat").write_text(
        "".join(f"{s} {35 + 0.01 * k} -117.0\n" for k, s in enumerate(stations))
    )
    lines = []
    for e, ws in enumerate(weights, start=1):
        lines.append(f"# 2020 1 1 0 0 {10 * e}.0 35.0 -117.0 5.0 1.0 0 0 0 {e}")
        lines += [
            f"{s} {1 + 0.1 * k + 0.01 * e:.4f} {w} P"
            for k, (s, w) in enumerate(zip(stations, ws, strict=True))
        ]
    (tmp_path / "phase.dat").write_text("\n".join(lines) + "\n")
    (tmp_path / "ph2dt.inp").write_text("station.dat\nphase.dat\n0 500 10 10 1 1 100\n")
    programs.run_program("ph2dt", ["ph2dt.inp"], cwd=tmp_path)
    out = {}
    for line in (tmp_path / "dt.ct").read_text().splitlines():
        parts = line.split()
        if parts and parts[0] != "#":
            out[parts[0]] = float(parts[3])
    return out


class TestDifferentialTimeWeights:
    WEIGHTS = ([1.0, 0.5, 1.0, 0.8, 0.3, 0.0], [1.0, 0.5, 0.5, 0.2, 0.6, 1.0])

    def _catalog(self):
        t0 = UTCDateTime(2020, 1, 1)
        out = []
        for e, ws in enumerate(self.WEIGHTS, start=1):
            origin = ev.Origin(
                time=t0 + 10 * e, latitude=35.0, longitude=-117.0, depth=5000.0
            )
            picks = []
            for k, w in enumerate(ws):
                pick = ev.Pick(
                    time=origin.time + 1 + 0.1 * k + 0.01 * e,
                    waveform_id=ev.WaveformStreamID("XX", f"ST{k}"),
                    phase_hint="P",
                )
                picks.append(pick)
                origin.arrivals.append(
                    ev.Arrival(pick_id=pick.resource_id, phase="P", time_weight=w)
                )
            out.append(ev.Event(picks=picks, origins=[origin]))
        return ev.Catalog(events=out)

    def test_mean_of_pick_weights(self):
        dt = relative.catalog_differential_times(self._catalog())
        expected = [0.5 * (a + b) for a, b in zip(*self.WEIGHTS, strict=True)]
        assert dt["weight"].tolist() == pytest.approx(expected)
        assert dt["cc"].isna().all()

    def test_pick_weight_rule(self):
        # A pick's weight is its arrival's time_weight where set and finite,
        # else 1.0; a row's weight is the mean of its two picks' weights.
        cat = self._catalog()
        given = [np.nan, np.inf, -np.inf, 0.0, 0.25, None]
        for arrival, w in zip(cat[1].origins[0].arrivals, given, strict=True):
            arrival.__dict__["time_weight"] = w  # (ObsPy's setter refuses NaN)
        dt = relative.catalog_differential_times(cat)
        first = self.WEIGHTS[0]
        second = [1.0, 1.0, 1.0, 0.0, 0.25, 1.0]
        expected = [0.5 * (a + b) for a, b in zip(first, second, strict=True)]
        assert dt["weight"].tolist() == pytest.approx(expected)
        # A pick without an arrival weighs 1.0.
        del cat[1].origins[0].arrivals[:]
        dt = relative.catalog_differential_times(cat)
        assert dt["weight"].tolist() == pytest.approx([0.5 * (a + 1.0) for a in first])

    @requires_reference("ph2dt")
    def test_agrees_with_ph2dt(self, tmp_path):
        theirs = _ph2dt_weights(tmp_path, self.WEIGHTS)
        dt = relative.catalog_differential_times(self._catalog())
        ours = dict(zip(dt["station"], dt["weight"], strict=True))
        assert ours.keys() == theirs.keys()
        for station, weight in theirs.items():
            assert ours[station] == pytest.approx(weight, abs=5e-5), station


class TestGrowClustInputs:
    def test_rxcor(self):
        dt = pd.DataFrame(
            {"cc": [0.9, np.nan, 0.4, -1.0], "weight": [0.1, 0.2, 0.3, 0.4]}
        )
        assert relative.growclust_rxcor(dt).tolist() == [0.9, 1.0, 0.4, -1.0]
        for bad in (np.inf, -np.inf, 1.5):
            with pytest.raises(ValueError, match=r"cc must lie in \[-1, 1\]"):
                relative.growclust_rxcor(dt.assign(cc=[0.9, np.nan, bad, 0.0]))

    @staticmethod
    def _table(**extra):
        return pd.DataFrame(
            {"event_id_1": ["a", "a"], "event_id_2": ["b", "b"]}
            | {"network": ["XX", "XX"], "station": ["A", "B"], "phase": ["P", "S"]}
            | {"dt": [0.5, 0.7], "weight": [0.6, 0.9]}
            | extra
        )

    def test_missing_cc_warns_when_read(self):
        with pytest.warns(aw.MissingCorrelationWarning, match=r"rxcor is set to 1\.0"):
            out = relative.check_differential_times(self._table(), reads_cc=True)
        assert relative.growclust_rxcor(out).tolist() == [1.0, 1.0]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            relative.check_differential_times(
                self._table(cc=[0.8, np.nan]), reads_cc=True
            )
            relative.check_differential_times(self._table())  # (not read)
            relative.check_differential_times(self._table().iloc[:0], reads_cc=True)

    def test_growclust_reference_warns(self, small_synthetic, tmp_path):
        from aseis.reference.growclust.core import write_inputs

        dt = relative.catalog_differential_times(small_synthetic.catalog).drop(
            columns="cc"
        )
        with pytest.warns(aw.MissingCorrelationWarning, match="no cc column"):
            write_inputs(
                tmp_path,
                small_synthetic.catalog,
                small_synthetic.inventory,
                dt,
                small_synthetic.model,
            )

    def test_ids_as_text(self):
        # astype(str) of a pydantic id is its repr; the ids must come back.
        table = self._table(cc=[0.8, 0.9]).astype({"event_id_1": object})
        table["event_id_1"] = [sc.ResourceIdentifier(id="smi:a")] * 2
        table["event_id_2"] = [ev.ResourceIdentifier("smi:b"), "smi:b"]
        out = relative.check_differential_times(table)
        assert out["event_id_1"].tolist() == ["smi:a", "smi:a"]
        assert out["event_id_2"].tolist() == ["smi:b", "smi:b"]

    def test_cc_is_optional(self):
        dt = pd.DataFrame(
            {"event_id_1": ["a"], "event_id_2": ["b"], "network": ["XX"]}
            | {"station": ["A"], "phase": ["P"], "dt": [0.5], "weight": [1.0]}
        )
        out = relative.check_differential_times(dt)
        assert list(out.columns) == relative.DT_ALL_COLUMNS and out["cc"].isna().all()

    def test_event_numbers_name_copies(self, small_synthetic):
        cat = small_synthetic.catalog + small_synthetic.catalog.copy()
        numbers = relative.event_numbers(cat)
        first = cat[0].resource_id.id
        n = len(small_synthetic.catalog)
        assert numbers[first] == 1 and numbers[f"{first}#2"] == n + 1
        dt = relative.catalog_differential_times(cat)
        assert set(dt["event_id_1"]) | set(dt["event_id_2"]) <= set(numbers)


@pytest.mark.parametrize(
    ("value", "on"),
    [
        (None, False),
        ("", False),
        (" ", False),
        ("0", False),
        ("false", False),
        ("No", False),
        ("OFF", False),
        ("1", True),
        ("true", True),
        ("TRUE", True),
        (" yes\n", True),
        ("on", True),
    ],
)
def test_env_flag_rule(monkeypatch, value, on):
    """The one rule of every environment switch (the same table as
    ``aseis_core::env``'s test)."""
    if value is None:
        monkeypatch.delenv("ASEIS_TEST_SWITCH", raising=False)
    else:
        monkeypatch.setenv("ASEIS_TEST_SWITCH", value)
    assert env_flag("ASEIS_TEST_SWITCH") is on


@pytest.mark.parametrize(
    "value", ["2", "y", "enabled", "-1", "0.0", "\x1cyes", "\u00a01"]
)
def test_env_flag_rejects_other_values(monkeypatch, value):
    monkeypatch.setenv("ASEIS_TEST_SWITCH", value)
    with pytest.raises(ValueError, match="ASEIS_TEST_SWITCH="):
        env_flag("ASEIS_TEST_SWITCH")
