"""Tests of the selections, times, warnings, parameters and geo helpers."""

from __future__ import annotations

import copy
import datetime as dt
import json
import os
import pickle
import warnings

import numpy as np
import pandas as pd
import pytest
from obspy import UTCDateTime
from obspy.core import event as ev
from obspy.core.inventory import Inventory, Network, Station

from seis.core import _checks as checks
from seis.core import _warn, geo, select, times
from seis.core import tables as T
from seis.core._params import Defaults, reject_unknown
from seis.test.reference._events import reference_origin
from seis.warnings import (
    EventSkippedWarning,
    MissingElevationWarning,
    MissingStationWarning,
    PickSkippedWarning,
    SeisWarning,
    StationPositionWarning,
)


class TestSelect:
    def test_preferred_origins(self):
        origins = pd.DataFrame(
            {
                "event_id": ["b", "a", "a", "b", "c"],
                "resource_id": ["b1", "a1", "a2", "b2", "c1"],
                "time": pd.to_datetime(["2024-01-01"] * 5),
            }
        )
        events = pd.DataFrame(
            {
                "event_id": ["a", "b", "c", "d"],
                "preferred_origin_id": ["a1", "", "", ""],
            }
        )
        t = T.to_tables({"events": events, "origins": origins})
        best = select.preferred_origins(t)
        # Preferred when set, else the last listed; in events-table order.
        assert best["resource_id"].tolist() == ["a1", "b2", "c1"]
        assert best.index.tolist() == ["a", "b", "c"]
        empty = select.preferred_origins(T.to_tables({}))
        assert len(empty) == 0

    def test_preferred_mechanisms(self):
        mechanisms = pd.DataFrame(
            {
                "event_id": ["b", "a", "a", "b", "c", "c"],
                "resource_id": ["b1", "a1", "a2", "b2", "c1", "c2"],
            }
        )
        events = pd.DataFrame(
            {
                "event_id": ["a", "b", "c", "d"],
                "preferred_focal_mechanism_id": ["a2", "", "b2", ""],
            }
        )
        t = T.to_tables({"events": events, "focal_mechanisms": mechanisms})
        best = select.preferred_mechanisms(t)
        # Preferred when set, else the first listed (b2 is none of c's).
        assert best["resource_id"].tolist() == ["a2", "b1", "c1"]
        assert best.index.tolist() == ["a", "b", "c"]
        assert len(select.preferred_mechanisms(T.to_tables({}))) == 0

    def test_phase_kind_and_polarity(self):
        kinds = select.phase_kind(["P", "Pg", "pP", "s", "Sn", "", None, "L", "PKP"])
        assert kinds.tolist() == ["P", "P", "", "S", "S", "", "", "", ""]
        codes = select.polarity_codes(["positive", "negative", "undecidable", "", None])
        assert codes.tolist() == [1, -1, 0, 0, 0] and codes.dtype == np.int8

    def test_phase_picks(self, small_synthetic):
        t = T.to_tables(small_synthetic.catalog)
        picks = select.phase_picks(t)
        assert len(picks) == len(t.picks)
        assert set(picks["phase"]) == {"P", "S"}
        assert np.isnan(picks["time_weight"]).all()
        assert len(select.phase_picks(t, ("P",))) == len(t.picks) // 2

    def test_phase_picks_of_a_pick_table(self):
        """A table without events, as a picker gives or a file holds."""
        table = pd.DataFrame(
            {
                "station": ["A", "B", None, "C"],
                "phase_hint": ["P", "Sg", "P", "pP"],
                "time": pd.to_datetime(["2024-01-01"] * 4),
                "strength": [1.0, 2.0, 3.0, 4.0],
            },
            index=[7, 7, 8, 9],
        )
        given = table.copy()
        with pytest.warns(PickSkippedWarning, match="without a station code") as got:
            picks = select.phase_picks(table)
        assert len(got) == 1
        assert picks["station"].tolist() == ["A", "B"]
        assert picks["phase"].tolist() == ["P", "S"]
        assert picks["strength"].tolist() == [1.0, 2.0]
        assert picks["derived_uncertainty"].isna().all()
        pd.testing.assert_frame_equal(table, given)
        errors = {"uncertainty": [pd.NA, 0.1], "lower_uncertainty": [0.02, None]}
        picks = select.phase_picks(given[:2].assign(**errors))
        assert picks["derived_uncertainty"].tolist() == [0.02, 0.1]
        with pytest.raises(ValueError, match="phase_hint"):
            select.phase_picks(table.drop(columns="phase_hint"))

    def test_phase_from_arrival(self):
        pick = ev.Pick(
            waveform_id=ev.WaveformStreamID("XX", "A", "", "HHZ"),
            time=UTCDateTime(0),
        )
        nameless = ev.Pick(waveform_id=ev.WaveformStreamID("XX", "", "", "HHZ"))
        arrival = ev.Arrival(pick_id=pick.resource_id, phase="Sg", time_weight=0.5)
        origin = ev.Origin(time=UTCDateTime(0), arrivals=[arrival])
        event = ev.Event(picks=[pick, nameless], origins=[origin])
        event.preferred_origin_id = origin.resource_id
        picks = select.phase_picks(T.to_tables(event))
        assert picks["phase"].tolist() == ["S"]
        assert picks["time_weight"].tolist() == [0.5]
        assert picks["arrival_id"].tolist() == [str(arrival.resource_id)]
        bare = select.phase_picks(T.to_tables(event), arrivals=False)
        assert "time_weight" not in bare

    def test_relative_seconds(self, small_synthetic):
        t = T.to_tables(small_synthetic.catalog)
        origins = select.preferred_origins(t)
        rel = select.relative_seconds(t.picks, origins)
        first = small_synthetic.catalog.events[0]
        expected = first.picks[0].time - first.preferred_origin().time
        # ObsPy rounds differences to its precision (microseconds).
        assert rel[0] == pytest.approx(expected, abs=1e-6)
        series = origins["time"]
        np.testing.assert_array_equal(select.relative_seconds(t.picks, series), rel)
        none = select.relative_seconds(t.picks, series.iloc[:0])
        assert np.isnan(none).all()

    def test_join_stations(self, small_synthetic):
        t = T.to_tables(small_synthetic.catalog)
        joined = select.join_stations(t.picks, small_synthetic.inventory)
        assert len(joined) == len(t.picks)
        assert (
            joined[["latitude", "longitude", "elevation", "depth"]].notna().all().all()
        )
        # Station-level inventory: coordinates by station.
        inv = small_synthetic.inventory.select(station="S000").copy()
        for sta in inv[0]:
            sta.channels = []
        joined = select.join_stations(t.picks, inv)
        assert set(joined["station"]) == {"S000"}
        assert joined["latitude"].iloc[0] == inv[0][0].latitude
        left = select.join_stations(t.picks, inv, how="left")
        assert len(left) == len(t.picks) and left["latitude"].isna().any()
        missing = select.missing_stations(t.picks, inv)
        assert "XX.S001" in missing and "XX.S000" not in missing
        with pytest.raises(ValueError, match="how: must be"):
            select.join_stations(t.picks, inv, how="outer")

    def test_join_prebuilt_channel_table(self, small_synthetic, monkeypatch):
        from seis.core import stations

        t = T.to_tables(small_synthetic.catalog)
        chan = stations.channel_table(small_synthetic.inventory)
        want = select.join_stations(t.picks, small_synthetic.inventory)
        # A channel table is used as is: no Inventory walk, no copy.
        monkeypatch.setattr(stations, "is_inventory", lambda _: False)
        assert stations.channel_table(chan) is chan
        pd.testing.assert_frame_equal(select.join_stations(t.picks, chan), want)
        assert select.missing_stations(t.picks, chan) == []

    def test_reference_origins(self):
        """One row per events-table row, in its order; missing values and
        ``found`` False for an event without an origin."""
        origins = pd.DataFrame(
            {
                "event_id": ["b", "a", "a"],
                "resource_id": ["b1", "a1", "a2"],
                "time": pd.to_datetime(["2024-01-02", "2024-01-01", "2024-01-03"]),
                "latitude": [2.0, 1.0, 3.0],
            }
        )
        events = pd.DataFrame(
            {"event_id": ["a", "c", "b"], "preferred_origin_id": ["a1", "", ""]}
        )
        t = T.to_tables({"events": events, "origins": origins})
        ref = select.reference_origins(t)
        assert ref.index.tolist() == [0, 1, 2]
        assert ref["event_id"].tolist() == ["a", "c", "b"]
        assert ref["found"].tolist() == [True, False, True]
        assert ref["resource_id"].iloc[[0, 2]].tolist() == ["a1", "b1"]
        np.testing.assert_array_equal(ref["latitude"], [1.0, np.nan, 2.0])
        assert pd.isna(ref["time"].iloc[1]) and not pd.isna(ref["time"].iloc[0])
        bare = select.reference_origins(T.to_tables({"events": events}))
        assert bare["event_id"].tolist() == ["a", "c", "b"]
        assert not bare["found"].any() and bare["latitude"].isna().all()

    def test_usable_origins(self):
        """The reference origins, and which lack a required column: NaT,
        NaN and infinite values, and all of them without an origin."""
        origins = pd.DataFrame(
            {
                "event_id": ["a", "b", "c", "d"],
                "resource_id": ["a1", "b1", "c1", "d1"],
                "time": pd.to_datetime(["2024-01-01", None, "2024-01-01"] * 2)[:4],
                "latitude": [1.0, 1.0, np.inf, 1.0],
                "longitude": 2.0,
                "depth": [3.0, 3.0, 3.0, np.nan],
            }
        )
        events = pd.DataFrame({"event_id": ["d", "none", "c", "b", "a"]})
        t = T.to_tables({"events": events, "origins": origins})
        ref, usable, missing = select.usable_origins(t)
        pd.testing.assert_frame_equal(ref, select.reference_origins(t))
        assert usable.tolist() == [False, False, False, False, True]
        assert {k: np.flatnonzero(m).tolist() for k, m in missing.items()} == {
            "time": [1, 3],
            "latitude": [1, 2],
            "longitude": [1],
            "depth": [0, 1],
        }
        _, usable, missing = select.usable_origins(t, ("latitude",))
        assert usable.tolist() == [True, False, False, True, True]
        assert list(missing) == ["latitude"]
        _, usable, missing = select.usable_origins(t, ())
        assert usable.tolist() == [True] * 5 and missing == {}

    @pytest.mark.parametrize("wanted", ["other", "unknown"])
    def test_preferred_ids_are_looked_up_in_the_event(self, wanted):
        """A preferred origin id that names another event's origin, or
        none, counts as not given: the event's last origin is used, in
        tables and in the oracle wrappers (ObsPy's ``preferred_origin()``
        follows the id to the other event)."""
        a, b, other = (
            ev.Origin(time=UTCDateTime(i), latitude=i, longitude=i) for i in range(3)
        )
        rid = other.resource_id if wanted == "other" else "smi:local/unknown"
        first = ev.Event(origins=[a, b], preferred_origin_id=rid)
        catalog = ev.Catalog(events=[first, ev.Event(origins=[other])])
        if wanted == "other":
            assert first.preferred_origin() is other
        ref = select.reference_origins(T.to_tables(catalog))
        assert ref["latitude"].tolist() == [1.0, 2.0]
        assert reference_origin(first) is b

    def test_located_picks_and_offsets(self, small_synthetic):
        """Picks sorted by event row, each event's in table order, with
        their table position; offsets of the grouped rows."""
        t = T.to_tables(small_synthetic.catalog)
        reversed_picks = t.picks.iloc[::-1].reset_index(drop=True)
        t = t.replace(picks=reversed_picks)
        located = select.located_picks(t, small_synthetic.inventory, phases=("P",))
        picks = located.picks
        assert (np.diff(picks["event"].to_numpy()) >= 0).all()
        assert (picks["phase"] == "P").all() and "time_weight" not in picks
        for _, group in picks.groupby("event"):
            assert (np.diff(group["listed"].to_numpy()) > 0).all()
        row = pd.Index(t.events["event_id"]).get_indexer(picks["event_id"])
        np.testing.assert_array_equal(picks["event"], row)
        off = select.offsets(picks["event"], len(t.events))
        assert off.dtype == np.int64 and off[0] == 0 and off[-1] == len(picks)
        np.testing.assert_array_equal(
            np.diff(off), np.bincount(row, minlength=len(t.events))
        )
        np.testing.assert_array_equal(select.offsets([], 2), [0, 0, 0])
        assert located.usable.all()
        stations = located.channels["station"].to_numpy()[located.receiver]
        np.testing.assert_array_equal(stations, picks["station"])

    def test_a_pick_is_reported_under_its_first_problem(self, small_synthetic):
        """Time, then station, then uncertainty; one warning per kind."""
        t = T.to_tables(small_synthetic.catalog)
        picks = t.picks.iloc[:8].copy()
        picks["phase_hint"] = "P"
        picks["uncertainty"] = 0.1
        picks["confidence_level"] = np.nan
        name = picks.columns.get_loc
        picks.iloc[[0, 1, 2, 3], name("time")] = pd.NaT
        picks.iloc[[1, 3, 4, 5], name("station")] = "NOPE"
        picks.iloc[[2, 3, 5, 6], name("uncertainty")] = -0.1
        picks.iloc[[3, 6], name("confidence_level")] = 95.0
        t = T.EventTables(events=t.events, picks=picks)
        located = select.located_picks(t, small_synthetic.inventory)
        by_row = dict(zip(located.picks["listed"], located.problem, strict=True))
        assert [by_row[k] for k in range(8)] == [
            *["time"] * 4,
            *["station"] * 2,
            "uncertainty",
            "",
        ]
        assert located.usable.sum() == 1
        with pytest.warns(SeisWarning) as record:
            located.warn(PickSkippedWarning, MissingStationWarning)
        messages = {type(w.message): str(w.message) for w in record}
        assert len(record) == len(messages) == 2
        channel = select.seed_ids(picks.iloc[[4]]).iat[0]
        assert channel in messages[MissingStationWarning]
        skipped = messages[PickSkippedWarning]
        ids = picks["resource_id"].tolist()
        assert skipped.startswith("5 pick(s) without a time or with an infinite")
        assert all(f"{i} (no time)" in skipped for i in ids[:4])
        assert f"{ids[6]} (time uncertainty -0.1 at 95.0 %)" in skipped

    def test_pick_errors(self):
        """As given, as one standard deviation, and whether they are errors."""
        rows = pd.DataFrame(
            {
                "uncertainty": [0.1, 0.1, np.nan, np.nan, np.inf, -0.1, 0.0],
                "lower_uncertainty": [np.nan, 9.0, 0.1, np.nan, 0.1, 0.1, 0.1],
                "upper_uncertainty": [np.nan, 9.0, 0.3, np.nan, 0.1, 0.1, 0.1],
                "confidence_level": [np.nan, 95.0, 68.3, 95.0, 95.0, 95.0, 95.0],
            }
        )
        reported, sigma, invalid = select.pick_errors(rows)
        np.testing.assert_array_equal(
            reported, [0.1, 0.1, 0.2, np.nan, np.inf, -0.1, 0.0]
        )
        np.testing.assert_allclose(
            sigma,
            [0.1, 0.1 / 1.959964, 0.2, np.nan, np.inf, -0.1 / 1.959964, 0.0],
            rtol=1e-6,
        )
        assert invalid.tolist() == [False] * 4 + [True] * 2 + [False]
        # Absent columns count as missing.
        reported, sigma, invalid = select.pick_errors(pd.DataFrame({"time": [0, 1]}))
        assert np.isnan(reported).all() and np.isnan(sigma).all()
        assert not invalid.any()

    def test_seed_ids(self):
        rows = pd.DataFrame(
            {"network": ["XX"], "station": ["A"], "location": [""], "channel": ["HHZ"]}
        )
        assert select.seed_ids(rows).tolist() == ["XX.A..HHZ"]
        assert select.NSLC == ("network", "station", "location", "channel")


class TestStations:
    def test_station_level_inventory(self):
        from seis.core.stations import StationLookup, channel_table, station_table

        inv = Inventory(
            networks=[Network("XX", stations=[Station("A", 1.0, 2.0, 3.0)])], source="t"
        )
        table = channel_table(inv)
        assert table[["latitude", "longitude", "elevation"]].iloc[0].tolist() == [
            1.0,
            2.0,
            3.0,
        ]
        assert station_table(inv)["station"].tolist() == ["A"]
        lookup = StationLookup(inv)
        assert lookup.get("XX", "A", "00", "HHZ").latitude == 1.0
        assert lookup.get("XX", "B") is None

    def test_dataframe_input(self):
        from seis.core.stations import channel_table

        df = pd.DataFrame(
            {
                "network": ["XX"],
                "station": ["A"],
                "latitude": [1],
                "longitude": [2],
                "elevation": [3],
                "location": [np.nan],
                "start_date": [0],
            }
        )
        table = channel_table(df)
        assert table["location"].tolist() == [""] and table["depth"].tolist() == [0.0]
        # Float coordinates whatever the input: the result is a channel table.
        assert table["latitude"].dtype == np.float64
        assert channel_table(table) is table
        for not_one in (
            table.drop(columns="depth"),
            table.assign(network=table["network"].astype(object)),
            table.assign(depth=np.nan),
            table.assign(latitude=1),
            pd.concat([table, table]),
        ):
            assert channel_table(not_one) is not not_one
        with pytest.raises(ValueError, match="missing columns"):
            channel_table(df.drop(columns="latitude"))
        with pytest.raises(TypeError, match="Inventory"):
            channel_table([1])


class TestTimes:
    @pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
    def test_units(self, unit):
        values = np.array(["2024-01-01T00:00:01.5", "NaT"], dtype=f"datetime64[{unit}]")
        out = times.to_datetime64(values)
        assert out.dtype == np.dtype("datetime64[ns]")
        expected = 1_704_067_201_000_000_000 + (0 if unit == "s" else 500_000_000)
        assert out[0].astype(np.int64) == expected and np.isnat(out[1])
        swapped = values.astype(values.dtype.newbyteorder())
        np.testing.assert_array_equal(times.to_datetime64(swapped), out)

    @pytest.mark.parametrize("unit", ["us", "ns", "ms"])
    def test_pandas_units(self, unit):
        s = pd.Series(pd.to_datetime(["2024-01-01T00:00:01.25"])).astype(
            f"datetime64[{unit}]"
        )
        assert times.epoch_ns(s)[0] == 1_704_067_201_250_000_000
        aware = s.dt.tz_localize("US/Pacific")
        assert times.epoch_ns(aware)[0] == 1_704_067_201_250_000_000 + 8 * 3600 * 10**9
        assert times.epoch_ns(pd.DatetimeIndex(aware))[0] == times.epoch_ns(aware)[0]

    def test_scalars_and_objects(self):
        ns = 1_700_000_000_123_456_789
        values = [
            UTCDateTime(ns=ns),
            pd.Timestamp(ns, unit="ns"),
            pd.Timestamp(ns, unit="ns", tz="UTC").tz_convert("Asia/Tokyo"),
            np.datetime64(ns, "ns"),
            dt.datetime(2023, 11, 14, 22, 13, 20, 123457),
            dt.datetime(2023, 11, 14, 22, 13, 20, 123457, tzinfo=dt.UTC),
            1_700_000_000.5,
            "2023-11-14T22:13:20.123456789",
            None,
            "",
            pd.NaT,
            float("nan"),
        ]
        out = times.epoch_ns(values)
        assert out[:4].tolist() == [ns] * 4
        assert out[4] == out[5] == 1_700_000_000_123_457_000
        assert out[6] == 1_700_000_000_500_000_000
        assert out[7] == ns
        assert (out[8:] == np.iinfo(np.int64).min).all()
        assert times.to_datetime64(np.datetime64(ns, "ns")).astype(np.int64) == ns
        assert times.to_datetime64(UTCDateTime(ns=ns)).astype(np.int64) == ns

    def test_strings_vectorized(self):
        s = pd.Series(["2024-01-01T00:00:00Z", None], dtype="str")
        out = times.to_datetime64(s)
        assert out[0] == np.datetime64("2024-01-01", "ns") and np.isnat(out[1])
        out = times.to_datetime64(["2024-01-01", "2024-01-02T00:00:00.5"])
        assert out[1] - out[0] == np.timedelta64(86_400_500_000_000, "ns")

    def test_numbers(self):
        out = times.to_datetime64(np.array([0.0, 1.5, np.nan]))
        assert out[1].astype(np.int64) == 1_500_000_000 and np.isnat(out[2])
        assert times.epoch_seconds(out)[1] == 1.5
        assert np.isnan(times.epoch_seconds(out)[2])

    def test_seconds_since_and_back(self):
        a = times.to_datetime64(["2024-01-01T00:00:10.000000001", None])
        ref = times.to_datetime64(["2024-01-01T00:00:00", "2024-01-01"])
        rel = times.seconds_since(a, ref)
        assert rel[0] == 10.000000001 and np.isnan(rel[1])
        assert times.seconds_since(a, ref[0])[0] == rel[0]
        back = times.from_seconds(np.array([10.000000001]), ref[0])
        assert back[0] == a[0]
        assert times.from_seconds(np.array([1.0]))[0].astype(np.int64) == 10**9
        assert np.isnat(times.from_seconds(np.array([np.nan]))[0])

    def test_conversions(self):
        t = times.to_datetime64(["2024-01-01T00:00:00.1234567", None])
        utc = times.to_utcdatetimes(t)
        assert utc[0].ns == 1_704_067_200_123_456_700 and utc[1] is None
        assert times.to_utcdatetimes(t[0])[0].ns == utc[0].ns
        with pytest.raises(ValueError):
            times.to_utcdatetimes("not a time")
        py = times.to_pydatetimes(t)
        assert py == [dt.datetime(2024, 1, 1, 0, 0, 0, 123457), None]

    def test_microseconds_round_to_nearest(self):
        # 499 ns rounds down, 500 ns up (not up from 1 ns, not to even).
        base = 1_704_067_200_000_000_000
        ns = np.array([base + 1, base + 499, base + 500, base + 1499, base + 1500])
        us = [d.microsecond for d in times.to_pydatetimes(ns.view("datetime64[ns]"))]
        assert us == [0, 0, 1, 1, 2]
        neg = np.array([-1, -500, -501]).view("datetime64[ns]")
        assert [d.microsecond for d in times.to_pydatetimes(neg)] == [0, 0, 999999]

    def test_scalar_inputs(self):
        assert times.epoch_seconds("2024-01-01") == 1_704_067_200.0
        assert np.isnan(times.epoch_seconds(None))
        assert times.seconds_since("2024-01-01", "2023-01-01") == 365 * 86400.0
        both = times.seconds_since(["2024-01-01", None], "2023-01-01")
        assert both[0] == 365 * 86400.0 and np.isnan(both[1])

    def test_missing_values(self):
        out = times.to_datetime64([pd.NA, "2020-01-01", None, np.nan, pd.NaT])
        assert np.isnat(out[[0, 2, 3, 4]]).all() and not np.isnat(out[1])
        for dtype in (object, "str"):
            s = pd.Series([pd.NA, "2020-01-01"], dtype=dtype)
            assert np.isnat(times.to_datetime64(s)[0])
        mixed = times.to_datetime64([pd.NA, dt.datetime(2020, 1, 1)])
        assert np.isnat(mixed[0]) and mixed[1] == np.datetime64("2020-01-01")

    def test_arrow_timestamps(self):
        import pyarrow as pa

        # Nulls never send the integers through float64.
        ns = [1_704_067_200_123_456_789, None, 2**63 - 1]
        exact = pd.Series(
            pd.array(
                pa.array(ns, pa.timestamp("ns", tz="UTC")),
                dtype=pd.ArrowDtype(pa.timestamp("ns", tz="UTC")),
            )
        )
        assert times.epoch_ns(exact).tolist() == [ns[0], -(2**63), ns[2]]

        for tz in (None, "UTC", "Europe/Paris"):
            kind = pd.ArrowDtype(pa.timestamp("us", tz=tz))
            first = pd.Timestamp("2020-01-01 01:00", tz=tz)
            s = pd.Series(pd.array([first, None], dtype=kind))
            out = times.to_datetime64(s)
            assert out[0] == np.datetime64(
                first.tz_localize(None)
                if tz is None
                else first.tz_convert("UTC").tz_localize(None)
            )
            assert np.isnat(out[1])
        far = pd.Series(
            pd.array(
                [pd.Timestamp("2500-01-01")], dtype=pd.ArrowDtype(pa.timestamp("s"))
            )
        )
        with pytest.raises(ValueError, match="2262-04-11"):
            times.to_datetime64(far)

    def test_max_seconds(self):
        assert times.MAX_SECONDS == 9_223_372_036.0
        for bad in (9.5e9, -9.5e9, times.MAX_SECONDS, -times.MAX_SECONDS):
            with pytest.raises(ValueError, match="2262-04-11"):
                times.to_datetime64([bad])
            with pytest.raises(ValueError, match="2262-04-11"):
                times.to_datetime64(np.array([bad]))
        ok = times.to_datetime64(np.array([9.2e9, -9.2e9]))
        assert ok.astype(np.int64).tolist() == [
            9_200_000_000 * 10**9,
            -9_200_000_000 * 10**9,
        ]

    def test_other_and_unsupported_units(self):
        tens = np.array([1], dtype="datetime64[10s]")
        assert times.epoch_ns(tens)[0] == 10 * 10**9
        weeks = np.array([1], dtype="datetime64[W]")
        assert times.epoch_ns(weeks)[0] == 7 * 86_400 * 10**9
        with pytest.raises(ValueError, match="2262-04-11"):
            times.to_datetime64(np.array([10**8], dtype="datetime64[D]"))
        with warnings.catch_warnings():
            # numpy deprecates the generic unit; seis reads it as all NaT.
            warnings.simplefilter("ignore", DeprecationWarning)
            generic = np.array([np.datetime64("NaT")])
            assert np.isnat(times.to_datetime64(np.datetime64("NaT")))
        assert np.isnat(times.to_datetime64(generic)).all()
        # Calendar units and units finer than 1 ns: nothing gives them.
        for unit in ("Y", "M", "ps", "fs", "as", "10ps"):
            with pytest.raises(ValueError, match=r"datetime64\[.*\] times are not"):
                times.to_datetime64(np.array([1], dtype=f"datetime64[{unit}]"))

    def test_infinity_is_out_of_range(self):
        for value in (np.array([np.inf]), np.array([-np.inf]), [np.inf]):
            with pytest.raises(ValueError, match="2262-04-11"):
                times.to_datetime64(value)
            ns, bad = times._checked_ns(value)
            assert bad.tolist() == [True] and ns.tolist() == [-(2**63)]
        ns, bad = times._checked_ns(np.array([np.nan]))
        assert bad.tolist() == [False] and ns.tolist() == [-(2**63)]

    def test_arrow_dates(self):
        days = pd.Series(
            pd.array([dt.date(2024, 5, 1), None], dtype="date32[day][pyarrow]")
        )
        out = times.to_datetime64(days)
        assert out[0] == np.datetime64("2024-05-01") and np.isnat(out[1])
        ms = pd.Series(pd.array([dt.date(2024, 5, 1)], dtype="date64[pyarrow]"))
        assert times.to_datetime64(ms)[0] == np.datetime64("2024-05-01")

    def test_unreadable_strings(self):
        with pytest.raises(ValueError, match="cannot read 'nope' as a time"):
            times.to_datetime64(["2024-01-01", "nope"])

    def test_out_of_range_masked(self):
        ns, bad = times._checked_ns(["2500-01-01", "2020-01-01"])
        assert bad.tolist() == [True, False] and ns[0] == -(2**63)

    def test_bad_values(self):
        with pytest.raises((TypeError, ValueError)):
            times.to_datetime64([object()])


class TestWarnings:
    def test_message(self):
        msg = _warn.warning_message(
            "have no origin", [f"e{i}" for i in range(25)] + ["e0"]
        )
        assert msg.startswith("25 event(s) have no origin: e0, e1")
        assert msg.endswith("e19 and 5 more")
        assert (
            _warn.warning_message("x", ["a"], noun="station(s)") == "1 station(s) x: a"
        )

    def test_warn_events(self):
        class Mine(EventSkippedWarning):
            pass

        def api():
            return _warn.warn_events(Mine, "were skipped", ["a", "b"])

        with pytest.warns(Mine, match="2 event") as record:
            assert api()
        assert record[0].filename == __file__
        assert issubclass(Mine, SeisWarning) and issubclass(Mine, UserWarning)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert not _warn.warn_events(Mine, "x", [])

    def test_count(self):
        msg = _warn.warning_message(
            "lack stations", ["A", "A", "B"], noun="pick(s)", count=3
        )
        assert msg == "3 pick(s) lack stations: A, B"
        with pytest.warns(MissingStationWarning, match="^5 pick"):
            _warn.warn_events(
                MissingStationWarning, "x", ["A"], noun="pick(s)", count=5
            )


class TestChecks:
    def test_require_columns(self):
        frame = pd.DataFrame({"a": [1], "b": [2]})
        checks.require_columns(frame, ["a", "b"], "picks")
        with pytest.raises(ValueError, match=r"picks table is missing columns \['c'\]"):
            checks.require_columns(frame, ["a", "c"], "picks")
        with pytest.raises(
            TypeError, match="picks: must be a pandas DataFrame, got dict"
        ):
            checks.require_columns({"a": [1]}, ["a"], "picks")

    def test_positive(self):
        assert checks.positive("a", np.int64(2)) == 2.0
        assert checks.not_negative("a", 0) == 0.0
        for bad in (0.0, -1.0, np.nan, np.inf):
            with pytest.raises(ValueError, match="a: must be finite and positive, got"):
                checks.positive("a", bad)
        for bad in (-1.0, np.nan, np.inf):
            with pytest.raises(ValueError, match="a: must be finite and not negative"):
                checks.not_negative("a", bad)

    def test_numbers(self):
        assert checks.numbers("a", 2).tolist() == [2.0]
        assert checks.numbers("a", [0, 1], zero=True).tolist() == [0.0, 1.0]
        for zero, value in ((False, 0.0), (True, -1.0), (True, np.nan), (True, np.inf)):
            rule = "must be finite and " + ("not negative" if zero else "positive")
            for given, name in ((value, "a"), ([1.0, value, value], r"a\[1\]")):
                with pytest.raises(ValueError, match=f"^{name}: {rule}, got {value}$"):
                    checks.numbers("a", given, zero=zero)
        for bad in ([], [[1.0]]):
            with pytest.raises(ValueError, match="a: must be a number or a sequence"):
                checks.numbers("a", bad)

    def test_one_or_each(self):
        assert checks.one_or_each("a", 0, 2, "layers").tolist() == [0.0, 0.0]
        given = np.array([1.0, 2.0])
        out = checks.one_or_each("a", given, 2, "layers")
        assert out.tolist() == [1.0, 2.0] and not np.shares_memory(out, given)
        with pytest.raises(ValueError, match="or one for each of 3 layers"):
            checks.one_or_each("a", given, 3, "layers")
        with pytest.raises(ValueError, match=r"^a\[1\]: .* not negative, got -1\.0$"):
            checks.one_or_each("a", [0.0, -1.0], 2, "layers")

    def test_as_1d(self):
        x = np.arange(3.0)
        assert checks.as_1d(x, np.float64, "x") is x
        assert checks.as_1d([1, 2], np.float64, "x").dtype == np.float64
        assert checks.as_1d(None, np.float64, "x") is None
        with pytest.raises(ValueError, match="x: must be one-dimensional, got 2"):
            checks.as_1d(np.zeros((2, 2)), np.float64, "x")


class TestDefaults:
    def test_defaults(self):
        d = Defaults({"a": 1, "b": 2.0})
        assert dict(d) == {"a": 1, "b": 2.0} and len(d) == 2 and "a" in d
        assert d.value("a", None) == 1 and d.value("a", 5) == 5
        assert "Defaults(" in repr(d)
        with pytest.raises(TypeError, match="unknown parameter"):
            d.value("c", 1)

    def test_collect(self):
        """The given (not None) values of a scope, of the named defaults
        or of all of them; an unknown name or one missing from the scope
        is a programming error."""
        d = Defaults({"a": 1, "b": 2.0, "c": 3})

        def f(a=None, b=None, c=None, other=4):
            return d.collect(locals()), d.collect(locals(), ("a", "b"))

        assert f(b=3.0, c=5, other=1) == ({"b": 3.0, "c": 5}, {"b": 3.0})
        assert f() == ({}, {})
        with pytest.raises(TypeError, match="unknown parameter"):
            d.collect({"x": 1}, ("x",))
        with pytest.raises(KeyError):
            d.collect({"a": 1})

    def test_reject_unknown(self):
        """Python's own message for an unexpected keyword, with the
        replacement of a former name."""
        reject_unknown("f", {})
        reject_unknown("f", {}, {"old": "use new"})
        with pytest.raises(
            TypeError, match=r"^f\(\) got an unexpected keyword argument 'x'$"
        ):
            reject_unknown("f", {"x": 1, "y": 2}, {"y": "never reached"})
        with pytest.raises(
            TypeError,
            match=r"^f\(\) got an unexpected keyword argument 'old': use new$",
        ):
            reject_unknown("f", {"old": 1}, {"old": "use new"})

    def test_dict_idioms(self):
        """A dict: copies and ``|`` are plain dicts, JSON and pickle work."""
        d = Defaults({"w": [1.0, [2.0]], "n": 3, "nested": {"x": [1]}})
        assert isinstance(d, dict) and d == {
            "w": (1.0, (2.0,)),
            "n": 3,
            "nested": {"x": (1,)},
        }
        for edited in (d.copy(), d | {"n": 4}, {"n": 4} | d, dict(d), {**d}):
            assert type(edited) is dict
            edited["n"] = 5
        assert d["n"] == 3
        assert (d | {"n": 4})["n"] == 4
        assert json.loads(json.dumps(d)) == {
            "w": [1.0, [2.0]],
            "n": 3,
            "nested": {"x": [1]},
        }
        for again in (pickle.loads(pickle.dumps(d)), copy.deepcopy(d), copy.copy(d)):
            assert type(again) is Defaults and again == d

    def test_read_only(self):
        d = Defaults({"w": [1.0, 2.0], "nested": {"x": [1]}})
        changes = (
            lambda: d.__setitem__("w", 1),
            lambda: d.__delitem__("w"),
            lambda: d.update(w=1),
            lambda: d.pop("w"),
            lambda: d.popitem(),
            lambda: d.setdefault("z", 1),
            lambda: d.clear(),
            lambda: d["w"].append(3.0),
            lambda: d["nested"].update(x=2),
        )
        for change in changes:
            with pytest.raises((TypeError, AttributeError)):
                change()
        with pytest.raises(TypeError, match="read-only"):
            d |= {"w": 1}
        assert d == {"w": (1.0, 2.0), "nested": {"x": (1,)}}


class TestGeo:
    def test_azimuthal_gaps(self):
        event = np.array([2, 0, 0, 2, 2])
        azimuth = np.array([350.0, 90.0, 10.0, 10.0, 120.0])
        gaps = geo.azimuthal_gaps(event, azimuth, 3)
        np.testing.assert_allclose(gaps, [280.0, 360.0, 230.0])

    def test_wrap_longitude(self):
        assert geo.wrap_longitude(180.0) == -180.0
        assert geo.wrap_longitude(-180.0) == -180.0
        assert geo.wrap_longitude(190.0) == pytest.approx(-170.0)
        out = geo.wrap_longitude([359.0, -361.0, np.nan])
        np.testing.assert_allclose(out[:2], [-1.0, -1.0])
        assert np.isnan(out[2])
        # A value a rounding error below -180 wraps to -180, not 180.
        edge = np.nextafter(-180.0 - 360.0, -np.inf)
        assert -180.0 <= geo.wrap_longitude(edge) < 180.0
        assert geo.wrap_longitude(np.nextafter(-180.0, -np.inf)) < 180.0
        inside = np.array([-120.3, 0.1 + 0.2, -180.0, 179.99999999999997])
        assert geo.wrap_longitude(inside).tobytes() == inside.tobytes()

    def test_distances(self):
        from obspy.geodetics import gps2dist_azimuth

        d = geo.distance(0.0, 0.0, [0.0, 1.0, 0.0], [1.0, 0.0, 180.0])
        np.testing.assert_allclose(d, [6371000 * np.pi / 180] * 2 + [6371000 * np.pi])
        # Within the sphere-versus-ellipsoid difference of ObsPy's distance.
        ref = gps2dist_azimuth(35.0, -120.0, 35.5, -119.0)[0]
        assert geo.distance(35.0, -120.0, 35.5, -119.0) == pytest.approx(ref, rel=5e-3)
        xyz = geo.ecef([0.0, 0.0], [0.0, 0.0], [0.0, 10000.0])
        assert np.linalg.norm(xyz[0] - xyz[1]) == pytest.approx(10000.0)
        assert xyz.shape == (2, 3)
        # degrees and arc lengths, as ObsPy's (km) conversions
        from obspy.geodetics import degrees2kilometers, kilometers2degrees

        assert geo.degrees_to_metres(1.5) == pytest.approx(
            degrees2kilometers(1.5) * 1000, rel=1e-15
        )
        assert geo.metres_to_degrees(150000.0) == pytest.approx(
            kilometers2degrees(150.0), rel=1e-15
        )

    def test_synthetic_datasets_have_their_own_models(self):
        from seis import examples

        first = examples.make_synthetic(n_events=1, n_stations=2)
        second = examples.make_synthetic(n_events=1, n_stations=2)
        default_vp = examples.DEFAULT_MODEL.vp.copy()
        assert first.model is not examples.DEFAULT_MODEL
        first.model.loc[0, "vp"] = 5500.0
        assert second.model.vp[0] == default_vp[0]
        np.testing.assert_array_equal(examples.DEFAULT_MODEL.vp, default_vp)
        third = examples.make_synthetic(n_events=1, n_stations=2)
        assert third.model.vp[0] == default_vp[0]
        # A given model is copied too.
        given = examples.make_synthetic(1, 2, model=second.model)
        given.model.loc[0, "vp"] = 7000.0
        assert second.model.vp[0] == default_vp[0]

    def test_thread_census_reads_task_names(self, tmp_path, monkeypatch):
        # A stand-in for /proc/self/task, so this runs on every platform:
        # the main thread, a pool worker, an unnamed and a named thread, and
        # one that ended while it was read (no comm).
        from seis import test

        tasks = tmp_path / "task"
        for tid, name in [(os.getpid(), "python"), (1, "seis-0"), (2, "python")]:
            (tasks / str(tid)).mkdir(parents=True)
            (tasks / str(tid) / "comm").write_text(name + "\n")
        (tasks / "3").mkdir()
        (tasks / "4").mkdir()
        (tasks / "4" / "comm").write_text("tokio-runtime\n")
        real = test.Path
        monkeypatch.setattr(
            test, "Path", lambda p: tasks if p == "/proc/self/task" else real(p)
        )
        assert test.thread_census() == {"seis": 1, "unnamed": 1, "named": 1}
        tasks = tmp_path / "missing"  # (no /proc: not Linux; read late)
        with pytest.raises(RuntimeError, match="needs Linux"):
            test.thread_census()

    def test_synthetic_dataset_across_antimeridian(self):
        from shared import make_synthetic

        data = make_synthetic(n_events=2, n_stations=6, center=(35.0, 179.95))
        lons = [s.longitude for s in data.inventory[0]]
        assert all(-180 <= lon < 180 for lon in lons)
        assert min(lons) < -179 and max(lons) > 179
        assert data.truth["longitude"].between(-180, 180).all()


@pytest.mark.parametrize(
    "value",
    [
        np.array(["2263-01-01"], dtype="datetime64[us]"),
        pd.Series(pd.to_datetime(["2263-01-01"])),
        [dt.datetime(2263, 1, 1)],
        [1e10],
        np.array([-1e10]),
        ["2263-01-01"],
        [pd.Timestamp("1600-01-01").as_unit("s")],
    ],
)
def test_times_out_of_range(value):
    with pytest.raises(ValueError, match="1677-09-21 and 2262-04-11"):
        times.to_datetime64(value)


_FAR = [
    np.array(["2500-01-01"], dtype="datetime64[us]"),
    ["2500-01-01"],
    pd.Series(["2500-01-01"], dtype="str"),
    pd.Series(["2500-01-01"], dtype=object),
    pd.Series(pd.to_datetime(["2500-01-01"])),
    pd.DatetimeIndex(pd.to_datetime(["2500-01-01"])),
    pd.Series(pd.to_datetime(["2500-01-01"])).dt.tz_localize("UTC"),
    [np.datetime64("2500-01-01")],
]


@pytest.mark.parametrize("value", _FAR)
def test_far_times_are_never_wrapped(value):
    # numpy 2.2 casts datetime64[us] 2500-01-01 to ns silently, giving
    # 1915-06-14; every path checks the range before casting instead.
    # (Run against numpy 2.2.6 as well; see the report.)
    with pytest.raises(ValueError, match="2262-04-11"):
        times.to_datetime64(value)
    ns, bad = times._checked_ns(value)
    assert bad.all() and (ns == -(2**63)).all()


def test_arrival_of_other_event_ignored():
    picks = pd.DataFrame(
        {"event_id": ["a", "b"], "resource_id": ["pa", "pb"], "station": ["S", "S"]}
    )
    origins = pd.DataFrame({"event_id": ["a", "b"], "resource_id": ["oa", "ob"]})
    arrivals = pd.DataFrame(
        {"event_id": ["a"], "origin_id": ["oa"], "pick_id": ["pb"], "phase": ["S"]}
    )
    t = T.to_tables({"picks": picks, "origins": origins, "arrivals": arrivals})
    assert len(select.phase_picks(t)) == 0  # neither pick has a phase of its own


def test_uncertainty_from_lower_and_upper():
    inf = np.inf
    rows = [
        # (uncertainty, lower, upper, derived)
        (0.1, 0.5, 0.5, 0.1),  # the uncertainty wins
        (np.nan, 0.2, 0.4, 0.3),  # the mean of both bounds
        (np.nan, np.nan, np.nan, np.nan),
        (np.nan, 0.4, np.nan, 0.4),  # one bound: itself, not halved
        (np.nan, np.nan, 0.3, 0.3),
        (inf, 0.1, 0.1, inf),  # infinity kept, never made finite
        (np.nan, inf, 0.1, inf),
        (np.nan, np.nan, inf, inf),
        (np.nan, 1e308, 1e308, 1e308),  # no overflow
        # An invalid (negative) bound is never averaged into a valid value
        # or into NaN (which means missing): the result is that value.
        (np.nan, -0.1, 0.3, -0.1),
        (np.nan, 0.3, -0.1, -0.1),
        (np.nan, -0.2, -0.1, -0.2),
        (np.nan, -inf, 0.3, -inf),
        (np.nan, inf, -inf, -inf),
        (np.nan, -0.5, np.nan, -0.5),
        (-0.5, 0.1, 0.1, -0.5),  # a given uncertainty is kept as is
    ]
    unc, lo, hi, want = (list(c) for c in zip(*rows, strict=True))
    picks = pd.DataFrame(
        {
            "event_id": "e",
            "resource_id": [f"p{i}" for i in range(len(rows))],
            "station": "S",
            "phase_hint": "P",
            "uncertainty": unc,
            "lower_uncertainty": lo,
            "upper_uncertainty": hi,
        }
    )
    out = select.phase_picks(T.to_tables({"picks": picks}))
    np.testing.assert_allclose(out["derived_uncertainty"], want, rtol=1e-15)
    # The raw fields stay as given, for programs with their own rule.
    for column, values in zip(
        ("uncertainty", "lower_uncertainty", "upper_uncertainty"),
        (unc, lo, hi),
        strict=True,
    ):
        np.testing.assert_array_equal(out[column], values)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        both = select.derived_uncertainty([np.nan], [inf], [-inf])
    assert both[0] == -inf


def test_preferred_origin_is_per_event():
    # Event b prefers an origin id that event a also has (not preferred):
    # a's arrivals of that origin must not count.
    origins = pd.DataFrame(
        {"event_id": ["a", "a", "b"], "resource_id": ["oa", "ob", "ob"], "time": 0.0}
    )
    events = pd.DataFrame({"event_id": ["a", "b"], "preferred_origin_id": ["oa", "ob"]})
    picks = pd.DataFrame(
        {"event_id": ["a", "b"], "resource_id": ["p", "p"], "station": "S"}
    )
    arrivals = pd.DataFrame(
        {
            "event_id": ["a", "a", "b"],
            "origin_id": ["oa", "ob", "ob"],
            "pick_id": "p",
            "phase": ["P", "S", "S"],
            "time_weight": [0.9, 0.1, 0.5],
        }
    )
    t = T.to_tables(
        {"events": events, "origins": origins, "picks": picks, "arrivals": arrivals}
    )
    out = select.phase_picks(t, arrivals=True).set_index("event_id")
    assert out.loc["a", "phase"] == "P" and out.loc["a", "time_weight"] == 0.9
    assert out.loc["b", "phase"] == "S" and out.loc["b", "time_weight"] == 0.5


def _channels(**cols) -> pd.DataFrame:
    """A station DataFrame of network XX, station A, default coordinates."""
    base = {"network": "XX", "station": "A", "latitude": 40.0}
    base |= {"longitude": -120.0, "elevation": 100.0, "depth": 0.0}
    return pd.DataFrame(base | cols)


def _rows(*codes, **cols) -> pd.DataFrame:
    """Rows of XX.A with (location, channel) ``codes``."""
    loc, cha = zip(*codes, strict=True)
    return pd.DataFrame(
        {"network": "XX", "station": "A", "location": loc} | {"channel": cha} | cols
    )


class TestReceivers:
    """The one receiver rule (finding 4): channel, location, then station."""

    inventory = _channels(
        location=["00", "00", "10"], channel=["HHZ", "HNZ", "HHZ"], depth=[0, 0, 500.0]
    )

    @pytest.mark.parametrize(
        "location, channel, depth",
        [
            ("10", "HHZ", 500.0),  # the channel
            ("10", "", 500.0),  # the location (SeisBench picks have no channel)
            ("10", "BHZ", 500.0),  # the location, for a channel it lacks
            ("00", "", 0.0),  # the location, its channels at one position
            ("", "HHZ", np.nan),  # the station: 00 and 10 differ, ambiguous
            ("20", "", np.nan),
        ],
    )
    def test_match_order(self, location, channel, depth):
        from seis.core.stations import StationLookup

        rows = _rows((location, channel))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            joined = select.join_stations(rows, self.inventory, how="left")
            got = StationLookup(self.inventory).get("XX", "A", location, channel)
        np.testing.assert_equal(joined["depth"].to_numpy(), [depth])
        assert (got is None) == np.isnan(depth)
        if got is not None:
            assert got.depth == depth
        ambiguous = [w for w in caught if w.category is StationPositionWarning]
        assert len(ambiguous) == 2 * np.isnan(depth)

    def test_station_level_when_unambiguous(self):
        # one location only: picks of any location take it
        inv = self.inventory[self.inventory["location"] == "10"]
        joined = select.join_stations(_rows(("", ""), ("00", "HHZ")), inv)
        assert joined["depth"].tolist() == [500.0, 500.0]
        # positions within the tolerance are one
        near = self.inventory.assign(
            depth=0.0, latitude=40.0 + np.array([0.0, 3e-6, 6e-6])
        )
        assert select.join_stations(_rows(("", "")), near)["latitude"].tolist() == [
            40.0
        ]

    def test_conflicting_positions_warn_once(self):
        rows = _rows(("", "HHZ"), ("", "HHZ"), ("30", "X"))
        with pytest.warns(StationPositionWarning, match="2 channel") as caught:
            joined = select.join_stations(rows, self.inventory, how="left")
        assert len(caught) == 1
        assert str(caught[0].message).endswith(": XX.A..HHZ, XX.A.30.X")
        assert joined["latitude"].isna().all()

    @pytest.mark.parametrize("known", [0, 1])
    def test_a_missing_elevation_is_no_other_position(self, known):
        """The channel with an elevation gives its station's, in any order."""
        from seis.core.stations import at_sea_level, channel_table, first_channels

        elevation = [np.nan, np.nan]
        elevation[known] = 250.0
        table = _channels(channel=["HHZ", "HNZ"], elevation=elevation)
        table = channel_table(table)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            joined = select.join_stations(_rows(("", ""), ("", "HHZ")), table)
            assert joined["elevation"].tolist() == [250.0, 250.0]
            assert first_channels(table)["elevation"].tolist() == [250.0]
            assert at_sea_level(table)["elevation"].tolist() == [250.0, 250.0]
        # not one of a channel elsewhere
        moved = table.assign(latitude=[40.0, 41.0])
        with pytest.warns(MissingElevationWarning, match="^1 station"):
            level = at_sea_level(moved)["elevation"]
        assert sorted(level) == [0.0, 250.0]

    def test_receiver_elevation(self):
        from seis.core.stations import receiver_elevation

        table = select.join_stations(_rows(("10", "HHZ")), self.inventory)
        assert receiver_elevation(table).tolist() == [-400.0]
        # a missing depth is 0
        assert receiver_elevation(table.assign(depth=np.nan)).tolist() == [100.0]


class TestEpochs:
    """Epochs are kept and the pick's time selects one (finding 11)."""

    @staticmethod
    def inventory(end=None):
        from obspy.core.inventory import Channel

        def channel(lat, start, stop):
            return Channel(
                "HHZ",
                "",
                lat,
                -120.0,
                0.0,
                0.0,
                start_date=UTCDateTime(start),
                end_date=stop and UTCDateTime(stop),
            )

        return Inventory(
            [
                Network(
                    "XX",
                    [
                        Station(
                            "A",
                            40.0,
                            -120.0,
                            0.0,
                            channels=[
                                channel(40.0, "2000-01-01", "2010-01-01"),
                                channel(41.0, "2010-01-01", end),
                            ],
                        )
                    ],
                )
            ]
        )

    def test_relocated_arrivals_are_to_the_receiver_of_the_epoch(self):
        """Distances and azimuths carried to a relocated origin are to the
        receiver in the epoch of each pick."""
        from seis.locate._relocated import carried_arrivals

        def event(year):
            pick = ev.Pick(
                time=UTCDateTime(year, 1, 1),
                waveform_id=ev.WaveformStreamID("XX", "A", "", "HHZ"),
                phase_hint="P",
            )
            origin = ev.Origin(
                time=UTCDateTime(year, 1, 1),
                latitude=40.5,
                longitude=-120.0,
                depth=5000.0,
                arrivals=[ev.Arrival(pick_id=pick.resource_id, phase="P")],
            )
            return ev.Event(picks=[pick], origins=[origin])

        tables = T.to_tables(ev.Catalog([event(2005), event(2015)]))
        origins = tables.origins.assign(resource_id=["a", "b"])
        got = carried_arrivals(tables, origins, self.inventory(), "test")
        # 0.5 degree south of the first epoch, north of the second
        assert got["azimuth"].round().tolist() == [180.0, 0.0]
        assert got["distance"].to_numpy() == pytest.approx([0.5, 0.5], rel=1e-2)

    def test_channel_table_keeps_epochs(self):
        from seis.core.stations import channel_table, is_channel_table

        # an end beyond datetime64[ns] (StationXML's 2599 for open) is open
        table = channel_table(self.inventory("2599-12-31"))
        assert table["latitude"].tolist() == [40.0, 41.0]
        assert table["start_date"].dtype == "datetime64[ns]"
        assert table["end_date"].isna().tolist() == [False, True]
        assert is_channel_table(table)
        assert not is_channel_table(table.assign(start_date=0))

    def test_pick_time_selects_the_epoch(self):
        from seis.core.stations import StationLookup

        times = pd.to_datetime(["2005-01-01", "2015-01-01", "2010-01-01", None])
        rows = _rows(*[("", "HHZ")] * 4, time=times)
        with pytest.warns(StationPositionWarning, match="give the pick times"):
            joined = select.join_stations(rows, self.inventory(), how="left")
        np.testing.assert_equal(
            joined["latitude"].to_numpy(), [40.0, 41.0, 41.0, np.nan]
        )
        lookup = StationLookup(self.inventory())
        assert lookup.get("XX", "A", "", "HHZ", UTCDateTime(2003, 1, 1)).latitude == 40
        # the channels open at a time, an epoch's end excluded
        for time, latitude in (("2005", [40.0]), ("2010", [41.0]), ("1990", [])):
            rows = lookup.open_at(pd.Timestamp(time).value)
            assert rows["latitude"].tolist() == latitude
        # a time outside every epoch: both positions are candidates
        with pytest.warns(StationPositionWarning):
            assert lookup.get("XX", "A", "", "HHZ", UTCDateTime(1990, 1, 1)) is None

    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
    @pytest.mark.parametrize("column", ["latitude", "longitude"])
    def test_a_channel_without_coordinates_is_no_receiver(self, column, value):
        """In every program: a missing or infinite latitude or longitude."""
        from seis.core.stations import StationLookup

        table = _channels(
            station=["A", "B"], channel="HHZ", latitude=40.0, longitude=10.0
        )
        table.loc[0, column] = value
        rows = _rows(("", "HHZ"), ("", "HHZ")).assign(station=["A", "B"])
        lookup = StationLookup(table)
        assert lookup.resolve(rows).tolist() == [-1, 1]
        assert lookup.located.tolist() == [False, True]
        assert lookup.get("XX", "A", "", "HHZ") is None
        assert select.missing_stations(rows, table) == ["XX.A"]
        assert select.join_stations(rows, table)["station"].tolist() == ["B"]

    def test_data_of_no_single_position_use_the_stations_first(self):
        """For a program with one position per station, codes or a time that
        fit several positions give the station's first listed channel with
        coordinates; a channel without them is still no receiver."""
        from seis.core.stations import StationLookup

        lookup = StationLookup(
            _channels(
                station=["A", "A", "A", "B", "C", "C"],
                channel=["HHZ", "HHN", "HNZ", "HHZ", "HHZ", "HHZ"],
                depth=[0.0, 1.2, 0.0, 0.0, 0.0, 0.0],
                latitude=[np.nan, 40.0, 40.0, np.nan, 41.0, 41.1],
                start_date=[None] * 4 + ["2000-01-01", "2010-01-01"],
                end_date=[None] * 4 + ["2005-01-01", None],
            )
        )
        rows = _rows(*[("", c) for c in ("", "HNZ", "HHZ", "", "HHZ", "HHZ", "")])
        rows["station"] = ["A", "A", "A", "B", "C", "C", "D"]
        times = pd.to_datetime(["2007-01-01"] * 5 + ["2012-01-01"] * 2)
        with pytest.warns(StationPositionWarning) as caught:
            got = lookup._resolve_by_station(rows, times)
        assert got.tolist() == [1, 2, -1, -1, 4, 5, -1]
        assert len(caught) == 1
        message = str(caught[0].message)
        assert message.startswith("2 station(s)") and message.endswith("XX.A, XX.C")
        with pytest.warns(StationPositionWarning, match="2 channel.*XX.A.., XX.C"):
            got = lookup.resolve(rows, times)
        assert got.tolist() == [-1, 2, -1, -1, -1, 5, -1]

    def test_location_without_epoch_at_the_time_falls_back_to_the_station(self):
        """A pick whose location code has channels only in later epochs (at
        two positions) takes the station's position at its time, as UUSS
        labels old picks "01" (Green River B2)."""
        from seis.core.stations import StationLookup, channel_table

        df = _channels(
            location=["", "01", "01"],
            channel="HHZ",
            latitude=[40.0, 40.0, 40.1],
            start_date=["2000-01-01", "2010-01-01", "2012-01-01"],
            end_date=["2010-01-01", "2012-01-01", None],
        )
        lookup = StationLookup(channel_table(df))
        rows = _rows(*[("01", "HHZ")] * 3)
        times = pd.to_datetime(["2005-01-01", "2013-01-01", "2011-01-01"])
        with pytest.warns(
            StationPositionWarning, match="no epoch at the pick time"
        ) as caught:
            got = lookup.resolve(rows, times)
        assert len(caught) == 1 and str(caught[0].message).endswith("XX.A.01.HHZ")
        assert got.tolist() == [0, 2, 1]
        # the location's epochs where no level holds the time: ambiguous,
        # and the message does not ask for the times that were given
        with pytest.warns(StationPositionWarning) as caught:
            got = lookup.resolve(rows[:1], pd.to_datetime(["1990-01-01"]))
        assert got.tolist() == [-1]
        assert "give the pick times" not in str(caught[0].message)
        assert "at the pick time" in str(caught[0].message)

    def test_fallback_station_at_two_positions_is_ambiguous(self):
        from seis.core.stations import StationLookup, channel_table

        df = _channels(
            location=["", "", "01"],
            channel=["HHZ", "EHZ", "HHZ"],
            latitude=[40.0, 40.1, 40.0],
            start_date=["2000-01-01", "2000-01-01", "2010-01-01"],
            end_date=["2010-01-01", "2010-01-01", None],
        )
        lookup = StationLookup(channel_table(df))
        with pytest.warns(StationPositionWarning, match="at the pick time") as caught:
            got = lookup.resolve(_rows(("01", "HHZ")), pd.to_datetime(["2005-01-01"]))
        assert got.tolist() == [-1]
        assert len(caught) == 1

    def test_fallback_positions_are_compared_pairwise(self):
        """Two open channels 1.8 m apart, each within 1 m of a closed one
        listed first, are two positions."""
        from seis.core.stations import StationLookup, channel_table

        df = _channels(
            location=["01", "", ""],
            channel=["HHZ", "HHZ", "EHZ"],
            elevation=[1000.0, 999.1, 1000.9],
            start_date=["2010-01-01", "2000-01-01", "2000-01-01"],
            end_date=[None, "2010-01-01", "2010-01-01"],
        )
        lookup = StationLookup(channel_table(df))
        with pytest.warns(StationPositionWarning, match="at the pick time"):
            got = lookup.resolve(_rows(("01", "HHZ")), pd.to_datetime(["2005-01-01"]))
        assert got.tolist() == [-1]

    def test_same_position_epochs_need_no_time(self):
        from seis.core.stations import channel_table

        table = channel_table(self.inventory()).assign(latitude=40.0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            joined = select.join_stations(_rows(("", "")), table)
        assert joined["latitude"].tolist() == [40.0]

    def test_dataframe_epochs_and_repeats(self):
        from seis.core.stations import channel_table

        df = _channels(
            channel="HHZ",
            latitude=[40.0, 41.0, 42.0],
            start_date=["2000-01-01", "2010-01-01", "2010-01-01"],
            end_date=["2010-01-01", None, None],
        )
        # the third row repeats the second's epoch at another position
        with pytest.warns(StationPositionWarning, match="listed twice") as caught:
            table = channel_table(df)
        assert "XX.A..HHZ" in str(caught[0].message)
        assert table["latitude"].tolist() == [40.0, 41.0]
        assert table["start_date"].tolist() == list(
            pd.to_datetime(["2000-01-01", "2010-01-01"])
        )
        # a repeat at the same position is dropped silently
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert len(channel_table(pd.concat([df[:1], df[:1]]))) == 1

    def test_epochs_beyond_datetime64(self):
        from seis.core.stations import channel_table

        df = _channels(
            channel=["A", "B", "C", "D", "E"],
            start_date=["1500-01-01", "2500-01-01", None, None, np.inf],
            end_date=["2599-12-31", None, "1600-01-01", "3000-01-01", None],
        )
        table = channel_table(df)
        # a start in 2500 never begins and an end in 1600 is over: left out
        assert table["channel"].tolist() == ["A", "D"]
        assert table[["start_date", "end_date"]].isna().all().all()
        # the same of datetime64 objects
        for name in ("start_date", "end_date"):
            df[name] = [np.datetime64(t) if type(t) is str else t for t in df[name]]
            df[name] = df[name].astype(object)
        pd.testing.assert_frame_equal(channel_table(df), table)

    def test_open_starts_of_two_channels_are_two_epochs(self):
        from seis.core.stations import channel_table

        df = _channels(station=["A", "A", "B", "B"], latitude=[1.0, 1.0, 2.0, 2.0])
        # each station repeated at its own position: no warning
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            assert channel_table(df)["latitude"].tolist() == [1.0, 2.0]

    def test_colocated_epochs_give_the_one_of_the_time(self):
        from seis.core.stations import StationLookup

        inv = self.inventory()
        inv[0][0].channels[1].latitude = 40.000001
        lookup = StationLookup(inv)
        late = lookup.get("XX", "A", "", "HHZ", UTCDateTime(2015, 1, 1))
        assert late.latitude == 40.000001
        assert lookup.get("XX", "A", "", "HHZ").latitude == 40.0

    def test_one_time_per_row(self):
        from seis.core.stations import StationLookup

        with pytest.raises(ValueError, match="times: 2 values for 1 rows"):
            StationLookup(self.inventory()).resolve(_rows(("", "")), [0, 1])

    def test_one_position_per_station(self):
        from seis.core.stations import channel_table, first_channels, station_table

        table = channel_table(self.inventory())
        with pytest.warns(StationPositionWarning, match="one position per station"):
            first = first_channels(table)
        assert first["latitude"].tolist() == [40.0]
        with pytest.warns(StationPositionWarning, match="XX.A"):
            station_table(table)


def test_join_empty_station_table():
    rows = pd.DataFrame(
        {"network": ["XX"], "station": ["A"], "location": [""], "channel": ["Z"]}
    )
    empty = pd.DataFrame(
        columns=["network", "station", "latitude", "longitude", "elevation"]
    )
    assert len(select.join_stations(rows, empty)) == 0
    left = select.join_stations(rows, empty, how="left")
    assert len(left) == 1 and np.isnan(left["latitude"][0])


def test_times_at_the_range_edges():
    top = np.array([np.iinfo(np.int64).max], dtype="int64").view("datetime64[ns]")
    assert times.to_pydatetimes(top)[0] == dt.datetime(2262, 4, 11, 23, 47, 16, 854776)
    far = times.seconds_since(["2200-01-01"], "1700-01-01")[0]
    assert far == pytest.approx(500 * 365.2425 * 86400, rel=1e-4)
    assert times.seconds_since(["1700-01-01"], "2200-01-01")[0] == -far
    with pytest.raises(ValueError, match="2262-04-11"):
        times.from_seconds(np.array([86400.0 * 10]), "2262-04-10")
    assert times.from_seconds(np.array([-1.0]), "2262-04-10")[0] < np.datetime64(
        "2262-04-10"
    )


#: (lat1, lon1, lat2, lon2), (distance m, azimuth, back azimuth) from
#: GeographicLib 2.1 (Python), as obspy's gps2dist_azimuth returns them.
GEODESICS = [
    (
        (40.0, -120.0, 41.0, -121.0),
        (139698.75539274927, 322.96670009824686, 142.3172176863621),
    ),
    (
        (0.0, 0.0, 0.5, 179.7),
        (19944127.420750458, 15.556882793490544, 344.4425138908549),
    ),
    (
        (-33.9, 18.4, 33.9, -161.6),
        (20003931.458625447, 180.00000000000082, 179.99999999999918),
    ),
    ((89.9, 10.0, -89.9, -170.0), (20003931.458625447, -0.0, 0.0)),
    (
        (35.0, 139.0, 35.00001, 139.00001),
        (1.4367094360513588, 39.44947262828974, 219.4494783640548),
    ),
    (
        (-10.0, 170.0, 5.0, -175.0),
        (2349129.043408258, 45.74171042988528, 225.07793531935914),
    ),
    ((0.0, 0.0, 0.0, 180.0), (20003931.458625447, 0.0, 360.0)),
    ((12.0, 34.0, 12.0, 34.0), (0.0, 180.0, 360.0)),
]


class TestGeodesic:
    def test_geographiclib_values(self):
        """
        Karney's solution, nearly antipodal pairs included: distances to
        1e-12 relative, azimuths to 1e-9 degrees plus what the inputs'
        rounding allows. An endpoint is known to about one ulp of the
        Earth's radius (eps * a, 0.7 nm), which turns the azimuth of a line
        of length s by up to eps * a / s radians; libm's trig functions
        differ by an ulp or so across platforms, so the bound allows 8 such
        units. That is negligible next to 1e-9 on lines of a kilometre or
        more, but 4.5e-7 degrees on the 1.4 m line, where macOS and Windows
        differ from glibc by 9e-9.
        """
        points = np.array([p for p, _ in GEODESICS]).T
        want = np.array([w for _, w in GEODESICS]).T
        got = geo.gps2dist_azimuth(*points)
        np.testing.assert_allclose(got[0], want[0], rtol=1e-12, atol=1e-9)
        s = np.where(want[0] > 0, want[0], np.inf)  # (no line: the convention)
        tolerance = 1e-9 + np.degrees(8 * np.finfo(float).eps * 6378137.0 / s)
        assert tolerance.max() < 1e-6  # (still meaningful on the shortest line)
        for a, b in zip(got[1:], want[1:], strict=True):
            # (Pole to pole the back azimuth is 0 or 360: one direction.)
            d = np.abs(a - b) % 360.0
            assert (np.minimum(d, 360.0 - d) < tolerance).all()
        assert ((got[1] >= 0) & (got[1] < 360) & (got[2] >= 0) & (got[2] <= 360)).all()

    def test_matches_obspy(self):
        """
        obspy's own result per pair: GeographicLib's if installed (to 1e-9),
        else its Vincenty fallback, which is itself off by up to ~2e-6.
        """
        from obspy.geodetics import base

        rng = np.random.default_rng(3)
        n = 300
        lat1, lat2 = np.degrees(np.arcsin(rng.uniform(-1, 1, (2, n))))
        lon1, lon2 = rng.uniform(-180, 180, (2, n))
        lat2[:20] = -lat1[:20] + 30.0  # (far from antipodal: Vincenty converges)
        s, az, baz = geo.gps2dist_azimuth(lat1, lon1, lat2, lon2)
        ref = np.array(
            [
                base.gps2dist_azimuth(*p)
                for p in zip(lat1, lon1, lat2, lon2, strict=True)
            ]
        ).T
        exact = base.HAS_GEOGRAPHICLIB
        np.testing.assert_allclose(s, ref[0], rtol=1e-9 if exact else 1e-5)
        for a, b in ((az, ref[1]), (baz, ref[2])):
            d = np.abs(a - b) % 360.0
            assert np.minimum(d, 360.0 - d).max() < (1e-9 if exact else 1e-4)

    def test_broadcast_and_missing(self):
        s, az, baz = geo.gps2dist_azimuth(40.0, -120.0, [[41.0, np.nan, 95.0]], -121.0)
        assert s.shape == az.shape == baz.shape == (1, 3)
        assert s[0, 0] == pytest.approx(139698.75539274927, rel=1e-12)
        assert np.isnan(s[0, 1:]).all() and np.isnan(baz[0, 1:]).all()
        scalar = geo.gps2dist_azimuth(0.0, 0.0, 0.0, 1.0)
        assert all(x.shape == () for x in scalar)
        # 1-D inputs, broadcast ones too, reach Rust without a copy.
        lat = np.broadcast_to(np.float64(10.0), (4,))
        out = geo.gps2dist_azimuth(lat, np.arange(4.0), lat, np.arange(4.0) + 1.0)
        assert out[0].shape == (4,) and np.isfinite(out[0]).all()


def test_standard_deviation_of_uncertainties():
    """Uncertainties at a confidence level become Gaussian standard
    deviations; without a level (or with one outside (0, 100)) they are
    taken as one."""
    from seis.core._uncertainty import MAD_LEVEL, ONE_SIGMA, standard_deviation

    got = standard_deviation(
        [1959.964, 1.0, 1.0, 2.0, 3.0, 4.0, np.nan, 5.0],
        [95.0, MAD_LEVEL, ONE_SIGMA, np.nan, 100.0, 0.0, 95.0, 68.3],
    )
    # One-sigma levels as catalogs round them leave the value exactly.
    assert got[2] == 1.0 and got[7] == 5.0
    np.testing.assert_allclose(
        got, [1000.0, 1.482602, 1.0, 2.0, 3.0, 4.0, np.nan, 5.0], rtol=1e-6
    )
    assert standard_deviation(5.0, np.nan) == 5.0
    assert standard_deviation([], []).shape == (0,)


def test_standard_deviation_at_the_edge_levels():
    """Every level inside (0, 100) is converted, those just inside 0 and 100
    included, and a standard deviation falls as its level rises: at
    100 - 1 ulp the divisor is 8.262956 (from the upper tail), just above 0
    sqrt(pi / 2) level / 100 (from erfinv's series, below 1 %). Levels of
    0, 100 and outside are not given:
    the uncertainty stays. 0 (not given) stays 0 at any level, and a
    negative uncertainty (an error) converts as a positive one, keeping its
    sign. Before, a level just below 100 raised
    `statistics.StatisticsError` and one just above 0 gave infinities of
    either sign with a `RuntimeWarning`; after #60's first version, those
    levels made every uncertainty infinite, 0 and negative ones included."""
    from seis.core._uncertainty import standard_deviation

    top = float(np.nextafter(100.0, 0.0))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = standard_deviation([0.1, 0.1, 0.1, 0.1], [top, 1e-17, 1e-300, 5e-324])
        np.testing.assert_allclose(
            got[:3],
            [
                0.1 / 8.262956071936543,
                0.1 / 1.2533141373155e-19,
                0.1 / 1.2533141373155e-302,
            ],
            rtol=1e-12,
        )
        # the divisor underflows to 0: the limit
        assert got[3] == np.inf
        for dimensions in (1, 2):
            given = standard_deviation(
                [0.0, -0.0, np.nan, 5e-324, -5e-324, 0.1, 0.1, 0.1, 0.1, 0.1],
                [top, 1e-17, top, 99.0, 99.0, 0.0, 100.0, 150.0, -5.0, np.nan],
                dimensions=dimensions,
            )
            np.testing.assert_array_equal(
                given, [0.0, -0.0, np.nan, 5e-324, -5e-324, 0.1, 0.1, 0.1, 0.1, 0.1]
            )
            assert np.signbit(given[1]) and not np.signbit(given[0])
            # a negative value at a level converts as a positive one
            np.testing.assert_array_equal(
                standard_deviation([-0.1, -0.1], [top, 1e-17], dimensions=dimensions),
                -standard_deviation([0.1, 0.1], [top, 1e-17], dimensions=dimensions),
            )
    # at a level whose divisor underflows to 0, 0 stays 0 (not NaN) and the
    # rest is the limit; no numpy error state makes the conversion raise
    for dimensions in (1, 2):
        with np.errstate(all="raise"):
            vanishing = standard_deviation(
                [0.0, -0.0, np.nan, 0.1, -0.1, np.inf, -np.inf],
                5e-324,
                dimensions=dimensions,
            )
            standard_deviation([-5e-324, 0.1], [99.0, 1e-17], dimensions=dimensions)
        np.testing.assert_array_equal(
            vanishing, [0.0, -0.0, np.nan, np.inf, -np.inf, np.inf, -np.inf]
        )
        assert np.signbit(vanishing[1]) and not np.signbit(vanishing[0])
    # monotonic over adjacent levels at both edges and where the divisor
    # changes form (at 1 %, and where 0.5 + level / 200 rounds to 1)
    one = [1.0]
    for _ in range(8):
        one = [
            float(np.nextafter(one[0], 0.0)),
            *one,
            float(np.nextafter(one[-1], 2.0)),
        ]
    near_top = [top]
    for _ in range(8):
        near_top.insert(0, float(np.nextafter(near_top[0], 0.0)))
    levels = [5e-324, 1e-321, 1e-300, 1e-17, 1e-13, 1e-4, *one, 5.0, 50.0, 95.0]
    levels += [99.9999, *near_top]
    for dimensions in (1, 2):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            sigma = standard_deviation(0.1, levels, dimensions=dimensions)
        # (inf where the divisor or the standard deviation overflows)
        assert (sigma[:-1] >= sigma[1:]).all(), dimensions
        assert np.isfinite(sigma[2:]).all()
        # standard deviations that underflow stay nonzero, of their sign, and
        # monotonic too
        for value in (5e-324, 1e-323, 1e-322, -1e-323):
            tiny = standard_deviation(value, [99.0, 99.999, top], dimensions=dimensions)
            assert (np.sign(tiny) == np.sign(value)).all()
            assert (np.diff(np.abs(tiny)) <= 0.0).all(), (value, dimensions)
    # an ellipse's divisor stays finite up to 100, and is 0 only where the
    # level's hundredth underflows to 0
    ellipse = standard_deviation([0.1, 0.1], [top, 5e-324], dimensions=2)
    np.testing.assert_array_equal(np.isinf(ellipse), [False, True])
    assert 0.0 < ellipse[0] < 0.1


def test_standard_deviation_of_horizontal_ellipses():
    """The semi-axes of a horizontal ellipse at a level are divided by the
    radius that holds that much of a two-dimensional Gaussian."""
    from seis.core._uncertainty import ONE_SIGMA, standard_deviation

    got = standard_deviation(
        [2447.7468, 1515.1948, 1.0, 2.0, 3.0, np.nan],
        [95.0, ONE_SIGMA, 100.0 * (1.0 - np.exp(-0.5)), np.nan, 0.0, 95.0],
        dimensions=2,
    )
    np.testing.assert_allclose(got, [1000.0, 1000.0, 1.0, 2.0, 3.0, np.nan], rtol=1e-6)
    # 95% of a sample lies within the ellipse whose semi-axes convert back
    # to its standard deviations at 95%.
    sigma = np.array([3.0, 1.0])
    axes = sigma * np.sqrt(-2.0 * np.log(0.05))
    np.testing.assert_allclose(standard_deviation(axes, 95.0, dimensions=2), sigma)
    xy = np.random.default_rng(0).normal(size=(200_000, 2)) * sigma
    assert abs((((xy / axes) ** 2).sum(axis=1) <= 1.0).mean() - 0.95) < 0.003
    with pytest.raises(ValueError, match="dimensions: must be 1 or 2"):
        standard_deviation(1.0, 95.0, dimensions=3)
