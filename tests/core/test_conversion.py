"""
Conversions between ObsPy catalogs and event tables, the ids the tables
give objects without one, and events that cannot be used: the caller's
objects are never changed, and one bad event never aborts the catalog.
"""

from __future__ import annotations

import copy
import io
import re
import sys
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from _rich import rich_catalog
from obspy import UTCDateTime, read_events
from obspy.core import event as ev
from obspy.core.util import AttribDict

from seis.core import _keys, to_catalog
from seis.core import tables as T
from seis.test.reference import _events as E
from seis.warnings import AdjustedWarning, DataSkippedWarning, EventSkippedWarning

T0 = UTCDateTime("2024-05-01T12:00:00.123456")


def _picks(n: int, location=None) -> list:
    return [
        ev.Pick(
            time=T0 + 1 + i,
            waveform_id=ev.WaveformStreamID("XX", f"S{i}", location, "HHZ"),
            phase_hint="P",
        )
        for i in range(n)
    ]


def _awkward_catalog() -> ev.Catalog:
    """
    Unusual events that ObsPy allows: None location codes, a pick and arrivals
    without a publicID, an origin without time.
    """
    picks = _picks(3)
    picks[0].resource_id = None
    origin = ev.Origin(time=T0, latitude=1.0, longitude=2.0)
    origin.arrivals = [
        ev.Arrival(pick_id=p.resource_id, phase="P", force_resource_id=False)
        for p in picks[1:]
    ]
    first = ev.Event(
        resource_id=ev.ResourceIdentifier("smi:local/awkward/0"),
        picks=picks,
        origins=[origin],
        station_magnitudes=[
            ev.StationMagnitude(
                mag=1.0, waveform_id=ev.WaveformStreamID("XX", "S0", None, None)
            )
        ],
    )
    untimed = ev.Event(
        resource_id=ev.ResourceIdentifier("smi:local/awkward/1"),
        origins=[ev.Origin(latitude=1.0, longitude=2.0)],
        picks=_picks(3),
    )
    plain = ev.Event(
        resource_id=ev.ResourceIdentifier("smi:local/awkward/2"),
        origins=[ev.Origin(time=T0, latitude=3.0, longitude=4.0)],
        picks=_picks(3, "00"),
    )
    return ev.Catalog(events=[first, untimed, plain])


def _attribute_names(obj, out=None, path="") -> dict:
    """The attribute names of every ObsPy object within ``obj``, by path."""
    out = {} if out is None else out
    if isinstance(obj, list):
        for i, x in enumerate(obj):
            _attribute_names(x, out, f"{path}[{i}]")
    elif hasattr(obj, "__dict__") and not isinstance(obj, UTCDateTime):
        out[path] = sorted(obj.__dict__)
        for name, value in obj.__dict__.items():
            if name not in ("_object_id", "_parent_key"):
                _attribute_names(value, out, f"{path}.{name}")
    return out


def _new_origin(t: T.EventTables, eid: str) -> dict:
    origins = T.new_rows(
        "origins",
        "test",
        event_id=[eid],
        time=[np.datetime64("2024-05-01T12:00:05", "ns")],
        latitude=1.5,
    )
    pick = t.picks.loc[t.picks["event_id"] == eid, "resource_id"].iloc[0]
    arrivals = T.new_rows(
        "arrivals",
        "test",
        origin_id=origins["resource_id"].to_numpy(),
        pick_id=[pick],
        phase="P",
    )
    return {"origins": origins, "arrivals": arrivals}


class TestInputUnchanged:
    def test_of_results(self):
        cat = _awkward_catalog()
        before, names = copy.deepcopy(cat), _attribute_names(cat)
        t = T.to_tables(cat)
        for results in ({}, _new_origin(t, "smi:local/awkward/2")):
            out = T.output_results(cat, t, results)
            assert [e.resource_id.id for e in out] == [
                f"smi:local/awkward/{i}" for i in range(3)
            ]
        assert cat == before and _attribute_names(cat) == names
        first = out.events[0]
        assert first.picks[0].waveform_id.location_code is None
        assert first.picks[0].resource_id.id == "smi:local/awkward/0/pick/0"
        origin = first.origins[0]
        assert [a.resource_id.id for a in origin.arrivals] == [
            f"{origin.resource_id.id}/arrival/{j}" for j in range(2)
        ]


class TestObsPyOutput:
    """An ObsPy catalog that seis returns is an ordinary one, which shares
    nothing with the input."""

    @staticmethod
    def _parts(obj) -> list:
        """The lists, times and event objects within ``obj``."""
        if isinstance(obj, list):
            return [obj, *(y for x in obj for y in TestObsPyOutput._parts(x))]
        if isinstance(obj, ev.Catalog | AttribDict):
            values = obj.__dict__.values()
            return [obj, *(y for x in values for y in TestObsPyOutput._parts(x))]
        return [obj] if isinstance(obj, UTCDateTime) else []

    def _outputs(self, cat) -> list:
        t = T.to_tables(cat)
        first = {cat[0].picks[0].resource_id.id: lambda pick: {"polarity": "negative"}}
        return [
            T.to_catalog(cat),
            T.output_results(cat, t, _new_origin(t, t.events["event_id"][0])),
            T.update_children(cat, "picks", {t.events["event_id"][0]: first}),
        ]

    def test_shares_nothing_and_can_be_edited(self):
        cat = rich_catalog()
        cat[0].extra = AttribDict(note=AttribDict(value=[1, 2], namespace="n"))
        cat[0].extra.number = np.float64(1.5)
        before = copy.deepcopy(cat)
        given = self._parts(cat)
        for out in self._outputs(cat):
            parts = self._parts(out)
            assert not {id(x) for x in given} & {id(x) for x in parts}
            assert len({id(x) for x in parts}) == len(parts)
            assert {type(x).__module__.split(".")[0] for x in parts} <= {
                "obspy",
                "builtins",
            }
            assert out[0].extra == cat[0].extra
            out[0].picks[0].time += 1.0
            out[0].picks.append(ev.Pick())
            out[0].extra.note.value.append(3)
            assert cat == before
            assert T.to_tables(out).picks["time"][0] - T.to_tables(cat).picks["time"][
                0
            ] == pd.Timedelta("1s")

    def test_references_stay_within_each_catalog(self):
        """Also those of the input that were bound to nothing."""
        cat = rich_catalog()
        event = cat[0]
        origin = event.origins[0]
        event.preferred_origin_id = origin.resource_id.id
        for out in self._outputs(cat):
            assert event.preferred_origin() is origin
            for e in (event, out[0]):
                for arrival in e.origins[0].arrivals:
                    pick = arrival.pick_id.get_referred_object()
                    assert any(pick is p for p in e.picks)
            assert any(out[0].preferred_origin() is o for o in out[0].origins)


class TestNeverAbort:
    def test_untouched_events_pass_through(self):
        cat = _awkward_catalog()
        other = cat.events[2]
        t = T.to_tables(cat)
        out = T.output_results(cat, t, _new_origin(t, "smi:local/awkward/1"))
        assert out.events[2] is not other and out.events[2] == other
        assert len(out.events[1].origins) == 2

    def test_repeated_pick_keeps_its_event(self):
        cat = _awkward_catalog()
        plain = cat.events[2]
        plain.picks.append(copy.deepcopy(plain.picks[0]))  # the same id again
        rid = plain.picks[0].resource_id.id
        with pytest.warns(
            DataSkippedWarning,
            match=rf"picks {re.escape(rid)} \(event smi:local/awkward/2\)",
        ):
            t = T.to_tables(cat)
        mine = t.picks[t.picks["event_id"] == "smi:local/awkward/2"]
        assert mine["resource_id"].tolist() == [
            p.resource_id.id for p in plain.picks[:3]
        ]
        out = T.output_results(cat, t, _new_origin(t, "smi:local/awkward/2"))
        assert len(out.events[2].origins) == 2
        assert out.events[2].picks == plain.picks  # the output keeps the objects

    def test_repeated_magnitude_id_keeps_its_event(self, small_synthetic):
        cat = to_catalog(small_synthetic.catalog)
        bad = cat.events[2]
        mag = ev.Magnitude(mag=1.0)
        bad.magnitudes = [mag, mag]  # no program reads magnitudes
        rid, eid = re.escape(mag.resource_id.id), re.escape(bad.resource_id.id)
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(
                DataSkippedWarning, match=rf"magnitudes {rid} \(event {eid}\)"
            ):
                t = T.to_tables(cat)
            assert len(t.events) == len(cat)
            assert t.magnitudes["resource_id"].tolist() == [mag.resource_id.id]
            with pytest.warns(DataSkippedWarning):
                picks = E.pick_table(cat)
        assert set(picks["event_index"]) == set(range(len(cat)))

    def test_constructor_warnings_point_at_the_caller(self):
        origins = pd.DataFrame(
            {"event_id": ["a"], "time": [0.0], "creation_time": ["2500-01-01"]}
        )
        with pytest.warns(AdjustedWarning) as record:
            T.EventTables(origins=origins)
        assert record[0].filename == __file__


class TestConvert:
    """``to_catalog`` and ``to_tables``."""

    def test_a_catalog_is_copied_as_it_is(self, small_synthetic):
        cat = to_catalog(small_synthetic.catalog)
        names = _attribute_names(cat)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            same = T.to_catalog(cat)
        assert _attribute_names(cat) == names  # nothing written into the input
        assert same == cat and same is not cat
        assert same.events[0] is not cat.events[0]
        assert same.events[0].picks is not cat.events[0].picks
        assert same.events[0].picks[0] is not cat.events[0].picks[0]

    def test_events_and_tables(self, small_synthetic):
        event = small_synthetic.catalog.events[0]
        one = T.to_catalog(event)
        assert isinstance(one, ev.Event) and len(one.picks) == len(event.picks)
        t = T.to_tables(event)
        assert isinstance(t, T.EventTables) and len(t.picks) == len(event.picks)
        assert isinstance(T.to_catalog(t), ev.Catalog)
        with pytest.raises(TypeError, match=r"catalog: must be a path, .* got int$"):
            T.to_catalog(42)


class TestGeneratedIds:
    """Ids the tables give objects without one reach the output objects."""

    def test_pick_without_id(self):
        cat = _awkward_catalog()
        source_pick = cat.events[0].picks[0]
        t = T.to_tables(cat)
        pid = t.picks["resource_id"].iloc[0]
        assert pid == "smi:local/awkward/0/pick/0"
        origins = T.new_rows(
            "origins", "p", event_id=["smi:local/awkward/0"], time=[0.0]
        )
        arrivals = T.new_rows(
            "arrivals",
            "p",
            origin_id=origins["resource_id"].to_numpy(),
            pick_id=[pid],
            phase="P",
        )
        out = T.output_results(cat, t, {"origins": origins, "arrivals": arrivals})
        event = out.events[0]
        assert event.picks[0].resource_id.id == pid
        arrival = event.origins[-1].arrivals[0]
        assert arrival.pick_id.get_referred_object() is event.picks[0]
        assert event.picks[0] is not source_pick
        assert source_pick.resource_id is None

    def test_origin_without_id(self):
        picks = _picks(3)
        origin = ev.Origin(time=T0, force_resource_id=False)
        origin.arrivals = [
            ev.Arrival(pick_id=p.resource_id, phase="P", force_resource_id=False)
            for p in picks
        ]
        event = ev.Event(
            resource_id=ev.ResourceIdentifier("smi:x/e"), picks=picks, origins=[origin]
        )
        t = T.to_tables(event)
        oid = t.origins["resource_id"].iloc[0]
        assert oid == "smi:x/e/origin/0"
        assert t.arrivals["origin_id"].tolist() == [oid] * 3
        assert t.arrivals["resource_id"].tolist() == [
            f"{oid}/arrival/{j}" for j in range(3)
        ]
        out = T.output_results(event, t, _new_origin(t, "smi:x/e"))
        assert out.origins[0].resource_id.id == oid
        assert [a.resource_id.id for a in out.origins[0].arrivals] == [
            f"{oid}/arrival/{j}" for j in range(3)
        ]
        assert origin.resource_id is None
        assert all(a.resource_id is None for a in origin.arrivals)


class TestQuakeML:
    def test_converted_output_writes_and_reads(self, tmp_path):
        cat = rich_catalog(3)
        t = T.to_tables(cat)
        eid = t.events["event_id"].iloc[0]
        out = T.to_catalog(T.output_results(cat, t, _new_origin(t, eid)))
        path = tmp_path / "out.xml"
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # ("smi:x/..." ids are not URIs)
            out.write(str(path), "QUAKEML")
            back = read_events(str(path))
        a, b = T.to_tables(out), T.to_tables(back)
        for name in ("events", "origins", "picks", "arrivals", "magnitudes"):
            x, y = getattr(a, name), getattr(b, name)
            assert len(x) == len(y) >= 3, name
            assert x["resource_id" if name != "events" else "event_id"].tolist() == (
                y["resource_id" if name != "events" else "event_id"].tolist()
            )
        assert back.events[0].origins[-1].arrivals[0].pick_id.id == (
            out.events[0].origins[-1].arrivals[0].pick_id.id
        )

    def test_awkward_catalog_round_trip(self):
        cat = _awkward_catalog()
        t = T.to_tables(cat)
        out = T.output_results(cat, t, _new_origin(t, "smi:local/awkward/0"))
        buf = io.BytesIO()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            out.write(buf, "QUAKEML")
            buf.seek(0)
            back = read_events(buf)
        assert len(back) == 3 and back.events[0].picks[0].resource_id.id == (
            "smi:local/awkward/0/pick/0"
        )


class TestStreams:
    def test_copies_share_a_stream(self, small_synthetic):
        cat = small_synthetic.catalog + to_catalog(small_synthetic.catalog)
        t = T.to_tables(cat)
        n = len(small_synthetic.catalog)
        streams = T.stream_ids(t)
        assert t.events["event_id"].iloc[n].endswith("#2")
        np.testing.assert_array_equal(streams[:n], streams[n:])
        assert len(set(streams[:n])) == n


class TestIdStrings:
    def test_id_string(self):
        from seis.core._keys import id_string, id_strings

        assert id_string(None) == "" and id_string("smi:x") == "smi:x"
        assert id_string(ev.ResourceIdentifier("smi:x")) == "smi:x"
        assert id_string(7) == "7"
        mixed = pd.Series([ev.ResourceIdentifier("smi:a"), "c", 4])
        assert id_strings(mixed).tolist() == ["smi:a", "c", "4"]
        for dtype in ("str", object):
            text = pd.Series(["smi:a", "b"], dtype=dtype)
            assert id_strings(text).tolist() == ["smi:a", "b"]
            assert str(id_strings(text).dtype) == "str"


def test_obspy_that_another_thread_is_importing(monkeypatch):
    """The module is in ``sys.modules`` before its classes exist."""
    event, name = ev.Event(), "obspy.core.event"
    assert _keys.is_obspy(event, "Catalog", "Event")
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    assert not _keys.is_obspy(event, "Catalog", "Event")


class TestOddObjects:
    def test_attribute_missing_from_an_object(self):
        picks = _picks(3)
        del picks[1].__dict__["onset"]  # (made without ObsPy's __init__)
        t = T.to_tables(ev.Event(picks=picks))
        assert t.picks["onset"].tolist() == ["", "", ""]

    def test_numpy_scalars_and_text_subclasses(self):
        class Text(str):
            pass

        origin = ev.Origin(time=T0, latitude=np.float64(1.5), depth=np.float32(2.0))
        origin.region = Text("somewhere")
        (got,) = T.to_tables(ev.Event(origins=[origin])).origins.itertuples()
        assert (got.latitude, got.depth, got.region) == (1.5, 2.0, "somewhere")

    def test_objects_column_of_the_wrong_class(self):
        events = pd.DataFrame(
            {"event_id": ["a"], "station_magnitudes": [(ev.Comment(text="x"),)]}
        )
        with pytest.raises(ValueError, match=r"station_magnitudes holds \['Comment'\]"):
            T.to_tables({"events": events})
        event = ev.Event(station_magnitudes=[ev.Comment(text="x")])
        with pytest.raises(TypeError, match="station_magnitudes holds Comment"):
            T.to_tables(event)


class TestCounterpartFindings:
    """Generated ids of copies, preferred ids of copied lists, numpy values."""

    def test_copy_ids_follow_the_tables(self):
        event = ev.Event(resource_id=ev.ResourceIdentifier("smi:x/e"), picks=_picks(3))
        event.picks[0].resource_id = None
        cat = ev.Catalog(events=[event, event.copy()])
        t = T.to_tables(cat)
        assert t.picks["resource_id"].iloc[3] == "smi:x/e#2/pick/0"
        parts = [_new_origin(t, e) for e in ("smi:x/e", "smi:x/e#2")]
        results = {
            n: pd.concat([p[n] for p in parts], ignore_index=True)
            for n in ("origins", "arrivals")
        }
        out = T.output_results(cat, t, results)
        for e in out.events:
            pick_ids = {p.resource_id.id for p in e.picks}
            assert e.origins[-1].arrivals[0].pick_id.id in pick_ids
        assert out.events[1].resource_id.id == "smi:x/e"
        assert out.events[1].picks[0].resource_id.id == "smi:x/e#2/pick/0"

    def test_preferred_origin_follows_its_copy(self):
        picks = _picks(3)
        origin = ev.Origin(time=T0)
        origin.arrivals = [
            ev.Arrival(pick_id=p.resource_id, phase="P", force_resource_id=False)
            for p in picks
        ]
        event = ev.Event(
            resource_id=ev.ResourceIdentifier("smi:x/e"),
            picks=picks,
            origins=[origin],
            preferred_origin_id=origin.resource_id,
        )
        t = T.to_tables(event)
        rows = T.new_rows("focal_mechanisms", "p", event_id=["smi:x/e"])
        out = T.output_results(event, t, {"focal_mechanisms": rows})
        assert out.preferred_origin() is out.origins[0] is not origin
        assert out.origins[0].arrivals[0].resource_id is not None
        assert event.preferred_origin() is origin
        assert origin.arrivals[0].resource_id is None

    def test_numpy_values_in_quantity_errors(self):
        """ObsPy keeps them; the objects that tables hold have plain numbers."""
        error = ev.QuantityError(uncertainty=np.float64(0.05))
        mag = ev.StationMagnitude(mag=1.0, mag_errors=error)
        assert type(mag.mag_errors.uncertainty) is np.float64
        t = T.to_tables(ev.Event(station_magnitudes=[mag]))
        value = t.events["station_magnitudes"][0][0].mag_errors.uncertainty
        assert value == 0.05 and type(value) is float
