"""
Conversions between ObsPy and pydantic catalogs, the ids the tables
give objects without one, and events that cannot be used: the caller's
objects are never changed, and one bad event never aborts the catalog.
"""

from __future__ import annotations

import copy
import io
import pathlib
import re
import subprocess
import sys
import tokenize
import types
import warnings

import numpy as np
import pandas as pd
import pytest
from _rich import rich_catalog
from obspy import UTCDateTime, read_events
from obspy.core import event as ev
from shared import as_kind

from seis.core import _keys, to_obspy
from seis.core import _pydantic as sc
from seis.core import tables as T
from seis.test.reference import _events as E
from seis.warnings import DuplicateWarning, EventSkippedWarning, TimeOutOfRangeWarning

T0 = UTCDateTime("2024-05-01T12:00:00.123456")
CORE = pathlib.Path(T.__file__).parent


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
    Valid QuakeML that obsplus's conversion trips on: None location
    codes, a pick and arrivals without a publicID, an origin without time.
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
    def test_obspy_to_pydantic(self):
        cat = _awkward_catalog()
        before, names = copy.deepcopy(cat), _attribute_names(cat)
        t = T.to_tables(cat)
        for results in ({}, _new_origin(t, "smi:local/awkward/2")):
            with pytest.warns(EventSkippedWarning, match="smi:local/awkward/1"):
                out = T.to_pydantic(T.output_results(cat, t, results))
            assert [e.resource_id.id for e in out.events] == [
                "smi:local/awkward/0",
                "smi:local/awkward/2",
            ]
        assert cat == before and _attribute_names(cat) == names
        first = out.events[0]
        assert first.picks[0].waveform_id.location_code is None
        assert first.picks[0].resource_id.id == "smi:local/awkward/0/pick/0"
        origin = first.origins[0]
        assert [a.resource_id.id for a in origin.arrivals] == [
            f"{origin.resource_id.id}/arrival/{j}" for j in range(2)
        ]

    def test_pydantic_to_obspy(self):
        cat = rich_catalog(3)
        for e in cat.events:
            e.picks[0].waveform_id.location_code = None
            e.picks[1].waveform_id.channel_code = None
        before = cat.model_dump()
        names = [(type(x), sorted(x.__dict__)) for x in _models(cat)]
        t = T.to_tables(cat)
        eid = t.events["event_id"].iloc[1]
        out = T.to_obspy(T.output_results(cat, t, _new_origin(t, eid)))
        assert cat.model_dump() == before
        assert [(type(x), sorted(x.__dict__)) for x in _models(cat)] == names
        assert out.events[0].picks[0].waveform_id.location_code is None
        assert len(out.events[1].origins) == len(cat.events[1].origins) + 1


def _models(model) -> list:
    """Every pydantic model within ``model``."""
    out = [model]
    for value in model.__dict__.values():
        for x in value if isinstance(value, list) else [value]:
            if hasattr(type(x), "model_fields"):
                out += _models(x)
    return out


class TestNeverAbort:
    def test_untouched_bad_events_pass_through(self):
        cat = _awkward_catalog()
        bad = cat.events[2]
        # Its reference origin cannot be read: the event is left out.
        bad.origins[0].time = UTCDateTime(2500, 1, 1)
        with pytest.warns(EventSkippedWarning, match="smi:local/awkward/2"):
            t = T.to_tables(cat)
        assert "smi:local/awkward/2" not in set(t.events["event_id"])
        out = T.output_results(cat, t, _new_origin(t, "smi:local/awkward/1"))
        # A frozen copy of the ordinary input's event ...
        assert out.events[2] is not bad and out.events[2] == bad
        assert len(out.events[1].origins) == 2
        # ... and a frozen input's event itself.
        frozen = out
        with pytest.warns(EventSkippedWarning, match="smi:local/awkward/2"):
            t = T.to_tables(frozen)
        again = T.output_results(frozen, t, _new_origin(t, "smi:local/awkward/0"))
        assert again.events[2] is frozen.events[2]
        assert len(again.events[0].origins) == len(frozen.events[0].origins) + 1

    def test_repeated_pick_keeps_its_event(self):
        cat = _awkward_catalog()
        plain = cat.events[2]
        plain.picks.append(copy.deepcopy(plain.picks[0]))  # the same id again
        rid = plain.picks[0].resource_id.id
        with pytest.warns(
            DuplicateWarning,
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
        cat = to_obspy(small_synthetic.catalog)
        bad = cat.events[2]
        mag = ev.Magnitude(mag=1.0)
        bad.magnitudes = [mag, mag]  # no program reads magnitudes
        rid, eid = re.escape(mag.resource_id.id), re.escape(bad.resource_id.id)
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(
                DuplicateWarning, match=rf"magnitudes {rid} \(event {eid}\)"
            ):
                t = T.to_tables(cat)
            assert len(t.events) == len(cat)
            assert t.magnitudes["resource_id"].tolist() == [mag.resource_id.id]
            with pytest.warns(DuplicateWarning):
                picks = E.pick_table(cat)
        assert set(picks["event_index"]) == set(range(len(cat)))

    def test_far_time_on_an_unused_pick(self, small_synthetic):
        cat = to_obspy(small_synthetic.catalog)
        event = cat.events[1]
        far = ev.Pick(
            time=UTCDateTime(1600, 1, 1),
            phase_hint="L",
            waveform_id=ev.WaveformStreamID("XX", "S0"),
        )
        event.picks.append(far)
        rid = re.escape(far.resource_id.id)
        with warnings.catch_warnings():
            warnings.simplefilter("error", EventSkippedWarning)
            with pytest.warns(
                TimeOutOfRangeWarning,
                match=rf"1 pick\(s\) or origin\(s\).*picks {rid}",
            ):
                t = T.to_tables(cat)
        assert len(t.events) == len(cat)
        mine = t.picks[t.picks["event_id"] == event.resource_id.id]
        assert len(mine) == len(event.picks) - 1
        assert far.resource_id.id not in set(t.picks["resource_id"])

    def test_skipped_events_are_not_also_out_of_range(self):
        far = UTCDateTime(2500, 1, 1)
        events = [
            ev.Event(
                resource_id=ev.ResourceIdentifier(f"smi:e/{i}"),
                origins=[
                    ev.Origin(
                        time=far if i == 1 else T0,
                        creation_info=ev.CreationInfo(creation_time=far),
                    )
                ],
                # Also a far pick and a repeated one: named with the event only.
                picks=[ev.Pick(resource_id=ev.ResourceIdentifier("smi:p"), time=far)]
                * 2,
            )
            for i in range(2)
        ]
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            T.to_tables(ev.Catalog(events=events))
        by_kind = {type(w.message): str(w.message) for w in record}
        assert "smi:e/1" in by_kind[EventSkippedWarning]
        out_of_range = by_kind[TimeOutOfRangeWarning]
        assert "smi:e/0" in out_of_range and "smi:e/1" not in out_of_range
        assert "smi:e/1" not in by_kind[DuplicateWarning]
        assert all(w.filename == __file__ for w in record)

    def test_constructor_warnings_point_at_the_caller(self):
        origins = pd.DataFrame(
            {"event_id": ["a"], "time": [0.0], "creation_time": ["2500-01-01"]}
        )
        with pytest.warns(TimeOutOfRangeWarning) as record:
            T.EventTables(origins=origins)
        assert record[0].filename == __file__


class TestConvert:
    """``to_obspy``, ``to_pydantic`` and ``to_tables``: kinds into kinds,
    without obsplus's validators."""

    def test_obspy_and_pydantic_without_warnings(self, small_synthetic):
        cat = to_obspy(small_synthetic.catalog)
        names = _attribute_names(cat)
        with warnings.catch_warnings():
            warnings.simplefilter("error")  # (no 'Setting attribute "seed_string"')
            pyd = T.to_pydantic(cat)
            back = T.to_obspy(pyd)
            same = T.to_obspy(cat)
        assert _attribute_names(cat) == names  # nothing written into the input
        assert isinstance(pyd, sc.Catalog) and isinstance(back, ev.Catalog)
        assert pyd.events[0].picks[0].waveform_id.seed_string.startswith("XX.")
        for out in (back, same):
            a, b = T.to_tables(out).picks, T.to_tables(cat).picks
            cols = ["event_id", "resource_id", "network", "station", "phase_hint"]
            pd.testing.assert_frame_equal(a[cols], b[cols])
        # Of its own kind: an ordinary copy, sharing no object.
        assert same is not cat and same.events[0] is not cat.events[0]
        assert same.events[0].picks is not cat.events[0].picks
        assert same.events[0].picks[0] is not cat.events[0].picks[0]
        assert same.events[0].picks[0] == cat.events[0].picks[0]

    def test_events_and_tables(self, small_synthetic):
        event = small_synthetic.catalog.events[0]
        one = T.to_pydantic(event)
        assert isinstance(one, sc.Event) and len(one.picks) == len(event.picks)
        t = T.to_tables(event)
        assert isinstance(t, T.EventTables) and len(t.picks) == len(event.picks)
        assert isinstance(T.to_obspy(t), ev.Catalog)
        with pytest.raises(TypeError, match="expected an ObsPy"):
            T.to_obspy(42)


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
        out = T.to_obspy(T.output_results(cat, t, _new_origin(t, eid)))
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
        cat = small_synthetic.catalog + to_obspy(small_synthetic.catalog)
        t = T.to_tables(cat)
        n = len(small_synthetic.catalog)
        streams = T.stream_ids(t)
        assert t.events["event_id"].iloc[n].endswith("#2")
        np.testing.assert_array_equal(streams[:n], streams[n:])
        assert len(set(streams[:n])) == n


#: Ways an id becomes text without ``id_string``: ``str(x.resource_id)``,
#: an f-string field ``{x.resource_id}``, and ``.astype(str)`` (or
#: ``.map(str)``) of an id column; ``str`` of a pydantic id is its repr.
_ID_TEXT = {
    "str": re.compile(r"\bstr\([^()]*(resource_id|_id\b|\brid\b)"),
    "f-string": re.compile(
        r"(?<!\{)\{\s*[\w.]*(resource_id|_id|\brid)\s*(![rsa])?(:[^{}]*)?\}"
    ),
    "astype": re.compile(
        r"(resource_id|_id(_\d)?|\brid)\b[^=\n]*?\.(astype|map|apply)\(\s*[\"']?str\b"
    ),
}


def _fstrings(source: str) -> list[tuple[int, str]]:
    """(line, text) of each f-string of a module's source."""
    lines = source.splitlines(keepends=True)
    starts = [0]
    for line in lines:
        starts.append(starts[-1] + len(line))
    out, begin = [], []
    for tok in tokenize.generate_tokens(io.StringIO(source).readline):
        if tok.type == tokenize.FSTRING_START:
            begin.append(tok.start)
        elif tok.type == tokenize.FSTRING_END:
            (row, col) = begin.pop()
            a = starts[row - 1] + col
            b = starts[tok.end[0] - 1] + tok.end[1]
            out.append((row, source[a:b]))
    return out


def _id_text_hits(path: pathlib.Path) -> list[str]:
    source = path.read_text()
    hits = [
        f"{path.name}:{i}: {kind}: {line.strip()}"
        for i, line in enumerate(source.splitlines(), 1)
        for kind in ("str", "astype")
        if _ID_TEXT[kind].search(line)
    ]
    hits += [
        f"{path.name}:{i}: f-string: {text}"
        for i, text in _fstrings(source)
        if _ID_TEXT["f-string"].search(text)
    ]
    return hits


class TestIdStrings:
    def test_no_str_of_ids_in_core(self):
        """Ids become text through ``id_string`` or ``id_strings``."""
        hits = [
            hit
            for path in [*CORE.glob("*.py"), CORE.parent / "examples" / "_synthetic.py"]
            for hit in _id_text_hits(path)
        ]
        assert hits == []

    @pytest.mark.parametrize(
        "line, kind",
        [
            ("x = str(e.resource_id)", "str"),
            ('x = f"{e.resource_id}"', "f-string"),
            ('x = f"a {row.event_id!s:>10} b"', "f-string"),
            ("x = f'{rid}'", "f-string"),
            ('out["event_id_1"] = out["event_id_1"].astype(str)', "astype"),
            ('ids = ev["event_id"].astype("str")', "astype"),
            ("x = arrival_id[keep].astype(str)", "astype"),
            ("x = df.pick_id.map(str)", "astype"),
        ],
    )
    def test_lint_catches(self, tmp_path, line, kind):
        path = tmp_path / "m.py"
        path.write_text(f"{line}\nok = f'{{{{rid}}}} {{name}}'\n")
        hits = _id_text_hits(path)
        assert len(hits) == 1 and f": {kind}: " in hits[0], hits

    def test_id_string(self):
        from seis.core._keys import id_string, id_strings

        assert id_string(None) == "" and id_string("smi:x") == "smi:x"
        assert id_string(ev.ResourceIdentifier("smi:x")) == "smi:x"
        assert id_string(sc.ResourceIdentifier(id="smi:x")) == "smi:x"
        assert id_string(7) == "7"
        mixed = pd.Series(
            [ev.ResourceIdentifier("smi:a"), sc.ResourceIdentifier(id="smi:b"), "c", 4]
        )
        assert id_strings(mixed).tolist() == ["smi:a", "smi:b", "c", "4"]
        for dtype in ("str", object):
            text = pd.Series(["smi:a", "b"], dtype=dtype)
            assert id_strings(text).tolist() == ["smi:a", "b"]
            assert str(id_strings(text).dtype) == "str"


def test_reading_tables_imports_no_obsplus():
    """Importing seis and reading tables imports neither obsplus nor
    pydantic (obsplus's import pulls in matplotlib and sets a pandas
    option)."""
    code = (
        "import sys, pandas as pd\n"
        "from seis.core import tables, select\n"
        "picks = pd.DataFrame({'event_id': ['a'], 'time': [0.0]})\n"
        "t = tables.to_tables({'picks': picks})\n"
        "select.phase_picks(t)\n"
        "print(sorted(m for m in ('obsplus', 'pydantic') if m in sys.modules))\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]"


def _modules(x) -> set:
    """The modules of the pydantic classes in ``x``."""
    if hasattr(type(x), "model_fields"):
        fields = (getattr(x, f) for f in type(x).model_fields)
        return {type(x).__module__}.union(*map(_modules, fields))
    return set().union(*map(_modules, x)) if isinstance(x, list | tuple) else set()


def test_the_catalog_functions_need_no_obsplus():
    """Every catalog kind, a program's results and ISOLA's moment tensors
    with an obsplus that cannot be imported."""
    code = (
        "import sys; sys.modules['obsplus'] = None\n"
        "from seis import core, examples\n"
        "from seis.source import hash\n"
        "from seis.source.isola import _catalog\n"
        "data = examples.load()\n"
        "cat = core.to_pydantic(data.catalog.select(data.truth['event_id'][:2]))\n"
        "out = hash.focal_mechanisms(cat, data.inventory, data.model, n_trials=2)\n"
        "ids = _catalog.waveform_ids([('XX', 'A', '', 'HHZ')])\n"
        "print(type(out).__module__, type(core.to_catalog(out)).__name__,\n"
        "      len(core.to_tables(out).picks) > 0, ids[0].seed_string)\n"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    assert out.stdout.split() == ["seis.core._pydantic", "Catalog", "True", "XX.A..HHZ"]


def test_obsplus_catalogs_keep_their_classes():
    """An obsplus catalog is read as seis's own pydantic one, and results
    attached to it are obsplus's objects too."""
    schema = pytest.importorskip("obsplus.events.schema")
    own = rich_catalog(2)
    theirs = schema.Catalog(**own.model_dump())
    assert _modules(theirs) == {"obsplus.events.schema"}
    tables = T.to_tables(theirs)
    for name, frame in T.to_tables(own).as_dict().items():
        pd.testing.assert_frame_equal(getattr(tables, name), frame)
    new = T.new_rows(
        "origins", "test", event_id=tables.events["event_id"], time=T0.datetime
    )
    for source, module in ((theirs, "obsplus.events.schema"), (own, sc.__name__)):
        out = T.output_results(source, tables, {"origins": new})
        assert _modules(out) == {module}
        assert [len(e.origins) for e in out.events] == [4, 4]
    assert _modules(T.to_pydantic(tables)) == {sc.__name__}
    with pytest.raises(TypeError, match="ObsPy or pydantic Catalog"):
        T.to_tables(theirs.events)


def test_validating_an_obspy_catalog_leaves_it_as_it_was():
    """obsplus's validator wrote the seed string into ObsPy's waveform ids and
    refused a missing code."""
    wid = ev.WaveformStreamID("XX", "S1", None, "HHZ")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        out = sc.WaveformStreamID.model_validate(wid)
        assert out.seed_string == "XX.S1..HHZ" and out.location_code is None
    assert "seed_string" not in wid.__dict__
    given = {"seed_string": "XX.S2.00.HHN"}
    out = sc.WaveformStreamID(**given)
    assert (out.network_code, out.station_code) == ("XX", "S2")
    assert (out.location_code, out.channel_code) == ("00", "HHN")
    for wrong in ("XX.S1..HHZ", 123, ["XX", "S1"]):  # no codes to read
        with pytest.raises(ValueError, match="waveform_id"):
            sc.Pick(waveform_id=wrong)


def test_a_schema_that_another_thread_is_importing(monkeypatch):
    """The module is in ``sys.modules`` before its classes exist."""
    name = "seis.core._pydantic"
    monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    assert not _keys.is_pydantic(ev.Event(), "Catalog", "Event")


class TestUntimedOrigins:
    def test_tables_to_pydantic_leave_the_event_out(self):
        origins = pd.DataFrame(
            {"event_id": ["a", "b"], "time": [0.0, np.nan], "latitude": [1.0, 2.0]}
        )
        t = T.to_tables({"origins": origins})
        with pytest.warns(EventSkippedWarning, match="b"):
            cat = T.to_pydantic(t)
        assert [e.resource_id.id for e in cat.events] == ["a"]
        assert len(T.to_obspy(t).events) == 2

    def test_single_event_to_pydantic_raises(self):
        event = _awkward_catalog().events[1]
        with pytest.raises(ValueError, match="use to_catalog or to_tables"):
            T.to_pydantic(event)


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
        event = ev.Event(origins=[origin], picks=_picks(3))
        out = T.to_pydantic(event)
        got = out.origins[0]
        assert type(got.latitude) is float and got.latitude == 1.5
        assert got.depth == 2.0 and got.region == "somewhere"

    def test_objects_column_of_the_wrong_class(self):
        events = pd.DataFrame(
            {"event_id": ["a"], "station_magnitudes": [(sc.Comment(text="x"),)]}
        )
        with pytest.raises(ValueError, match=r"station_magnitudes holds \['Comment'\]"):
            T.to_tables({"events": events})
        event = ev.Event(station_magnitudes=[ev.Comment(text="x")])
        with pytest.raises(TypeError, match="station_magnitudes holds Comment"):
            T.to_tables(event)


class TestCounterpartFindings:
    """Generated ids of copies, preferred ids of copied lists, numpy values."""

    def test_copy_ids_follow_the_tables_across_kinds(self):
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
        out = T.to_pydantic(T.output_results(cat, t, results))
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

    @pytest.mark.parametrize("output", ["pydantic", "obspy"])
    def test_numpy_values_in_quantity_errors(self, output):
        picks = _picks(3)
        picks[0].time_errors = ev.QuantityError(uncertainty=np.std([0.1, 0.2]))
        assert type(picks[0].time_errors.uncertainty) is np.float64
        cat = ev.Catalog(events=[ev.Event(picks=picks, origins=[ev.Origin(time=T0)])])
        source = cat if output == "pydantic" else T.to_pydantic(T.to_tables(cat))
        source.events[0].picks[0].time_errors.uncertainty = np.float64(0.05)
        out = as_kind(source, output)
        value = out.events[0].picks[0].time_errors.uncertainty
        assert value == 0.05 and type(value) is float
