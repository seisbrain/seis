"""
seis's QuakeML reader and writer (`seis.io.quakeml`) against ObsPy's: the
catalogs, warnings and errors of ObsPy's reader on every QuakeML file of
ObsPy's own tests, the text of its writer, the event tables of both
paths, and fuzzing of the bindings.
"""

from __future__ import annotations

import contextlib
import gzip
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
import pytest
from _rich import lost_fields, rich_catalog, without_catalog_id
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from obspy import UTCDateTime
from obspy.core.event import ResourceIdentifier
from seis._seis import quakeml as _q

import seis.io as sio
from seis import core
from seis.core import _frozen, to_obspy, to_tables
from seis.io import quakeml

DATA = Path(obspy.__file__).parent / "io" / "quakeml" / "tests" / "data"
FILES = sorted(DATA.glob("*.xml"))
HEAD = (
    '<?xml version="1.0" encoding="UTF-8"?>\n'
    '<q:quakeml xmlns:q="http://quakeml.org/xmlns/quakeml/1.2" '
    'xmlns="http://quakeml.org/xmlns/bed/1.2" xmlns:x="urn:x">'
    '<eventParameters publicID="smi:cat">'
)
TAIL = "</eventParameters></q:quakeml>"
TABLES = (
    "events",
    "origins",
    "picks",
    "arrivals",
    "amplitudes",
    "focal_mechanisms",
    "magnitudes",
)


def doc(events: str) -> str:
    return f"{HEAD}{events}{TAIL}"


def differences(a, b, path="catalog", out=None) -> list[str]:
    """Where two ObsPy object trees differ (types, values, ``extra``, ids);
    an empty ``QuantityError`` equals ObsPy's None for a missing error."""
    out = [] if out is None else out
    for x, y in ((a, b), (b, a)):
        if (
            type(x).__name__ == "QuantityError"
            and y is None
            and not any(x.__dict__.values())
        ):
            return out
    if path == "catalog.resource_id" and a.id.startswith("smi:local/"):
        return out  # (a random id, of a catalog without one)
    if type(a) is not type(b):
        out.append(f"{path}: {type(a).__name__} != {type(b).__name__}")
    elif isinstance(a, ResourceIdentifier):
        if a.id != b.id:
            out.append(f"{path}: {a.id!r} != {b.id!r}")
    elif isinstance(a, UTCDateTime):
        if (a.ns, a.precision) != (b.ns, b.precision):
            out.append(f"{path}: {a!r} != {b!r}")
    elif isinstance(a, list):
        if len(a) != len(b):
            out.append(f"{path}: {len(a)} != {len(b)} items")
        for i, (x, y) in enumerate(zip(a, b, strict=False)):
            differences(x, y, f"{path}[{i}]", out)
    elif isinstance(a, dict):
        if list(a) != list(b):
            out.append(f"{path}: keys {list(a)} != {list(b)}")
        for k in a.keys() & b.keys():
            differences(a[k], b[k], f"{path}[{k!r}]", out)
    elif hasattr(a, "__dict__"):
        if set(a.__dict__) != set(b.__dict__):
            out.append(f"{path}: attributes {set(a.__dict__) ^ set(b.__dict__)}")
        for k in a.__dict__.keys() & b.__dict__.keys():
            differences(a.__dict__[k], b.__dict__[k], f"{path}.{k}", out)
    elif a != b and not (a != a and b != b):  # (NaN equals NaN here)
        out.append(f"{path}: {a!r} != {b!r}")
    return out


def obspy_read(source):
    """ObsPy's catalog (frozen), its warnings, or its error."""
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            got = _frozen.freeze(obspy.read_events(source, "QUAKEML"))
        except Exception as e:
            got = e
    return got, [(x.category, str(x.message)) for x in w]


def seis_read(source):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            got = quakeml.read_quakeml(source)
        except Exception as e:
            got = e
    return got, [(x.category, str(x.message)) for x in w]


def assert_reads_as_obspy(data: bytes) -> None:
    theirs, their_warnings = obspy_read(io.BytesIO(data))
    ours, our_warnings = seis_read(data)
    if isinstance(theirs, Exception):
        assert isinstance(ours, ValueError), (theirs, ours)
    else:
        assert not isinstance(ours, Exception), ours
        assert differences(ours, theirs) == []
    assert our_warnings == their_warnings


def obspy_text(cat) -> bytes:
    """ObsPy's QuakeML of a catalog (of an ordinary copy of a frozen one,
    whose namespaces are a dict again, as ObsPy's reader gives them)."""
    if _frozen.is_frozen(cat):
        cat = _frozen.thaw(cat)
        cat.nsmap = dict(cat.nsmap)
    buf = io.BytesIO()
    cat.write(buf, "QUAKEML")
    return buf.getvalue()


def tables_equal(a, b) -> None:
    for name in TABLES:
        pd.testing.assert_frame_equal(getattr(a, name), getattr(b, name))


@pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
class TestObsPyFiles:
    def test_reads_as_obspy(self, path):
        assert_reads_as_obspy(path.read_bytes())

    def test_writes_as_obspy(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            cat = obspy.read_events(path, "QUAKEML")
            ours = quakeml.quakeml_bytes(cat)
            assert ours == obspy_text(cat)
            # A frozen catalog (seis's) writes the same.
            assert quakeml.quakeml_bytes(_frozen.freeze(cat)) == ours

    def test_tables_without_objects(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            direct = sio.read_events(path, format="quakeml")
            via = to_tables(quakeml.read_quakeml(path), need_origin=False)
        tables_equal(direct, via)


def assert_writes_as_obspy(obj) -> None:
    """Event tables, or a pydantic catalog or event, written without ObsPy
    objects: the file ObsPy writes of `seis.core.to_obspy()` of it, with the
    warnings of writing that."""
    cat = to_obspy(obj)
    if isinstance(cat, obspy.core.event.Event):
        cat = obspy.Catalog([cat])
    with warnings.catch_warnings(record=True) as ours_w:
        warnings.simplefilter("always")
        ours = quakeml.quakeml_bytes(obj)
    with warnings.catch_warnings(record=True) as theirs_w:
        warnings.simplefilter("always")
        assert quakeml.quakeml_bytes(cat) == obspy_text(cat)
    assert {str(w.message) for w in ours_w} == {str(w.message) for w in theirs_w}
    theirs = obspy_text(cat)
    if getattr(obj, "events", None) is None or isinstance(obj, core.EventTables):
        # (Tables and an event have no id of their catalog: a new random one.)
        ours, theirs = without_catalog_id(ours), without_catalog_id(theirs)
    assert ours == theirs


class TestTablesAndPydantic:
    @pytest.mark.parametrize("path", FILES, ids=[p.name for p in FILES])
    def test_obspy_files(self, path):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            tables = sio.read_events(path, format="quakeml")
        assert_writes_as_obspy(tables)
        cat = core.to_pydantic(tables)
        assert_writes_as_obspy(cat)
        for event in cat.events:
            assert_writes_as_obspy(event)

    def test_every_field(self):
        cat = rich_catalog()
        assert_writes_as_obspy(cat)
        tables = to_tables(cat)
        assert_writes_as_obspy(tables)
        assert_writes_as_obspy(to_obspy(tables))
        # ObsPy reads back all of it but what QuakeML has no place for: a
        # seed_string, fractions in the errors of whole numbers.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            back = obspy.read_events(io.BytesIO(quakeml.quakeml_bytes(tables)))
        pairs = zip(
            core.to_pydantic(tables).events, core.to_pydantic(back).events, strict=True
        )
        assert set().union(*(lost_fields(a, b) for a, b in pairs)) == {
            "QuantityError.lower_uncertainty",
            "QuantityError.uncertainty",
            "QuantityError.upper_uncertainty",
            "WaveformStreamID.seed_string",
        }

    def test_ids_and_times_as_obspy(self):
        # Ids ObsPy prefixes or cannot make valid, blank ones; times of whole
        # nanoseconds, before 1970 and of the first and last years of
        # datetime64; seis's own fields, numbers and text.
        t = rich_catalog(1)
        t = to_tables(t)
        origins, picks = t.origins, t.picks
        origins.loc[0, "method_id"] = "a method"
        origins.loc[1, "method_id"] = "quakeml:xyz/m"
        origins.loc[2, "earth_model_id"] = "model 7"
        picks["time"] = np.array(
            [
                "1677-09-21T00:12:44",
                "2262-04-11T23:47:16.854775807",
                "2020-01-01T00:00:00.123456789",
            ],
            "datetime64[ns]",
        )
        assert_writes_as_obspy(t.replace(origins=origins, picks=picks))

    def test_empty_resource_uris_as_obspy(self):
        cat = rich_catalog(1)
        event = cat.events[0]
        for waveform_id in (
            event.picks[0].waveform_id,
            event.focal_mechanisms[0].waveform_id[0],
        ):
            waveform_id.resource_uri.id = ""
        assert_writes_as_obspy(cat)
        assert_writes_as_obspy(to_tables(cat))

    def test_empty_elements(self):
        data = doc(
            '<event publicID="e"><focalMechanism publicID="f"><momentTensor/>'
            "<nodalPlanes/></focalMechanism></event>"
        ).encode()
        tables = sio.read_events(data, format="quakeml")
        assert tables.focal_mechanisms["moment_tensor"].tolist() == [()]
        assert b"momentTensor" not in quakeml.quakeml_bytes(tables)
        via = to_tables(quakeml.read_quakeml(data), need_origin=False)
        for name, table in tables.as_dict().items():
            pd.testing.assert_frame_equal(via.as_dict()[name], table)

    def test_precision_of_obspys_users(self, monkeypatch):
        t = to_tables(rich_catalog(1))
        picks = t.picks
        picks["time"] = np.datetime64("2020-01-01T00:00:00.123456789", "ns")
        t = t.replace(picks=picks)
        for precision in (3, 9):
            monkeypatch.setattr(UTCDateTime, "DEFAULT_PRECISION", precision)
            assert_writes_as_obspy(t)
            digits = f".{'123456789'[:precision]}Z<".encode()
            assert digits in quakeml.quakeml_bytes(t)

    def test_program_results(self, synthetic):
        import seis.locate.hypoinverse as hypo
        import seis.source.hash as hash

        tables = to_tables(synthetic.catalog)
        located = hypo.locate(tables, synthetic.inventory, synthetic.model)
        out = hash.focal_mechanisms(located, synthetic.inventory, synthetic.model)
        assert_writes_as_obspy(out)
        assert_writes_as_obspy(core.to_pydantic(out))

    def test_empty(self):
        tables = to_tables(obspy.Catalog())
        assert_writes_as_obspy(tables)
        assert_writes_as_obspy(core.to_pydantic(tables))


@settings(max_examples=300, deadline=None)
@given(
    st.one_of(
        st.text(max_size=12),
        st.from_regex(r"(smi|quakeml):[\w.()*~' -]{0,5}/[\w.()*+?~'=,;#/&: -]{0,6}"),
    )
)
def test_fuzz_ids_as_obspy(text):
    try:
        theirs = ResourceIdentifier(text).get_quakeml_uri_str()
    except ValueError:
        theirs = None
    ours = quakeml._uri(text)
    if text.strip():
        assert ours == theirs
    else:  # a new random id
        assert ours.startswith("smi:local/") and theirs.startswith("smi:local/")


def test_round_trips_with_obspy(tmp_path, synthetic):
    cat = to_obspy(synthetic.catalog)
    path = tmp_path / "c.xml"
    quakeml.write_quakeml(cat, path)
    assert path.read_bytes() == obspy_text(cat)
    back = obspy.read_events(path)
    assert differences(_frozen.freeze(back), quakeml.read_quakeml(path)) == []
    tables = sio.read_events(path)
    quakeml.write_quakeml(tables, tmp_path / "t.xml.gz")
    tables_equal(sio.read_events(tmp_path / "t.xml.gz"), tables)


def test_sources_and_legacy_obspy(tmp_path):
    data = (DATA / "usgs_event.xml").read_bytes()
    with pytest.warns(UserWarning, match="does not comply"):
        base = quakeml.read_quakeml(data)
    for source in (io.BytesIO(data), gzip.compress(data)):
        with pytest.warns(UserWarning, match="does not comply"):
            assert differences(quakeml.read_quakeml(source), base) == []
    with pytest.warns(UserWarning, match="does not comply"):
        assert differences(quakeml.read_quakeml(text=data.decode()), base) == []
    with pytest.warns(UserWarning, match="does not comply"):
        legacy = quakeml.read_quakeml(data, legacy_obspy=True)
    assert differences(legacy, base) == []
    with pytest.warns(UserWarning, match="does not comply"):
        tables = sio.read_events(data, format="quakeml", legacy_obspy=True)
    with pytest.warns(UserWarning, match="does not comply"):
        tables_equal(tables, sio.read_events(data, format="quakeml"))
    buf = io.BytesIO()
    sio.write_events(base, buf, format="quakeml", legacy_obspy=True)
    assert (
        differences(
            quakeml.read_quakeml(buf.getvalue()),
            quakeml.read_quakeml(quakeml.quakeml_bytes(base)),
        )
        == []
    )
    with pytest.raises(TypeError):
        sio.read_events(data, format="quakeml", bogus=1)


def test_documents_left_to_obspy():
    # UTF-16 and document type declarations: read by ObsPy.
    text = doc('<event publicID="smi:e"><type>earthquake</type></event>')
    for data in (
        text.replace("UTF-8", "UTF-16").encode("utf-16"),
        text.replace("?>", "?><!DOCTYPE q:quakeml>", 1).encode(),
    ):
        assert_reads_as_obspy(data)
        tables = sio.read_events(data, format="quakeml")
        assert tables.events["event_id"].tolist() == ["smi:e"]


def test_other_quakeml_versions_as_obspy():
    # Under a root of another QuakeML version, ObsPy still reads the BED
    # 1.2 elements, and also keeps them in the extra of their parents (the
    # events in the catalog's).
    data = (
        doc(
            '<x:a>1</x:a><event publicID="smi:e"><description><text>t</text>'
            '</description></event><x:b>1</x:b><event publicID="smi:f"/>'
        )
        .replace("quakeml/1.2", "quakeml/1.3")
        .encode()
    )
    assert_reads_as_obspy(data)
    cat = quakeml.read_quakeml(data)
    assert list(cat.extra) == ["a", "event", "b"]
    assert quakeml.quakeml_bytes(cat) == obspy_text(obspy.read_events(io.BytesIO(data)))


@pytest.mark.parametrize(
    "events",
    [
        # Conversions ObsPy warns about, and drops.
        '<event publicID="e"><origin publicID="o"><time><value>bad</value></time>'
        "<latitude><value>x</value></latitude><evaluationMode>no</evaluationMode>"
        "<quality><usedPhaseCount>1.5</usedPhaseCount></quality></origin></event>",
        '<event publicID="e"><type>quarry</type></event><event publicID="f"/>',
        # Values Python converts that the Rust reader does not decide.
        '<event publicID="e"><origin publicID="o"><time><value>'
        "2020-01-01T00:00:00.123456789Z</value></time><latitude><value> 1_0 "
        "</value></latitude><longitude><value>\uff11.\uff15</value></longitude>"
        "</origin><pick><time><value>2500-01-01T00:00:00Z</value></time></pick>"
        "</event>",
        '<event publicID="e"><focalMechanism publicID="f"><nodalPlanes '
        'preferredPlane="x"><nodalPlane1><strike><value>1</value></strike>'
        '</nodalPlane1></nodalPlanes></focalMechanism><focalMechanism publicID="g">'
        '<nodalPlanes preferredPlane="99999999999999999999"><nodalPlane1>'
        "<strike><value>1</value></strike></nodalPlane1></nodalPlanes></focalMechanism>"
        '<focalMechanism publicID="h"><nodalPlanes preferredPlane="\u00e9">'
        "<nodalPlane1><strike><value>1</value></strike></nodalPlane1></nodalPlanes>"
        "</focalMechanism></event>",
        # Errors ObsPy raises.
        '<event publicID="e"><origin publicID="o"><depth><value>nan</value></depth>'
        "</origin></event>",
        '<event publicID="e"><amplitude publicID="a"><snr>x</snr></amplitude></event>',
        '<event publicID="e"><amplitude publicID="a"><snr>inf</snr></amplitude>'
        "</event>",
        '<event publicID="e"><creationInfo/><creationInfo/></event>',
        # extra: nested, attributes, names repeated.
        '<x:c>1</x:c><event publicID="e" x:a="1"><x:n><x:m k="v">1</x:m><x:m>2</x:m>'
        '</x:n><x:e k="v"/><x:a>3</x:a><origin publicID="o"><time x:t="1"><value>'
        "2020-01-01T00:00:00Z</value><x:u>u</x:u></time></origin></event>",
        # No ids (the tables give digests), and a catalog without one.
        "<event><origin><time><value>2020-01-01T00:00:00Z</value></time></origin>"
        "<pick><time><value>2020-01-01T00:00:01Z</value></time></pick></event>",
    ],
)
def test_reads_as_obspy_in_odd_cases(events):
    data = doc(events).encode()
    assert_reads_as_obspy(data)
    assert_reads_as_obspy(data.replace(b' publicID="smi:cat"', b""))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            via = to_tables(quakeml.read_quakeml(data), need_origin=False)
    except ValueError:
        with pytest.raises(ValueError), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sio.read_events(data, format="quakeml")
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables_equal(sio.read_events(data, format="quakeml"), via)


def test_tables_of_unusual_catalogs():
    # Times out of the datetime64 range, deferred values in children,
    # several descriptions, own fields in extra, objects without ids.
    ns = "https://seisbrain.github.io/seis"
    events = (
        f'<event publicID="e" xmlns:s="{ns}"><description><text>a</text></description>'
        "<description><text>b</text></description>"
        '<origin publicID="o"><time><value>2020-01-01T00:00:00Z</value></time>'
        "<creationInfo><creationTime>1500-01-01T00:00:00.1234567Z</creationTime>"
        "</creationInfo><s:cluster>3</s:cluster><s:n_dt_p><s:x>1</s:x></s:n_dt_p>"
        "<compositeTime><year><value>2020</value></year><month><value>x</value>"
        "</month></compositeTime>"
        "<arrival><pickID>p</pickID><phase>P</phase></arrival><arrival/></origin>"
        "<origin><time><value>2500-01-01T00:00:00.1234567891Z</value></time></origin>"
        "<pick><time><value>2020-01-01T00:00:01Z</value></time><waveformID "
        'networkCode="N" stationCode="S"/></pick>'
        "<amplitude><genericAmplitude><value>1</value></genericAmplitude>"
        "<timeWindow><begin>0</begin><end>1</end><reference>bad</reference>"
        "</timeWindow></amplitude>"
        '<focalMechanism><momentTensor publicID="m"><scalarMoment><value>1</value>'
        '</scalarMoment></momentTensor><waveformID networkCode="N"/>'
        "<principalAxes><tAxis><azimuth><value>1</value></azimuth></tAxis>"
        "</principalAxes><s:quality>A</s:quality></focalMechanism>"
        "<magnitude><mag><value>1</value></mag><stationMagnitudeContribution>"
        "<stationMagnitudeID>sm</stationMagnitudeID></stationMagnitudeContribution>"
        '</magnitude><stationMagnitude publicID="sm"><mag><value>1</value></mag>'
        "</stationMagnitude></event>"
        '<event publicID="e"/>'
    )
    data = doc(events).encode()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        via = to_tables(quakeml.read_quakeml(data), need_origin=False)
        direct = sio.read_events(data, format="quakeml")
    tables_equal(direct, via)
    assert direct.events["event_id"].tolist() == ["e", "e#2"]
    # Detected by content.
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tables_equal(sio.read_events(data), direct)
    assert direct.origins["cluster"].tolist()[0] == 3


def test_resource_ids_bind_to_their_objects():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = quakeml.read_quakeml(DATA / "preferred.xml")
    event = cat[0]
    assert event.preferred_origin() is event.origins[1]
    assert event.preferred_magnitude() is event.magnitudes[1]
    assert event.resource_id.get_referred_object() is event
    assert cat.resource_id.get_referred_object() is cat
    assert event._format == "QUAKEML"
    with pytest.raises(TypeError):
        event.origins.append(None)


def test_catalog_without_id_gets_one():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cat = quakeml.read_quakeml(doc("").replace(' publicID="smi:cat"', "").encode())
    assert cat.resource_id.id.startswith("smi:local/")
    assert cat.creation_info is not None and cat.creation_info.author is None


def test_errors():
    with pytest.raises(ValueError, match="not readable as QuakeML: malformed XML"):
        quakeml.read_quakeml(b"<q:quakeml")
    with pytest.raises(ValueError, match="not QuakeML"):
        quakeml.read_quakeml(text="<a/>")
    with pytest.raises(ValueError, match="give a file"):
        quakeml.read_quakeml()


def _extra_catalog(**items):
    cat = obspy.read_events(DATA / "quakeml_1.2_event.xml")
    cat[0].extra = items
    return cat


def test_writes_extra_as_obspy():
    ns = "urn:a"
    cat = _extra_catalog(
        flag={"value": True, "namespace": ns},
        none={"value": None, "namespace": ns},
        num={"value": 1.5, "namespace": ns, "attrib": {"k": "v", "{urn:b}j": "w"}},
        nest={"value": {"in": {"value": 1, "namespace": ns}}, "namespace": ns},
        att={"value": 2, "namespace": ns, "type": "attribute"},
    )
    cat.nsmap = {"a": ns, "b": "urn:b"}
    assert quakeml.quakeml_bytes(cat) == obspy_text(cat)
    bad = _extra_catalog(x={"value": 1, "namespace": ns, "type": "bogus"})
    with pytest.raises(ValueError, match="Invalid 'type'"):
        quakeml.quakeml_bytes(bad)
    with pytest.raises(ValueError, match="invalid name"):
        quakeml.quakeml_bytes(_extra_catalog(**{"1x": {"value": 1, "namespace": ns}}))


def test_writes_odd_values_as_obspy():
    cat = obspy.read_events(DATA / "quakeml_1.2_origin.xml")
    origin = cat[0].origins[0]
    origin.time = UTCDateTime(2020, 1, 1, 0, 0, 0, 123456, precision=3)
    origin.depth = 1e20
    origin.time_fixed = False
    cat[0].picks.append(
        obspy.core.event.Pick(
            waveform_id=obspy.core.event.WaveformStreamID("N", "S", resource_uri=""),
            method_id="bad id with spaces",
        )
    )
    cat[0].picks[0].resource_id = ResourceIdentifier("smi:p")
    with pytest.warns(UserWarning, match="not a valid QuakeML URI"):
        ours = quakeml.quakeml_bytes(cat)
    with pytest.warns(UserWarning, match="not a valid QuakeML URI"):
        assert ours == obspy_text(cat)
    cat.description = "a\x01b"
    with (
        pytest.raises(ValueError, match="cannot be written"),
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        quakeml.quakeml_bytes(cat)


def test_differences_from_obspy():
    # (PORTING.md, "Differences from ObsPy".) XML comments inside objects,
    # on which ObsPy raises TypeError, are skipped.
    origin = '<event publicID="e"><origin publicID="o">{}</origin></event>'
    time = "<time><value>2020-01-01T00:00:00Z</value></time>"
    data = doc(origin.format(f"<!-- c -->{time}<x:n><!-- c --><x:m>1</x:m></x:n>"))
    with pytest.raises(TypeError):
        obspy.read_events(io.BytesIO(data.encode()))
    extra = quakeml.read_quakeml(data.encode())[0].origins[0].extra
    assert extra.n.value.m.value == "1"
    # An element of another namespace holding only BED elements: ObsPy
    # raises AttributeError.
    data = doc(origin.format(f"{time}<x:n><time>1</time></x:n>"))
    with pytest.raises(AttributeError):
        obspy.read_events(io.BytesIO(data.encode()))
    assert dict(quakeml.read_quakeml(data.encode())[0].origins[0].extra.n.value) == {}
    # A time with a space and a time zone: ObsPy drops it, or reads the zone
    # as seconds.
    for text, utc, theirs in (
        ("2020-01-01 12:00:00-05:00", UTCDateTime(2020, 1, 1, 17), None),
        (
            "2020-01-01 12:00-08",
            UTCDateTime(2020, 1, 1, 20),
            UTCDateTime(2020, 1, 1, 12, 0, 8),
        ),
    ):
        data = doc(origin.format(f"<time><value>{text}</value></time>")).encode()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert obspy.read_events(io.BytesIO(data))[0].origins[0].time == theirs
        assert quakeml.read_quakeml(data)[0].origins[0].time == utc
    # Principal axes with an axis of None: ObsPy raises AttributeError; the
    # axis is left out (and read back empty, as ObsPy reads a missing one).
    cat = obspy.read_events(DATA / "quakeml_1.2_focalmechanism.xml")
    cat[0].focal_mechanisms[0].principal_axes.p_axis = None
    with pytest.raises(AttributeError):
        obspy_text(cat)
    back = quakeml.read_quakeml(quakeml.quakeml_bytes(cat))
    axes = back[0].focal_mechanisms[0].principal_axes
    assert (
        axes.p_axis.azimuth is None
        and axes.t_axis == cat[0].focal_mechanisms[0].principal_axes.t_axis
    )


def test_reader_arrays_are_moved():
    store = _q.read(doc('<event publicID="e"><origin publicID="o"/></event>').encode())
    origins = store["tables"][[k for k, *_ in _q.SCHEMA].index("Origin")]
    values, missing, deferred = origins["latitude"]
    for arr in (values, missing, origins["quality"], *origins["arrivals"]):
        assert arr.flags.owndata is False and arr.base is not None
    assert deferred is None


def test_parallel_reading_is_deterministic():
    event = (DATA / "quakeml_1.2_pick.xml").read_text()
    body = event[event.index("<event ") : event.index("</event>") + 8]
    data = doc(body * 3000).encode()
    serial = _q.read(data, parallel=False)
    parallel = _q.read(data, parallel=True)
    assert (
        len(serial["tables"][[k for k, *_ in _q.SCHEMA].index("Event")]["event_type"])
        == 3000
    )
    for a, b in zip(serial["tables"], parallel["tables"], strict=True):
        assert a.keys() == b.keys()
        for k in a:
            x, y = a[k], b[k]
            for u, v in zip(
                *((x, y) if isinstance(x, tuple) else ((x,), (y,))), strict=True
            ):
                if isinstance(u, np.ndarray):
                    np.testing.assert_array_equal(u, v)
                else:
                    assert u == v, k
    assert serial["extras"] == parallel["extras"]


@pytest.mark.skipif(sys.platform != "linux", reason="thread census needs Linux")
def test_reads_on_seis_pool():
    from seis.test import assert_runs_on_seis_pool

    assert_runs_on_seis_pool(
        "from seis._seis import quakeml as q\n"
        "import seis.io.quakeml as m\n"
        f"d = open({str(DATA / 'quakeml_1.2_pick.xml')!r}).read()\n"
        "i, j = d.index('<event '), d.index('</event>') + 8\n"
        "q.read((d[:i] + d[i:j] * 5000 + d[j:]).encode(), parallel=True)\n"
    )


def test_writer_checks_stores():
    store = _q.read(doc("").encode())
    with pytest.raises(ValueError, match="missing"):
        _q.write({"tables": []})
    with pytest.raises(ValueError, match="missing"):
        _q.write({"tables": [], "extras": {}, "nsmap": []})
    sto = quakeml._Store().store(obspy.read_events(DATA / "quakeml_1.2_event.xml"))
    sto["extras"]["name"].append("x")
    with pytest.raises(ValueError, match="different lengths"):
        _q.write(sto)
    sto = quakeml._Store().store(obspy.read_events(DATA / "quakeml_1.2_event.xml"))
    sto["tables"][0]["uncertainty"].append(1.0)
    with pytest.raises(ValueError, match="values for"):
        _q.write(sto)
    assert store["warnings"] == []


@settings(max_examples=200, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(st.binary(max_size=300))
def test_fuzz_read_bytes(data):
    with contextlib.suppress(ValueError):
        _q.read(data)


VALID = (DATA / "quakeml_1.2_focalmechanism.xml").read_bytes()


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.too_slow])
@given(
    st.integers(0, len(VALID)),
    st.integers(0, 40),
    st.binary(max_size=8) | st.sampled_from([b"<", b">", b"&amp;", b"<x:a/>", b"nan"]),
)
def test_fuzz_mangled_documents(at, cut, junk):
    data = VALID[:at] + junk + VALID[at + cut :]
    assert_writes_what_it_reads(data)


def assert_writes_what_it_reads(data: bytes) -> None:
    """What the Rust reader reads (not left to ObsPy) also writes, and what
    it writes reads back and writes the same (ids that are not URIs are
    written as QuakeML URIs, as ObsPy writes them, so the first write may
    change them)."""
    try:
        _q.read(data)
    except ValueError:
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            cat = quakeml.read_quakeml(data)
        except ValueError:  # (a value ObsPy refuses)
            return
        text = quakeml.quakeml_bytes(cat)
        again = quakeml.read_quakeml(text)
        assert quakeml.quakeml_bytes(again) == text


def test_writes_what_it_reads_pinned():
    # A space in the root's namespace, which lxml refuses (as ObsPy then
    # does): the Rust reader leaves it to ObsPy.
    data = VALID[:135] + b" " + VALID[135:]
    assert b"quakeml/ 1.2" in data
    with pytest.raises(ValueError, match="unsupported"):
        _q.read(data)
    assert_writes_what_it_reads(data)


@settings(max_examples=100, deadline=None)
@given(
    st.dictionaries(
        st.sampled_from(["tables", "extras", "nsmap", "warnings", "x"]),
        st.none() | st.integers() | st.lists(st.integers(), max_size=3),
        max_size=5,
    )
)
def test_fuzz_write_store(store):
    with contextlib.suppress(ValueError, TypeError):
        _q.write(store)


def _two_events() -> bytes:
    """Two events, each with a pick, an origin whose arrival refers to it,
    and a preferred origin, with the same ids."""
    event = (
        '<event publicID="smi:e{n}"><preferredOriginID>smi:o</preferredOriginID>'
        '<origin publicID="smi:o"><time><value>2020-01-01T00:00:00Z</value></time>'
        "<latitude><value>{n}</value></latitude><longitude><value>1</value>"
        '</longitude><arrival publicID="smi:a{n}"><pickID>smi:p</pickID>'
        '<phase>P</phase></arrival></origin><pick publicID="smi:p"><time><value>'
        "2020-01-01T00:00:0{n}Z</value></time></pick></event>"
    )
    return doc(event.format(n=1) + event.format(n=2)).encode()


@pytest.mark.parametrize("route", ["catalog", "tables"])
def test_references_stay_in_their_event(route):
    # Ids repeated across events and catalogs: each event's references
    # resolve to its own objects, as in ObsPy's scoped catalogs.
    def read():
        if route == "catalog":
            return quakeml.read_quakeml(_two_events())
        return core.to_catalog(sio.read_events(_two_events(), format="quakeml"))

    first, second = read(), read()
    for cat in (first, second):
        for event in cat:
            assert event.preferred_origin() is event.origins[0]
            arrival = event.origins[0].arrivals[0]
            assert arrival.pick_id.get_referred_object() is event.picks[0]
    assert first[0].preferred_origin() is not second[0].preferred_origin()


def test_non_finite_uncertainties_as_obspy(tmp_path):
    # A QuantityError holds any float (only the setters of the event
    # classes refuse NaN), also in a file ObsPy writes.
    cat = obspy.read_events(DATA / "quakeml_1.2_origin.xml")
    origin = cat[0].origins[0]
    origin.latitude_errors.uncertainty = float("nan")
    origin.longitude_errors.confidence_level = float("inf")
    cat.write(tmp_path / "nan.xml", "QUAKEML")
    assert_reads_as_obspy((tmp_path / "nan.xml").read_bytes())
    back = quakeml.read_quakeml(tmp_path / "nan.xml")
    assert np.isnan(back[0].origins[0].latitude_errors.uncertainty)
    assert quakeml.quakeml_bytes(back) == (tmp_path / "nan.xml").read_bytes()


def test_writes_events_and_frozen_catalogs(tmp_path):
    cat = quakeml.read_quakeml(DATA / "quakeml_1.2_origin.xml")
    sio.write_events(cat[0], tmp_path / "one.xml", format="quakeml")
    assert len(quakeml.read_quakeml(tmp_path / "one.xml")) == 1
    # A frozen catalog's own write: the Rust writer, the bytes ObsPy writes.
    cat.write(tmp_path / "cat.xml", format="QUAKEML")
    assert (tmp_path / "cat.xml").read_bytes() == obspy_text(cat)
    cat[0].write(tmp_path / "event.xml", format="quakeml")
    assert len(quakeml.read_quakeml(tmp_path / "event.xml")) == 1


def test_writes_unusual_values_as_obspy():
    cat = obspy.read_events(DATA / "quakeml_1.2_origin.xml")
    origin = cat[0].origins[0]
    # Attributes of other namespaces on a quantity, xml:lang, a float that
    # Python rounds to even, an int in a float column, a float uncertainty
    # of an integer, a count beyond 64 bits, an odd time precision.
    origin.latitude_errors.extra = {
        "foo": {"value": "hi", "namespace": "urn:x", "type": "attribute"}
    }
    origin.extra = {
        "note": {
            "value": "n",
            "namespace": "urn:x",
            "attrib": {"{http://www.w3.org/XML/1998/namespace}lang": "en"},
        }
    }
    origin.longitude = 2**-25
    origin.depth_errors.uncertainty = 3
    origin.composite_times[0].year_errors.uncertainty = 1.5
    origin.quality.used_station_count = 99999999999999999999
    cat.nsmap = {"qml": "http://quakeml.org/xmlns/quakeml/1.2"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        ours = quakeml.quakeml_bytes(cat)
        assert ours == obspy_text(cat)
    assert ours.splitlines()[1].startswith(b"<qml:quakeml")
    # Two picks without ids get two ids (each written id is new).
    cat = obspy.read_events(DATA / "quakeml_1.2_origin.xml")
    a = obspy.core.event.Arrival(phase="P")
    b = obspy.core.event.Arrival(phase="S")
    for x in (a, b):
        x.pick_id = obspy.core.event.ResourceIdentifier("x")
        x.pick_id.id = ""
    cat[0].origins[0].arrivals = [a, b]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        picks = quakeml.read_quakeml(quakeml.quakeml_bytes(cat))[0].origins[0]
    assert picks.arrivals[0].pick_id != picks.arrivals[1].pick_id


@settings(max_examples=200, deadline=None)
@given(st.floats(allow_nan=False, allow_infinity=False))
def test_fuzz_floats_as_python(x):
    cat = obspy.read_events(DATA / "quakeml_1.2_origin.xml")
    cat[0].origins[0].latitude_errors.uncertainty = x
    assert f"<uncertainty>{x!r}</uncertainty>".encode() in quakeml.quakeml_bytes(cat)


def test_left_to_obspy_or_refused():
    text = doc('<event publicID="smi:e"><type>earthquake</type></event>')
    # Text before the root, a local name starting with a digit: refused.
    with pytest.raises(ValueError, match="text before the root"):
        _q.read(b"oops" + text.encode())
    with pytest.raises(ValueError, match="invalid name"):
        _q.read(doc('<event publicID="smi:e"><x:1n/></event>').encode())
    # UTF-16 without a byte order mark, other QuakeML versions: ObsPy's.
    for data in (
        text.replace("UTF-8", "UTF-16").encode("utf-16-le"),
        text.replace("quakeml/1.2", "quakeml/2.0").encode(),
    ):
        with pytest.raises(ValueError, match="unsupported"):
            _q.read(data)
        assert_reads_as_obspy(data)


def test_warnings_in_obspy_order():
    # A value converted in Python between two enum warnings, and an error
    # in an object after a warning.
    assert_reads_as_obspy(
        doc(
            '<event publicID="e"><origin publicID="o"><time><value>2020-01-01T00:00'
            ":00Z</value></time><latitude><value>x</value></latitude>"
            "<depthType>bad</depthType><evaluationMode>no</evaluationMode>"
            "<compositeTime><year><value>y</value><uncertainty>z</uncertainty>"
            "<confidenceLevel>c</confidenceLevel></year></compositeTime></origin>"
            "</event>"
        ).encode()
    )


def test_tables_keep_nested_own_fields():
    ns = "https://seisbrain.github.io/seis"
    data = doc(
        f'<event publicID="e" xmlns:s="{ns}"><focalMechanism publicID="f">'
        "<s:quality><s:a>1</s:a></s:quality></focalMechanism></event>"
    ).encode()
    via = to_tables(quakeml.read_quakeml(data), need_origin=False).focal_mechanisms
    direct = sio.read_events(data, format="quakeml").focal_mechanisms
    # (A text column: the text of a dict, or of ObsPy's AttribDict.)
    item = {"a": {"value": "1", "namespace": ns}}
    assert direct.pop("quality").tolist() == [str(item)]
    assert via.pop("quality").str.contains(str(item["a"]), regex=False).all()
    pd.testing.assert_frame_equal(direct, via)
