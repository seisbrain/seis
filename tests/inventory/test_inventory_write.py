"""
Inventories written as StationXML by seis (`seis.inventory`, `seis.io`):
ObsPy reads from them what it reads from the original file and from its own
writer's file, they follow the FDSN schemas, and everything else in the
original file is kept.
"""

from __future__ import annotations

import io
import pickle
import random
import warnings
from pathlib import Path

import numpy as np
import obspy
import pandas as pd
import pytest
from lxml import etree
from obspy.io.stationxml.core import validate_stationxml
from seis._seis import stationxml as _sx

import seis
import seis.io as sio
from seis.inventory._inventory import _view
from seis.io import _obspy


def _files():
    for path in sorted(Path(obspy.__path__[0]).rglob("*.xml")):
        data = path.read_bytes()
        if b"FDSNStationXML" in data[:2000] and len(data) < 3_000_000:
            yield pytest.param(path, id=path.name)


FILES = list(_files())


def _read(data, reader=obspy.read_inventory):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return reader(io.BytesIO(data), format="STATIONXML")


def _written(inv, **kwargs) -> bytes:
    buf = io.BytesIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        inv.write(buf, format="STATIONXML", **kwargs)
    return buf.getvalue()


def _lazy(inv) -> bool:
    return _view(inv) is not None


def _valid(data: bytes) -> bool:
    """Whether the FDSN schema of the file's version allows it."""
    if etree.fromstring(data).get("schemaVersion") not in ("1.0", "1.1", "1.2"):
        return False
    return validate_stationxml(io.BytesIO(data))[0]


def _infoset(node) -> tuple:
    """An element, comment or instruction without the white space between
    elements."""
    text = node.text if len(node) == 0 else (node.text or "").strip()
    return (
        node.tag,
        dict(node.attrib),
        text,
        (node.tail or "").strip(),
        [_infoset(e) for e in node],
    )


def _assert_same(got, want) -> None:
    """The inventories are equal, with what ``==`` does not compare."""
    assert got == want
    attributes = [{**vars(inv), "_networks": None} for inv in (got, want)]
    assert attributes[0] == attributes[1]


@pytest.mark.parametrize("path", FILES)
class TestObsPyFiles:
    def test_tables(self, path):
        """The table read is the one of ObsPy's inventory, with its warnings."""
        with warnings.catch_warnings(record=True) as want:
            warnings.simplefilter("always")
            table = seis.core.channel_table(obspy.read_inventory(str(path)))
        with warnings.catch_warnings(record=True) as got:
            warnings.simplefilter("always")
            pd.testing.assert_frame_equal(sio.read_stations(path), table)
        assert {str(w.message) for w in got} >= {
            str(w.message) for w in want if "Proceed with caution" not in str(w.message)
        }

    def test_whole(self, path):
        data = path.read_bytes()
        inv = _read(data, seis.read_inventory)
        if not _lazy(inv):
            pytest.skip("read by ObsPy")
        ours = _written(inv)
        assert _lazy(inv)
        # ObsPy reads the same inventory as from the file.
        _assert_same(_read(ours), _read(data))
        # A valid file stays valid.
        if _valid(data):
            assert _valid(ours)
        # Written again, the same file.
        assert _written(_read(ours, seis.read_inventory)) == ours

    def test_selections(self, path):
        data = path.read_bytes()
        inv = _read(data, seis.read_inventory)
        if not _lazy(inv):
            pytest.skip("read by ObsPy")
        original = _read(data)
        for choice in (
            {"channel": "*Z"},
            {"station": "[A-M]*"},
            {"network": "no such"},
            {"starttime": obspy.UTCDateTime(2010, 1, 1), "keep_empty": True},
        ):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                part = inv.select(**choice)
                want = original.select(**choice)
            table = seis.core.channel_table(part)
            pd.testing.assert_frame_equal(table, seis.core.channel_table(want))
            _assert_same(_read(_written(part)), want)
            assert _lazy(part)


def test_keeps_what_obspy_has_no_place_for():
    data = b"""<?xml version="1.0" encoding="ISO-8859-1"?>
<?xml-stylesheet href="station.xsl"?>
<!-- exported -->
<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" xmlns:x="urn:x"
 schemaVersion="1.1">
  <Source>J\xf6rg</Source>
  <Created>2020-01-01T00:00:00</Created>
  <Network code="N" x:flag="1">
    <x:note>kept <x:b/></x:note>
    <Station code="S">
      <!-- surveyed twice -->
      <Latitude>1.50</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>
      <Site><Name>site</Name></Site>
    </Station>
  </Network>
</FDSNStationXML>"""
    ours = _written(seis.read_inventory(data))
    assert "<Source>J\xf6rg</Source>".encode() in ours
    for text in (b"stylesheet", b"exported", b"1.50", b'x:flag="1"', b"kept <x:b/>"):
        assert text in ours
    assert _infoset(etree.fromstring(ours)) == _infoset(etree.fromstring(data))


def _shuffle(element, rng) -> None:
    """Put the children of ``element``, at every depth, in a random order
    (those of one name stay in order)."""
    key = {name: rng.random() for name in {e.tag for e in element}}
    for child in element:
        _shuffle(child, rng)
    element[:] = sorted(element, key=lambda e: key[e.tag])


@pytest.mark.parametrize("version", ["1.0", "1.1", "1.2"])
def test_orders_elements_as_the_schema(version):
    """Files with their elements in any order are written in the schema's."""
    checked = 0
    for param in FILES:
        data = param.values[0].read_bytes()
        root = etree.fromstring(data)
        if root.get("schemaVersion") != version or not _valid(data):
            continue
        _shuffle(root, random.Random(checked))
        shuffled = etree.tostring(root)
        inv = _read(shuffled, seis.read_inventory)
        if not _lazy(inv):
            continue
        ours = _written(inv)
        assert _valid(ours)
        _assert_same(_read(ours), _read(data))
        checked += 1
    assert checked >= 2


def test_reading_does_not_change_the_file():
    """Coordinates, the channel table and selections are taken from the
    document: no ObsPy object is made that would leave the file to ObsPy."""
    inv = seis.read_inventory(TWO)
    time = obspy.UTCDateTime(2020, 1, 1)
    assert inv.get_coordinates("N.A.00.HHZ", time)["elevation"] == 3.0
    assert inv.get_orientation("N.A.00.HHZ", time) == {"azimuth": None, "dip": None}
    assert inv.get_channel_metadata("N.A.00.HHN")["local_depth"] == 0.0
    assert len(seis.core.channel_table(inv)) == 2
    assert len(seis.core.station_table(inv.select(channel="HHN"))) == 1
    assert _written(inv) == _written(seis.read_inventory(TWO))
    assert b"kept" in _written(inv)


def test_changed_inventories_are_written_by_obspy():
    inv = seis.read_inventory(TWO)
    inv.source = "me"
    assert _read(_written(inv)).source == "me"
    inv = seis.read_inventory(TWO)
    inv[0].code = "QQ"
    assert _read(_written(inv))[0].code == "QQ"
    # (Equal to the date in the file, at its precision.)
    for created in (obspy.UTCDateTime(2020, 1, 1, precision=0), "2020-01-01"):
        inv = seis.read_inventory(TWO.replace(b"00:00:00", b"00:00:00.1234"))
        inv.created = created
        assert f"<Created>{created}</Created>".encode() in _written(inv)
    # A channel handed out, in the inventory and in selections with it only.
    inv = seis.read_inventory(TWO)
    response = inv.get_response("N.A.00.HHZ", obspy.UTCDateTime(2020, 1, 1))
    response.instrument_sensitivity.value = 7.0
    assert b"kept" in _written(inv.select(channel="HHN"))
    for changed in (inv.select(channel="HHZ"), inv):
        out = _read(_written(changed))
        assert out[0][0][0].response.instrument_sensitivity.value == 7.0
    # (Lookups and tables read that object.)
    changed[0][0][0].latitude = 5.0
    assert inv.get_coordinates("N.A.00.HHZ")["latitude"] == 5.0
    assert seis.core.channel_table(inv)["latitude"].tolist() == [5.0, 1.0]
    # Options are ObsPy's.
    inv = seis.read_inventory(TWO)
    assert b"<Channel" not in _written(inv, level="station")
    with pytest.raises(TypeError, match="not int"):
        seis.read_inventory(TWO).write(7, format="stationxml")


def _channel(code: str) -> str:
    return (
        f'<Channel code="{code}" locationCode="00"><!-- kept -->'
        "<Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>"
        "<Depth>0</Depth><Response><InstrumentSensitivity><Value>2</Value>"
        "<Frequency>1</Frequency><InputUnits><Name>M/S</Name></InputUnits>"
        "<OutputUnits><Name>V</Name></OutputUnits></InstrumentSensitivity>"
        "</Response></Channel>"
    )


TWO = (
    '<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">'
    '<Source>s</Source><Created>2020-01-01T00:00:00</Created><Network code="N">'
    '<Station code="A"><Latitude>1</Latitude><Longitude>2</Longitude>'
    "<Elevation>3</Elevation><Site><Name>n</Name></Site>"
    f"{_channel('HHZ')}{_channel('HHN')}</Station></Network></FDSNStationXML>"
).encode()


def test_files(tmp_path):
    inv = seis.read_inventory(TWO)
    by_obspy = seis.read_inventory(TWO)
    assert len(by_obspy.networks) == 1  # (its ObsPy objects are built)
    for which in (inv, by_obspy):
        for name in ("a.xml", "a.xml.gz", "a.xml.bz2", "a.xml.xz", "a.xml.zst"):
            path = tmp_path / name
            which.write(path, format="stationxml")
            assert path.read_bytes().startswith(b"<?xml") == (name == "a.xml")
            packed = path.read_bytes()
            for source in (path, str(path), packed, io.BytesIO(packed)):
                got = seis.read_inventory(source, _strict=True)
                assert got == seis.read_inventory(TWO)
    sio.write_stations(inv.select(channel="HHN"), tmp_path / "b.xml")
    assert (tmp_path / "b.xml").read_bytes().count(b"kept") == 1
    copy = pickle.loads(pickle.dumps(inv))
    assert _written(copy) == _written(seis.read_inventory(TWO))


def _table() -> pd.DataFrame:
    times = np.array(
        ["2020-01-01", "NaT", "2021-01-01T01:02:03.000004567", "2022-01-01", "NaT"],
        "datetime64[ns]",
    )
    return pd.DataFrame(
        {
            "network": ["XX", "YY", "XX", "XX", "Y&"],
            "station": ["A", "B", "A", "A", "C"],
            "location": ["00", "", "", "", ""],
            "channel": ["HHZ", "", "HHN", "HHN", "BHZ"],
            "latitude": [1.5, -90.0, 1.5, 1.6, 12.123456789],
            "longitude": [2.0, 180.0, 2.0, 2.1, -170.0],
            "elevation": [10.0, 1e-7, 10.0, 10.0, -5000.0],
            "depth": [0.0, 0.0, 5.5, 5.5, 1e3],
            "start_date": times,
            "end_date": np.roll(times, -2),
        }
    )


def test_tables_as_obspy_writes_them():
    """The file of a table: valid, and the one ObsPy writes of the networks
    read from it, but for the names of the programs."""
    buf = io.BytesIO()
    sio.write_stations(_table(), buf, format="stationxml")
    ours = buf.getvalue()
    assert _valid(ours)
    inv = _read(ours)
    assert inv.module == f"seis {seis.__version__}" and inv.source == "seis"
    assert _written(inv) == ours
    assert [n.code for n in inv] == ["XX", "YY", "Y&"]
    assert [len(s) for n in inv for s in n] == [3, 0, 1]
    at = [(s.latitude, s.longitude, s.elevation) for n in inv for s in n]
    assert at == [(1.5, 2.0, 10.0), (-90.0, 180.0, 1e-7), (12.123456789, -170.0, -5e3)]
    got = sio.read_stations(ours)
    want = seis.core.channel_table(_table().sort_values("network", kind="stable"))
    pd.testing.assert_frame_equal(
        got.sort_values([*got.columns[:4], "latitude"], ignore_index=True),
        want.assign(start_date=want["start_date"].dt.round("us"),
                    end_date=want["end_date"].dt.round("us"))
        .sort_values([*got.columns[:4], "latitude"], ignore_index=True),
    )  # fmt: skip


def test_tables_of_padded_codes_and_unused_rows():
    one = _table().iloc[[0, 0]]
    table = one.assign(
        network=" XX ",
        station=["A ", "A"],
        location="  ",
        channel=["HHZ ", " "],
        latitude=[1.5, np.nan],  # (a station's coordinates are its first row's)
    )
    buf = io.BytesIO()
    sio.write_stations(table, buf, format="stationxml")
    assert b'<Network code="XX">' in buf.getvalue()
    assert b'<Station code="A">' in buf.getvalue()
    assert (
        b'<Channel code="HHZ" startDate="2020-01-01T00:00:00.000000Z"' in buf.getvalue()
    )
    assert b'locationCode=""' in buf.getvalue()
    with pytest.raises(
        ValueError, match=r"stations: the latitude of XX\.A: must be finite, got NaN"
    ):
        sio.write_stations(table[::-1], buf, format="stationxml")


def test_tables_in_obspys_other_formats(tmp_path):
    table = _table().query("channel != ''")
    sio.write_stations(table, tmp_path / "s.txt", format="STATIONTXT", level="channel")
    lines = (tmp_path / "s.txt").read_text().splitlines()[1:]
    assert sorted(line.split("|")[1] for line in lines) == ["A", "A", "A", "C"]


def test_dropped_channels_are_warned_of_at_the_call():
    data = TWO.replace(b"<Depth>0</Depth>", b"", 1)
    with pytest.warns(UserWarning, match=r"Channel 00\.HHZ of station A") as caught:
        assert sio.read_stations(data)["channel"].tolist() == ["HHN"]
    assert [w.filename for w in caught] == [__file__]


def test_tables_of_documents_left_to_obspy(monkeypatch):
    """Documents seis's reader refuses are read, or refused, by ObsPy if it is
    installed."""
    utf16 = TWO.decode().encode("utf-16")
    assert len(sio.read_stations(utf16, format="stationxml")) == 2
    with pytest.raises(ValueError, match="not readable as STATIONXML"):
        sio.read_stations(TWO[:-9])
    monkeypatch.setattr(_obspy, "installed", lambda: False)
    with pytest.raises(ValueError, match=r"UTF-16 .* not supported.*not installed"):
        sio.read_stations(utf16, format="stationxml")


def test_binding_checks_its_input():
    doc = _sx.parse(TWO)
    ints = lambda *v: np.array(v, dtype=np.int64)  # noqa: E731
    assert doc.write(ints(0), ints(0), ints(1)).count(b"kept") == 1
    assert doc.write(channels=ints()).count(b"<Channel") == 0
    for bad in ((ints(1),), (ints(0), ints(-1)), (ints(0), ints(0), ints(1, 0))):
        with pytest.raises(ValueError, match=r"out of range|not ascending"):
            doc.write(*bad)
