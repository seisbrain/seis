"""Shared data for the StationXML tests: ObsPy's bundled StationXML files,
small documents to edit, and comparisons with ``obspy.read_inventory``."""

from __future__ import annotations

import functools
import glob
import io
import os
import re
import warnings
from pathlib import Path

import obspy
import pytest
from inventory_helpers import OBSPY, _require_data
from obspy.io.stationxml.core import _is_stationxml

import seis

HEAD = (
    '<?xml version="1.0" encoding="UTF-8"?>'
    '<FDSNStationXML xmlns="http://www.fdsn.org/xml/station/1" schemaVersion="1.2">'
    "<Source>test</Source><Created>2020-01-01T00:00:00</Created>"
)
COORDS = "<Latitude>1</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>"
PZ = (
    '<Stage number="1"><PolesZeros><InputUnits><Name>M/S</Name></InputUnits>'
    "<OutputUnits><Name>V</Name></OutputUnits>"
    "<PzTransferFunctionType>LAPLACE (RADIANS/SECOND)</PzTransferFunctionType>"
    "<NormalizationFactor>1</NormalizationFactor>"
    "<NormalizationFrequency>1</NormalizationFrequency>"
    "<Pole><Real>-1</Real><Imaginary>1</Imaginary></Pole>"
    "<Pole><Real>-1</Real><Imaginary>-1</Imaginary></Pole></PolesZeros>"
    "<StageGain><Value>1000</Value><Frequency>1</Frequency></StageGain></Stage>"
    '<Stage number="2"><Coefficients><InputUnits><Name>V</Name></InputUnits>'
    "<OutputUnits><Name>COUNTS</Name></OutputUnits>"
    "<CfTransferFunctionType>DIGITAL</CfTransferFunctionType></Coefficients>"
    "<Decimation><InputSampleRate>100</InputSampleRate><Factor>1</Factor>"
    "<Offset>0</Offset><Delay>0</Delay><Correction>0</Correction></Decimation>"
    "<StageGain><Value>10</Value><Frequency>1</Frequency></StageGain></Stage>"
)
RESPONSE = (
    "<Response><InstrumentSensitivity><Value>10000</Value><Frequency>1</Frequency>"
    "<InputUnits><Name>M/S</Name></InputUnits>"
    f"<OutputUnits><Name>COUNTS</Name></OutputUnits></InstrumentSensitivity>{PZ}"
    "</Response>"
)


def channel(
    code: str = "HHZ",
    location: str = "00",
    start: str = "2010-01-01T00:00:00",
    end: str | None = None,
    inner: str = RESPONSE,
    rate: str = "100",
) -> str:
    end_ = f' endDate="{end}"' if end else ""
    return (
        f'<Channel code="{code}" locationCode="{location}" startDate="{start}"{end_}>'
        f"{COORDS}<Depth>0</Depth><Azimuth>0</Azimuth><Dip>-90</Dip>"
        f"<SampleRate>{rate}</SampleRate>{inner}</Channel>"
    )


def station(
    code: str = "STA", channels: str = "", lat: str = "1", start: str = "2000-01-01"
) -> str:
    return (
        f'<Station code="{code}" startDate="{start}T00:00:00">'
        f"<Latitude>{lat}</Latitude><Longitude>2</Longitude><Elevation>3</Elevation>"
        f"<Site><Name>site {code}</Name></Site>{channels}</Station>"
    )


def network(code: str = "XX", stations: str = "") -> str:
    return (
        f'<Network code="{code}" startDate="2000-01-01T00:00:00">{stations}</Network>'
    )


def document(networks: str) -> bytes:
    return (HEAD + networks + "</FDSNStationXML>").encode()


def example() -> bytes:
    """Two networks, stations with several channel epochs, one without a
    response, one with a code shared across epochs."""
    return document(
        network(
            "XX",
            station(
                "AAA",
                channel("HHZ", "00", "2010-01-01T00:00:00", "2015-01-01T00:00:00")
                + channel("HHZ", "00", "2015-01-01T00:00:00")
                + channel("HHN", "00", "2010-01-01T00:00:00", rate="50")
                + channel("LHZ", "", "2010-01-01T00:00:00", inner="", rate="1"),
            )
            + station("BBB", channel("HHZ", "10", "2012-06-01T00:00:00"), lat="40")
            + station("CCC")
            + station(
                "DDD", channel("HHZ", "", "2018-01-01T00:00:00"), start="2018-01-01"
            ),
        )
        + network("YY", station("AAA", channel("BHZ", "", "2001-01-01T00:00:00")))
        + network("ZZ")
    )


@functools.cache
def stationxml_files() -> tuple[str, ...]:
    """ObsPy's bundled files it detects as StationXML."""
    files = sorted(
        f
        for f in glob.glob(os.path.join(OBSPY, "**/tests/data/**/*"), recursive=True)
        if os.path.isfile(f)
    )
    out = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for f in files:
            try:
                if _is_stationxml(f):
                    out.append(f)
            except Exception:
                pass
    return tuple(out)


def corpus_ids() -> list[str]:
    return [os.path.relpath(f, OBSPY) for f in stationxml_files()]


def require_corpus() -> None:
    _require_data()


def message(e: BaseException) -> str:
    """An exception's text without object addresses and temporary names
    (addresses are upper case on Windows; ObsPy's temporary files live in
    the platform's temporary directory)."""
    text = re.sub(r"0x[0-9A-Fa-f]+", "0x", str(e))
    text = re.sub(r"\S*obspy-\w+\.tmp", "<obspy temporary file>", text)
    return re.sub(r"/tmp/\S+", "/tmp/...", text)


def outcome(f):
    """``f()`` or ``(type, message)`` of what it raised."""
    try:
        return f()
    except Exception as e:
        return type(e), message(e)


def read_both(*args, **kwargs):
    """``(obspy result or exception, obspy warnings, seis result or
    exception, seis warnings)`` for the same input."""
    out = []
    for reader in (obspy.read_inventory, seis.read_inventory):
        source = args[0] if args else None
        if isinstance(source, io.BytesIO):
            source = io.BytesIO(source.getvalue())
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                result = reader(source, *args[1:], **kwargs)
            except Exception as e:
                result = e
        out += [result, [(x.category, message(x.message)) for x in w]]
    return tuple(out)


def same_outcome(source, **kwargs) -> tuple:
    """Assert that seis reads ``source`` as ObsPy does (equal inventory,
    header, text and warnings, or the same exception); return both."""
    a, wa, b, wb = read_both(source, **kwargs)
    if isinstance(a, Exception):
        assert type(b) is type(a) and message(b) == message(a), (a, b)
        assert wa == wb
        return a, b
    assert isinstance(b, seis.Inventory), b
    assert wa == wb
    assert outcome(lambda: str(a)) == outcome(lambda: str(b))
    assert len(a) == len(b)
    assert a.get_contents() == b.get_contents()
    header = {k: v for k, v in a.__dict__.items() if k != "_networks"}
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        equal = a == b
        assert b.__dict__ == {**header, "_networks": b.networks}
    assert not w, [str(x.message) for x in w]
    if not equal:
        # Only with NaN values, where ObsPy's inventory is not equal to
        # another reading of the same file: compare what each writes.
        assert a != read_both(source, **kwargs)[0]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            assert outcome(lambda: written(a)) == outcome(lambda: written(b))
    return a, b


def written(inv) -> bytes:
    buf = io.BytesIO()
    inv.write(buf, format="STATIONXML")
    return buf.getvalue()


def same_columns(a: dict, b: dict) -> bool:
    """Whether two sets of response columns are equal, bit for bit."""
    if set(a) != set(b):
        return False
    for k in a:
        if k == "input_units":
            if list(a[k]) != list(b[k]):
                return False
        elif a[k].dtype != b[k].dtype or a[k].tobytes() != b[k].tobytes():
            return False
    return True


def compiled_like_obspy(obspy_inv, lazy_inv, selections=((None, None),)) -> int:
    """Assert that every response the reader compiles from the document
    equals the one compiled from ObsPy's objects (or both raise); return
    how many were compared."""
    import numpy as np

    from seis.inventory._compile import compile_responses

    src = lazy_inv.__dict__["_lazy"].source
    channels = [c for n in obspy_inv for s in n for c in s]
    assert len(channels) == len(src.compilable)
    compared = 0
    for i, cha in enumerate(channels):
        if not src.compilable[i]:
            continue
        for start, end in selections:
            try:
                want = compile_responses([cha.response], ["x"], start, end)
            except ValueError:
                want = None
            try:
                got = src.doc.response_columns(np.array([i]), start, end)
            except ValueError:
                got = None
            assert (want is None) == (got is None), (i, start, end)
            assert want is None or same_columns(want, got), (i, start, end)
            compared += 1
    return compared


def _files():
    """ObsPy's StationXML files, smaller than 3 MB, as parameters."""
    for path in sorted(Path(OBSPY).rglob("*.xml")):
        data = path.read_bytes()
        if b"FDSNStationXML" in data[:2000] and len(data) < 3_000_000:
            yield pytest.param(path, id=path.name)


FILES = list(_files())


def read(data, reader=obspy.read_inventory):
    """The inventory ``reader`` reads from StationXML, without warnings."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return reader(io.BytesIO(data), format="STATIONXML")


def infoset(node) -> tuple:
    """An element, comment or instruction without the white space between
    elements."""
    text = node.text if len(node) == 0 else (node.text or "").strip()
    return (
        node.tag,
        dict(node.attrib),
        text,
        (node.tail or "").strip(),
        [infoset(e) for e in node],
    )
