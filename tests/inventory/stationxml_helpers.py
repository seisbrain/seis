"""Shared data for the StationXML tests: ObsPy's bundled StationXML files,
small documents to edit, and comparisons with ``obspy.read_inventory``."""

from __future__ import annotations

import io
import math
import warnings
from pathlib import Path

import obspy
import pandas as pd
import pytest
from inventory_helpers import OBSPY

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


def table(inv) -> pd.DataFrame:
    """The channels of an ObsPy inventory as `seis.Inventory.channels` has
    them, for times within the range of datetime64[ns]."""
    rows = [(net, sta, cha) for net in inv for sta in net for cha in sta]

    def date(time) -> pd.Timestamp:
        inside = time is not None and 1678 < time.year < 2262
        return pd.Timestamp(time._ns) if inside else pd.NaT

    def numbers(*names: str) -> list[float]:
        values = [getattr(cha, name) for name in names for *_, cha in rows]
        return [math.nan if v is None else float(v) for v in values]

    columns: dict = {
        "network": pd.Series([n.code for n, _, _ in rows], dtype="str"),
        "station": pd.Series([s.code for _, s, _ in rows], dtype="str"),
        "location": pd.Series([c.location_code for *_, c in rows], dtype="str"),
        "channel": pd.Series([c.code for *_, c in rows], dtype="str"),
    }
    for name in ("latitude", "longitude", "elevation", "depth", "azimuth", "dip"):
        columns[name] = numbers(name)
    columns["sampling_rate"] = numbers("sample_rate")
    for name, of in (("time_min", "start_date"), ("time_max", "end_date")):
        times = [date(getattr(cha, of)) for *_, cha in rows]
        columns[name] = pd.Series(times, dtype="datetime64[ns]")
    has = [has_response(cha.response) for *_, cha in rows]
    columns["has_response"] = pd.Series(has, dtype=bool)
    return pd.DataFrame(columns)


def has_response(response) -> bool:
    """Whether there is anything in an ObsPy response."""
    return response is not None and bool(
        response.response_stages
        or response.instrument_polynomial
        or response.instrument_sensitivity
    )


def assert_same_channels(inv: seis.Inventory, want) -> None:
    """The channel tables of seis's inventory and of ObsPy's are equal."""
    got, want = inv.channels, table(want)
    assert set(got) == set(want)
    pd.testing.assert_frame_equal(got[list(want)], want)


def written(inv: seis.Inventory) -> bytes:
    """The file of an inventory."""
    buf = io.BytesIO()
    inv.write(buf)
    return buf.getvalue()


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
        return reader(io.BytesIO(data), "STATIONXML")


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
