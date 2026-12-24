"""
Slips in the tables that a user gives. Each is an error or one warning, and the
right table beside it is read without a word.
"""

from __future__ import annotations

import io
import re
import warnings

import numpy as np
import pandas as pd
import pytest

import seis
from seis import Inventory, core
from seis.associate import _picks as associate
from seis.associate.real import io as real
from seis.core._relative import check_differential_times
from seis.core.select import phase_picks
from seis.core.stations import channel_table
from seis.core.times import to_datetime64
from seis.locate._delays import check_delays
from seis.pick._catalog import pick_labels
from seis.simulate.specfem2d.core import _stations
from seis.source.hash._catalog import _sp_rows
from seis.source.isola._catalog import check_station_settings
from seis.waveform._window import _pick_table


def silent(call, *args, **kwargs):
    """What ``call`` returns, any warning an error."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call(*args, **kwargs)


# ----------------------------------------------------- codes read as numbers


def stations_file(locations, **options) -> pd.DataFrame:
    """Stations 1001, 1002, ... with these location codes, as pandas reads them
    from a CSV file."""
    lines = ["network,station,location,channel,latitude,longitude,elevation"]
    lines += [
        f"XX,{1001 + k},{code},HHZ,48.{k},11.0,500" for k, code in enumerate(locations)
    ]
    return pd.read_csv(io.StringIO("\n".join(lines)), **options)


@pytest.mark.parametrize("read", [channel_table, Inventory.from_table])
@pytest.mark.parametrize(("codes", "number"), [(["00", ""], "0.0"), (["00", "10"], 0)])
def test_a_location_read_as_a_number(codes, number, read):
    """pandas makes 0 of a location 00, and 0.0 beside an empty one."""
    message = (
        f"stations.location: must be text, got {number} (a code read as a number? "
        'read the file with dtype={"location": str})'
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        read(stations_file(codes))
    # A station's number is its code, and a column without a code is empty.
    right = silent(channel_table, stations_file(codes, dtype={"location": str}))
    assert right["location"].tolist() == codes
    assert right["station"].tolist() == ["1001", "1002"]
    empty = silent(channel_table, stations_file(["", ""]))
    assert empty["location"].tolist() == ["", ""]


#: Two rows for each table with codes: picks, times, delays, receivers, ...
ROWS = pd.DataFrame(
    {
        "network": "XX",
        "station": [1001, 1002],
        "location": "00",
        "channel": "HHZ",
        "phase_hint": "P",
        "time": pd.to_datetime(["2024-01-01T00:00:01", "2024-01-01T00:00:02"]),
        "latitude": [48.0, 48.1],
        "longitude": 11.0,
        "elevation": 500.0,
    }
)

_EVENTS = pd.DataFrame({"event_id": ["e"], "source_id": [""]})

#: The functions that read such a table, by the table and the name it has in
#: their messages.
READERS = {
    ("event tables", "picks"): lambda rows: core.to_tables(
        {"picks": rows.assign(event_id="e")[["event_id", *ROWS.columns[:6]]]}
    ),
    ("picks to associate", "picks"): lambda rows: associate.prepare(rows, ROWS),
    ("phase picks", "picks"): phase_picks,
    ("picks to measure", "picks"): pick_labels,
    ("picks of windows", "picks"): lambda rows: _pick_table(rows, "P"),
    ("REAL's picks", "picks"): lambda rows: real.write_picks(
        rows, "picks", date="2024-01-01"
    ),
    ("REAL's stations", "stations"): lambda rows: real.write_stations(
        rows, io.BytesIO()
    ),
    ("stations of REAL's picks", "stations"): lambda rows: real.read_picks(
        "picks", rows, date="2024-01-01"
    ),
    ("differential times", "differential times"): lambda rows: check_differential_times(
        rows.assign(event_id_1="a", event_id_2="b", phase="P", dt=0.1)
    ),
    ("delays", "delays"): lambda rows: check_delays(rows.assign(delay=0.1)),
    ("ISOLA", "station_settings"): lambda rows: check_station_settings(
        rows[["network", "station"]]
    ),
    ("S/P ratios", "sp_ratios"): lambda rows: _sp_rows(
        _EVENTS, rows.assign(event_id="e", sp_ratio=2.0), _EVENTS
    ),
    ("receivers", "receivers"): lambda rows: _stations(
        rows.assign(x=[0.0, 1.0], depth=0.0), {"Z": (0, 0, 1)}, "XX"
    ),
}


@pytest.mark.parametrize("reader", READERS, ids=lambda reader: reader[0])
def test_a_station_read_as_a_float(reader, tmp_path, monkeypatch):
    """A station 1001 beside one without a code."""
    monkeypatch.chdir(tmp_path)
    read = READERS[reader]
    message = (
        rf'^{reader[1]}\.station: must be text, got 1001\.0 .*\{{"station": str\}}\)$'
    )
    with pytest.raises(ValueError, match=message):
        read(ROWS.assign(station=[1001.0, np.nan]))
    silent(read, ROWS)


def test_codes_of_mixed_types():
    """A number among texts, as pandas reads a long file in parts."""
    table = stations_file(["00", "10"], dtype={"location": str})
    for location in ([0, "10"], ["00", 10.0], ["00", np.float32(10)]):
        mixed = table.assign(location=pd.Series(location, dtype=object))
        with pytest.raises(ValueError, match=r"^stations\.location: must be text"):
            channel_table(mixed)
    mixed = table.assign(station=pd.Series([1001, "A"], dtype=object))
    assert silent(channel_table, mixed)["station"].tolist() == ["1001", "A"]


# --------------------------------------------------------------- times as text

NOON = np.datetime64("2007-03-01T12:30:00", "ns")


@pytest.mark.parametrize(
    "text",
    [
        "01.03.2007",  # pandas reads 3 January
        "03/04/2020 12:30:00",
        "24.08.2009",
        "07-03-01",
        "1 March 2007",
        "12:30",  # today
        "now",
        "today",
        "2007-13-01",
        "2007-03-01 12:30 UTC+2",  # pandas adds the two hours
        "2007-03-21 12.30",  # ObsPy reads 2 March, 01:01:02.3
        "2007-03-21T12.30",  # ObsPy reads 12:00:00.3
        "2007 060.5",
        "2007-03 12:30",  # no day
    ],
)
def test_text_that_is_no_time(text):
    """Its date would be a guess."""
    message = re.escape(f"cannot read {text!r} as a time: write the year first, as ")
    for given in (text, [text], ["2007-03-01", None, text], [text, NOON]):
        with pytest.raises(ValueError, match=rf"^{message}2007-03-01T12:30:00 \("):
            to_datetime64(given)


@pytest.mark.parametrize(
    "text",
    [
        "2007-03-01T12:30:00",
        "2007-03-01 12:30",
        "20070301T1230",
        "2007/03/01 12:30:00",
        "2007-03-01T14:30:00+02:00",
        "2007-060T12:30",
        "2007,3,1,12,30",
        "2007 060 12:30",  # ObsPy reads 12:03
        "2007-3-1 12-30-00",
        "2007-03-01\t12:30",
        "2007.03.01, 12:30",
        "2007/03/01-12:30:00 UTC",
        "2007 Mar 1 12:30",
        "2007-March-01 12:30",
        "2007-03-01 12:30:00 UTC",
        "2007-03-01 12:30 PM",
        " 2007-03-01T12:30:00Z ",
    ],
)
def test_text_with_the_year_first(text):
    for given in (text, [text], ["2007-03-01", None, text], [text, NOON]):
        times = np.ravel(silent(to_datetime64, given))
        assert times[0 if len(times) == 2 else -1] == NOON


def test_minutes_after_a_hyphen():
    """A time zone to pandas."""
    assert to_datetime64("2007-03-01-12-05") == np.datetime64("2007-03-01T12:05")


def test_a_time_of_every_kind_of_table():
    """One reader serves them all."""
    day, right = "01.03.2007", "2007-03-01"
    event = pd.DataFrame({"event_id": ["a"], "latitude": 48.0, "longitude": 11.0})
    stations = stations_file(["00"], dtype={"location": str})
    patch = seis.Patch.from_timeseries(np.zeros(3), start=right, step=1.0)
    readers = {
        "events.time": lambda time: core.to_tables({"events": event.assign(time=time)}),
        "stations.start_date": lambda time: channel_table(
            stations.assign(start_date=time)
        ),
        "starttime": lambda time: Inventory.from_table(stations).select(starttime=time),
        "time": lambda time: patch.select(time=(time, None)),
    }
    for name, read in readers.items():
        message = f"cannot read '{day}' as a time: write the year first"
        with pytest.raises(ValueError, match=message) as error:
            read(day)
        assert "." not in name or str(error.value).startswith(f"{name}: ")
        silent(read, right)
