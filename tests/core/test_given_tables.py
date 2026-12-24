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

from seis import Inventory, core
from seis.associate import _picks as associate
from seis.associate.real import io as real
from seis.core._relative import check_differential_times
from seis.core.select import phase_picks
from seis.core.stations import channel_table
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
    message = rf'^{reader[1]}\.station: must be text, got 1001\.0 .*\{{"station": str\}}\)$'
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
