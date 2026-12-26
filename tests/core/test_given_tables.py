"""
Slips in the tables that a user gives. Each is an error or one warning, and the
right table beside it is read without a word.
"""

from __future__ import annotations

import io
import re
import warnings
from functools import partial

import numpy as np
import pandas as pd
import pytest
from shared import written

import seis
from seis import Inventory, catalog, core
from seis.associate import _picks as associate
from seis.associate.real import io as real
from seis.core._relative import catalog_differential_times, check_differential_times
from seis.core.earth import model_for
from seis.core.select import join_stations, missing_stations, phase_picks
from seis.core.stations import StationLookup, channel_table
from seis.core.times import to_datetime64
from seis.core.traveltime import first_arrival
from seis.locate import hypodd
from seis.locate._delays import check_delays
from seis.locate.growclust import _catalog as growclust
from seis.locate.nonlinloc.core import travel_time_grids
from seis.pick._catalog import pick_labels
from seis.source.hash._catalog import _sp_rows
from seis.source.isola._catalog import check_station_settings
from seis.surface._inversion import check_curves
from seis.synthetic.specfem2d.core import _stations
from seis.warnings import DataSkippedWarning, EventSkippedWarning, RiskySettingWarning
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
        f"stations.location: must be text, got {number} (text read as a number? "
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


def test_a_location_of_rows_to_be_placed():
    """Not that of the location "0", if there is one."""
    lookup = StationLookup(stations_file(["00", "0"], dtype={"location": str}))
    rows = stations_file([0])[["network", "station", "location", "channel"]]
    with pytest.raises(ValueError, match=r"^location: must be text, got 0 "):
        lookup.resolve(rows)
    assert silent(lookup.resolve, rows.assign(location="00")).tolist() == [0]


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
        "now",  # pandas reads the time of the call
        "today",
        "03/04/2020 12:30:00",
        "24.08.2009",
        "07-03-01",
        "1 March 2007",
        "12:30",  # today
        "2007-13-01",
        "2007-03-01 12:30 UTC+2",  # pandas adds the two hours
        "2007-03-21 12.30",  # ObsPy reads 2 March, 01:01:02.3
        "2007,5,6",  # ObsPy reads 1 June
        "2007-060T12:30",
        "2007 Mar 1",
    ],
)
def test_text_that_is_no_time(text):
    """Its date would be a guess, or it has a form of its own."""
    message = re.escape(f"cannot read {text!r} as a time: write it as 2007-03-01T12:30")
    for given in (text, [text], ["2007-03-01", None, text], [text, NOON]):
        with pytest.raises(ValueError, match=f"^{message}"):
            to_datetime64(given)


@pytest.mark.parametrize(
    "text",
    [
        "2007-03-01T12:30:00",
        "2007-03-01 12:30",
        "2007/3/1 12:30:00.000",
        "20070301T1230",
        "2007-03-01T14:30:00+02:00",
        " 2007-03-01T12:30:00Z ",
    ],
)
def test_text_with_the_year_first(text):
    for given in (text, [text], ["", text], ["2007-03-01", None, text], [text, NOON]):
        times = np.ravel(silent(to_datetime64, given))
        assert times[0 if given[-1] is NOON else -1] == NOON


def test_a_time_of_every_kind_of_table():
    """One reader serves them all."""
    day, right = "01.03.2007", "2007-03-01"
    event = pd.DataFrame({"event_id": ["a"], "latitude": 48.0, "longitude": 11.0})
    stations = stations_file(["00"], dtype={"location": str})
    patch = seis.Patch.from_timeseries(np.zeros(3), start=right, step=1.0)
    readers = {
        "events.time": lambda time: core.to_tables({"events": event.assign(time=time)}),
        "stations.time_min": lambda time: channel_table(stations.assign(time_min=time)),
        "epochs": lambda time: Inventory.from_table(stations).select(time=(time, None)),
        "samples": lambda time: patch.select(time=(time, None)),
    }
    for name, read in readers.items():
        message = f"cannot read '{day}' as a time: write it as 2007-03-01T12:30:00"
        with pytest.raises(ValueError, match=message) as error:
            read(day)
        assert "." not in name or str(error.value).startswith(f"{name}: ")
        silent(read, right)


# ------------------------------------------------------- tables of events

#: Four events in California, as a user has them.
EVENTS = pd.DataFrame(
    {
        "event_id": ["a", "b", "c", "d"],
        "time": pd.date_range("2024-01-01", periods=4, freq="h"),
        "latitude": [37.1, 37.2, 37.3, 37.4],
        "longitude": -119.5,
        "depth": [7850.0, 12300.0, 9000.0, 10000.0],
        "magnitude": [2.0, 1.1, 1.7, 2.4],
    }
)
PICKS = pd.DataFrame(
    {
        "event_id": ["a", "b", "c"],
        "station": "S",
        "phase_hint": "P",
        "time": EVENTS["time"][:3] + pd.Timedelta(seconds=5),
    }
)


def one_warning(category, message: str, call, *args, **kwargs):
    """What ``call`` returns, after this one warning."""
    with pytest.warns(category, match=f"^{re.escape(message)}$") as record:
        out = call(*args, **kwargs)
    assert len(record) == 1
    return out


STATIONS = pd.DataFrame(
    {
        "network": ["XX", "XX"],
        "station": "S",
        "latitude": 37.0,
        "longitude": -119.0,
        "elevation": 0.0,
        "time_min": ["2020-01-01", "2022-01-01"],
        "time_max": ["2022-01-01", ""],
    }
)


PAIRS = pd.DataFrame(
    {"event_id_1": ["a"], "event_id_2": "b", "network": "XX", "station": "S"}
).assign(phase="P", dt=0.1, cc=0.9)

CURVES = pd.DataFrame(
    {"wave": ["love"], "velocity_type": "phase", "period": 5.0, "velocity": 3e3}
).assign(uncertainty=10.0, mode=1)


@pytest.mark.parametrize(
    "what, read, table, others",
    [
        ("events", core.to_tables, EVENTS, "event_id=id latitude=lat magnitude=mag"),
        ("events", core.to_tables, EVENTS, "event_id=#EventID time=Time"),
        ("picks", core.to_tables, PICKS, "phase_hint=phase"),
        ("picks", core.to_tables, PICKS, "station=sta"),
        ("picks", phase_picks, PICKS, "phase_hint=phase"),
        ("stations", core.channel_table, STATIONS, "time_min=start_date"),
        (
            "stations",
            core.channel_table,
            STATIONS,
            "time_min=StartTime time_max=EndTime",
        ),
        (
            "stations",
            seis.Inventory.from_table,
            STATIONS,
            "latitude=lat time_max=endtime",
        ),
        (
            "rows",
            lambda rows: join_stations(rows, STATIONS),
            ROWS,
            "station=sta time=Time",
        ),
        (
            "picks",
            lambda picks: real.write_picks(picks, "picks", date="2024-01-01"),
            ROWS.assign(probability=0.9, amplitude=1.0),
            "probability=Probability amplitude=Amplitude",
        ),
        (
            "events",
            lambda events: hypodd.io.write_events(events, io.BytesIO()),
            EVENTS.rename(columns={"event_id": "id"}),
            "magnitude=mag",
        ),
        ("curves", check_curves, CURVES, "mode=Mode"),
        (
            "differential times",
            lambda table: growclust.inputs(core.to_tables(EVENTS), STATIONS, table, 1),
            PAIRS,
            "cc=CC",
        ),
    ],
)
def test_columns_with_other_names(what, read, table, others):
    """An error that has them and the right names, never a result without them."""
    names = dict(pair.split("=") for pair in others.split())
    said = f"{what}: there is no column {', '.join(names)}; is it "
    said += ", ".join(f"`{other}`" for other in names.values()) + "?"
    with pytest.raises(ValueError, match=f"^{re.escape(said)}$"):
        read(table.rename(columns=names))


def test_the_time_of_a_pick_is_not_that_of_the_origin():
    """A table can have both."""
    rows = ROWS.drop(columns="time").assign(origin_time=ROWS["time"])
    assert silent(join_stations, rows, STATIONS)["latitude"].tolist() == []
    with pytest.raises(ValueError, match=r"there is no column time; the columns are"):
        core.to_tables(rows.assign(event_id="a"))


def test_a_table_of_seis_or_of_hypodd(tmp_path):
    """One with the ids or the codes of both would lose one of them."""
    path = tmp_path / "stations.csv"
    ids, codes = pd.DataFrame({"id": [1, 2]}), STATIONS.assign(code="001")
    both = ids.assign(event_id=[3, 4])
    codes.to_csv(path, index=False)
    ct = partial(hypodd.io.read_dt_ct, text="# 1 2\n001 1.1 1.0 1.0 P\n")
    cc = partial(hypodd.io.read_dt_cc, text="# 1 2 0.0\n001 0.1 1.0 P\n")
    events = "events: must have the column id or event_id, not both"
    stations = "stations: must have the column code or station, not both"
    for message, call in (
        (events, lambda: written(hypodd.io.write_events, EVENTS.assign(id=range(4)))),
        (events, lambda: ct(events=both, stations=STATIONS)),
        (events, lambda: cc(events=both, stations=STATIONS)),
        (stations, lambda: cc(events=ids, stations=codes)),
        (stations, lambda: cc(events=ids, stations=path)),
        ("events: there is no column id; .*", lambda: ct(events=EVENTS, stations=path)),
    ):
        with pytest.raises(ValueError, match=f"^{message}$"):
            call()
    # (a file of HypoDD's own table is this table)
    own = codes[["code", "latitude", "longitude", "elevation"]][:1]
    own.to_csv(path, index=False)
    text = written(hypodd.io.write_stations, path)
    assert text == written(hypodd.io.write_stations, own)
    assert text.split()[:2] == ["001", "37.000000"]
    # (HypoDD's times are seconds)
    events = EVENTS.drop(columns="event_id").assign(id=range(4))
    with pytest.raises(ValueError, match=r"^time: must be numbers, got datetime64"):
        hypodd.io.write_events(events, io.BytesIO())


def test_a_table_of_picks_without_station():
    """The error names it, as no other table has a column `phase_hint`."""
    picks = pd.concat([PICKS, PICKS])
    other = picks.drop(columns="station")
    message = f"picks: there is no column station; the columns are {[*other]}"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        core.to_tables(other)
    with pytest.raises(ValueError, match=r"no column phase_hint; is it `phase`\?$"):
        core.to_tables(other.rename(columns={"phase_hint": "phase"}))
    # All columns with another name are named at once.
    names = {"event_id": "id", "phase_hint": "phase", "time": "Time"}
    with pytest.raises(ValueError, match=r"is it `id`, `phase`, `Time`\?$"):
        core.to_tables(picks.rename(columns=names))


def test_stations_whose_codes_are_integers():
    assert missing_stations(ROWS, ROWS) == []
    assert missing_stations(ROWS, ROWS[:1]) == ["XX.1002"]


def test_columns_that_no_table_has():
    left_out = "are not columns of this table and are left out"
    message = f"events: columns ['remarks'] {left_out}"
    slip = {"events": EVENTS.assign(remarks="")}
    for given in (slip, slip["events"]):
        tables = one_warning(DataSkippedWarning, message, core.to_tables, given)
        assert len(tables.origins) == len(tables.magnitudes) == 4
    slip["picks"] = PICKS.assign(quality=1)
    message = f"{message}; picks: columns ['quality'] {left_out}"
    one_warning(DataSkippedWarning, message, core.EventTables, **slip)

    tables = silent(core.to_tables, {"events": EVENTS, "picks": PICKS})
    # Tables that seis made, whatever a program or a user adds to them.
    more = {name: df.assign(mine=1) for name, df in tables.as_dict().items()}
    silent(core.to_tables, more)
    silent(tables.replace, **more)
    silent(core.to_tables, {"picks": more["picks"].drop(columns="event_id")[:0]})
    # Of a table by itself the user is told, as the others may have what is left out.
    message = f"picks: columns ['mine'] {left_out}"
    for picks in (more["picks"], PICKS.assign(mine=1)):
        for read in (True, False):
            one_warning(
                DataSkippedWarning, message, core.to_tables, picks, read_picks=read
            )
    silent(core.to_tables, more["picks"][:0])


#: The functions that read event ids, by the table and the name that the column has
#: in their messages.
ID_READERS = {
    ("events", "events.event_id"): lambda ids: core.to_tables(
        {"events": EVENTS[:3].assign(event_id=ids)}
    ),
    ("picks", "picks.event_id"): lambda ids: core.to_tables(
        {"picks": PICKS.assign(event_id=ids)}
    ),
    ("phase picks", "picks.event_id"): lambda ids: phase_picks(
        PICKS.assign(event_id=ids)
    ),
    ("pairs", "differential times.event_id_2"): lambda ids: check_differential_times(
        PICKS.assign(network="XX", event_id_1="a", event_id_2=ids, phase="P", dt=0.1)
    ),
    ("S/P ratios", "sp_ratios.event_id"): lambda ids: _sp_rows(
        _NUMBERED, PICKS.assign(network="XX", event_id=ids, sp_ratio=2.0), _NUMBERED
    ),
    ("planes", "planes.event_id"): lambda ids: catalog.compare_planes(
        pd.DataFrame({"event_id": ids, "strike": 30.0, "dip": 60.0}),
        {
            "focal_mechanisms": _NUMBERED[["event_id"]].assign(
                strike_1=30.0, dip_1=60.0, rake_1=90.0
            )
        },
    ),
}

_NUMBERED = pd.DataFrame({"event_id": ["1", "2", "3"], "source_id": ""})


@pytest.mark.parametrize("reader", ID_READERS, ids=lambda reader: reader[0])
def test_an_event_id_read_as_a_float(reader):
    """pandas makes 1.0 of an event 1 in a column with a gap."""
    read, name = ID_READERS[reader], reader[1]
    column = name.rpartition(".")[2]
    message = rf'^{re.escape(name)}: must be text, got 1\.0 .*\{{"{column}": str\}}\)$'
    for ids in ([1.0, np.nan, 3.0], [1.0, 2.0, 3.0]):  # (the gap taken out)
        with pytest.raises(ValueError, match=message):
            read(ids)
    for ids in ([1, 2, 3], ["1", "2", "3"]):
        silent(read, ids)


def test_a_differential_time_without_an_event():
    message = r"^differential times\.event_id_2\[1\]: must name an event, got nan$"
    with pytest.raises(ValueError, match=message):
        ID_READERS["pairs", "differential times.event_id_2"](["1", np.nan, "3"])


def test_ids_of_picks_to_associate():
    """An associator makes events of its own, of picks that keep their ids."""
    ids = [1.0, np.nan]
    picks = silent(associate.prepare, ROWS.assign(event_id=ids), ROWS).picks
    assert "event_id" not in picks
    with pytest.raises(
        ValueError, match=r"^picks\.resource_id: must be text, got 1\.0"
    ):
        associate.prepare(ROWS.assign(resource_id=ids), ROWS)


@pytest.mark.parametrize(
    ("events", "left_out", "lacks"),
    [
        (EVENTS.drop(columns="time"), "abcd", "without an origin time"),
        (
            EVENTS.assign(latitude=[37.1, *[np.nan] * 3]),
            "bcd",
            "without an origin latitude",
        ),
        (
            EVENTS.drop(columns=["latitude", "longitude"]),
            "abcd",
            "missing one or more of origin latitude, longitude",
        ),
        (  # (b has no latitude, c and d no time)
            EVENTS.assign(
                latitude=[37.1, np.nan, 37.1, 37.1],
                time=EVENTS["time"].where(EVENTS.index < 2),
            ),
            "bcd",
            "missing one or more of origin time, latitude",
        ),
        (None, "abc", "missing one or more of origin time, latitude, longitude, depth"),
    ],
)
def test_events_that_leave_no_pair(events, left_out, lacks):
    """There are no differential times, and the warning says why."""
    pairs = partial(catalog_differential_times, max_separation=50e3)
    assert len(silent(pairs, {"events": EVENTS, "picks": PICKS})) == 3
    message = (
        f"{len(left_out)} event(s) {lacks} left out of the pairs: {', '.join(left_out)}"
    )
    given = {"events": events, "picks": PICKS}
    assert not len(one_warning(EventSkippedWarning, message, pairs, given))


def test_columns_that_programs_add():
    """The tables by event of the programs, joined to a user's events."""
    rng, n = np.random.default_rng(1), 40
    events = pd.DataFrame(
        {
            "event_id": [f"smi:local/{k}" for k in range(n)],
            "time": pd.date_range("2024-01-01", periods=n, freq="D"),
            "latitude": rng.normal(37.0, 0.01, n),
            "longitude": rng.normal(-119.5, 0.01, n),
            "depth": rng.normal(8000.0, 500.0, n),
            "magnitude": rng.exponential(0.4, n) + 1.0,
        }
    )
    given = {"events": events}
    errors = {"horizontal_uncertainty": 100.0, "depth_uncertainty": 100.0}
    planes = {"max_separation": 5000.0, "n_trials": 5, **errors}
    region = [(36.5, -120.0), (36.5, -119.0), (37.5, -119.0), (37.5, -120.0)]
    parameters = {
        **{"background_rate": 1.0, "k": 0.1, "alpha": 1.5, "c": 600.0, "p": 1.1},
        **{"tau": 1e8, "d": 1e6, "gamma": 1.2, "q": 1.7, "b_value": 1.0},
        "reference_magnitude": 1.0,
    }
    with warnings.catch_warnings():  # (of what so few events can tell)
        warnings.simplefilter("ignore")
        joined = [
            catalog.decluster(given),
            catalog.event_planes(given, **planes),
            catalog.fault_planes(given, **planes)[1],
            catalog.fit_etas(given, 1.0, region)[1],
        ]
    for rows in joined:
        assert len(rows) and len(rows.columns) > 2
        silent(core.to_tables, {"events": events.merge(rows, on="event_id")})
    days = "2024-01-01", "2024-02-01"
    _, parents = catalog.simulate_etas(parameters, region, *days, seed=1)
    silent(core.to_tables, {"events": parents})


def test_an_events_table_without_all_events():
    """It would keep the others, whose origins and picks are there."""
    tables = core.to_tables({"events": EVENTS, "picks": PICKS})
    message = (
        "events: must hold the 4 events of the other tables, got 2 of them "
        "(tables.select(event_ids) gives the tables of some events)"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        tables.replace(events=tables.events[:2])
    two = silent(tables.select, ["a", "b"])
    assert len(two.origins) == len(two.picks) == 2
    turned = silent(tables.replace, events=tables.events[::-1])
    assert turned.events["event_id"].tolist() == ["d", "c", "b", "a"]
    # Given with it, the other tables add the events that it lacks.
    first = {name: df[:2] for name, df in tables.as_dict().items()}
    first["events"] = first["events"][:1]
    assert silent(tables.replace, **first).events["event_id"].tolist() == ["a", "b"]


@pytest.mark.parametrize("name", ["events", "origins", "stations"])
def test_a_latitude_beyond_a_pole(name):
    read = channel_table
    right = EVENTS.assign(network="XX", station=EVENTS["event_id"], elevation=0.0)
    if name != "stations":
        right = EVENTS
        read = lambda rows: core.to_tables({name: rows.drop(columns="magnitude")})  # noqa: E731
    turned = {"latitude": "longitude", "longitude": "latitude"}
    message = (
        f"{name}.latitude: must be within -90 and 90, got -119.5 "
        f"({'XX.a' if name == 'stations' else 'a'}): exchanged with the longitude?"
    )
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        read(right.rename(columns=turned))
    silent(read, right)
    silent(read, right.assign(latitude=[90.0, -90.0, 0.0, np.nan]))
    if name == "stations":  # as text and numbers of the right types already
        turned = read(right).rename(columns=turned)[channel_table(right).columns]
        with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
            read(turned)


def test_events_without_coordinates():
    """Their times are not lost."""
    plain = EVENTS[["event_id", "time", "magnitude"]]
    origins = silent(core.to_tables, {"events": plain}).origins
    assert origins["time"].tolist() == EVENTS["time"].tolist()
    assert origins[["latitude", "longitude", "depth"]].isna().all(axis=None)
    fits = [silent(catalog.b_positive, {"events": df}) for df in (plain, EVENTS)]
    pd.testing.assert_series_equal(*map(pd.Series, fits))
    # An event without a time or place has no origin, but its magnitude.
    plain = plain.assign(time=[pd.NaT, *plain["time"][1:]])
    tables = silent(core.to_tables, {"events": plain})
    assert tables.origins["event_id"].tolist() == ["b", "c", "d"]
    assert len(silent(core.to_catalog, tables).events) == 4
    # (a depth alone is a place)
    depths = core.to_tables(EVENTS[["depth"]]).origins["depth"]
    assert depths.tolist() == EVENTS["depth"].tolist()


def test_event_depths_in_km():
    km = EVENTS.assign(depth=EVENTS["depth"] / 1000)
    message = "events.depth: must be in m, the deepest is 12.3 (km?)"
    tables = one_warning(RiskySettingWarning, message, core.to_tables, {"events": km})
    given = {"events": EVENTS[["event_id"]], "origins": km.drop(columns="magnitude")}
    message = message.replace("events", "origins")
    one_warning(RiskySettingWarning, message, core.to_tables, given)
    # A fixed depth, one known depth, a mine with a deeper event, seis's own table.
    for depth in (10.0, [np.nan, 12.3, np.nan, np.nan], [-20.0, 5.0, 150.0, 0.0]):
        silent(core.to_tables, {"events": EVENTS.assign(depth=depth)})
    silent(core.to_tables, {"origins": tables.origins})


#: What reads a table of layers.
MODEL_READERS = {
    "most programs": lambda model: model_for("HypoDD", model),
    "NonLinLoc's grids": lambda model: travel_time_grids(
        channel_table(stations_file(["00"], dtype=str)),
        model,
        margin=3000.0,
        depth_max=3000.0,
        angles=False,
    ),
    "a ray": lambda model: first_arrival(model, 10.0, 5.0, "P"),
}


@pytest.mark.parametrize("reader", MODEL_READERS)
def test_layers_in_km(reader):
    read = MODEL_READERS[reader]
    vp = np.array([5000.0, 6000.0, 8000.0])
    table = seis.LayeredModel(depth_min=[0, 4, 15], vp=vp, vs=vp / 1.75).to_frame()
    say = "velocity_model.depth_min: must be in m, the deepest is 15 (km?)"
    one_warning(RiskySettingWarning, say, read, table)
    silent(read, table.assign(depth_min=table["depth_min"] * 1000))
    silent(read, table[:1])
    # Soil is ordinary there.
    layers = table.assign(density=2700.0, qp=300.0, qs=150.0)
    silent(partial(model_for, "QSEIS"), layers)
