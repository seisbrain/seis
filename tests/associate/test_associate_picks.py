"""What Octo and REAL share: the picks and stations of an association
(`seis.associate._picks`)."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import pandas as pd
import pytest

import seis.associate.octo as octo
import seis.associate.real as real
from seis.associate import _picks
from seis.core import tables as T
from seis.core.stations import channel_table
from seis.core.velocity import layered_model
from seis.examples import make_synthetic
from seis.warnings import MissingStationWarning, StationPositionWarning


def pick_table(*rows) -> pd.DataFrame:
    """A pick table of (station, location, phase hint, time) rows, every
    row with the index 7."""
    station, location, hint, time = zip(*rows, strict=True)
    return pd.DataFrame(
        {
            "network": "XX",
            "station": station,
            "location": location,
            "channel": "HHZ",
            "phase_hint": hint,
            "time": pd.to_datetime(list(time), format="mixed"),
        },
        index=[7] * len(rows),
    )


def channels() -> pd.DataFrame:
    """A at two positions (it moved in 2020), B at location 00 and C
    without coordinates."""
    return channel_table(
        pd.DataFrame(
            {
                "network": "XX",
                "station": ["A", "A", "B", "C"],
                "location": ["", "", "00", ""],
                "channel": "HHZ",
                "latitude": [10.0, 11.0, 12.0, np.nan],
                "longitude": [20.0, 21.0, 22.0, 23.0],
                "elevation": [0.0, 100.0, 200.0, 300.0],
                "depth": 0.0,
                "start_date": pd.to_datetime([None, "2020-01-01", None, None]),
                "end_date": pd.to_datetime(["2020-01-01", None, None, None]),
            }
        )
    )


def test_prepare():
    """Picks that cannot be used, interleaved with those that can, keep
    their rows; a station is a network and station code, whatever its location
    codes, at the receiver of its first usable pick, at its time; the table
    given is kept."""
    picks = pick_table(
        ("B", "", "P", None),  # no time
        ("A", "", "PKP", "2021-01-01"),  # no first arrival
        ("B", "10", "Pg", "2021-01-01 23:59:59"),  # at the station's 00
        ("NOPE", "", "P", "2021-01-01 12:00:00"),
        ("C", "", "S", "2021-01-01 12:00:00"),  # no coordinates
        ("A", None, "Sn", "2021-01-02 00:00:01"),  # the second epoch
        ("B", "00", "S", "2021-01-02 00:00:02"),
        ("B", "20", "S", "2021-01-02 00:00:02"),  # a second sensor
    )
    given = picks.copy()
    with pytest.warns(MissingStationWarning, match="2 station.*XX.NOPE, XX.C") as w:
        got = _picks.prepare(picks, channels(), MissingStationWarning)
    assert len(w) == 1
    pd.testing.assert_frame_equal(picks, given)
    assert got.picks.index.tolist() == list(range(8))
    assert got.picks["location"].tolist() == ["", "", "10", "", "", "", "00", "20"]
    assert got.kind.tolist() == ["P", "", "P", "P", "S", "S", "S", "S"]
    assert got.usable.tolist() == [False, False] + 6 * [True]
    assert got.use.tolist() == [False, False, True, False, False, True, True, True]
    assert got.stations["key"].tolist() == ["XX.B", "XX.A"]
    assert got.stations["latitude"].tolist() == [12.0, 11.0]
    assert got.station.tolist() == [-1, -1, 0, -1, -1, 1, 0, 0]
    np.testing.assert_array_equal(got.latitude[got.use], [12.0, 11.0, 12.0, 12.0])
    times = got.picks["time"].to_numpy()
    for midnight, reference in (
        (False, "2021-01-01T23:59:59"),
        (True, "2021-01-01T00:00:00"),
    ):
        seconds, phase, start = _picks.relative_inputs(
            got.kind, times, got.use, midnight=midnight
        )
        assert start == np.datetime64(reference, "ns")
        first = 86399.0 if midnight else 0.0
        last = [first + 2, first + 3, first + 3]
        assert seconds.tolist() == [0, 0, first, 0, 0, *last]
        assert phase[got.use].tolist() == [0, 1, 1, 1]


def test_a_station_that_moved_between_its_picks():
    """One position per station: the first pick's, with a warning."""
    picks = pick_table(("A", "", "P", "2019-01-01"), ("A", "", "S", "2021-01-01"))
    with pytest.warns(StationPositionWarning, match="position per station"):
        got = _picks.prepare(picks, channels(), MissingStationWarning)
    assert got.stations["latitude"].tolist() == [10.0]
    assert got.station.tolist() == [0, 0]
    # the distances and azimuths of its arrivals are those of each epoch
    assert got.latitude.tolist() == [10.0, 11.0]


def test_sensors_at_different_positions():
    """A station whose sensors are apart is one station, at the place of its
    first location code, with a warning that says so."""
    table = channels()
    deep = table[table["station"] == "B"].assign(location="20", depth=100.0)
    table = pd.concat([deep, table], ignore_index=True)
    picks = pick_table(("B", "20", "P", "2021-01-01"), ("B", "00", "S", "2021-01-01"))
    match = r"^1 station.*XX\.B \(location '00'\)"
    with pytest.warns(StationPositionWarning, match=match):
        got = _picks.prepare(picks, table, MissingStationWarning)
    assert got.stations[["key", "depth"]].to_numpy().tolist() == [["XX.B", 0.0]]
    assert got.station.tolist() == [0, 0]


@pytest.fixture(scope="module")
def borehole():
    """Picks of an event at stations with a borehole sensor (location 10), and
    the stations."""
    model = layered_model([0.0], [6000.0], [3500.0])
    ds = make_synthetic(
        n_events=1,
        n_stations=12,
        model=model,
        station_radius=1000.0,
        event_radius=200.0,
        depth_range=(2500.0, 3500.0),
    )
    table = channel_table(ds.inventory)
    table = pd.concat([table, table.assign(location="10", depth=1500.0)])
    picks = ds.catalog.picks.drop(columns="event_id")
    late = picks["time"] + pd.Timedelta("20ms")
    deep = picks.assign(
        location="10", time=late, resource_id=picks["resource_id"] + "/10"
    )
    return picks, deep, table.reset_index(drop=True), model


#: The programs, and what each needs for the network of `borehole`.
SMALL = pytest.mark.parametrize(
    ("program", "options"),
    [(octo, {}), (real, {"search_radius": 1e3})],
    ids=["octo", "real"],
)


@SMALL
def test_the_order_of_sensors_apart_does_not_move_events(program, options, borehole):
    """Nor that of the picks, nor that of the stations."""
    picks, deep, table, _ = borehole
    v = (6000.0, 3500.0)
    both = pd.concat([picks, deep], ignore_index=True)
    alone = program.associate(picks, table, v, **options).origins
    alone = alone[["latitude", "depth"]]
    assert len(alone) == 1
    for p in (both, both.iloc[::-1]):
        for stations in (table, table.iloc[::-1]):
            with pytest.warns(StationPositionWarning, match="location ''"):
                got = program.associate(p, stations, v, **options)
            np.testing.assert_allclose(
                got.origins[["latitude", "depth"]], alone, rtol=1e-12
            )


@SMALL
def test_a_sensor_without_picks_does_not_place_the_station(program, options, borehole):
    """Picks of the borehole sensors alone are at these, with no warning."""
    _, deep, table, _ = borehole
    v = (6000.0, 3500.0)
    own = table[table["location"] == "10"]
    with warnings.catch_warnings():
        warnings.simplefilter("error", StationPositionWarning)
        want = program.associate(deep, own, v, **options).origins["depth"].tolist()
        for stations in (table, table.iloc[::-1]):
            got = program.associate(deep, stations, v, **options).origins["depth"]
            assert len(got) == 1 and got.tolist() == pytest.approx(want, rel=1e-12)


def test_station_tables_are_at_the_places_of_the_association(borehole):
    """Whatever the order of the stations, also for picks of one sensor only."""
    _, deep, table, model = borehole
    options = {"depth_range": (0.0, 30e3)}
    depths = []
    for stations in (table, table.iloc[::-1]):
        with pytest.warns(StationPositionWarning, match="12 station.*location ''"):
            tables = octo.station_tables(model, stations, max_distance=65e3, **options)
        with pytest.warns(StationPositionWarning):
            got = octo.associate(deep, stations, tables, **options)
        assert tables.n_padding == 1
        depths.append(got.origins["depth"].tolist())
    assert len(depths[0]) == 1 and depths[0] == depths[1]


PROGRAMS = {
    "octo": lambda picks, ds, **kw: octo.associate(picks, ds.inventory, ds.model, **kw),
    "real": lambda picks, ds, **kw: real.associate(
        picks, ds.inventory, (6000.0, 3500.0), **{"search_radius": 4e4, **kw}
    ),
}


@pytest.fixture(scope="module")
def two_sensors():
    """A dataset whose stations have a second sensor (location 20), picked 20 ms
    after the first."""
    model = layered_model([0.0], [6000.0], [3500.0])
    ds = make_synthetic(n_events=4, n_stations=16, model=model)
    picks = ds.catalog.picks.drop(columns="event_id")
    late = picks["time"] + pd.Timedelta("20ms")
    return ds, picks, picks.assign(location="20", time=late)


@pytest.mark.parametrize("program", PROGRAMS)
def test_two_sensors_count_as_one_station(program, two_sensors):
    """An event takes the earlier pick of two sensors and counts one station;
    the two do not make an event of too few sites."""
    ds, one, other = two_sensors
    associate = PROGRAMS[program]
    both = pd.concat([other, one], ignore_index=True)
    want, got = associate(one, ds), associate(both, ds)
    assert len(got.events) == 4
    assert (got.origins["associated_station_count"] == 16).all()
    assert not (got.picks["location"] == "20").any()
    columns = ["time", "latitude", "longitude", "depth"]
    pd.testing.assert_frame_equal(got.origins[columns], want.origins[columns])
    # P picks of five sites, ten sensors
    few = both[
        both["station"].isin(sorted(both["station"].unique())[:5])
        & (both["phase_hint"] == "P")
    ]
    minima = dict(min_s_picks=0, min_p_and_s_picks=0)
    assert not len(associate(few, ds, min_picks=6, min_p_picks=6, **minima).events)
    assert len(associate(few, ds, min_picks=5, min_p_picks=5, **minima).events)


def test_real_takes_the_likelier_of_two_sensors(two_sensors):
    ds, one, other = two_sensors
    both = pd.concat(
        [one.assign(probability=0.5), other.assign(probability=0.9)], ignore_index=True
    )
    got = PROGRAMS["real"](both, ds)
    assert len(got.events) == 4 and (got.picks["location"] == "20").all()


@pytest.mark.parametrize("late", [0.0, 0.02])
def test_real_takes_the_likeliest_of_three_sensors_in_any_order(two_sensors, late):
    """Also with an unlikely pick between the two others, in time or in the rows."""
    ds, one, _ = two_sensors
    sensors = [
        one.assign(
            location=code,
            probability=p,
            time=one["time"] + pd.Timedelta(seconds=late * k),
            resource_id=one["resource_id"] + code,
        )
        for k, (code, p) in enumerate([("00", 0.9), ("10", 0.1), ("20", 1.0)])
    ]
    for order in itertools.permutations(sensors):
        got = PROGRAMS["real"](pd.concat(order, ignore_index=True), ds)
        assert len(got.events) == 4 and (got.picks["location"] == "20").all()


def test_no_usable_picks():
    picks = pick_table(("A", "", "PKP", "2019-01-01"), ("B", "", "P", None))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = _picks.prepare(picks, channels(), MissingStationWarning)
    assert not len(got.stations) and (got.station == -1).all()
    for midnight in (False, True):
        seconds, phase, reference = _picks.relative_inputs(
            got.kind, got.picks["time"].to_numpy(), got.use, midnight=midnight
        )
        assert reference == np.datetime64(0, "ns")
        assert (seconds == 0).all() and phase.dtype == np.int64


def test_new_associations():
    """Origins and arrivals of two events; a pick of both is in both."""
    picks = pick_table(
        ("A", "", "PKP", "2021-01-01"),
        ("A", "", "P", "2021-01-01 00:00:10"),
        ("A", "", "S", "2021-01-01 00:00:20"),
        ("B", "00", "P", "2021-01-01 00:00:15"),
    )
    got = _picks.prepare(picks, channels(), MissingStationWarning)
    reference = np.datetime64("2021-01-01T00:00:00", "ns")
    origins, arrivals = _picks.new_associations(
        "octo",
        got,
        reference,
        time=np.array([1.5, 9.0]),
        latitude=np.array([11.0, 12.0]),
        longitude=np.array([20.0, 22.0]),
        depth=np.array([5000.0, 6000.0]),
        n_picks=np.array([3, 1]),
        event=np.array([0, 0, 0, 1]),
        pick=np.array([1, 2, 3, 3]),
        residual=np.array([0.1, 0.2, 0.3, 0.4]),
    )
    assert origins["associated_station_count"].tolist() == [2.0, 1.0]
    assert origins["used_phase_count"].tolist() == [3.0, 1.0]
    assert origins["time"][0] == pd.Timestamp("2021-01-01 00:00:01.5")
    assert arrivals["phase"].tolist() == ["P", "S", "P", "P"]
    # A is 1 degree of longitude east of the first event, B at the second
    assert arrivals["azimuth"][0] == pytest.approx(90.0, abs=0.2)
    assert arrivals["distance"][0] == pytest.approx(0.982, abs=2e-3)
    assert arrivals["distance"][3] == 0.0
    out = T.new_events("octo", origins, got.picks, **arrivals)
    assert len(out.events) == 2 and len(out.arrivals) == len(out.picks) == 4
