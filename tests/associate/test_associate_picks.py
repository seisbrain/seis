"""What Octo and REAL share: the picks and stations of an association
(`seis.associate._picks`)."""

from __future__ import annotations

import itertools

import numpy as np
import pandas as pd
import pytest

import seis.associate.octo as octo
import seis.associate.real as real
from seis import LayeredModel
from seis.associate import _picks
from seis.core import tables as T
from seis.core.stations import channel_table
from seis.examples import make_synthetic
from seis.warnings import AdjustedWarning, MissingStationWarning, PickSkippedWarning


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
                "time_min": pd.to_datetime([None, "2020-01-01", None, None]),
                "time_max": pd.to_datetime(["2020-01-01", None, None, None]),
            }
        )
    )


def test_prepare():
    """Picks that cannot be used, interleaved with those that can, keep
    their rows; a station is a network and station code, whatever its location
    codes, at the receiver of its first listed channel; the table given is
    kept."""
    picks = pick_table(
        ("B", "", "P", None),  # no time
        ("A", "", "PKP", "2021-01-01"),  # no first arrival
        ("B", "10", "Pg", "2021-01-01 23:59:59"),  # at the station's 00
        ("NOPE", "", "P", "2021-01-01 12:00:00"),
        ("C", "", "S", "2021-01-01 12:00:00"),  # no coordinates
        ("A", None, "Sn", "2021-01-02 00:00:01"),
        ("B", "00", "S", "2021-01-02 00:00:02"),
        ("B", "20", "S", "2021-01-02 00:00:02"),  # a second sensor
    )
    given = picks.copy()
    stations = channels().drop_duplicates(["station", "location"])
    with (
        pytest.warns(MissingStationWarning, match="2 station.*XX.NOPE, XX.C"),
        pytest.warns(PickSkippedWarning, match=r"^2 pick.*not P or S.*: P, PKP$") as w,
    ):
        got = _picks.prepare(picks, stations)
    assert len(w) == 2
    pd.testing.assert_frame_equal(picks, given)
    assert got.picks.index.tolist() == list(range(8))
    assert got.picks["location"].tolist() == ["", "", "10", "", "", "", "00", "20"]
    assert got.kind.tolist() == ["P", "", "P", "P", "S", "S", "S", "S"]
    assert got.use.tolist() == [False, False, True, False, False, True, True, True]
    assert got.stations["key"].tolist() == ["XX.A", "XX.B"]
    assert got.stations["latitude"].tolist() == [10.0, 12.0]
    assert got.station.tolist() == [-1, -1, 1, -1, -1, 0, 1, 1]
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


def test_a_station_with_several_positions():
    """It has one, that of its first listed channel, whichever has the picks."""
    table = channels()
    deep = table[table["station"] == "B"].assign(location="20", depth=100.0)
    picks = pick_table(("B", "20", "P", "2021-01-01"), ("B", "00", "S", "2021-01-01"))
    for order, depth in (([deep, table], 100.0), ([table, deep], 0.0)):
        stations = pd.concat(order, ignore_index=True)
        with pytest.warns(AdjustedWarning, match=r"^1 station.*: XX\.B$"):
            got = _picks.prepare(picks, stations)
        assert got.stations[["key", "depth"]].to_numpy().tolist() == [["XX.B", depth]]
        assert got.station.tolist() == [0, 0]


@pytest.fixture(scope="module")
def borehole():
    """Picks of an event at stations with a borehole sensor (location 10), and
    the stations."""
    model = LayeredModel(depth_min=[0.0], vp=[6000.0], vs=[3500.0])
    ds = make_synthetic(
        n_events=1,
        n_stations=12,
        velocity_model=model,
        station_radius=1000.0,
        event_radius=200.0,
        depth_min=2500.0,
        depth_max=3500.0,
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
def test_events_do_not_depend_on_which_sensor_has_picks(program, options, borehole):
    """Nor on the order of the picks."""
    picks, deep, table, _ = borehole
    v = (6000.0, 3500.0)
    both = pd.concat([picks, deep], ignore_index=True)
    first = table[table["location"] == ""]
    alone = program.associate(picks, first, v, **options).origins
    assert len(alone) == 1
    for p in (picks, both, both.iloc[::-1]):
        with pytest.warns(AdjustedWarning, match="12 station.*first listed"):
            got = program.associate(p, table, v, **options).origins
        want = alone[["latitude", "depth"]]
        np.testing.assert_allclose(got[["latitude", "depth"]], want, rtol=1e-12)


def test_station_tables_are_at_the_places_of_the_association(borehole):
    """Also for picks of one sensor only."""
    _, deep, table, model = borehole
    with pytest.warns(AdjustedWarning, match="12 station"):
        tables = octo.station_tables(model, table, depth_min=0.0, depth_max=30e3)
    with pytest.warns(AdjustedWarning):
        got = octo.associate(deep, table, tables, depth_max=30e3)
    assert tables.n_padding == 1
    assert len(got.origins) == 1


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
    model = LayeredModel(depth_min=[0.0], vp=[6000.0], vs=[3500.0])
    ds = make_synthetic(n_events=4, n_stations=16, velocity_model=model)
    picks = ds.catalog.picks.drop(columns="event_id")
    late = picks["time"] + pd.Timedelta("20ms")
    ids = picks["resource_id"] + "/20"
    return ds, picks, picks.assign(location="20", time=late, resource_id=ids)


@pytest.mark.parametrize("program", PROGRAMS)
def test_different_picks_with_one_id(program, two_sensors):
    """Its arrivals could be of either; a repeated row and missing ids are
    fine."""
    ds, one, _ = two_sensors
    name = one["resource_id"].iloc[0]
    twice = one.assign(resource_id=[name, name, *one["resource_id"][2:]])
    with pytest.raises(ValueError, match=f"different picks have one.*{name}"):
        PROGRAMS[program](twice, ds)
    for picks in (
        one.iloc[[0, *range(len(one))]],
        one.assign(resource_id=None),
        one.assign(resource_id=""),
    ):
        assert len(PROGRAMS[program](picks, ds).events) == 4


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
    assert not len(associate(few, ds, min_picks=6, min_p_picks=6).events)
    assert len(associate(few, ds, min_picks=5, min_p_picks=5).events)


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
    with pytest.warns(PickSkippedWarning, match="2 pick") as w:
        got = _picks.prepare(picks, channels())
    assert len(w) == 1
    assert not len(got.stations) and (got.station == -1).all()
    for midnight in (False, True):
        seconds, phase, reference = _picks.relative_inputs(
            got.kind, got.picks["time"].to_numpy(), got.use, midnight=midnight
        )
        assert reference == np.datetime64(0, "ns")
        assert (seconds == 0).all() and phase.dtype == np.int64


def test_columns_that_a_pick_table_may_lack():
    picks = pick_table(("A", "", "P", "2021-01-01"))
    few = picks.drop(columns=["location", "channel"])
    got = _picks.prepare(few, channels())
    assert got.use.all() and got.picks[["location", "channel"]].eq("").all(axis=None)
    with pytest.raises(ValueError, match="phase_hint"):
        _picks.prepare(picks.drop(columns="phase_hint"), channels())


def test_new_associations():
    """Origins and arrivals of two events; a pick of both is in both."""
    picks = pick_table(
        ("A", "", "PKP", "2021-01-01"),
        ("A", "", "P", "2021-01-01 00:00:10"),
        ("A", "", "S", "2021-01-01 00:00:20"),
        ("B", "00", "P", "2021-01-01 00:00:15"),
    )
    with pytest.warns(PickSkippedWarning, match="PKP"):
        got = _picks.prepare(picks, channels())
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
    # A is 1 degree south of the first event, B at the second
    assert arrivals["azimuth"][0] == pytest.approx(180.0, abs=0.2)
    assert arrivals["distance"][0] == pytest.approx(0.995, abs=2e-3)
    assert arrivals["distance"][3] == 0.0
    out = T.new_events("octo", origins, got.picks, **arrivals)
    assert len(out.events) == 2 and len(out.arrivals) == len(out.picks) == 4
