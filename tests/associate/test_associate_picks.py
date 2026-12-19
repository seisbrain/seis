"""What Octo and REAL share: the picks and stations of an association
(`seis.associate._picks`)."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest

from seis.associate import _picks
from seis.core import tables as T
from seis.core.stations import channel_table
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
    their rows; a station is the receiver of its first usable pick, at its
    time, under that receiver's location code; the table given is kept."""
    picks = pick_table(
        ("B", "", "P", None),  # no time
        ("A", "", "PKP", "2021-01-01"),  # no first arrival
        ("B", "10", "Pg", "2021-01-01 23:59:59"),  # at the station's 00
        ("NOPE", "", "P", "2021-01-01 12:00:00"),
        ("C", "", "S", "2021-01-01 12:00:00"),  # no coordinates
        ("A", None, "Sn", "2021-01-02 00:00:01"),  # the second epoch
        ("B", "00", "S", "2021-01-02 00:00:02"),
    )
    given = picks.copy()
    with pytest.warns(MissingStationWarning, match="2 station.*XX.NOPE, XX.C") as w:
        got = _picks.prepare(picks, channels(), MissingStationWarning)
    assert len(w) == 1
    pd.testing.assert_frame_equal(picks, given)
    assert got.picks.index.tolist() == list(range(7))
    assert got.picks["location"].tolist() == ["", "", "10", "", "", "", "00"]
    assert got.kind.tolist() == ["P", "", "P", "P", "S", "S", "S"]
    assert got.usable.tolist() == [False, False, True, True, True, True, True]
    assert got.use.tolist() == [False, False, True, False, False, True, True]
    assert got.stations["key"].tolist() == ["XX.B.00", "XX.A."]
    assert got.stations["latitude"].tolist() == [12.0, 11.0]
    assert got.station.tolist() == [-1, -1, 0, -1, -1, 1, 0]
    np.testing.assert_array_equal(got.latitude[got.use], [12.0, 11.0, 12.0])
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
        assert seconds.tolist() == [0, 0, first, 0, 0, first + 2, first + 3]
        assert phase[got.use].tolist() == [0, 1, 1]


def test_a_station_that_moved_between_its_picks():
    """One position per station: the first pick's, with a warning."""
    picks = pick_table(("A", "", "P", "2019-01-01"), ("A", "", "S", "2021-01-01"))
    with pytest.warns(StationPositionWarning, match="network, station and loc"):
        got = _picks.prepare(picks, channels(), MissingStationWarning)
    assert got.stations["latitude"].tolist() == [10.0]
    assert got.station.tolist() == [0, 0]
    # the distances and azimuths of its arrivals are those of each epoch
    assert got.latitude.tolist() == [10.0, 11.0]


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
