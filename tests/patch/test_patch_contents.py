"""`seis.Spool.get_channels()` and `get_gaps()`: ObsPy lists the same gaps, and
what `chunk()` joins is none."""

from __future__ import annotations

import numpy as np
import obspy
import pandas as pd
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

import seis

T0 = obspy.UTCDateTime("2024-01-01T00:00:00.25")
CODES = ["seed_id", "network", "station", "location", "channel", "sampling_rate"]
COUNTS = ["n_channels", "n_records", "n_samples"]


def trace(n, start=0.0, code="XX.A..HHZ", rate=100.0) -> obspy.Trace:
    """``n`` samples from ``start`` s after `T0` on."""
    names = ("network", "station", "location", "channel")
    header = dict(zip(names, code.split("."), strict=True))
    header |= {"sampling_rate": rate, "starttime": T0 + start}
    return obspy.Trace(np.arange(n, dtype="i4"), header)


def spool(*traces) -> seis.Spool:
    return seis.Spool.from_obspy(obspy.Stream(traces))


def at(seconds) -> pd.Timestamp:
    return pd.Timestamp((T0 + seconds).ns)


def test_channels(tmp_path):
    """Of a file with several channels in a patch, in the order of the spool;
    a channel of two sampling rates has two rows. No samples are read."""
    traces = [
        trace(500, 0.0, "XX.A..HHZ"),
        trace(500, 0.0, "XX.B..HHZ"),
        trace(300, 10.0, "XX.A..HHZ"),
        trace(100, 20.0, "XX.A..HHZ", 50.0),
        trace(100, 20.0, "XX.A.10.HHZ"),
    ]
    path = tmp_path / "day.mseed"
    obspy.Stream(traces).write(path, "MSEED")
    of_file = seis.spool(path)
    table = of_file.get_channels()
    assert list(table.columns) == [*CODES, "time_min", "time_max", *COUNTS]
    assert len(of_file) < len(traces)
    rows = table.set_index(["seed_id", "sampling_rate"])
    for key, start, end, n_records, n_samples in (
        (("XX.A..HHZ", 100.0), 0.0, 12.99, 2, 800),
        (("XX.B..HHZ", 100.0), 0.0, 4.99, 1, 500),
        (("XX.A..HHZ", 50.0), 20.0, 21.98, 1, 100),
        (("XX.A.10.HHZ", 100.0), 20.0, 20.99, 1, 100),
    ):
        row = rows.loc[key]
        assert (row.time_min, row.time_max) == (at(start), at(end))
        assert row[COUNTS].tolist() == [1, n_records, n_samples]
    assert len(table) == 4
    assert list(table["channel"]) == ["HHZ"] * 4
    gaps = of_file.get_gaps()
    assert list(gaps.columns) == [*CODES, "time_min", "time_max", "duration"]
    assert gaps[["seed_id", "time_min", "time_max"]].to_numpy().tolist() == [
        ["XX.A..HHZ", at(4.99), at(10.0)]
    ]
    assert not any(patch._raw.is_loaded for patch in of_file)
    # in the order of the spool, not of the codes or the times
    first = spool(trace(9, 5.0, "XX.Z..HHZ"), trace(9, 0.0, "XX.A..HHZ"))
    assert first.get_channels()["station"].tolist() == ["Z", "A"]


@pytest.mark.parametrize(
    "given_",
    [
        [],
        [
            seis.Patch(
                np.zeros((2, 0)), {"time": np.zeros(0, "M8[ns]")}, ("channel", "time")
            )
        ],
    ],
)
def test_empty(given_):
    """Tables without rows have the columns and types of others."""
    other = spool(trace(9), trace(9, 5.0))
    empty = seis.Spool(given_)
    for name in ("get_channels", "get_gaps"):
        table, like = getattr(empty, name)(), getattr(other, name)()
        assert len(table) == 0 and len(like) == 1
        pd.testing.assert_frame_equal(table, like.iloc[:0], check_index_type=False)


steps = st.one_of(
    st.integers(-60, 200).map(float),
    # (away from where the rules of ObsPy, half a sample, and `chunk()` change)
    st.sampled_from([-3.4, -1.4, -0.4, -0.21, -0.19, 0.19, 0.21, 0.4, 0.6, 1.4, 7.3]),
)


@settings(deadline=None)
@given(st.lists(st.tuples(steps, st.integers(61, 200)), min_size=1, max_size=5))
def test_obspys(records):
    """Records that start where the last one ends but for ``off`` samples: the
    gaps and overlaps of ObsPy, and in time order, whatever the order given."""
    traces, start, offs = [trace(150)], 1.5, []
    for off, n in records:
        start += off / 100.0
        traces.append(trace(n, start))
        offs.append(off)
        start += n / 100.0
    table = spool(*traces[::-1]).get_gaps()
    listed = [off for off in offs if abs(off) > 0.2]
    np.testing.assert_allclose(table["duration"], np.array(listed) / 100.0, atol=1e-8)
    # (ObsPy counts samples, so it leaves out what is less than half of one)
    theirs = obspy.Stream(traces).get_gaps()
    ours = table[table["duration"].abs() > 0.005]
    assert len(ours) == len(theirs)
    for row, (*codes, last, after, duration, _) in zip(
        ours.itertuples(), theirs, strict=True
    ):
        assert [row.network, row.station, row.location, row.channel] == codes
        assert [row.time_min.value, row.time_max.value] == sorted([last.ns, after.ns])
        assert row.duration == pytest.approx(duration, abs=1e-6)
    # what `chunk()` joins is no gap
    pieces = spool(*traces).chunk(time=None)
    assert len(pieces) >= 1 + (table["duration"] > 0).sum()
    if not (np.array(listed) % 1).any():
        assert len(pieces) == 1 + (table["duration"] > 0).sum()
        assert (pieces.get_gaps()["duration"] > 0).all()


@pytest.mark.parametrize("step", [10_000_000, 8_333_333, 1_000_000_000])
@pytest.mark.parametrize("sign", [1, -1])
def test_the_rule_of_chunk(step, sign):
    """To the nanosecond."""

    def patch(start):
        time = seis.get_coord(
            start=np.datetime64(start, "ns"), step=np.timedelta64(step, "ns"), shape=50
        )
        coords = {"station": ("channel", ["A"]), "time": time}
        return seis.Patch(np.zeros((1, 50)), coords, ("channel", "time"))

    joined = []
    for off in range(-3, 4):
        given_ = seis.Spool(
            [patch(T0.ns), patch(T0.ns + 50 * step + sign * (step // 5 + off))]
        )
        joined.append(len(given_.chunk(time=None)) == 1)
        assert joined[-1] == (len(given_.get_gaps()) == 0)
    assert joined[0] and not joined[-1]


def test_years_apart():
    """More than an integer holds in nanoseconds."""
    late = trace(2)
    late.stats.starttime = obspy.UTCDateTime("2210-01-01")
    early = trace(2)
    early.stats.starttime = obspy.UTCDateTime("1900-01-01")
    assert spool(early, late).get_gaps()["duration"][0] == pytest.approx(
        late.stats.starttime - early.stats.starttime, rel=1e-6
    )


def test_a_record_within_another():
    """All of it is an overlap, and the next record goes on from the longer one,
    where ObsPy has a gap of 7 s."""
    given_ = spool(trace(1001), trace(101, 2.0), trace(100, 10.01), trace(9, 20.0))
    table = given_.get_gaps()
    assert table["time_min"].tolist() == [at(2.0), at(11.0)]
    assert table["time_max"].tolist() == [at(3.0), at(20.0)]
    np.testing.assert_allclose(table["duration"], [-1.01, 8.99], atol=1e-9)
    assert len(given_.chunk(time=None)) == 2


def test_rates_in_their_last_digits():
    """Are one channel, and one of another rate is another."""
    given_ = spool(
        trace(100), trace(100, 1.0, rate=100.00001), trace(9, 3.0, rate=50.0)
    )
    table = given_.get_channels()
    assert table["n_records"].tolist() == [2, 1]
    assert table["sampling_rate"].tolist() == [100.0, 50.0]
    assert len(given_.get_gaps()) == 0


def cable(start, labels=(0.0, 10.0, 20.0), dim="distance", station=None):
    """100 samples of each channel from ``start`` s after `T0` on."""
    time = seis.get_coord(
        start=np.datetime64((T0 + start).ns, "ns"), step=0.01, shape=100
    )
    coords = {"time": time}
    if not isinstance(labels, int):  # (else only their number)
        coords[dim], labels = list(labels), len(labels)
    if station:
        coords["station"] = (dim, list(station))
    return seis.Patch(np.zeros((labels, 100)), coords, (dim, "time"))


@pytest.mark.parametrize("station", [None, "AAA"])
def test_a_cable(station):
    """Has one row, with the number of its channels, and one for each gap."""
    files = seis.Spool([cable(s, station=station) for s in (0.0, 1.0, 5.0)])
    ((_, row),) = files.get_channels().iterrows()
    assert row["seed_id"] == ("..." if station is None else ".A..")
    assert row[COUNTS].tolist() == [3, 3, 300]
    assert files.get_gaps()["duration"].tolist() == pytest.approx([3.0])
    assert len(files.chunk(time=None)) == 2


@pytest.mark.parametrize("station", [None, "AA"])
def test_two_cables(station):
    """Recorded at once, are told by the labels of their channels."""
    far = [1000.0, 1010.0]
    files = seis.Spool(
        [
            cable(s, labels, station=station)
            for s in (0.0, 1.0, 2.0)
            for labels in ([0.0, 10.0], far)
        ]
    )
    assert files.get_channels()[COUNTS].to_numpy().tolist() == [[2, 3, 300]] * 2
    assert len(files.get_gaps()) == 0
    assert len(files.chunk(time=None)) == 2


@pytest.mark.parametrize(
    ("one", "other"),
    [
        ({}, {"labels": (10.0, 20.0)}),  # (begins one channel further on)
        ({}, {"labels": (0, 10, 20)}),
        ({}, {"labels": (0.0, 10.0, 20.0), "dim": "depth"}),
        ({}, {"labels": 3}),
        ({"labels": 3}, {"labels": 2}),
        ({"labels": 3}, {"labels": 3}),
        ({}, {}),
        ({"labels": "abc"}, {"labels": "abc"}),
        ({"labels": "abc"}, {"labels": "abd"}),
        ({"labels": (0, 1), "dim": "channel"}, {"labels": (1, 2), "dim": "channel"}),
        ({"station": "AAA"}, {"station": "AAA", "labels": (5.0, 6.0, 7.0)}),
        ({"station": "AAA"}, {}),
        ({"labels": (0.0,)}, {"labels": (1.0,)}),
    ],
)
def test_cables_as_chunk_joins_them(one, other):
    files = seis.Spool([cable(0.0, **one), cable(1.0, **other)])
    assert len(files.get_channels()) == len(files.chunk(time=None))
    assert len(files.get_gaps()) == 0


def test_a_cable_beside_channels_with_codes():
    files = seis.Spool([cable(s, station="ABA") for s in (0.0, 1.0)])
    table = files.get_channels()
    assert table["station"].tolist() == ["A", "B"]
    assert table[COUNTS].to_numpy().tolist() == [[2, 2, 200], [1, 2, 200]]
    # of one dimension
    time = cable(0.0).coords["time"]
    alone = seis.Spool([seis.Patch(np.zeros(100), {"time": time}, ("time",))])
    assert alone.get_channels()[COUNTS].to_numpy().tolist() == [[1, 1, 100]]


def test_no_waveforms():
    spectrum = seis.Patch(
        np.zeros((2, 3)), {"frequency": [0.0, 1.0, 2.0]}, ("channel", "frequency")
    )
    for name in ("get_channels", "get_gaps"):
        with pytest.raises(ValueError, match="patch 0: waveforms have time"):
            getattr(seis.Spool([spectrum]), name)()


@pytest.mark.parametrize("ids_alone", [False, True])
def test_a_station_that_goes_on_alone(ids_alone):
    """Stations A and B, then B alone: B is whole, though its row changes."""
    patches = [
        seis.Patch.from_timeseries(
            np.arange(first, first + 300.0) + np.array(offsets)[:, None],
            start=np.datetime64("2026-01-01") + np.timedelta64(10 * first, "ms"),
            step=0.01,
            channel=ids,
        )
        for ids, offsets, first in [
            (["XX.A..HHZ", "XX.B..HHZ"], [0, 1000], 0),
            (["XX.B..HHZ"], [1000], 300),
        ]
    ]
    if ids_alone:  # (without the coordinates of the codes)
        patches = [
            seis.Patch(p.data, {k: p.coords[k] for k in p.dims}, p.dims)
            for p in patches
        ]
        assert "station" not in patches[0].coords
    files = seis.spool(patches)
    assert files.get_channels()["station"].tolist() == ["A", "B"]
    assert len(files.get_gaps()) == 0
    a, b = files.chunk(time=None)
    for patch, name, samples in ((a, "XX.A..HHZ", 300), (b, "XX.B..HHZ", 600)):
        assert patch.get_array("seed_id").tolist() == [name]
        assert np.array_equal(patch.data[0], np.arange(samples) + 1000 * (patch is b))
