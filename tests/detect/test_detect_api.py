"""The functions of seis.detect: what they take, refuse and warn of, and what
changes nothing."""

from __future__ import annotations

import copy
import warnings
from pathlib import Path

import detect_helpers as dh
import numpy as np
import pandas as pd
import pytest
from obspy.core import AttribDict
from seis._seis import xcorr as _xcorr
from shared import as_kind, run_with_threads

import seis
from seis import detect, examples
from seis.core import _objects
from seis.core.tables import object_kind, to_catalog, to_tables
from seis.detect._detectors import magnitude_variance
from seis.exceptions import SeisError
from seis.io import read_events, write_events
from seis.warnings import EventSkippedWarning, MissingWaveformWarning
from seis.waveform import correlation_differential_times

SCRIPT = """
import pickle
import detect_helpers as dh
from seis import detect

ex, records, detectors = dh.swarm(n_stations=2)
found = detect.scan(records, detectors)
events = detect.associate(found, ex.catalog)
tables = detectors.table, found, events.origins.drop(columns="creation_time")
drop = "resource_id", "creation_time"
values = [
    column.to_numpy()
    for table in tables
    for name, column in table.items()
    if name not in drop and column.dtype.kind in "iufM"
]
sys.stdout.buffer.write(pickle.dumps(values))
"""


@pytest.fixture(scope="module")
def data():
    return dh.swarm(n_stations=3)


@pytest.fixture(scope="module")
def detections(data):
    _, records, detectors = data
    return detect.scan(records, detectors)


def one_event():
    """An example of one event, its record, the detector of it, and the sample
    of the arrival."""
    ex = examples.make_swarm(1, 0, 1, duration=180.0)
    record = ex.waveforms[0]
    made = dh.make(ex.catalog, record)
    pick = ex.catalog.picks["time"].iloc[0].to_datetime64()
    at = np.abs(record.get_array("time") - pick).argmin()
    return ex, record, made, int(at)


def same(a, b):
    """Two results of the detectors, bit for bit."""
    pd.testing.assert_frame_equal(a.table, b.table, check_exact=True)
    pd.testing.assert_frame_equal(a.events, b.events, check_exact=True)
    for x, y in zip((*a.bases, *a.waveforms), (*b.bases, *b.waveforms), strict=True):
        np.testing.assert_array_equal(x, y)
    assert a._laws == b._laws


def test_the_groups_and_their_waveforms(data):
    ex, _, detectors = data
    table, events = detectors.table, detectors.events
    assert repr(detectors) == (
        f"Detectors({len(table)} detectors of 8 events at 3 stations)"
    )
    # Every event is in one detector of each station.
    of = events.join(table["station"], on="detector")
    assert (of.groupby(["event_id", "station"]).size() == 1).all()
    assert len(of) == 24
    assert (events.groupby("detector").size() == table["n_events"]).all()
    for i, row in table.iterrows():
        basis, windows = detectors.bases[i], detectors.waveforms[i]
        assert basis.shape == (row["n_dimensions"], 3, 360)
        assert windows.shape == (row["n_events"], 3, 360)
        flat = basis.reshape(len(basis), -1)
        np.testing.assert_allclose(flat @ flat.T, np.eye(len(basis)), atol=1e-12)
        # As few dimensions as capture 90 % of the energy of the events.
        rows = windows.reshape(len(windows), -1)
        share = np.cumsum((rows @ flat.T) ** 2, axis=1) / (rows**2).sum(1)[:, None]
        captured = share.mean(axis=0)
        assert captured[-1] >= 0.9 and (captured[:-1] < 0.9).all()
        mine = events[events["detector"] == i]
        np.testing.assert_allclose(mine["energy_captured"], share[:, -1])
        # (without the noise, which has less than a fiftieth of the energy)
        share = mine["amplitude"] ** 2 / (rows**2).sum(axis=1)
        assert share.between(0.98, 1.0, inclusive="left").all()
        assert row["energy_captured"] == pytest.approx(captured[-1])
        assert mine["time"].is_monotonic_increasing
    # Events are lined up: closer to each other than their picks (30 ms) are.
    arrival = dh.arrivals(ex)
    at = ex.truth["event_id"].map(lambda e: e)
    off = [
        (t.time - arrival[t.station][at[at == t.event_id].index[0]]).total_seconds()
        for t in of.itertuples()
    ]
    assert pd.Series(off).groupby(of["detector"]).std().median() < 0.025


def test_the_number_of_dimensions(data):
    ex, records, _ = data
    whole = dh.make(ex.catalog, records, min_cc=0.3, energy=1.0)
    assert (whole.table["n_dimensions"] == whole.table["n_events"]).all()
    assert whole.table["energy_captured"].to_numpy() == pytest.approx(1.0)
    single = dh.make(ex.catalog, records)  # (the default)
    assert (single.table["n_dimensions"] == 1).all() and len(single.table) == 24


def test_picks_of_s(data):
    ex, records, _ = data
    options = dict(pre=2.0, post=5.0, phase="S", min_cc=0.3)
    made = dh.make(ex.catalog, records, records, **options)
    found = detect.scan(records, made)
    p, s = (
        ex.catalog.picks.query("phase_hint == @phase and station == 'S000'")["time"]
        for phase in "PS"
    )
    after = (s.to_numpy() - p.to_numpy()).mean() / np.timedelta64(1, "s")
    here = found[found["station"] == "S000"]
    arrival = dh.arrivals(ex)["S000"] + pd.Timedelta(seconds=after)
    assert (dh.matched(here["time"], arrival) >= 0).mean() > 0.9


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"pre": -1.0}, "pre: must"),
        ({"pre": 0.0, "post": 0.0}, "pre \\+ post: must be"),
        ({"phase": "Pn"}, "phase: must be 'P' or 'S'"),
        ({"energy": 0.0}, "energy: must be above 0 and at most 1"),
        ({"energy": 1.1}, "energy: must be above 0 and at most 1"),
        ({"min_cc": 2.0}, "min_cc"),
        ({"max_lag": -1.0}, "max_lag"),
    ],
)
def test_parameters_out_of_range(data, options, message):
    ex, records, _ = data
    with pytest.raises(ValueError, match=message):
        dh.make(ex.catalog, records, **options)


def test_other_parameters_out_of_range(data, detections):
    ex, records, detectors = data
    for rate in (0.0, np.nan, 1001.0):
        with pytest.raises(ValueError, match="false_alarm_rate: must be above 0 and"):
            detect.set_thresholds(detectors, records, false_alarm_rate=rate)
    with pytest.raises(ValueError, match="min_separation"):
        detect.scan(records, detectors, min_separation=-1.0)
    with pytest.raises(ValueError, match="min_stations: must be"):
        detect.associate(detections, ex.catalog, min_stations=0)
    with pytest.raises(ValueError, match="max_time_difference"):
        detect.associate(detections, ex.catalog, max_time_difference=0.0)
    for column in ("cc", "event_time"):
        with pytest.raises(ValueError, match=column):
            detect.associate(detections.drop(columns=column), ex.catalog)
    with pytest.raises(TypeError, match=r"catalog: must be .*, got Detectors$"):
        detect.associate(detections, detectors)
    others = detections.assign(event_id=np.resize(["b", "a"], len(detections)))
    with pytest.raises(ValueError, match=r"2 event\(s\) that the .* have: b, a$"):
        detect.associate(others, ex.catalog)
    slow = records.resample(time=20.0)
    with pytest.raises(ValueError, match="its detectors 40"):
        detect.scan(slow, detectors)
    mixed = seis.spool([*records, *slow.select(channel="*")])
    with pytest.raises((ValueError, SeisError), match="Hz"):
        detect.scan(mixed, detectors)


def test_detectors_without_thresholds(data):
    ex, records, _ = data
    made = detect.make_detectors(ex.catalog, records, **dh.WINDOW)
    with pytest.raises(ValueError, match=r"have no thresholds: .*\.set_thresholds\("):
        detect.scan(records, made)


def test_events_without_waveforms(data):
    ex, records, _ = data
    start = records[0].get_coord("time").values[0]
    middle = ex.truth["time"][ex.truth["known"]].iloc[4]
    late = records.select(time=(middle - pd.Timedelta(seconds=60), None))
    with pytest.warns(MissingWaveformWarning, match="12 pick"):
        made = dh.make(ex.catalog, late)
    assert made.events["event_id"].nunique() == 4
    # A station without records is none that the user forgot.
    some = records.select(station="S000")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert set(dh.make(ex.catalog, some).table["station"]) == {"S000"}
    # Of no event.
    first = ex.truth["time"].iloc[0] - pd.Timedelta(seconds=20)
    early = records.select(time=(start, first))
    with pytest.raises(ValueError, match="none of the 24 P picks"):
        dh.make(ex.catalog, early)


def test_the_component_that_most_events_lack_is_left_out(data):
    ex, records, _ = data
    known = ex.truth["time"][ex.truth["known"]]
    cut = known.iloc[6] - pd.Timedelta(seconds=60)
    parts = [
        *records.select(time=(None, cut), channel=["HHZ", "HHN"]),
        *records.select(time=(cut, None)),
    ]
    two = seis.spool(parts).select(channel=["HHZ", "HHE"])
    made = dh.make(ex.catalog, two)
    assert (made.table["components"] == "Z").all()
    assert made.events["event_id"].nunique() == 8


def test_picks_far_off_are_lined_up_along_a_chain_of_events():
    """Each pick 0.4 s later than that of the event before, and a search of
    0.5 s: the last is moved by more than that."""
    ex, records, whole = dh.swarm(n_hidden=0, n_stations=1, radius=20.0)
    picks = ex.catalog.picks
    order = picks["time"].groupby(picks["event_id"]).transform("min")
    late = pd.to_timedelta(0.4 * (order.rank(method="dense") - 4.5), unit="s")
    catalog = ex.catalog.replace(picks=picks.assign(time=picks["time"] + late))
    made = dh.make(catalog, records, max_lag=0.5, min_cc=0.5)
    assert made.table["n_events"].tolist() == whole.table["n_events"].tolist() == [8]
    shift = made.events["time"].to_numpy() - whole.events["time"].to_numpy()
    assert np.ptp(shift) <= np.timedelta64(50, "ms")


def test_a_station_without_picks_has_no_detectors(data):
    ex, records, detectors = data
    more = seis.spool([*records, dh.patch(records[0].data, "S099")])
    same(
        dh.make(ex.catalog, more),
        dh.make(ex.catalog, records),
    )
    assert len(detect.scan(more, detectors)) == len(detect.scan(records, detectors))


def test_order_and_kind_of_input_change_nothing(data, detections):
    ex, records, detectors = data
    rng = np.random.default_rng(0)
    tables = {
        name: table.iloc[rng.permutation(len(table))]
        for name in ("events", "origins", "picks", "magnitudes", "arrivals")
        for table in [getattr(ex.catalog, name)]
    }
    shuffled = ex.catalog.replace(**tables)
    patches = [p.select(channel=[c]) for p in records for c in ("HHN", "HHE", "HHZ")]
    backwards = seis.spool(patches[::-1])

    def run(catalog, waveforms):
        made = dh.make(catalog, waveforms, waveforms, min_cc=0.5)
        return made, detect.scan(waveforms, made)

    made, found = run(shuffled, backwards)
    same(made, detectors)
    pd.testing.assert_frame_equal(found, detections, check_exact=True)
    # ObsPy's objects, and detections in another order.
    stream = records.to_obspy()
    made = dh.make(to_catalog(ex.catalog), stream, min_cc=0.5)
    pd.testing.assert_frame_equal(made.table.iloc[:, :8], detectors.table.iloc[:, :8])
    events = detect.associate(detections, ex.catalog)
    mixed = detections.iloc[rng.permutation(len(detections))]
    again = detect.associate(mixed, ex.catalog)
    for name in ("event_id", "preferred_origin_id"):
        assert again.events[name].notna().all()
    ids = ["event_id", "time", "latitude", "longitude", "depth"]
    pd.testing.assert_frame_equal(events.origins[ids], again.origins[ids])


def test_threads_change_nothing():
    here = Path(__file__).parent
    run_with_threads(SCRIPT, path=[here, here.parent])


def test_files_of_any_length_change_little(data, detections, tmp_path):
    """The records as miniSEED files of 7 minutes, read a part at a time."""
    _, records, detectors = data
    records.chunk(time=420.0, keep_partial=True).write(tmp_path, "MSEED")
    files = seis.spool(tmp_path)
    assert len(files) > 50
    found = detect.scan(files, detectors)
    near = ["detector", "station", "time", "event_id"]
    pd.testing.assert_frame_equal(found[near], detections[near])
    np.testing.assert_allclose(found["statistic"], detections["statistic"], atol=1e-5)


def test_filtered_files_that_overlap(data, detections):
    """Files filtered one by one, with a minute of the next at the end of each,
    are as good as the whole: a filter spoils the ends."""
    ex, _, detectors = data
    parts = ex.waveforms.chunk(time=1200, overlap=60, keep_partial=True)
    parts = parts.pass_filter(time=(1.0, 10.0))
    found = detect.scan(parts, detectors)
    near = ["detector", "station", "time", "event_id"]
    pd.testing.assert_frame_equal(found[near], detections[near])
    np.testing.assert_allclose(found["statistic"], detections["statistic"], atol=1e-4)


def test_parts_of_the_records_change_nothing(data, detections, monkeypatch):
    """Detections are the same wherever the records are cut to be scanned."""
    from seis.detect import _scan

    _, records, detectors = data
    monkeypatch.setattr(_scan, "CHUNK", 7919)
    found = detect.scan(records, detectors)
    pd.testing.assert_frame_equal(found, detections, rtol=1e-9)


def test_detectors_need_all_their_channels(data, detections):
    """A gap of one channel costs the windows that it is in, as one of all does;
    with a value for what is missing, only the gap of all costs any."""
    _, records, detectors = data
    first = records[0]
    time, x = first.get_array("time"), np.array(first.data)
    third, half = (np.arange(len(time)) > len(time) // n for n in (3, 2))
    gap = np.arange(len(time)) - len(time) // 3
    x[2, ~half] = np.nan
    parts = [dh.patch(x[:, of], "S000", time[of][0]) for of in (~third, gap > 4000)]
    plain = detections[detections["station"] == "S000"].reset_index(drop=True)
    exact = ["detector", "time", "event_id"]
    with pytest.warns(MissingWaveformWarning, match="fill_value") as warned:
        found = detect.scan(seis.spool(parts), detectors)
    assert "XX.S000..HH (2.00 h)" in str(warned[-1].message)
    # (a window from a second before the arrival on)
    whole = plain["time"] > time[half][0] + np.timedelta64(1, "s")
    pd.testing.assert_frame_equal(
        found[exact], plain.loc[whole, exact].reset_index(drop=True)
    )
    with pytest.warns(MissingWaveformWarning, match="fill_value") as warned:
        found = detect.scan(seis.spool(parts), detectors, fill_value=0.0)
    assert "XX.S000..HH (0.03 h)" in str(warned[-1].message)
    later = found["time"] > time[half][0] + np.timedelta64(9, "s")
    assert (~later).sum() > 5
    zero = seis.spool([dh.patch(np.nan_to_num(x), "S000", time[0])])
    other = detect.scan(zero, detectors)
    lost = time[gap == 0][0] - np.timedelta64(9, "s"), time[gap == 4001][0]
    rest = other[~other["time"].between(*lost)].reset_index(drop=True)
    pd.testing.assert_frame_equal(found[exact], rest[exact])


@pytest.mark.parametrize("ends", [True, False])
def test_a_station_that_stops_or_begins_before_the_others(data, ends):
    """It is named like one with a gap, though it lacks nothing by itself."""
    _, records, detectors = data
    time = records[0].get_array("time")
    half = (None, time[len(time) // 2]) if ends else (time[len(time) // 2], None)
    given = seis.spool([records[0].select(time=half), *records[1:]])
    with pytest.warns(MissingWaveformWarning, match=r": XX.S000..HH \(2.00 h\)$"):
        detect.scan(given, detectors)


@pytest.mark.parametrize("missing", ["file", "nan"])
def test_a_channel_that_is_missing_throughout(data, missing):
    _, records, detectors = data
    record = records[0]
    lost = np.array([1.0, 1.0, np.nan])[:, None] * record.data
    two = record.select(channel=["HHZ", "HHN"])
    if missing == "nan":
        two = record.update(data=lost)
    with pytest.warns(MissingWaveformWarning, match=r"fill_value.*HH \(throughout\)"):
        assert not len(detect.scan(two, detectors))
    # (also of a cut-out of 18 s, and of all channels for less than a window)
    time = record.get_array("time")
    for short in (
        two.select(time=(None, time[720])),
        record.select(time=(None, time[200])),
    ):
        with pytest.warns(MissingWaveformWarning, match=r"HH \(throughout\)"):
            assert not len(detect.scan(short, detectors))
    filled = record.update(data=np.nan_to_num(lost))
    found = detect.scan(two, detectors, fill_value=0.0)
    assert len(found) > 5
    pd.testing.assert_frame_equal(found, detect.scan(filled, detectors))
    # There is no noise of all channels; with zeros for the one that is missing,
    # that of the others gives thresholds.
    theory = detect.set_thresholds(detectors, None)
    with pytest.raises(ValueError, match=r"noise: no .* 17 minutes .*S000..HH\[ENZ\]"):
        detect.set_thresholds(detectors, two)
    with pytest.warns(MissingWaveformWarning, match="thresholds of theory"):
        ready = detect.set_thresholds(detectors, filled)
    here = detectors.table["station"] == "S000"
    other = ready.table["threshold"] != theory.table["threshold"]
    assert (other == here).all()


def test_noise_goes_on_after_a_gap():
    """Pieces of 2 minutes with gaps give the threshold of the whole."""
    *_, detectors, _ = one_event()
    rng = np.random.default_rng(42)
    start = [dh.NOISE_START + np.timedelta64(121 * i, "s") for i in range(40)]
    noise = [dh.patch(rng.standard_normal((3, 4800)), "S000", t) for t in start]
    whole = dh.patch(np.concatenate([p.data for p in noise], axis=1), "S000")
    parts, whole, theory = (
        detect.set_thresholds(detectors, of).table["threshold"][0]
        for of in (seis.spool(noise), whole, None)
    )
    assert parts == pytest.approx(whole, rel=0.1)
    assert parts < 0.5 * theory


def test_events_without_a_signal_make_no_detectors():
    ex, record, *_ = one_event()
    still = record.update(data=np.zeros_like(record.data))
    with pytest.raises(ValueError, match="none of the 1 P picks"):
        dh.make(ex.catalog, still)


def test_a_quiet_station_of_integer_counts():
    """A sample is as good as another, however many are equal in a row."""
    ex, record, detectors, _ = one_event()
    counts = np.rint(np.array(record.data) * 1e6)
    assert (np.diff(counts) == 0).mean() > 0.5
    quiet = record.update(data=counts)
    (found,) = detect.scan(quiet, detectors).itertuples()
    assert found.statistic > 0.95
    assert len(dh.make(ex.catalog, quiet).table) == 1


def test_a_pick_between_two_files():
    ex, record, detectors, _at = one_event()
    time = record.get_array("time")
    pick = ex.catalog.picks["time"].iloc[0]
    end = np.searchsorted(time, pick.to_datetime64())
    assert time[end - 1] < pick < time[end]
    files = [
        dh.patch(record.data[:, part], "S000", time[part][0])
        for part in (slice(None, end), slice(end, None))
    ]
    made = dh.make(ex.catalog, seis.spool(files))
    np.testing.assert_array_equal(made.waveforms[0], detectors.waveforms[0])


def test_a_clock_that_drifts():
    """The window is at the pick, however far the clock went from the rate that
    the recorder states: here 1.4 s in two hours."""
    ex, record, detectors, at = one_event()
    lead, step = 2 * 3600 * 40, 0.025 * (1 + 200e-6)
    time = seis.get_coord(
        start=record.get_array("time")[at]
        - np.timedelta64(round((lead + at) * step * 1e9), "ns"),
        step=step,
        shape=lead + record.data.shape[1],
    )
    data = np.pad(record.data, ((0, 0), (lead, 0)))
    coords = {"seed_id": record.get_array("seed_id"), "time": time}
    late = seis.Patch(data, coords, record.dims).update_attrs(sample_rate=40.0)
    made = dh.make(ex.catalog, late)
    np.testing.assert_allclose(made.waveforms[0], detectors.waveforms[0])


def test_overlapping_events_where_two_parts_meet():
    """What is taken out for the first is before the part of the second."""
    from seis.detect import _scan

    _, record, detectors, at = one_event()
    event = np.array(record.data[:, at - 40 : at + 320])
    data = 1e-7 * np.random.default_rng(42).normal(size=(3, _scan.CHUNK + 3000))
    data[:, _scan.CHUNK - 460 : _scan.CHUNK - 100] += event
    second = 0.3 * event
    second[2] = np.roll(second[2], 3)
    data[:, _scan.CHUNK : _scan.CHUNK + 360] += second
    start = dh.NOISE_START + np.timedelta64(25, "s")
    whole = detect.scan(dh.patch(data, "S000"), detectors)
    later = detect.scan(dh.patch(data[:, 1000:], "S000", start), detectors)
    assert len(whole) == 2
    pd.testing.assert_frame_equal(whole, later, rtol=1e-9)


def test_no_two_detections_at_the_same_sample(data):
    """Of several detectors the best counts, however close detections may be."""
    ex, records, _ = data
    single = dh.make(ex.catalog, records)
    found = detect.scan(records, single, min_separation=0.0)
    assert len(found) > 24
    assert not found.duplicated(["station", "time"]).any()


def test_one_earthquake_is_one_detection():
    """What its detector explains of it does not count again, where the detector
    has a second arrival that is like the first."""
    ex, record, _, at = one_event()
    event = np.array(record.data[:, at - 40 : at + 320])
    data = np.array(record.data)
    data[:, at + 80 : at + 440] += 0.3 * event
    made = dh.make(ex.catalog, record.update(data=data))
    for x in (record.data, data):
        found = detect.scan(record.update(data=x), made)
        assert found["time"].tolist() == [
            ex.catalog.picks["time"].iloc[0].round("25ms")
        ]


def test_picks_keep_their_channels():
    """Those of the known event, also where another instrument of the station has
    detected the new one."""
    ex, record, *_ = one_event()
    day = np.timedelta64(1, "D")
    start = record.get_array("time")[0]
    channel = [f"XX.S000.10.EH{c}" for c in "ZNE"]
    first, later = (
        seis.Patch.from_timeseries(
            record.data, start=t, step=1 / 40, units="m/s", channel=channel
        )
        for t in (start, start + day)
    )
    both = seis.spool([record, first])
    made = dh.make(ex.catalog, both)
    with pytest.warns(MissingWaveformWarning, match="did not run, of: XX.S000..HH"):
        found = detect.scan(later, made)
    assert found["location"].tolist() == ["10"]
    known = ex.catalog.picks
    events = detect.associate(found, ex.catalog, min_stations=1)
    new = events.picks.iloc[len(known) :]
    codes = ["phase_hint", "network", "station", "location", "channel"]
    assert new[codes].to_numpy().tolist() == known[codes].to_numpy().tolist()
    moved = new["time"].to_numpy() - known["time"].to_numpy()
    assert (moved == found["time"][0] - found["event_time"][0]).all()
    pairs = correlation_differential_times(events, seis.spool([record, first, later]))
    assert len(pairs) == 2


def test_picks_that_the_location_rejected_are_left_out():
    """A wrong pick of a known event does not go on to the new ones."""
    ex, record, made, _ = one_event()
    p, s = ex.catalog.picks["resource_id"]
    origin = ex.catalog.origins.iloc[0]
    arrivals = pd.DataFrame(
        {
            "event_id": origin["event_id"],
            "origin_id": origin["resource_id"],
            "pick_id": [p, s],
            "phase": ["P", "S"],
            "time_weight": [1.0, 0.0],
        }
    )
    located = ex.catalog.replace(arrivals=arrivals)
    start = record.get_array("time")[0] + np.timedelta64(1, "D")
    channel = [f"XX.S000..HH{c}" for c in "ZNE"]
    later = seis.Patch.from_timeseries(
        record.data, start=start, step=1 / 40, units="m/s", channel=channel
    )
    events = detect.associate(detect.scan(later, made), located, min_stations=1)
    assert events.picks["phase_hint"].tolist() == ["P", "S", "P"]
    with pytest.raises(ValueError, match="none of the 0 S picks"):
        dh.make(located, record, phase="S")


def test_thresholds(data):
    _, records, detectors = data
    assert detectors.table["threshold"].between(0.0, 1.0, inclusive="neither").all()
    fewer = detect.set_thresholds(detectors, records, false_alarm_rate=0.1)
    more = detect.set_thresholds(detectors, records, false_alarm_rate=10.0)
    assert (fewer.table["threshold"] > detectors.table["threshold"]).all()
    assert (more.table["threshold"] < detectors.table["threshold"]).all()
    short = records.select(
        time=(None, records[0].get_array("time")[0] + np.timedelta64(600, "s"))
    )
    for none in (short, []):
        with pytest.raises(ValueError, match="noise: no detector has the 17 minutes"):
            detect.set_thresholds(detectors, none)
    # The highest rate gives a threshold below the commonest statistic, if at
    # all, and that is the threshold.
    from seis.detect import _law

    law = _law.Law(0.0, 1.0, 100.0, 200.0)
    assert law.level(1e3) == law.commonest
    # A law that the largest peaks can't have is passed over without a warning.
    rng = np.random.default_rng(0)
    peaks = rng.beta(10, 140, (17280, 30)).max(axis=1)
    quakes = 0.1 * rng.exponential(size=17280) * (rng.random(17280) < 0.05)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        law = _law.fitted(np.minimum(peaks + quakes, 0.99), 17280.0, 20, 300.0)
    assert np.isfinite(law).all()


def test_an_archive_longer_than_a_day_gives_its_noise_in_parts(data):
    _, _, detectors = data
    rng = np.random.default_rng(3)
    records = dh.noise_records(rng, "white", ["S000"], days=2)
    with pytest.warns(MissingWaveformWarning, match="thresholds of theory"):
        ready = detect.set_thresholds(detectors, records)
    here = ready.table["station"] == "S000"
    theory = detect.set_thresholds(detectors, None).table["threshold"]
    assert (ready.table["threshold"][here] < theory[here]).all()
    assert (ready.table["threshold"][~here] == theory[~here]).all()


def test_detections_read_from_a_file(data, detections, tmp_path):
    """pandas leaves the times as text, and makes a number of the id 1, 1.0 in a
    column with a gap."""
    given = data[0].catalog
    number = {e: str(i) for i, e in enumerate(given.events["event_id"])}

    def numbered(table):
        return table.assign(event_id=table["event_id"].map(number))

    names = ("events", "origins", "picks", "magnitudes", "arrivals")
    catalog = given.replace(**{name: numbered(getattr(given, name)) for name in names})
    found = numbered(detections)
    found.to_csv(tmp_path / "found.csv", index=False)
    found.to_parquet(tmp_path / "found.parquet")
    read = pd.read_csv(tmp_path / "found.csv")
    assert read["event_id"].dtype == np.int64 and read["time"].dtype == "str"
    text = pd.read_csv(tmp_path / "found.csv", dtype=str, na_filter=False)
    whole = detect.associate(found, catalog)
    made = ["creation_time", "resource_id", "origin_id", "pick_id"]
    for table in (read, text, pd.read_parquet(tmp_path / "found.parquet")):
        again = detect.associate(table, catalog)
        for name in ("origins", "picks", "arrivals", "magnitudes"):
            pd.testing.assert_frame_equal(
                *(
                    getattr(x, name).drop(columns=made, errors="ignore")
                    for x in (whole, again)
                )
            )
    with pytest.raises(ValueError, match=r"^cannot read '01\.03\.2007' as a time"):
        detect.associate(found.assign(time="01.03.2007"), catalog)
    read.loc[:1, "time"] = np.nan
    with pytest.warns(
        EventSkippedWarning, match=r"^2 detection\(s\) without a time left out, at: XX"
    ):
        detect.associate(read, catalog)
    # A station 000 comes back as 0, at which there is no pick.
    coded, picks = (
        t.assign(station=t["station"].str[1:]) for t in (found, catalog.picks)
    )
    coded.to_csv(tmp_path / "found.csv", index=False)
    read = pd.read_csv(tmp_path / "found.csv")
    for table, some in ((read, picks), (found, picks[:0])):
        with pytest.raises(ValueError, match=r"of 3 station\(s\) at .*: XX.*dtype=str"):
            detect.associate(table, catalog.replace(picks=some))
    with pytest.raises(ValueError, match=r"^detections\.event_id: must be text, got"):
        detect.associate(found.astype({"event_id": float}), catalog)


def test_events_without_magnitudes_or_origins(data, detections):
    ex, records, _ = data
    bare = ex.catalog.replace(magnitudes=ex.catalog.magnitudes.iloc[:0])
    made = dh.make(bare, records, records, min_cc=0.5)
    found = detect.scan(records, made)
    pd.testing.assert_series_equal(found["time"], detections["time"])
    assert (found.pop("magnitude_type") == "").all()
    assert found.filter(like="magnitude").isna().all(axis=None)
    found["magnitude_type"] = ""
    events = detect.associate(found, bare)
    assert len(events.events) > 8 and not len(events.magnitudes)

    # An event without a depth is no place for new ones.
    origins = bare.origins
    origins.loc[origins["event_id"] == found["event_id"][0], "depth"] = np.nan
    with pytest.warns(
        EventSkippedWarning, match=r"^1 event\(s\) have no reference origin with"
    ):
        events = detect.associate(found, bare.replace(origins=origins))
    assert len(events.events) > 8 and events.origins["depth"][8:].notna().all()
    # A table of picks makes detectors, but is no place for new events.
    picks = ex.catalog.picks
    same(dh.make(picks, records, records, min_cc=0.5), made)
    with pytest.raises(ValueError, match=r"no event has an origin .* locate"):
        detect.associate(found, picks)


def test_events_of_stations(data, detections):
    catalog = data[0].catalog
    pairs = detect.associate(detections, catalog, min_stations=2)
    threes = detect.associate(detections, catalog, min_stations=3)
    assert 8 < len(threes.events) <= len(pairs.events)
    assert len(detect.associate(detections.iloc[:0], catalog).events) == 8
    ones = detect.associate(detections, catalog, min_stations=1)
    new = ones.origins.iloc[8:]
    alone = new["associated_station_count"] == 1
    assert alone.any() and new["time_uncertainty"][alone].isna().all()
    # The time of a detection is that of a sample, so stations that agree know it to
    # the rounding.
    assert new["time_uncertainty"].min() > 0.99 / (np.sqrt(12) * dh.RATE)
    two = detections.drop_duplicates("station")[:2]
    two = two.assign(event_id=two["event_id"].iloc[0])
    two["time"] = two["event_time"] + pd.Timedelta(days=1)
    (made,) = detect.associate(two, catalog).origins.iloc[8:].itertuples()
    assert made.time_uncertainty == pytest.approx(1 / (np.sqrt(12) * dh.RATE))
    # Two detections of a station within the time are not two stations.
    twice = pd.concat([detections[detections["station"] == "S000"]] * 2)
    twice["time"] += pd.to_timedelta(np.arange(len(twice)) % 2 * 0.1, unit="s")
    with pytest.warns(EventSkippedWarning, match=r"are of 1 station\(s\).*: min_s.*=1"):
        assert len(detect.associate(twice, catalog).events) == 8


def test_which_events_are_known(data, detections):
    """All of the catalog, also those that the detectors were not made of."""
    ex, records, _ = data
    half = ex.catalog.select(ex.catalog.events["event_id"][::2])
    found = detect.scan(records, dh.make(half, records, records))
    true = ex.truth["time"][ex.truth["known"]]
    for catalog, others in ((half, 4), (ex.catalog, 0)):
        events = detect.associate(found, catalog)
        new = events.select(events.events.query("is_new")["event_id"]).origins["time"]
        assert len(events.events) == len(catalog.events) + len(new)
        assert (dh.matched(true, new) >= 0).sum() == others
    # A place is not needed for that.
    origins = ex.catalog.origins
    origins.loc[~origins["event_id"].isin(half.events["event_id"]), "depth"] = np.nan
    with pytest.warns(EventSkippedWarning, match=r"^4 event\(s\) have no"):
        unplaced = detect.associate(found, ex.catalog.replace(origins=origins))
    assert len(unplaced.events) == len(events.events)
    # The largest time difference counts as within it, on both sides.
    own = detections[detections["time"] == detections["event_time"]]
    for seconds, count in ((-1.0, 0), (1.0, 0), (-1.001, 8), (1.001, 8)):
        moved = own.assign(time=own["time"] + pd.Timedelta(seconds=seconds))
        assert len(detect.associate(moved, ex.catalog).events) == 8 + count
    # (Exactly: in seconds 7.002 + 1 < 8.002, and over years they lose digits.)
    pair = ex.catalog.select(ex.catalog.events["event_id"][:2])
    own, origins = own[own["event_id"] == pair.events["event_id"][1]], pair.origins
    for gap in ("8.002s", "1000 days 00:00:00.1"):
        known = origins["time"][0] + pd.Timedelta(gap)
        both = pair.replace(origins=origins.assign(time=[origins["time"][0], known]))
        for ms, new in ((-1001, True), (-1000, False), (1000, False), (1001, True)):
            shift = pd.Timedelta(ms, "ms")
            events = detect.associate(own.assign(time=own["time"] + shift), both)
            assert events.origins["time"][2:].tolist() == [known + shift] * new
    # The detections of two days, one after the other, are those of one scan, and
    # those of two sets of detectors go together.
    whole = detect.associate(detections, ex.catalog)
    days = [detections[:40], detections[40:].reset_index(drop=True)]
    parts = [records.select(station=of) for of in ("S000", ["S001", "S002"])]
    sets = [detect.scan(x, dh.make(ex.catalog, x, x, min_cc=0.5)) for x in parts]
    for tables in (days, sets):
        again = detect.associate(pd.concat(tables), ex.catalog)
        assert again.events["event_id"].tolist() == whole.events["event_id"].tolist()
    # The same detections once more add nothing.
    again = detect.associate(detections, whole)
    assert again.events["event_id"].tolist() == whole.events["event_id"].tolist()


def test_new_events_go_with_the_origins_of_the_known_ones(data, detections):
    """The detectors need not be made again of a catalog that is located since."""
    given = data[0].catalog
    later = pd.Timedelta(seconds=0.5)
    origins = given.origins.assign(depth=given.origins["depth"] + 100.0)
    moved = given.replace(
        origins=origins.assign(time=origins["time"] + later),
        magnitudes=given.magnitudes.assign(magnitude_type="Mw"),
    )
    before, after = (detect.associate(detections, x) for x in (given, moved))
    a, b = before.origins, after.origins
    assert len(a) > 8 and (b["time"] - a["time"] == later).all()
    assert (b["depth"] - a["depth"]).to_numpy() == pytest.approx(100.0)
    pd.testing.assert_series_equal(before.picks["time"], after.picks["time"])
    # The magnitudes come from those that the detectors were made of, and so does
    # their type: none where the stations have several.
    several = detections.assign(magnitude_type=detections["station"])
    several = detect.associate(several, given)
    for events, kind in ((after, "ML"), (several, "")):
        assert (events.magnitudes["magnitude_type"][8:] == kind).all()


def test_groups_of_which_some_events_have_magnitudes(data):
    """These alone count in the uncertainty and give the type."""
    ex, records, _ = data
    two = ex.catalog.magnitudes[3:5]  # (in one group at each station)
    for types, kind in ((["ML", "ML"], "ML"), (["ML", "Mw"], "")):
        catalog = ex.catalog.replace(magnitudes=two.assign(magnitude_type=types))
        made = dh.make(catalog, records, records, min_cc=0.5)
        found = detect.scan(records, made).dropna(subset="magnitude")
        assert len(found) > 8 and (found["magnitude_type"] == kind).all()
        shared = np.sqrt(magnitude_variance(made) / 2)
        assert found["magnitude_uncertainty_shared"].to_numpy() == pytest.approx(shared)


@pytest.mark.parametrize("kind", ["tables", "obspy", "pydantic"])
def test_new_events_are_marked(data, detections, kind, tmp_path):
    """In a catalog of the kind that was given, and in a file of it. To the next call
    they are known."""
    given = as_kind(data[0].catalog, kind)
    events = detect.associate(detections, given)
    assert object_kind(events) == kind
    is_new = to_tables(events).events["is_new"]
    assert not is_new[:8].any() and is_new[8:].all() and len(is_new) > 8
    write_events(events, tmp_path / "found.xml")
    read = read_events(tmp_path / "found.xml")
    assert read.events["is_new"].tolist() == is_new.tolist()
    again = to_tables(detect.associate(detections, events)).events["is_new"]
    assert len(again) == len(is_new) and not again.any()
    assert to_tables(events).events["is_new"].tolist() == is_new.tolist()
    # One that was moved by more than the largest time difference doesn't come twice.
    tables = to_tables(events)
    origins = tables.origins
    origins.loc[8, "time"] += pd.Timedelta(seconds=2)
    late = as_kind(tables.replace(origins=origins), kind)
    with pytest.raises(ValueError, match=r"^1 event id\(s\) appear in more than one"):
        detect.associate(detections, late)


@pytest.mark.parametrize("kind", ["obspy", "pydantic"])
def test_known_events_keep_what_no_table_has(data, detections, kind):
    given, kit = as_kind(data[0].catalog, kind), _objects.kit(kind)
    given.description, first = "a swarm", given.events[0]
    note = {"text": "mine", "creation_info": kit.new("CreationInfo", author="me")}
    first.comments.append(kit.new("Comment", **note))
    marked = (first, first.picks[0]) if kind == "obspy" else ()
    for obj in marked:
        obj.extra = AttribDict(mine={"value": "1", "namespace": "http://my.own"})
    before = copy.deepcopy(given)
    events = detect.associate(detections, given)
    assert events.description == "a swarm" and len(events.events) > 8
    assert events.events[:8] == given.events and given == before
    copied = events.events[0]
    for obj in (copied, copied.picks[0])[: len(marked)]:
        assert obj.extra.mine.value == "1"
    # One event is a catalog too.
    like = detections[detections["event_id"] == first.resource_id.id]
    events = detect.associate(like, first)
    assert type(events) is type(given) and events.events[0] == first


def test_the_statistic_checks_the_waveforms():
    t = np.arange(50) / 50.0
    wave = np.sin(2 * np.pi * 4 * t)
    basis = (wave / np.linalg.norm(wave)).reshape(1, 1, -1)
    record = np.concatenate([np.zeros(30), wave, np.zeros(30)])
    c = dh.statistic(record, basis)
    assert c.shape == (61,) and c.argmax() == 30
    assert c[30] == pytest.approx(1.0)
    np.testing.assert_array_equal(dh.statistic([record], basis), c)
    with pytest.raises(ValueError, match="orthonormal"):
        dh.statistic(record, 2 * basis)
    with pytest.raises(ValueError, match="finite"):
        dh.statistic(np.where(record == 0, np.nan, record), basis)
    with pytest.raises(ValueError, match="1 channels of at least 50 samples"):
        _xcorr.subspace_statistic(np.zeros((2, 90)), basis, np.array([0, 1]))
    # A sample far larger than all others hides no window without it.
    record[0] = 2.0**31
    c = dh.statistic(record, basis)
    assert c.argmax() == 30 and c[30] == pytest.approx(1.0)
