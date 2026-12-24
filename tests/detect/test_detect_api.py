"""The functions of seis.detect: what they take, refuse and warn of, and what
changes nothing."""

from __future__ import annotations

import dataclasses
import io
import warnings
from pathlib import Path

import detect_helpers as dh
import numpy as np
import pandas as pd
import pytest
from seis._seis import xcorr as _xcorr
from shared import run_with_threads

import seis
from seis import detect, examples
from seis.core.tables import to_catalog
from seis.exceptions import SeisError
from seis.warnings import EventSkippedWarning, MissingWaveformWarning
from seis.waveform import correlation_differential_times

SCRIPT = """
import pickle
import detect_helpers as dh
from seis import detect

ex, records, detectors = dh.swarm(n_stations=2)
found = detect.scan(records, detectors)
events = detect.associate(found, detectors)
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
    made = detect.make_detectors(ex.catalog, records, records, **options)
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
        ({"false_alarm_rate": 0.0}, "false_alarm_rate: must be above 0 and at most"),
        ({"false_alarm_rate": np.nan}, "false_alarm_rate: must be above 0"),
        ({"false_alarm_rate": 1001.0}, "false_alarm_rate: must be above 0"),
        ({"min_cc": 2.0}, "min_cc"),
        ({"max_lag": -1.0}, "max_lag"),
    ],
)
def test_parameters_out_of_range(data, options, message):
    ex, records, _ = data
    with pytest.raises(ValueError, match=message):
        dh.make(ex.catalog, records, **options)


def test_other_parameters_out_of_range(data, detections):
    _, records, detectors = data
    with pytest.raises(ValueError, match="min_separation"):
        detect.scan(records, detectors, min_separation=-1.0)
    for stations in (0, 4):
        with pytest.raises(ValueError, match="min_stations: must be 1 to 3, the num"):
            detect.associate(detections, detectors, min_stations=stations)
    with pytest.raises(ValueError, match="max_time_difference"):
        detect.associate(detections, detectors, max_time_difference=0.0)
    for column in ("cc", "statistic"):
        with pytest.raises(ValueError, match=column):
            detect.associate(detections.drop(columns=column), detectors)
    with pytest.raises(ValueError, match="other detectors"):
        detect.associate(detections.assign(detector=99), detectors)
    with pytest.raises(ValueError, match="don't have"):
        detect.associate(detections.assign(event_id="none"), detectors)
    slow = records.resample(time=20.0)
    with pytest.raises(ValueError, match="its detectors 40"):
        detect.scan(slow, detectors)
    mixed = seis.spool([*records, *slow.select(channel="*")])
    with pytest.raises((ValueError, SeisError), match="Hz"):
        detect.scan(mixed, detectors)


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
    events = detect.associate(detections, detectors)
    mixed = detections.iloc[rng.permutation(len(detections))]
    again = detect.associate(mixed, detectors)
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
    theory = dh.thresholds(detectors)
    with pytest.raises(ValueError, match=r"noise: no .* 17 minutes .*S000..HH\[ENZ\]"):
        dh.thresholds(detectors, two)
    with pytest.warns(MissingWaveformWarning, match="thresholds of theory"):
        ready = dh.thresholds(detectors, filled)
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
        dh.thresholds(detectors, of).table["threshold"][0]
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


def test_picks_are_of_the_instrument_that_detected():
    """The catalog event was picked on another one of the station; the new
    picks are on channels that have the waveforms."""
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
    events = detect.associate(found, made, min_stations=1)
    new = events.picks.iloc[len(ex.catalog.picks) :]
    codes = new.set_index("phase_hint")[["location", "channel"]]
    assert codes.loc["P"].tolist() == ["10", "EHZ"]
    assert codes.loc["S"].tolist() == ["10", "EHN"]
    pairs = correlation_differential_times(events, seis.spool([record, first, later]))
    assert len(pairs) == 2
    # A pick that names no channel is on the vertical one for P, and for S on a
    # horizontal one.
    bare = ex.catalog.replace(picks=ex.catalog.picks.assign(channel=""))
    events = detect.associate(
        found, dataclasses.replace(made, catalog=bare), min_stations=1
    )
    new = events.picks.iloc[len(bare.picks) :].set_index("phase_hint")
    assert new["channel"].to_dict() == {"P": "EHZ", "S": "EHE"}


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
    found = detect.scan(later, made)
    made = dataclasses.replace(made, catalog=located)
    events = detect.associate(found, made, min_stations=1)
    assert events.picks["phase_hint"].tolist() == ["P", "S", "P"]
    with pytest.raises(ValueError, match="none of the 0 S picks"):
        dh.make(located, record, phase="S")


def test_thresholds(data):
    _, records, detectors = data
    assert detectors.table["threshold"].between(0.0, 1.0, inclusive="neither").all()
    fewer = dh.thresholds(detectors, records, 0.1)
    more = dh.thresholds(detectors, records, 10.0)
    assert (fewer.table["threshold"] > detectors.table["threshold"]).all()
    assert (more.table["threshold"] < detectors.table["threshold"]).all()
    short = records.select(
        time=(None, records[0].get_array("time")[0] + np.timedelta64(600, "s"))
    )
    for none in (short, []):
        with pytest.raises(ValueError, match="noise: no detector has the 17 minutes"):
            dh.thresholds(detectors, none)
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
        ready = dh.thresholds(detectors, records)
    here = ready.table["station"] == "S000"
    theory = dh.thresholds(detectors).table["threshold"]
    assert (ready.table["threshold"][here] < theory[here]).all()
    assert (ready.table["threshold"][~here] == theory[~here]).all()


def test_detections_read_from_a_file(data, detections):
    """pandas leaves the times as text, and makes a number of the id 1, 1.0 in a
    column with a gap."""
    detectors = data[2]
    number = {e: str(i) for i, e in enumerate(detectors.catalog.events["event_id"])}

    def numbered(table):
        return table.assign(event_id=table["event_id"].map(number))

    names = ("events", "origins", "picks", "magnitudes", "arrivals")
    tables = {name: numbered(getattr(detectors.catalog, name)) for name in names}
    made = dataclasses.replace(
        detectors,
        catalog=detectors.catalog.replace(**tables),
        events=numbered(detectors.events),
    )
    found = numbered(detections)
    read = pd.read_csv(io.StringIO(found.to_csv(index=False)))
    assert read["event_id"].dtype == np.int64 and read["time"].dtype == "str"
    origins = [detect.associate(x, made).origins for x in (found, read)]
    columns = ["event_id", "time", "latitude", "longitude", "depth"]
    pd.testing.assert_frame_equal(*(x[columns] for x in origins))
    with pytest.raises(ValueError, match=r"^cannot read '01\.03\.2007' as a time"):
        detect.associate(found.assign(time="01.03.2007"), made)
    read.loc[:1, "time"] = np.nan
    with pytest.warns(
        EventSkippedWarning, match=r"^2 detection\(s\) without a time, or"
    ):
        detect.associate(read, made)
    with pytest.raises(ValueError, match=r"^detections\.event_id: must be text, got"):
        detect.associate(found.astype({"event_id": float}), made)


def test_events_without_magnitudes_or_origins(data, detections):
    ex, records, _ = data
    bare = ex.catalog.replace(magnitudes=ex.catalog.magnitudes.iloc[:0])
    made = dh.make(bare, records, records, min_cc=0.5)
    found = detect.scan(records, made)
    pd.testing.assert_series_equal(found["time"], detections["time"])
    assert found[["magnitude", "magnitude_uncertainty"]].isna().all(axis=None)
    events = detect.associate(found, made)
    assert len(events.events) > 8 and not len(events.magnitudes)

    lost = ex.catalog.events["event_id"].iloc[0]
    some = ex.catalog.origins[ex.catalog.origins["event_id"] != lost]
    made = dataclasses.replace(made, catalog=bare.replace(origins=some))
    if (found["event_id"] == lost).any():
        with pytest.warns(EventSkippedWarning, match="without an origin"):
            detect.associate(found, made)
    none = bare.replace(origins=ex.catalog.origins.iloc[:0])
    made = dataclasses.replace(made, catalog=none)
    with pytest.warns(EventSkippedWarning, match="without an origin"):
        assert detect.associate(found, made) is none


def test_events_of_stations(data, detections):
    ex, _, detectors = data
    pairs = detect.associate(detections, detectors, min_stations=2)
    threes = detect.associate(detections, detectors, min_stations=3)
    assert 8 < len(threes.events) <= len(pairs.events)
    assert detect.associate(detections.iloc[:0], detectors) is ex.catalog
    ones = detect.associate(detections, detectors, min_stations=1)
    new = ones.origins.iloc[8:]
    alone = new["associated_station_count"] == 1
    assert alone.any() and new["time_uncertainty"][alone].isna().all()
    # The time of a detection is that of a sample, so stations that agree know it to
    # the rounding.
    assert new["time_uncertainty"].min() > 0.99 / (np.sqrt(12) * dh.RATE)
    one = detections.iloc[[0, 0]].assign(detector=[0, 0])
    first = detectors.events.query("detector == 0").iloc[0]
    other = detectors.events.query(
        "detector != 0 and event_id == @first.event_id"
    ).iloc[0]
    day = pd.Timedelta(days=1)
    one = one.assign(
        detector=[0, other["detector"]],
        event_id=first["event_id"],
        time=[first["time"] + day, other["time"] + day],
    )
    (made,) = detect.associate(one, detectors).origins.iloc[8:].itertuples()
    assert made.time_uncertainty == pytest.approx(1 / (np.sqrt(12) * dh.RATE))
    # Two detections of a station within the time are not two stations.
    twice = pd.concat([detections[detections["station"] == "S000"]] * 2)
    twice["time"] += pd.to_timedelta(np.arange(len(twice)) % 2 * 0.1, unit="s")
    assert detect.associate(twice, detectors) is ex.catalog


def test_which_events_are_known(data, detections):
    """Those that the detectors were made of. The others of a catalog come back as
    new ones, which their author tells from those that were given."""
    ex, records, detectors = data
    half = ex.catalog.select(ex.catalog.events["event_id"][::2])
    made = dh.make(half, records, records)
    found = detect.associate(detect.scan(records, made), made)
    new = found.select(found.events.query("author == 'seis/detect'")["event_id"])
    assert len(found.events) == len(half.events) + len(new.events)
    true = ex.truth["time"][ex.truth["known"]]
    assert (dh.matched(true, new.origins["time"]) >= 0).sum() == 4
    # The detections of two days, one after the other, are those of one scan.
    whole = detect.associate(detections, detectors)
    new = whole.events.query("author == 'seis/detect'")
    assert len(new) == len(whole.events) - 8
    days = [detections[:40], detections[40:].reset_index(drop=True)]
    again = detect.associate(pd.concat(days), detectors)
    assert again.events["event_id"].tolist() == whole.events["event_id"].tolist()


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
