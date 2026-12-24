"""Subspace detection against known truth: false alarms on noise, the sizes of
the events found, magnitudes, picks and events. The numbers of the about page
are from longer runs of the same."""

from __future__ import annotations

import detect_helpers as dh
import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

import seis
from seis import detect, examples
from seis.core.geo import gps2dist_azimuth
from seis.core.traveltime import first_arrival
from seis.detect import _law

pytestmark = pytest.mark.filterwarnings("ignore::seis.warnings.MissingWaveformWarning")

STATIONS = ("S000", "S001")


def one_event():
    """The records of one event, their detector and the window on the event."""
    ex = examples.make_swarm(1, 0, 1, duration=180.0)
    detectors = dh.make(ex.catalog, ex.waveforms)
    return ex, detectors, detectors.waveforms[0][0][::-1]


@pytest.mark.parametrize(
    ("kind", "fitted", "theory"),
    [
        # (of as many as were asked for)
        ("white", (0.7, 1.3), (0.0, 0.3)),
        ("coloured", (0.4, 1.3), (0.0, 0.3)),
        ("traffic", (1.0, 3.0), (0.3, 5.0)),
    ],
)
def test_false_alarms(kind, fitted, theory):
    ex, records, _ = dh.swarm(n_hidden=0, n_stations=2, duration=3600.0)
    made = dh.make(ex.catalog, records, min_cc=0.3)
    rng, rate, days = np.random.default_rng(1), 50.0, 3
    ready = [
        detect.set_thresholds(made, noise, false_alarm_rate=rate)
        for noise in (dh.noise_records(rng, kind, STATIONS), None)
    ]
    found = [[], []]
    for day in range(days):
        noise = dh.noise_records(rng, kind, STATIONS, first=day + 1)
        for one, detectors in zip(found, ready, strict=True):
            one.append(detect.scan(noise, detectors))
    for one, (low, high) in zip(found, (fitted, theory), strict=True):
        rates = pd.concat(one)["false_alarm_rate"]
        assert (rates <= rate * (1 + 1e-9)).all()
        # The rates of the detections say the same of a higher threshold.
        for asked in (rate, rate / 5):
            expected = asked * days * len(STATIONS)
            chance = 3 * np.sqrt(expected)
            count = (rates <= asked).sum()
            assert low * expected - chance <= count <= high * expected + chance


def test_false_alarms_with_a_channel_filled():
    """The statistic is that of the other channels. Without one that had much of
    the noise and little of the events, thresholds of all channels give far too
    many false alarms, and those of noise without it as many as were asked for."""
    ex, _, _ = one_event()
    # (Z, N, E)
    weak, noisy, lost = (np.array([1.0, 1.0, x])[:, None] for x in (0.5, 2.0, np.nan))
    record = ex.waveforms[0]
    record = record.update(data=weak * record.data)
    made = dh.make(ex.catalog, record)
    rng, rate, days = np.random.default_rng(1), 50.0, 2
    noise = [noisy * dh.noise(rng, "white", dh.DAY) for _ in range(days + 1)]
    counts = []
    for first in (noise[0], np.nan_to_num(lost) * noise[0]):
        ready = detect.set_thresholds(
            made, dh.patch(first, "S000"), false_alarm_rate=rate
        )
        found = [
            detect.scan(dh.patch(lost * x, "S000"), ready, fill_value=0.0)
            for x in noise[1:]
        ]
        counts.append(sum(map(len, found)))
    expected = rate * days
    chance = 3 * np.sqrt(expected)
    assert counts[0] > 10 * expected
    assert 0.7 * expected - chance <= counts[1] <= 1.3 * expected + chance


def test_theory_holds_for_noise_of_the_spectrum_of_the_events():
    """At one place of the window Harris's beta distribution, and over a record
    Rice's rate of crossings, of which samples see most but not all."""
    rng = np.random.default_rng(2)
    size, d = 360, 3
    windows = dh.noise(rng, "white", 200 * size).reshape(3, 200, size).swapaxes(0, 1)
    windows = windows - windows.mean(axis=-1, keepdims=True)
    basis = np.linalg.qr(windows[:d].reshape(d, -1).T)[0].T.reshape(d, 3, size)
    law = _law.theoretical(basis, windows, dh.RATE)
    c = dh.statistic(dh.noise(rng, "white", 4_000_000), basis)
    for probability in (1e-2, 1e-3):
        level = beta.isf(probability, law.a, law.b)
        assert (c > level).mean() == pytest.approx(probability, rel=0.35)
    level = law.level(2000.0)
    rises = ((c[1:] >= level) & (c[:-1] < level)).sum() / (len(c) / dh.DAY)
    assert 0.6 * 2000.0 < rises < 1.1 * 2000.0


def stalta(record, sta=40, lta=1200):
    """STA/LTA of the energy of all channels, the short window after the long
    one."""
    energy = np.cumsum(np.pad((record**2).sum(axis=0), (1, 0)))
    short, long = ((energy[n:] - energy[:-n]) / n for n in (sta, lta))
    n = len(long) - sta
    return short[lta : lta + n] / long[:n]


def test_smaller_events_than_one_template_and_an_energy_trigger():
    """Each at the threshold that gives 20 false alarms a day on a day of noise
    of its own."""
    rate, sizes = 20.0, []
    for seed in range(3):
        ex = examples.make_swarm(
            8, 200, 1, duration=6 * 3600.0, noise_level=3e-7, seed=seed
        )
        records, truth = dh.filtered(ex.waveforms), ex.truth
        arrival = dh.arrivals(ex)["S000"]
        quiet = dh.filtered(
            examples.make_swarm(1, 0, 1, duration=86400.0, noise_level=3e-7).waveforms
        )
        hidden = ~truth["known"].to_numpy()

        def size(times, before=0.5, after=0.5, *, truth=truth, arrival=arrival):
            near = (times.to_numpy()[:, None] - arrival.to_numpy()) / np.timedelta64(
                1, "s"
            )
            found = ((near > -before) & (near < after)).any(axis=0)
            hidden = ~truth["known"].to_numpy()
            return dh.half_found(truth["magnitude"][hidden], found[hidden])

        first = ex.catalog.select(ex.catalog.events["event_id"][:1])
        for catalog in (ex.catalog, first):
            made = dh.make(catalog, records, min_cc=0.5)
            made = detect.set_thresholds(made, quiet, false_alarm_rate=rate)
            sizes.append(size(detect.scan(records, made)["time"]))
        noise = np.concatenate([stalta(p.data) for p in quiet])
        largest = noise[: len(noise) // 200 * 200].reshape(-1, 200).max(axis=1)
        level = np.sort(largest)[-round(rate)]
        whole = records[0]
        c = stalta(whole.data)
        on = np.flatnonzero((c[1:] >= level) & (c[:-1] < level)) + 1 + 1200
        assert hidden.sum() == 200
        times = pd.Series(whole.get_coord("time").values[on])
        sizes.append(size(times, 1.5, 6.0))
    subspace, one, energy = np.reshape(sizes, (-1, 3)).mean(axis=0)
    assert subspace < one - 0.05
    assert subspace < energy - 0.05


@pytest.mark.parametrize("min_cc", [1.0, 0.5], ids=["events", "groups"])
def test_events_of_a_swarm(min_cc):
    """Every event is a true one, most of the small ones are among them, and
    times, picks and magnitudes are as far off as they say."""
    ex, records, detectors = dh.swarm(min_cc, n_hidden=40, seed=3)
    before = dh.filtered(examples.make_swarm(1, 0).waveforms)
    detectors = detect.set_thresholds(detectors, before)
    truth = ex.truth
    detections = detect.scan(records, detectors)
    catalog = detect.associate(detections, ex.catalog, min_stations=3)
    assert (
        catalog.events["event_id"][:8].tolist()
        == ex.catalog.events["event_id"].tolist()
    )
    new = catalog.select(catalog.events["event_id"][8:])
    origins = new.origins
    event = dh.matched(origins["time"], truth["time"])
    assert (event >= 0).all() and len(set(event)) == len(event)
    found, hidden = truth.index.isin(event), ~truth["known"]
    assert not found[truth["known"]].any()
    assert found[hidden & (truth["magnitude"] > 0.0)].all()
    assert found[hidden].mean() > 0.5
    true = truth.loc[event].reset_index(drop=True)
    off = (origins["time"].to_numpy() - true["time"]).dt.total_seconds()
    assert off.std() < 0.05 and abs(off.mean()) < 0.03

    magnitudes = new.magnitudes.set_index("event_id").loc[origins["event_id"]]
    z = (magnitudes["magnitude"].to_numpy() - true["magnitude"]) / magnitudes[
        "magnitude_uncertainty"
    ].to_numpy()
    assert (magnitudes["magnitude_type"] == "ML").all()
    assert 0.5 < np.sqrt((z**2).mean()) < 1.4

    stations = ex.inventory.stations.set_index("station")
    by_event = true.set_index(origins["event_id"])
    z = []
    for pick in new.picks.itertuples():
        event, station = by_event.loc[pick.event_id], stations.loc[pick.station]
        distance = gps2dist_azimuth(
            event["latitude"],
            event["longitude"],
            station["latitude"],
            station["longitude"],
        )[0]
        time = first_arrival(ex.model, event["depth"], distance, pick.phase_hint)[0]
        off = (pick.time - event["time"]).total_seconds() - time
        z.append(off / pick.uncertainty)
    assert set(new.picks["phase_hint"]) == {"P", "S"}
    # (but for a few of the smallest, which are a cycle off)
    assert np.mean(np.abs(z) < 1.0) > 0.6
    assert np.mean(np.abs(z) < 2.0) > 0.9


def test_overlapping_events():
    """Two events 3 s apart in windows of 9 s, one three times as large."""
    ex, records, detectors = dh.swarm(n_hidden=0, n_stations=2, noise_level=2e-8)
    station = dh.arrivals(ex)["S000"]
    known = ex.catalog.events["event_id"].tolist()
    whole = records[0]
    at = round((station[0] - whole.get_coord("time").values[0]).total_seconds() * 40)
    event = np.array(whole.data[:, at - 80 : at + 800])
    rng = np.random.default_rng(0)
    data = 1e-9 * dh.noise(rng, "white", 40 * 600)
    data[:, 4000:4880] += event
    data[:, 4120:5000] += event / 3
    found = detect.scan(dh.patch(data, "S000"), detectors)
    times = dh.NOISE_START + (np.array([4080, 4200]) * 25).astype("timedelta64[ms]")
    assert dh.matched(found["time"], times).tolist() == [0, 1]
    assert set(found["event_id"]) <= set(known)
    size = ex.truth["magnitude"][0] - np.array([0.0, np.log10(3.0)])
    assert found["magnitude"].to_numpy() == pytest.approx(size, abs=0.25)


def test_a_magnitude_after_another_event():
    """The one before fills one of the ten windows that say how strong the noise is.
    Both are half like the known event, whose detector leaves half of their energy:
    that is no noise."""
    ex, detectors, event = one_event()
    rng, n, every = np.random.default_rng(42), 40, 4400
    other = rng.standard_normal(event.shape)
    other -= other.mean(axis=1, keepdims=True)
    other -= (other * event).sum() / (event**2).sum() * event
    half = (event + other * np.linalg.norm(event) / np.linalg.norm(other)) / 2**0.5
    quiet = dh.patch(1e-7 * rng.standard_normal((3, 4 * 144000)), "S000")
    detectors = detect.set_thresholds(detectors, quiet)
    data, sizes = 1e-7 * rng.standard_normal((3, n * every)), np.array([1.0, 0.5])
    for at in range(3600, n * every, every):
        for begin, size in zip((at, at + 400), sizes, strict=True):
            data[:, begin : begin + 360] += size * half
    found = detect.scan(dh.patch(data, "S000"), detectors)
    assert len(found) == 2 * n
    off = found["magnitude"].to_numpy().reshape(n, 2) - np.log10(sizes)
    off -= ex.catalog.magnitudes["magnitude"].iloc[0]
    assert off.mean(axis=0) == pytest.approx([0.0, 0.0], abs=0.01)


@pytest.mark.parametrize(
    ("kind", "size"),
    [("white", 0.1), ("white", 1.0), ("coloured", 0.05), ("growing", 0.1)],
)
def test_the_uncertainty_of_one_magnitude_in_noise(kind, size):
    """The noise is uncorrelated with the event only on average, and its energy is
    not that of the windows before. In coloured noise it changes by more; noise that
    doubles within an hour changes no more than other noise from one window to the
    next."""
    ex = examples.make_swarm(1, 0, 1, duration=180.0, noise_level=1e-12)
    detectors = dh.make(ex.catalog, ex.waveforms)
    event = detectors.waveforms[0][0][::-1]
    rng, n, every = np.random.default_rng(42), 300, 1200

    def noise(count):
        x = rng.standard_normal((3, count))
        if kind == "coloured":
            x = dh.noise(rng, kind, count)
        elif kind == "growing":
            x *= 2.0 ** (np.arange(count) / 144000)
        return 1e-7 * x / x[:, :every].std()

    detectors = detect.set_thresholds(detectors, dh.patch(noise(4 * 144000), "S000"))
    data = noise(n * every)
    for at in range(480, n * every, every):
        data[:, at : at + 360] += size * event
    found = detect.scan(dh.patch(data, "S000"), detectors)
    assert len(found) == n
    off = (
        found["magnitude"] - ex.catalog.magnitudes["magnitude"].iloc[0] - np.log10(size)
    )
    z = off / found["magnitude_uncertainty"]
    assert np.sqrt((z**2).mean()) == pytest.approx(1.0, rel=0.25)


def test_a_known_event_in_noise():
    """The noise is no part of the amplitude of a known event. Here it has half of
    the energy of the window: magnitudes from all of it would be 0.15 too small."""
    ex, _, event = one_event()
    rng, at, day = np.random.default_rng(42), 4000, pd.Timedelta(days=1)
    pick, known = (
        ex.catalog.picks["time"].iloc[0],
        ex.catalog.magnitudes["magnitude"].iloc[0],
    )
    weak = event / np.linalg.norm(event) * 1e-7 * event.size**0.5
    still = 1e-7 * rng.standard_normal((3, 8000))

    def record(size, of=weak, start=pick):
        data = still.copy()
        data[:, at : at + 360] += size * of
        return dh.patch(data, "S000", (start - (at + 40) * pd.Timedelta("25ms")).asm8)

    made = dh.make(ex.catalog, record(1.0))
    assert made.events["amplitude"][0] == pytest.approx(np.linalg.norm(weak), rel=0.05)
    (found,) = detect.scan(record(10.0, start=pick + day), made).itertuples()
    assert found.magnitude == pytest.approx(known + 1.0, abs=0.03)
    # The event itself has its own magnitude: the noise is taken off both sides.
    (found,) = detect.scan(record(1.0), made).itertuples()
    assert found.magnitude == pytest.approx(known, abs=1e-9)
    # Without a whole window before the event nothing is known of the noise.
    short = record(1.0).select(time=(pick - pd.Timedelta(seconds=2), None))
    made = dh.make(ex.catalog, short)
    whole = np.linalg.norm(made.waveforms[0])
    assert made.events["amplitude"][0] == pytest.approx(whole, rel=1e-12)
    # One that is not above the noise gives no magnitude.
    quieter = record(-0.5, still[:, at : at + 360])
    made = dh.make(ex.catalog, quieter)
    assert made.events["amplitude"].isna().all()
    (found,) = detect.scan(quieter, made).itertuples()
    assert found.statistic == pytest.approx(1.0)
    assert np.isnan(found.magnitude) and np.isnan(found.magnitude_uncertainty)


def test_an_exchanged_sensor():
    """One of twice the gain gives the same detections, with magnitudes too
    large by its logarithm if the records are not divided by it; one with other
    channel codes has no detectors."""
    ex, records, detectors = dh.swarm(n_stations=2)
    plain = detect.scan(records, detectors)
    # (a minute after an event and before the next)
    times = ex.truth["time"]
    exchange = times[(-times.diff(-1)).dt.total_seconds() > 120.0].iloc[2]
    exchange += pd.Timedelta(seconds=60)
    halves = [
        dh.patch(gain * p.data[:, part], p.get_array("station")[0], time[part][0])
        for p in records
        for time in [p.get_array("time")]
        for gain, part in ((1.0, time < exchange), (2.0, time >= exchange))
    ]
    found = detect.scan(seis.spool(halves), detectors)
    same = ["detector", "station", "time", "event_id"]
    pd.testing.assert_frame_equal(found[same], plain[same])
    late = found["time"] > exchange
    assert late.any() and not late.all()
    more = found["magnitude"] - plain["magnitude"]
    assert more[late].to_numpy() == pytest.approx(np.log10(2.0), abs=0.02)
    assert more[~late].to_numpy() == pytest.approx(0.0, abs=0.02)

    other = [dh.patch(records[0].data, "S000", instrument="EH")]
    with pytest.raises(ValueError, match=r"none are of an instrument .*: XX.S000..HH"):
        detect.scan(seis.spool(other), detectors)
