"""`seis.waveform.correlation_differential_times` and its array form:
synthetic truth, ObsPy's cross-correlation functions as the oracle, the
relocation programs' inputs, and dt.cc files."""

from __future__ import annotations

import itertools
import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from obspy.signal.cross_correlation import (
    correlate_template,
    xcorr_max,
    xcorr_pick_correction,
)
from shared import make_synthetic
from waveform_helpers import RATE, dataset_with_waveforms, shifted_pair

import seis.io as sio
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.waveform as wf
from seis import locate
from seis.core import to_obspy
from seis.core._relative import (
    DT_COLUMNS,
    catalog_differential_times,
    check_differential_times,
    pick_pairs,
    travel_time_differences,
)
from seis.core.stations import channel_table
from seis.examples import DEFAULT_MODEL
from seis.warnings import MissingWaveformWarning, StationPositionWarning

KEYS = ["event_id_1", "event_id_2", "network", "station", "phase"]
#: The columns of a correlation table, in the order of the shared schema.
XCORR_COLUMNS = [
    *DT_COLUMNS,
    *("cc", "pick_id_1", "pick_id_2", "lag", "n_components"),
]


def single_picks(records) -> tuple[obspy.Catalog, obspy.Stream]:
    """An event for each of ``records``, ``(samples, rate, time of its P pick
    after the first sample (s))``, a day apart at one place."""
    events, traces = [], []
    for k, (data, rate, at) in enumerate(records):
        start = obspy.UTCDateTime(2024, 1, 1) + 86_400 * k
        header = {"network": "XX", "station": "A", "channel": "HHZ"}
        header |= {"sampling_rate": rate, "starttime": start}
        traces.append(obspy.Trace(data, header))
        origin = obspy.core.event.Origin(
            time=start, latitude=0.0, longitude=0.0, depth=0.0
        )
        wave = obspy.core.event.WaveformStreamID(seed_string="XX.A..HHZ")
        p = obspy.core.event.Pick(time=start + at, waveform_id=wave, phase_hint="P")
        arrival = obspy.core.event.Arrival(pick_id=p.resource_id, phase="P")
        origin.arrivals = [arrival]
        events.append(obspy.core.event.Event(origins=[origin], picks=[p]))
    return obspy.Catalog(events), obspy.Stream(traces)


def arrays(a, b, i1=300.0, i2=300.0, **kw):
    return wf.correlation_differential_times_arrays(
        [a, b], RATE, [0], [i1], [1], [i2], **kw
    )


def bandpass(x, freqmin=1.0, freqmax=15.0):
    """``x`` (at `RATE`) through a zero-phase Butterworth bandpass."""
    tr = obspy.Trace(x, header={"sampling_rate": RATE})
    return tr.filter("bandpass", freqmin=freqmin, freqmax=freqmax, zerophase=True).data


# ----------------------------------------------------------------- truth


@pytest.mark.parametrize("shift", [0.0137, -0.0421, 0.0, 0.0999])
@pytest.mark.parametrize("filtered", [False, True])
@pytest.mark.parametrize(("noise", "samples"), [(0.0, 0.005), (0.05, 0.2)])
def test_known_shift_of_noisy_copies(shift, filtered, noise, samples):
    """A wavelet and a delayed copy, as recorded or filtered first: the
    delay to 0.005 sample without noise, 0.2 sample with noise at 5 % of
    the peak in both."""
    a, b = shifted_pair(shift, noise=noise, seed=7)
    if filtered:
        a, b = bandpass(a), bandpass(b)
    out = arrays(a, b, pre=0.5, post=0.8, max_lag=0.2)
    assert out["status"].tolist() == [0]
    assert abs(out["lag"][0] - shift) < samples / RATE
    assert 0.9 < out["cc"][0] <= 1.0
    # dt: the travel-time difference less the lag.
    out = arrays(a, b, pre=0.5, post=0.8, travel_time_1=[4.0], travel_time_2=[3.5])
    np.testing.assert_allclose(out["dt"], 0.5 - out["lag"], rtol=0, atol=1e-12)


def test_subsample_picks_enter_the_lag():
    """The same arrival picked at fractional samples: dt does not change."""
    a, b = shifted_pair(0.031, noise=0.0)
    base = arrays(a, b)
    for frac in (0.25, 0.5, -0.4):
        moved = arrays(a, b, i2=300.0 + frac)
        assert moved["lag"][0] == pytest.approx(base["lag"][0] - frac / RATE, abs=1e-9)


def test_cosine_interpolation_beats_the_parabola():
    """At 4 samples per period a parabola pulls towards whole samples; the
    cosine does not (the reason for the choice)."""
    freq = RATE / 4
    t = np.arange(600) / RATE
    errors = []
    for shift in np.linspace(-0.4, 0.4, 9) / RATE:
        a = np.exp(-(((t - 3.0) * 4.0) ** 2)) * np.cos(2 * np.pi * freq * (t - 3.0))
        tb = t - 3.0 - shift
        b = np.exp(-((tb * 4.0) ** 2)) * np.cos(2 * np.pi * freq * tb)
        out = arrays(a, b, pre=0.5, post=0.5, max_lag=0.05)
        errors.append(abs(out["lag"][0] - shift) * RATE)
        cc = correlate_template(b[245:356], a[250:351], normalize="full")
        k = int(np.argmax(cc))
        ym, y0, yp = cc[k - 1 : k + 2]
        vertex = 0.5 * (ym - yp) / (ym - 2 * y0 + yp)
        if abs(shift) * RATE > 0.15:
            assert abs(k - 5 + vertex - shift * RATE) > 3 * errors[-1]
    assert max(errors) < 0.02


def test_synthetic_catalog_dt_is_the_true_travel_time_difference():
    noisy, st, exact, _ = dataset_with_waveforms(noise=0.0, pick_noise=0.03)
    out = wf.correlation_differential_times(noisy, st)
    truth = catalog_differential_times(exact)
    assert list(out.columns) == XCORR_COLUMNS
    assert len(out) == len(truth) > 50
    m = out.merge(truth, on=KEYS, suffixes=("", "_true"), validate="one_to_one")
    assert np.abs(m["dt"] - m["dt_true"]).max() < 1e-4  # (0.01 sample)
    noisy_ct = catalog_differential_times(noisy).merge(truth, on=KEYS)
    assert np.abs(noisy_ct["dt_x"] - noisy_ct["dt_y"]).max() > 0.05
    assert (out["kind"] == "cc").all() and (out["cc"] > 0.999).all()
    np.testing.assert_array_equal(out["weight"], out["cc"] ** 2)
    assert set(out.loc[out["phase"] == "S", "n_components"]) == {2}
    assert set(out.loc[out["phase"] == "P", "n_components"]) == {1}
    # Rows in the order of the catalog differential times.
    order = catalog_differential_times(noisy)[KEYS]
    pd.testing.assert_frame_equal(out[KEYS], order)
    check_differential_times(out)


def test_synthetic_catalog_with_noise_and_filters():
    noisy, st, exact, _ = dataset_with_waveforms(noise=0.05)
    truth = catalog_differential_times(exact)
    filtered = st.copy().filter("bandpass", freqmin=1.0, freqmax=10.0, zerophase=True)
    for stream, kw in ((st, {}), (filtered, {}), (st, {"combine": "best"})):
        out = wf.correlation_differential_times(noisy, stream, **kw)
        m = out.merge(truth, on=KEYS, suffixes=("", "_true"))
        assert len(m) == len(truth)
        assert np.abs(m["dt"] - m["dt_true"]).max() < 0.005, kw


def test_pair_selection_and_channels():
    noisy, st, *_ = dataset_with_waveforms(n_events=4, noise=0.0)
    links = pick_pairs(noisy, max_separation=6000.0, min_observations=3)
    out = wf.correlation_differential_times(
        noisy, st, max_separation=6000.0, min_observations=3
    )
    assert len(out) == len(links.pick_1)
    # S on the vertical only (no S wavelet there: noise-free zeros, flat).
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        p_only = wf.correlation_differential_times(noisy, st, channels={"S": ""})
    assert set(p_only["phase"]) == {"P"}
    with pytest.warns(MissingWaveformWarning, match="without any record"):
        no_p = wf.correlation_differential_times(noisy, st, channels={"P": "X"})
    assert set(no_p["phase"]) == {"S"}
    best = wf.correlation_differential_times(noisy, st, combine="best")
    assert set(best["n_components"]) == {1, 2}
    for bad, match in (
        ({"Pg": "Z"}, "phases are P and S"),
        ({"S": ["N"]}, "must be a str"),
    ):
        with pytest.raises(ValueError, match=match):
            wf.correlation_differential_times(noisy, st, channels=bad)


def test_traces_are_matched_by_location_band_and_time():
    noisy, st, *_ = dataset_with_waveforms(n_events=3, n_stations=4, noise=0.0)
    full = wf.correlation_differential_times(noisy, st)
    # Another band of the same station and an extra location: ignored.
    other = st.copy()
    for tr in other:
        tr.stats.channel = "BH" + tr.stats.channel[-1]
        tr.data = tr.data[::-1].copy()
    pd.testing.assert_frame_equal(
        wf.correlation_differential_times(noisy, st + other), full
    )
    # Overlapping snippets first in the stream, holding the picks but too
    # short for the windows: the trace in which the pick is farthest from
    # its ends wins.
    snippets = obspy.Stream()
    for ev in noisy:
        for pick in ev.picks:
            letters = "Z" if pick.phase_hint == "P" else "NE"
            for tr in st.select(station=pick.waveform_id.station_code):
                inside = tr.stats.starttime < pick.time < tr.stats.endtime
                if tr.stats.channel[-1] in letters and inside:
                    snippets += tr.slice(pick.time - 0.3, pick.time + 0.2)
    pd.testing.assert_frame_equal(
        wf.correlation_differential_times(noisy, snippets + st), full
    )
    # Picks with a location: only that location's traces.
    located = to_obspy(noisy)
    for ev in located:
        for pick in ev.picks:
            pick.waveform_id.location_code = "00"
    with pytest.warns(MissingWaveformWarning, match="without any record"):
        assert len(wf.correlation_differential_times(located, st)) == 0
    for tr in st:
        tr.stats.location = "00"
    assert len(wf.correlation_differential_times(located, st)) == len(full)
    # Picks without a channel code: any band.
    for ev in located:
        for pick in ev.picks:
            pick.waveform_id.channel_code = ""
    assert len(wf.correlation_differential_times(located, st)) == len(full)


@pytest.fixture(scope="module")
def data():
    """Picks without a location and a channel, records on HH, their starts by
    event, and the times measured on them."""
    noisy, st, *_ = dataset_with_waveforms(n_events=4, n_stations=4)
    starts = [(ev.preferred_origin() or ev.origins[-1]).time - 5.0 for ev in noisy]
    noisy = to_obspy(noisy)
    for pick in (p for ev in noisy for p in ev.picks):
        pick.waveform_id.location_code = pick.waveform_id.channel_code = ""
    return noisy, st, starts, wf.correlation_differential_times(noisy, st)


def test_no_records_at_all(data):
    """All pairs are counted, none measured."""
    noisy, *_, alone = data
    with pytest.warns(MissingWaveformWarning, match="without any record"):
        out = wf.correlation_differential_times(noisy, obspy.Stream())
    assert out.empty and list(out) == list(alone)


class TestInstruments:
    """The two records of a pair come from one instrument of the station."""

    @staticmethod
    def beside(st, code, location=""):
        """The records of another instrument, on which all is 30 ms later."""
        out = st.copy()
        for tr in out:
            tr.stats.channel = code + tr.stats.channel[-1]
            tr.stats.location = location
            tr.data = np.roll(tr.data, 3)
        return out

    @staticmethod
    def of(table, event):
        """The rows with an event."""
        ids = table[["event_id_1", "event_id_2"]]
        return (ids == event.resource_id.id).any(axis=1)

    @pytest.mark.parametrize("other", [("HN", ""), ("HH", "10")])
    def test_one_for_both(self, data, other):
        """Whichever of the records holds a pick farther from its ends."""
        noisy, st, starts, alone = data
        assert set(alone["location"]) == {""}
        assert set(alone["channel"]) == {"HHZ", "HHN"}
        assert (alone["channel"].eq("HHZ") == alone["phase"].eq("P")).all()
        first = st.copy()
        for tr in first:
            if starts.index(tr.stats.starttime) % 2:
                tr.trim(tr.stats.starttime + 1)
        both = first + self.beside(st, *other)
        for records in (both, both[::-1]):
            out = wf.correlation_differential_times(noisy, records)
            pd.testing.assert_frame_equal(out, alone)

    def test_one_for_all_components(self, data):
        """That with the most components at both events."""
        noisy, st, starts, alone = data
        first = obspy.Stream(
            tr
            for tr in st
            if tr.stats.channel != "HHE" or tr.stats.starttime != starts[0]
        )
        out = wf.correlation_differential_times(noisy, first + self.beside(st, "HN"))
        assert (out["n_components"] == alone["n_components"]).all()
        moved = self.of(out, noisy[0]) & (out["phase"] == "S")
        assert set(out["channel"][moved]) == {"HNN"}
        pd.testing.assert_frame_equal(out[~moved], alone[~moved])

    def test_without_a_common_one(self, data):
        """Such pairs are not measured, and counted with their stations."""
        noisy, st, starts, alone = data
        second = self.beside(st, "HN")
        clipped = [tr for tr in st if tr.stats.starttime != starts[1]]
        clipped += [tr for tr in second if tr.stats.starttime == starts[1]]
        with pytest.warns(MissingWaveformWarning) as rec:
            out = wf.correlation_differential_times(noisy, obspy.Stream(clipped))
        left = self.of(alone, noisy[1])
        pd.testing.assert_frame_equal(out, alone[~left].reset_index(drop=True))
        (one,) = rec
        n, stations = int(left.sum()), sorted(set(alone["station"]))
        assert str(one.message) == (
            f"{n} of {len(alone)} pick pair(s) not measured: {n} at 4 station(s) "
            "whose records of the two events are of different instruments "
            f"(location, band or instrument code): XX.{', XX.'.join(stations)}"
        )

    def test_bands_of_one_sensor(self, data):
        """BH and HH are of one sensor, EH and HH are not."""
        noisy, st, starts, alone = data
        first = obspy.Stream(tr for tr in st if tr.stats.starttime == starts[0])
        rest = obspy.Stream(tr for tr in st if tr.stats.starttime != starts[0])
        broad, short = first.copy(), first.copy()
        for one, two in zip(broad, short, strict=True):
            one.stats.channel = "BH" + one.stats.channel[-1]
            two.stats.channel = "EH" + two.stats.channel[-1]
        changed = self.of(alone, noisy[0])
        out = wf.correlation_differential_times(noisy, rest + broad)
        assert set(out["channel"][changed]) == {""}
        pd.testing.assert_series_equal(out["dt"], alone["dt"])
        # (one band at both events comes first)
        out = wf.correlation_differential_times(noisy, rest + broad + first)
        pd.testing.assert_frame_equal(out, alone)
        with pytest.warns(MissingWaveformWarning, match="different instruments"):
            out = wf.correlation_differential_times(noisy, rest + short)
        pd.testing.assert_frame_equal(out, alone[~changed].reset_index(drop=True))

    @staticmethod
    def around(noisy, st, before, after):
        """The records around each pick, from ``before`` to ``after`` it (s)."""
        out = obspy.Stream()
        for pick in (p for ev in noisy for p in ev.picks):
            for tr in st.select(station=pick.waveform_id.station_code):
                right = (tr.stats.channel[-1] == "Z") == (pick.phase_hint == "P")
                if right and tr.stats.starttime < pick.time < tr.stats.endtime:
                    out += tr.slice(pick.time - before, pick.time + after)
        return out

    def test_one_that_holds_the_windows(self, data):
        """Whatever others hold the picks alone."""
        noisy, st, *_ = data
        second = self.beside(st, "HN")
        want = wf.correlation_differential_times(noisy, second)
        assert set(want["channel"]) == {"HNZ", "HNN"}
        short = self.around(noisy, st, 0.1, 0.1)
        out = wf.correlation_differential_times(noisy, short + second)
        pd.testing.assert_frame_equal(out, want)
        # The window of event 2 moves by max_lag: here only the first fits.
        kw = dict(pre=0.3, post=0.7, max_lag=0.5)
        fits = self.around(noisy, st, 0.3, 0.7)
        want = wf.correlation_differential_times(noisy, second, **kw)
        out = wf.correlation_differential_times(noisy, fits + second, **kw)
        pd.testing.assert_frame_equal(out, want)
        # Nor does a piece of the same channel in which the pick is farther
        # from the ends.
        good, piece = self.around(noisy, st, 0.6, 1.5), self.around(noisy, st, 0.8, 0.8)
        for records in (good + piece, piece + good):
            out = wf.correlation_differential_times(noisy, records)
            pd.testing.assert_frame_equal(out, data[-1])
        # Without another the reason is the window.
        with pytest.warns(MissingWaveformWarning, match="outside its record"):
            assert wf.correlation_differential_times(noisy, short).empty

    def test_picks_that_name_two(self, data):
        """Are measured on one that holds both, if there is one."""
        noisy, st, starts, alone = data
        named = to_obspy(noisy)
        for k, ev in enumerate(named):
            for pick in ev.picks:
                pick.waveform_id.channel_code = "HHZ" if k else "HNZ"
        second = self.beside(st, "HN")
        first = self.of(alone, noisy[0])
        assert 0 < first.sum() < len(alone)
        out = wf.correlation_differential_times(named, st + second)
        pd.testing.assert_frame_equal(out, alone)
        # Event 1 without records on HH: its pairs on HN, the others stay.
        rest = obspy.Stream(tr for tr in st if tr.stats.starttime != starts[0])
        out = wf.correlation_differential_times(named, rest + second)
        on_second = wf.correlation_differential_times(noisy, second)
        pd.testing.assert_frame_equal(out[~first], alone[~first])
        pd.testing.assert_frame_equal(out[first], on_second[first])
        # Each on its own only.
        own = [tr for tr in second if tr.stats.starttime == starts[0]]
        with pytest.warns(MissingWaveformWarning) as rec:
            out = wf.correlation_differential_times(named, rest + obspy.Stream(own))
        pd.testing.assert_frame_equal(out, alone[~first].reset_index(drop=True))
        n = int(first.sum())
        assert f"measured: {n} at 4 station(s) whose records" in str(rec[0].message)

    def test_the_channel_of_the_table(self, data):
        """Is that of a component that counted."""
        noisy, st, *_, alone = data
        best = wf.correlation_differential_times(noisy, st, combine="best")
        assert set(best["channel"]) == {"HHZ", "HHN", "HHE"}
        parts = [st.select(channel="HH[ZE]"), st.select(channel="HHN")]
        records = parts[0] + self.around(noisy, parts[1], 0.1, 0.1)
        out = wf.correlation_differential_times(noisy, records)
        assert set(out["n_components"]) == {1}
        assert (out["channel"] == np.where(out["phase"] == "P", "HHZ", "HHE")).all()
        named = to_obspy(noisy)
        for pick in (p for ev in named for p in ev.picks):
            pick.waveform_id.channel_code = "HHZ"
        out = wf.correlation_differential_times(named, st + self.beside(st, "HN"))
        pd.testing.assert_frame_equal(out, alone)

    def test_the_relocation_programs_take_it(self, data, tmp_path):
        """The columns come back from files, and tell HypoDD the sensor."""
        noisy, *_, dt = data
        for name in ("dt.csv", "dt.parquet"):
            sio.write_differential_times(dt, tmp_path / name)
            back = sio.read_differential_times(tmp_path / name)
            for column in ("location", "channel"):
                assert back[column].tolist() == dt[column].tolist()
        inventory = make_synthetic(n_events=4, n_stations=4, seed=3).inventory
        one = channel_table(inventory)
        events = locate.events_table(noisy)
        # An accelerometer 100 m away, which the data are not of.
        other = one["channel"].str.replace("HH", "HN")
        other = one.assign(channel=other, latitude=one["latitude"] + 1e-3)
        two = pd.concat([other, one], ignore_index=True)

        def relocated(program, stations, table):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                warnings.simplefilter("error", StationPositionWarning)
                return program.relocate_tables(
                    events, stations, DEFAULT_MODEL, differential_times=table
                )

        pd.testing.assert_frame_equal(relocated(hdd, two, dt), relocated(hdd, one, dt))
        blank = dt.assign(location="", channel="")
        with pytest.raises(StationPositionWarning, match="do not say which"):
            relocated(hdd, two, blank)
        for program in (hdd, grow):
            pd.testing.assert_frame_equal(
                relocated(program, one, dt), relocated(program, one, blank)
            )


def test_the_fastest_sensor_is_that_of_the_records_of_the_pair():
    """Not the one with the fastest record of another day, nor by the last digits
    of a measured rate."""

    def pulse(rate, late=0.0):
        t = np.arange(round(20 * rate)) / rate - 10 - late
        return np.exp(-((t / 0.3) ** 2)) * np.cos(2 * np.pi * 5 * t), rate, 10.0

    noisy, first = single_picks([pulse(200.0), pulse(200.0), pulse(100.0)])
    for pick in (p for ev in noisy for p in ev.picks):
        pick.waveform_id.location_code = pick.waveform_id.channel_code = ""
    pair = to_obspy(noisy)[:2]

    def second(*rates):
        """The records of a sensor on which event 2 is 40 ms later."""
        late = (0.0, 0.04, 0.0)
        _, out = single_picks([pulse(*x) for x in zip(rates, late, strict=True)])
        for tr in out:
            tr.stats.location = "10"
        return out

    for rates, location, dt in (
        ((100.0, 100.0, 250.0), "", 0.0),
        ((200.0, 200.0002, 250.0), "", 0.0),
        ((250.0, 100.0, 100.0), "", 0.0),
        ((250.0, 250.0, 100.0), "10", -0.04),
    ):
        for records in (first + second(*rates), second(*rates) + first):
            out = wf.correlation_differential_times(pair, records)
            assert out["location"].tolist() == [location]
            np.testing.assert_allclose(out["dt"], dt, atol=1e-3)


class TestUsableRecords:
    """Of overlapping records, and of several sensors, those that can be
    correlated are compared, whatever the order of the input."""

    @staticmethod
    def pulse(rate, before=10.0, after=10.0, late=0.0):
        """From ``before`` to ``after`` the pick (s), the pulse ``late``."""
        t = np.arange(round((before + after) * rate)) / rate - before - late
        return np.exp(-((t / 0.3) ** 2)) * np.cos(2 * np.pi * 5 * t), rate, before

    def pair(self, one, two, code="..HHZ"):
        """Records of two events on a channel."""
        _, out = single_picks([one, two])
        for tr in out:
            _, tr.stats.location, tr.stats.channel = code.split(".")
        return out

    def check(self, sets, location, dt, phase="P", at=10.0):
        """The sensor and the delay, for every order of ``sets``."""
        cat, _ = single_picks([(np.zeros(9), 1.0, at)] * 2)
        for ev in cat:
            ev.picks[0].phase_hint = ev.origins[0].arrivals[0].phase = phase
            code = ev.picks[0].waveform_id
            code.location_code = code.channel_code = ""
        for order in itertools.permutations(sets):
            records = obspy.Stream([tr for one in order for tr in one])
            out = wf.correlation_differential_times(cat, records)
            assert out["location"].tolist() == [location]
            np.testing.assert_allclose(out["dt"], dt, atol=1e-3)

    def on_10(self, rate=200.0, code=".10.HHZ"):
        """A sensor on which event 2 is 40 ms later."""
        return self.pair(self.pulse(rate), self.pulse(rate, late=0.04), code)

    def test_the_faster_of_equal_records(self):
        """Two of a channel, with the pick as far from the nearer end."""
        slow, fast = (
            self.pair(self.pulse(rate, 10.0, after), self.pulse(rate, 10.0, after))
            for rate, after in ((100.0, 11.0), (250.0, 12.0))
        )
        self.check([slow, fast, self.on_10()], "", 0.0)
        self.check([slow, self.on_10()], "10", -0.04)

    def test_a_component_too_short_says_nothing(self):
        """Its rate does not choose the sensor for the others."""
        east = self.pair(*[self.pulse(100.0)] * 2, "..HHE")
        north = self.pair(*[self.pulse(400.0, 10.0, 0.05)] * 2, "..HHN")
        other = self.on_10(code=".10.HHE")
        self.check([east, north, other], "10", -0.04, "S")

    def test_missing_samples(self):
        """In the window of one event; elsewhere they don't matter."""
        for seconds, location, dt in ((0.5, "10", -0.04), (5.0, "", 0.0)):
            fast = self.pair(*[self.pulse(250.0)] * 2)
            fast[1].data[round((10 + seconds) * 250)] = np.nan
            self.check([fast, self.on_10()], location, dt)
        # nor does a record with a hole hide another of its channel
        fast[1].data[2550] = np.nan
        self.check([fast, self.pair(*[self.pulse(100.0, 10.0, 9.0)] * 2)], "", 0.0)

    def test_missing_samples_beside_the_window(self):
        """Within ``max_lag`` of it they count in the second record alone."""
        x = np.random.default_rng(42).standard_normal(600)
        hole = np.where(np.arange(600) == 260, np.nan, x)
        cat, (one, two) = single_picks([(hole, 100.0, 3.0), (x, 100.0, 3.0)])
        late = one.slice(one.stats.starttime + 2.8)  # (in the window)
        for records in itertools.permutations([one, late, two]):
            out = wf.correlation_differential_times(cat, obspy.Stream(records))
            np.testing.assert_allclose(out["dt"], [0.0], atol=1e-3)
        cat, (one, two) = single_picks([(x, 100.0, 3.0), (hole, 100.0, 3.0)])
        clean = two.copy()
        clean.data = x[:590]
        for records in itertools.permutations([one, two, clean]):
            out = wf.correlation_differential_times(cat, obspy.Stream(records))
            np.testing.assert_allclose(out["dt"], [0.0], atol=1e-3)

    def test_a_window_lost_at_the_slower_rate(self):
        """The end of a record, or all of one with a hole, is lost where it is
        resampled to the rate of the other."""
        before = 10.0125  # (a sample later at 40 Hz)
        short, slow = self.pulse(100.0, before, 1.01), self.pulse(40.0, before)
        assert len(short[0]) - 1 == 1001 + 100
        other = (self.pulse(30.0, before), self.pulse(30.0, before, late=0.04))
        other = self.pair(*other, ".10.HHZ")
        self.check([self.pair(short, slow), other], "10", -0.04, at=before)
        hole = self.pulse(100.0, before)
        hole[0][1700] = np.nan
        self.check([self.pair(hole, slow), other], "10", -0.04, at=before)
        self.check([self.pair(hole, hole), other], "", 0.0, at=before)


def test_a_fragment_at_a_faster_rate_is_counted():
    """A record too short to be resampled holds no window; the other
    stations are measured."""
    noisy, st, *_ = dataset_with_waveforms(
        n_events=3, n_stations=3, noise=0.0, rates={0: 200.0}
    )
    full = wf.correlation_differential_times(noisy, st)
    p = next(p for p in noisy[0].picks if p.phase_hint == "P")
    code, cut = p.waveform_id.get_seed_string(), obspy.Stream()
    for tr in st:
        if tr.id == code and tr.stats.sampling_rate == 200.0:
            tr = tr.slice(p.time - 0.05, p.time + 0.046)
            assert len(tr) <= 20 and tr.stats.starttime < p.time
        cut += tr
    with pytest.warns(MissingWaveformWarning, match="window outside its record"):
        out = wf.correlation_differential_times(noisy, cut)
    first = (full[["event_id_1", "event_id_2"]] == str(noisy[0].resource_id)).any(
        axis=1
    )
    lost = first & (full["station"] == code.split(".")[1]) & (full["phase"] == "P")
    assert 0 < lost.sum() < len(full)
    pd.testing.assert_frame_equal(out, full[~lost].reset_index(drop=True))


def test_missing_and_partial_waveforms():
    noisy, st, *_ = dataset_with_waveforms(n_events=3, n_stations=4, noise=0.0)
    full = wf.correlation_differential_times(noisy, st)
    # Gappy traces are split; a pick in a gap has no trace.
    gappy = st.copy()
    for tr in gappy:
        tr.data = np.ma.masked_array(tr.data, mask=np.zeros(len(tr.data), bool))
        tr.data.mask[:100] = True
    assert len(wf.correlation_differential_times(noisy, gappy)) == len(full)
    # Short traces: windows outside them.
    short = st.copy().trim(endtime=st[0].stats.starttime + 1)
    with pytest.warns(MissingWaveformWarning, match="not measured") as rec:
        assert len(wf.correlation_differential_times(noisy, short)) == 0
    assert len(rec) == 1
    # One trace with NaN, another resampled: counted by reason.
    odd = st.copy()
    odd[0].data[:] = np.nan
    odd[1].stats.sampling_rate = 50.0
    with pytest.warns(MissingWaveformWarning) as rec:
        part = wf.correlation_differential_times(noisy, odd)
    assert "non-finite" in str(rec[0].message)
    assert 0 < len(part) < len(full)
    # No pairs at all, a lone Trace.
    one = noisy.replace(events=noisy[:1])
    empty = wf.correlation_differential_times(one, st[0])
    assert list(empty.columns) == XCORR_COLUMNS
    assert len(empty) == 0


def test_pairs_at_different_rates_are_measured_at_the_slower_rate():
    """A pair of traces at 100 and 40 Hz is measured with the faster one
    resampled to 40 Hz, not skipped (Green River: 114 pairs of 100 and
    40 Hz records); the input stream is unchanged."""
    # Each event's records sampled from the wavelets at its own rate, for
    # 40.02 s: 4002 samples at 100 Hz are 1600.8 at 40 Hz, which Fourier
    # resampling to 1600 samples (ObsPy's) would stretch by 18 ms.
    noisy, mixed, exact, _ = dataset_with_waveforms(
        noise=0.0, pick_noise=0.03, seconds=40.02, rates={0: 40.0}
    )
    first = str(noisy[0].resource_id)
    assert {tr.stats.sampling_rate for tr in mixed} == {40.0, 100.0}
    before = [tr.copy() for tr in mixed]
    with warnings.catch_warnings():
        warnings.simplefilter("error", MissingWaveformWarning)
        out = wf.correlation_differential_times(noisy, mixed)
    assert [tr.stats.sampling_rate for tr in mixed] == [
        tr.stats.sampling_rate for tr in before
    ]
    assert all(
        np.array_equal(a.data, b.data) for a, b in zip(mixed, before, strict=True)
    )
    truth = catalog_differential_times(exact)
    assert len(out) == len(truth)
    m = out.merge(truth, on=KEYS, suffixes=("", "_true"), validate="one_to_one")
    mixed_rows = (m["event_id_1"] == first) | (m["event_id_2"] == first)
    assert mixed_rows.sum() > 10
    # within a twentieth of a 40 Hz sample
    assert np.abs(m["dt"] - m["dt_true"])[mixed_rows].max() < 0.00125
    assert (m.loc[mixed_rows, "cc"] > 0.9).all()


def test_a_dead_channel_at_a_faster_rate_gives_no_measurement():
    """A constant record stays constant when it is resampled: what rounding
    would leave of it has no correlation with noise."""
    records = [
        (np.full(11_000, 4_661_104, dtype=np.int32), 1000.0, 1.0),
        (np.random.default_rng(0).standard_normal(31), 1.0, 9.0),
    ]
    out = wf.correlation_differential_times(
        *single_picks(records), pre=1.0, post=1.0, max_lag=2.0
    )
    assert len(out) == 0


@pytest.mark.parametrize("measured", [20.0001, 19.9999])
def test_a_pick_late_in_a_record_at_a_measured_rate(measured):
    """A digitizer that measures its rate states 20.0001 Hz, which is 20 Hz
    to `seis.core._lanes.same_rate()`: resampled for a record at 10 Hz, its
    pick stays where it is in the waveform, hours after the first sample."""

    def wave(time):
        near = np.abs(time) < 5.0
        out = np.zeros(len(time))
        t = time[near]
        for at, frequency in ((0.0, 2.0), (0.4, 3.0), (0.9, 1.5)):
            envelope = np.exp(-(((t - at) / 0.3) ** 2))
            out[near] += envelope * np.cos(2.0 * np.pi * frequency * (t - at))
        return out

    records = [
        (wave(np.arange(n) / rate - at), rate, at)
        for n, rate, at in (
            (420_000, measured, 20_000.0),
            (2_000, 20.0, 50.0),
            (2_000, 20.0, 50.0),
            (1_000, 10.0, 50.0),
        )
    ]
    out = wf.correlation_differential_times(
        *single_picks(records), pre=1.0, post=2.0, max_lag=0.5
    )
    assert len(out) == 6
    assert np.abs(out["lag"]).max() < 0.001
    assert out["cc"].min() > 0.99


def test_missing_stations_are_counted_apart_from_missing_event_records():
    """A station with no record in the waveforms (not downloaded) and a station
    without the records of one event: two counts in one warning, the first
    naming the missing station."""
    noisy, st, *_ = dataset_with_waveforms(n_events=3, n_stations=4, noise=0.0)
    full = wf.correlation_differential_times(noisy, st)
    lost, gap = sorted({tr.stats.station for tr in st})[:2]
    first = min(tr.stats.starttime for tr in st)
    partial = obspy.Stream(
        [
            tr
            for tr in st
            if tr.stats.station != lost
            and not (tr.stats.station == gap and tr.stats.starttime == first)
        ]
    )
    with pytest.warns(MissingWaveformWarning) as rec:
        out = wf.correlation_differential_times(noisy, partial)
    assert len(rec) == 1
    message = str(rec[0].message)
    n_lost = int((full.station == lost).sum())
    first_id = str(noisy[0].resource_id)
    n_gap = int(
        (
            (full.station == gap)
            & (full[["event_id_1", "event_id_2"]] == first_id).any(axis=1)
        ).sum()
    )
    assert n_lost and n_gap
    assert f"{n_lost + n_gap} of {len(full)} pick pair(s) not measured" in message
    assert f"{n_gap} without a record of the channels at one or both events" in message
    assert (
        f"{n_lost} with a pick at 1 station(s) without any record of the "
        f"channels in the waveforms: XX.{lost}"
    ) in message
    assert len(out) == len(full) - n_lost - n_gap


def test_negative_peaks_and_failures_left_out_quietly():
    noisy, st, *_ = dataset_with_waveforms(n_events=3, n_stations=4, noise=0.0)
    flipped = st.copy()
    first = min(tr.stats.starttime for tr in st)
    for tr in flipped:
        if tr.stats.starttime == first:
            tr.data = -tr.data
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        positive = wf.correlation_differential_times(noisy, flipped, max_lag=0.05)
        both = wf.correlation_differential_times(
            noisy, flipped, max_lag=0.05, allow_negative=True
        )
    assert len(both) > len(positive)
    assert (both["cc"] < -0.99).any()
    np.testing.assert_array_equal(both["weight"], both["cc"] ** 2)


def test_parameters_are_checked_before_the_catalog():
    with pytest.raises(ValueError, match="max_lag: must be"):
        wf.correlation_differential_times(None, [], max_lag=-1.0)
    with pytest.raises(ValueError, match="combine: must be one of"):
        wf.correlation_differential_times(None, [], combine="max")
    with pytest.raises(ValueError, match="not both be 0"):
        wf.correlation_differential_times_arrays(
            [[0.0]], 1.0, [0], [0], [0], [0], pre=0.0, post=0.0
        )
    with pytest.raises(TypeError, match="unexpected keyword"):
        wf.correlation_differential_times(None, [], window=1.0)
    assert set(wf.DEFAULTS) == {
        "pre",
        "post",
        "max_lag",
        "combine",
        "allow_negative",
        "channels",
    }
    assert wf.DEFAULTS["combine"] == "mean"
    assert wf.DEFAULTS["channels"] == {"P": "Z", "S": "NE12"}
    assert wf.CORRELATION_STATUS[0] == "measured"
    assert wf.CORRELATION_LIMITS["max_rows"] > 0
    with pytest.raises(TypeError):
        wf.DEFAULTS["pre"] = 1.0  # type: ignore[index]


def test_arrays_accept_two_dimensional_data_and_components():
    a, b = shifted_pair(0.02, noise=0.0)
    out = wf.correlation_differential_times_arrays(
        np.stack([a, b]),
        np.array([RATE, RATE]),
        [[0, -1]],
        [[300.0, 0]],
        [[1, 1]],
        [[300.0, 0]],
    )
    assert out["status"].tolist() == [0] and out["n_components"].tolist() == [1]
    # Two picks on one trace within the search: the window would find
    # itself (status 8); far enough apart, they are measured.
    one = wf.correlation_differential_times_arrays(a, RATE, [0], [300.0], [0], [310.0])
    assert one["status"].tolist() == [8] and np.isnan(one["lag"][0])
    assert wf.CORRELATION_STATUS[8].startswith("both windows on the same samples")
    two = wf.correlation_differential_times_arrays(
        np.concatenate([a, a]), RATE, [0], [300.0], [0], [900.0]
    )
    assert two["status"].tolist() == [0]
    assert two["lag"][0] == pytest.approx(0.0, abs=1e-4 / RATE)
    # Masked samples (an ObsPy trace with gaps) count as missing data.
    masked = np.ma.masked_array(b, mask=np.zeros(b.size, bool))
    masked.mask[290:320] = True
    out = wf.correlation_differential_times_arrays(
        [a, masked], RATE, [0], [300.0], [1], [300.0]
    )
    assert out["status"].tolist() == [4]
    masked.mask[:] = False
    out = wf.correlation_differential_times_arrays(
        [a, masked], RATE, [0], [300.0], [1], [300.0]
    )
    assert out["status"].tolist() == [0]
    with pytest.raises(ValueError, match="1-D or 2-D"):
        wf.correlation_differential_times_arrays(
            np.zeros((1, 1, 1)), RATE, [0], [0], [0], [0]
        )


# -------------------------------------------------------------- ObsPy oracle


@pytest.mark.parametrize("shift", [0.0137, -0.0421, 0.077])
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_obspy_correlate_template_and_xcorr_max(shift, noise):
    """The same windows through ObsPy: the coefficients of
    ``correlate_template(normalize="full")`` with the same cosine fit give
    our lag and cc to 1e-9 (both double precision); ``xcorr_max`` gives
    the same whole-sample peak."""
    pre, post, max_lag = 0.5, 0.8, 0.2
    nb, na, lags = round(pre * RATE), round(post * RATE), round(max_lag * RATE)
    a, b = shifted_pair(shift, noise=noise, seed=1)
    out = arrays(a, b, pre=pre, post=post, max_lag=max_lag)
    cc = correlate_template(
        b[300 - nb - lags : 300 + na + lags + 1],
        a[300 - nb : 300 + na + 1],
        mode="valid",
        normalize="full",
        demean=True,
    )
    shift_max, value_max = xcorr_max(cc, abs_max=False)
    k = int(np.argmax(cc))
    assert k - lags == shift_max
    ym, y0, yp = cc[k - 1 : k + 2]
    w = np.arccos((ym + yp) / (2 * y0))
    p = np.arctan2(ym - yp, 2 * y0 * np.sin(w))
    assert out["lag"][0] == pytest.approx((k - lags - p / w) / RATE, abs=1e-9)
    assert out["cc"][0] == pytest.approx(y0 / np.cos(p), abs=1e-9)
    assert out["cc"][0] >= value_max - 1e-12
    assert round(out["lag"][0] * RATE) == shift_max


@pytest.mark.parametrize("shift", [0.0137, -0.0421, 0.077])
@pytest.mark.parametrize("noise", [0.0, 0.05])
def test_obspy_xcorr_pick_correction(shift, noise):
    """``xcorr_pick_correction`` on the same picks: the same sign (its
    correction to pick 2 is our lag) within 0.2 sample. It correlates
    longer, zero-padded windows (``normalize="naive"``) and fits a
    parabola over the convex part of the peak, so its coefficient is lower,
    by at most 0.05 here."""
    pre, post, max_lag = 0.5, 0.8, 0.2
    a, b = shifted_pair(shift, noise=noise, seed=1)
    out = arrays(a, b, pre=pre, post=post, max_lag=max_lag)
    t0 = obspy.UTCDateTime(0)
    traces = [
        obspy.Trace(x.copy(), header={"sampling_rate": RATE, "starttime": t0})
        for x in (a, b)
    ]
    pick = t0 + 300 / RATE
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dt, coeff = xcorr_pick_correction(
            pick, traces[0], pick, traces[1], pre, post, 2 * max_lag
        )
    assert abs(out["lag"][0] - dt) < 0.2 / RATE
    assert 0 <= out["cc"][0] - coeff < 0.05


# ------------------------------------------- relocation programs and dt.cc


@pytest.fixture(scope="module")
def measured():
    noisy, st, _, inv = dataset_with_waveforms(n_events=6, n_stations=10)
    return noisy, inv, wf.correlation_differential_times(noisy, st)


def test_growclust_and_hypodd_take_the_table(measured):
    catalog, inv, dt = measured
    events = locate.events_table(catalog)
    both = pd.concat([catalog_differential_times(catalog), dt], ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = grow.relocate(
            catalog, inv, DEFAULT_MODEL, differential_times=dt, n_bootstrap=0
        )
        alone, mixed = (
            grow.relocate_tables(
                events, inv, DEFAULT_MODEL, differential_times=d, fill_cc=1.0
            )
            for d in (dt, both)
        )
        relocated = hdd.relocate(catalog, inv, DEFAULT_MODEL, differential_times=dt)
        table = hdd.relocate_tables(
            catalog, inv, DEFAULT_MODEL, differential_times=both
        )
    assert len(out) == len(catalog) and len(relocated) == len(catalog)
    # The measured times are used, alone and next to the catalog's.
    assert alone["relocated"].any() and alone["n_dt_p"].sum() > 0
    assert (mixed["n_dt_p"] > alone["n_dt_p"]).any()
    assert table["relocated"].any()
    assert table["n_cc_p"].sum() > 0 and table["n_ct_p"].sum() > 0


def _dt_cc_table(dt, third, otc=0.0, dt_values=None):
    numbers = {
        e: k + 1
        for k, e in enumerate(sorted(set(dt["event_id_1"]) | set(dt["event_id_2"])))
    }
    return numbers, pd.DataFrame(
        {
            "id_1": dt["event_id_1"].map(numbers),
            "id_2": dt["event_id_2"].map(numbers),
            "station": dt["station"],
            "dt": dt["dt"] if dt_values is None else dt_values,
            "weight": dt[third],
            "phase": dt["phase"],
            "origin_time_correction": otc,
        }
    )


def test_dt_cc_round_trip(measured, tmp_path):
    """dt.cc written with OTC 0 and DT the travel-time difference reads back
    as written by both programs' readers: hypoDD uses DT - OTC, and
    GrowClust (tdif_fmt 12) reads DT and the OTC the same way and the third
    column as rxcor (so its file takes ``cc`` there, HypoDD's
    ``weight``)."""
    catalog, _, dt = measured
    numbers, table = _dt_cc_table(dt, "weight")
    path = tmp_path / "dt.cc"
    hdd.io.write_dt_cc(table, path)
    assert path.read_text().splitlines()[0].endswith(" 0.000000")
    events = pd.DataFrame({"id": sorted(numbers.values())})
    stations = pd.DataFrame({"code": sorted(set(dt["station"]))})
    back = hdd.io.read_dt_cc(path, events=events, stations=stations)
    np.testing.assert_allclose(
        back["dt"] - back["origin_time_correction"], dt["dt"], rtol=0, atol=5e-7
    )
    np.testing.assert_allclose(back["weight"], dt["weight"], rtol=0, atol=5e-5)
    _, table = _dt_cc_table(dt, "cc")
    hdd.io.write_dt_cc(table, path)
    gc = grow.io.read_xcordat_inputs(path, tdif_fmt=12)
    np.testing.assert_allclose(gc["dt"], dt["dt"], rtol=0, atol=5e-7)
    np.testing.assert_allclose(gc["cc"], dt["cc"], rtol=0, atol=5e-5)
    # The other convention, DT the arrival-time difference with OTC the
    # origin-time difference, is the same to both readers (the compiled
    # GrowClust ignores the OTC, seis's reader keeps it).
    origins = {
        e.resource_id.id: (e.preferred_origin() or e.origins[-1]).time for e in catalog
    }
    otc = [
        origins[a] - origins[b]
        for a, b in zip(dt["event_id_1"], dt["event_id_2"], strict=True)
    ]
    _, table = _dt_cc_table(dt, "weight", otc=otc, dt_values=dt["dt"] + otc)
    hdd.io.write_dt_cc(table, path)
    back = hdd.io.read_dt_cc(path, events=events, stations=stations)
    np.testing.assert_allclose(
        back["dt"] - back["origin_time_correction"], dt["dt"], rtol=0, atol=2e-6
    )
    gc = grow.io.read_xcordat_inputs(path, tdif_fmt=12)
    assert np.abs(gc["dt"] - dt["dt"]).max() > 1.0
    np.testing.assert_allclose(travel_time_differences(gc), dt["dt"], rtol=0, atol=2e-6)


def test_picks_without_a_phase_hint_take_their_arrival_phase():
    """A pick without a phase hint is measured as the phase of the arrival
    that uses it (Green River case study: UUSS picks carry none)."""
    noisy, st, _, _ = dataset_with_waveforms(noise=0.0, pick_noise=0.03)
    from obspy.core.event import Arrival

    bare = to_obspy(noisy)
    for event in bare:
        event.preferred_origin().arrivals = [
            Arrival(pick_id=p.resource_id, phase=p.phase_hint) for p in event.picks
        ]
        for p in event.picks:
            p.phase_hint = ""
    out = wf.correlation_differential_times(bare, st)
    assert len(out) > 50
    pd.testing.assert_frame_equal(out, wf.correlation_differential_times(noisy, st))
