"""`seis.waveform.correlation_differential_times` and its binding: synthetic
truth, ObsPy's cross-correlation functions as the oracle, the relocation
programs' inputs, and dt.cc files."""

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
from seis._seis import xcorr as _xcorr
from shared import make_synthetic
from waveform_helpers import RATE, dataset_with_waveforms, shifted_pair, wavelet

import seis
import seis.io as sio
import seis.locate.growclust as grow
import seis.locate.hypodd as hdd
import seis.waveform as wf
from seis.core import to_catalog
from seis.core._relative import (
    DT_COLUMNS,
    catalog_differential_times,
    check_differential_times,
    pick_pairs,
    travel_time_differences,
)
from seis.core.stations import channel_table
from seis.core.tables import to_tables
from seis.examples import DEFAULT_MODEL
from seis.examples import make_synthetic as make_example
from seis.warnings import (
    EventSkippedWarning,
    MissingWaveformWarning,
    RiskySettingWarning,
)

KEYS = ["event_id_1", "event_id_2", "network", "station", "phase"]
BEST = {"settings": {"combine": "best"}}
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
    """The measurement of two traces at `RATE`, with the picks at two samples."""
    given = np.full(2, RATE), np.array([0]), np.array([i1]), np.array([1])
    return _xcorr.measure([a, b], *given, np.array([i2]), **kw)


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
    travel = {"travel_time_1": np.array([4.0]), "travel_time_2": np.array([3.5])}
    out = arrays(a, b, pre=0.5, post=0.8, **travel)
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
    for stream, kw in ((st, {}), (filtered, {}), (st, BEST)):
        out = wf.correlation_differential_times(noisy, stream, **kw)
        m = out.merge(truth, on=KEYS, suffixes=("", "_true"))
        assert len(m) == len(truth)
        assert np.abs(m["dt"] - m["dt_true"]).max() < 0.005, kw


def test_p_windows_that_reach_s():
    """Stations over a shallow swarm, whose S waves are on the vertical component
    too: a window with both in it measures neither of them."""
    swarm = dict(
        station_radius=4000.0, event_radius=500.0, depth_min=3e3, depth_max=4e3
    )
    catalog = make_example(n_events=4, n_stations=4, **swarm).catalog
    truth = catalog_differential_times(catalog)
    t = np.arange(400) / RATE - 1.0  # (s after P)
    records = [
        seis.Patch.from_timeseries(
            wavelet(t, 8.0) + wavelet(t - (s - p).total_seconds()),
            start=p - pd.Timedelta(1, "s"),
            step=1 / RATE,
            channel=f"XX.{station}..HHZ",
        )
        for (_, station), p, s in catalog.picks.pivot(
            index=["event_id", "station"], columns="phase_hint", values="time"
        ).itertuples()
    ]

    def off(post):
        out = wf.correlation_differential_times(
            catalog, records, components={"P": "Z"}, post=post
        )
        both = out.merge(truth, on=KEYS)
        assert len(both) == 24
        return np.abs(both["dt_x"] - both["dt_y"]).max()

    said = r"post=1 s: 16 of 16 P window\(s\) reach .* first 0\.\d+ s .* smaller post"
    with pytest.warns(RiskySettingWarning, match=said):
        assert off(1.0) > 0.05
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert off(0.2) < 1e-4


def test_pair_selection_and_components():
    noisy, st, *_ = dataset_with_waveforms(n_events=4, noise=0.0)
    # Each pair of events has P and S of 8 stations.
    links = pick_pairs(noisy, max_separation=10000.0)
    out = wf.correlation_differential_times(noisy, st, min_obs=16)
    assert len(out) == len(links.pick_1) == 64
    wide = wf.correlation_differential_times(noisy, st, max_separation=12000.0)
    assert len(wide) == 96
    # Those of the phases that are measured count.
    only = {"components": {"P": "Z"}}
    assert len(wf.correlation_differential_times(noisy, st, min_obs=8, **only)) == 32
    none = r"no two events within 10000 m \(max_separation\) have 9 pairs of P picks"
    with pytest.warns(EventSkippedWarning, match=none):
        nine = wf.correlation_differential_times(noisy, st, min_obs=9, **only)
    pd.testing.assert_frame_equal(nine, out.iloc[:0])
    with pytest.raises(ValueError, match="min_obs: must be at least 1, got 0"):
        wf.correlation_differential_times(noisy, st, min_obs=0)
    with pytest.raises(TypeError, match="min_obs: must be an integer, got float"):
        wf.correlation_differential_times(noisy, st, min_obs=2.5)
    # What counts is what was measured, not the picks that there are.
    upright = st.select(channel="*Z")
    some = obspy.Stream([tr for tr in upright if tr is not upright[0]])
    with pytest.warns(MissingWaveformWarning):
        every = wf.correlation_differential_times(noisy, some)
        enough = wf.correlation_differential_times(noisy, some, min_obs=8)
        with pytest.warns(MissingWaveformWarning, match="have 9 measured pairs"):
            nine = wf.correlation_differential_times(noisy, some, min_obs=9)
    assert not len(nine)
    lone = every.groupby(["event_id_1", "event_id_2"])["dt"].transform("size") == 7
    assert 0 < lone.sum() < len(every)
    pd.testing.assert_frame_equal(enough, every[~lone].reset_index(drop=True))
    # Only the phases that are named, and nothing is said of the other.
    every = wf.correlation_differential_times(noisy, st)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for phase, letters in (("P", "Z"), ("S", "ne")):
            out = wf.correlation_differential_times(
                noisy, st, components={phase: letters}
            )
            of = every[every["phase"] == phase].reset_index(drop=True)
            pd.testing.assert_frame_equal(out, of)
    with pytest.warns(MissingWaveformWarning, match="any record of the components"):
        no_p = wf.correlation_differential_times(
            noisy, st, components={"P": "X", "S": "NE"}
        )
    assert set(no_p["phase"]) == {"S"}
    best = wf.correlation_differential_times(noisy, st, **BEST)
    assert set(best["n_components"]) == {1, 2}
    for bad in ({"Pg": "Z"}, {"S": ["N"]}, {"S": ""}, {}):
        with pytest.raises(ValueError, match="components: must be the phases"):
            wf.correlation_differential_times(noisy, st, components=bad)


def test_traces_are_matched_by_time():
    noisy, st, *_ = dataset_with_waveforms(n_events=3, n_stations=4, noise=0.0)
    full = wf.correlation_differential_times(noisy, st)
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


@pytest.fixture(scope="module")
def data():
    """Picks without a location and a channel, records on HH, their starts by
    event, and the times measured on them."""
    noisy, st, *_ = dataset_with_waveforms(n_events=4, n_stations=4)
    starts = [(ev.preferred_origin() or ev.origins[-1]).time - 5.0 for ev in noisy]
    noisy = to_catalog(noisy)
    for pick in (p for ev in noisy for p in ev.picks):
        pick.waveform_id.location_code = pick.waveform_id.channel_code = ""
    return noisy, st, starts, wf.correlation_differential_times(noisy, st)


def test_nothing_measured_is_an_error(data):
    """With all the reasons, also those that are quiet otherwise."""
    noisy, st, _, alone = data
    none = f"none of the {len(alone)} pairs of picks was measured: "
    elsewhere = st.copy()
    for tr in elsewhere:
        tr.stats.network = "ZZ"
    with pytest.raises(ValueError, match=none + r".* without any record of the comp"):
        wf.correlation_differential_times(noisy, elsewhere)
    flat = st.copy()
    for tr in flat:
        tr.data[:] = 1.0
    with pytest.raises(ValueError, match=f"{none}{len(alone)} with constant samples$"):
        wf.correlation_differential_times(noisy, flat)


class TestInstruments:
    """The two records of a pair come from one instrument of the station: the one
    that both picks name, or else the first by code that recorded both."""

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

    def test_a_component_without_a_record(self, data):
        """Is left out, not looked for on another instrument."""
        noisy, st, starts, alone = data
        first = obspy.Stream(
            tr
            for tr in st
            if tr.stats.channel != "HHE" or tr.stats.starttime != starts[0]
        )
        out = wf.correlation_differential_times(noisy, first + self.beside(st, "HN"))
        assert (out["channel"] == alone["channel"]).all()
        fewer = self.of(out, noisy[0]) & (out["phase"] == "S")
        assert set(out["n_components"][fewer]) == {1}
        pd.testing.assert_frame_equal(out[~fewer], alone[~fewer])

    def test_without_a_common_one(self, data):
        """Such pairs are not measured, and counted."""
        noisy, st, starts, alone = data
        second = self.beside(st, "HN")
        clipped = [tr for tr in st if tr.stats.starttime != starts[1]]
        clipped += [tr for tr in second if tr.stats.starttime == starts[1]]
        with pytest.warns(MissingWaveformWarning) as rec:
            out = wf.correlation_differential_times(noisy, obspy.Stream(clipped))
        left = self.of(alone, noisy[1])
        pd.testing.assert_frame_equal(out, alone[~left].reset_index(drop=True))
        (one,) = rec
        n = int(left.sum())
        assert str(one.message) == (
            f"{n} of {len(alone)} pick pair(s) not measured: "
            f"{n} without records of one instrument at both events"
        )

    @staticmethod
    def naming(noisy, codes):
        """The catalog with a channel and a location for the picks of each event."""
        named = to_catalog(noisy)
        for ev, (channel, location) in zip(named, codes, strict=True):
            for pick in ev.picks:
                pick.waveform_id.channel_code = channel
                pick.waveform_id.location_code = location
        return named

    def test_the_one_that_both_picks_name(self, data):
        """Else the first by code, though one of the picks names another."""
        noisy, st, _, alone = data
        broad = self.beside(st, "BH", "10")
        both = st + broad
        first = wf.correlation_differential_times(noisy, both)
        want = wf.correlation_differential_times(noisy, broad)
        assert set(first["channel"]) == {"HHZ", "HHN"}  # (location "" is before "10")
        assert set(want["channel"]) == {"BHZ", "BHN"}
        for codes, result in (
            ([("BHZ", "10")] * 4, want),
            ([("BH", "")] * 4, want),
            ([("BHZ", "00")] * 4, first),
            ([("HNZ", "")] * 4, first),
            ([("Z", "")] * 4, first),
        ):
            named = self.naming(noisy, codes)
            out = wf.correlation_differential_times(named, both)
            pd.testing.assert_frame_equal(out, result)
        named = self.naming(noisy, [("HHZ", "")] + [("BHZ", "10")] * 3)
        out = wf.correlation_differential_times(named, both)
        of = self.of(out, noisy[0])
        pd.testing.assert_frame_equal(out[of], first[of])
        pd.testing.assert_frame_equal(out[~of], want[~of])
        # Where the one that they name lacks a record, the other is taken.
        lost = both.select(channel="HH*")
        out = wf.correlation_differential_times(named, lost)
        pd.testing.assert_frame_equal(out, alone)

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

    def test_a_window_outside_its_record(self, data):
        """Loses the pair, also where another instrument holds it; a longer
        record of the same channel does as well."""
        noisy, st, *_ = data
        short = self.around(noisy, st, 0.1, 0.1)
        with pytest.raises(ValueError, match=r"with a window outside its record$"):
            wf.correlation_differential_times(noisy, short + self.beside(st, "HN"))
        good, piece = self.around(noisy, st, 0.6, 1.5), self.around(noisy, st, 0.8, 0.8)
        for records in (good + piece, piece + good):
            out = wf.correlation_differential_times(noisy, records)
            pd.testing.assert_frame_equal(out, data[-1])

    def test_the_channel_of_the_table(self, data):
        """Is that of a component that counted."""
        noisy, st, *_, alone = data
        best = wf.correlation_differential_times(noisy, st, **BEST)
        assert set(best["channel"]) == {"HHZ", "HHN", "HHE"}
        parts = [st.select(channel="HH[ZE]"), st.select(channel="HHN")]
        records = parts[0] + self.around(noisy, parts[1], 0.1, 0.1)
        out = wf.correlation_differential_times(noisy, records)
        assert set(out["n_components"]) == {1}
        assert (out["channel"] == np.where(out["phase"] == "P", "HHZ", "HHE")).all()
        named = to_catalog(noisy)
        for pick in (p for ev in named for p in ev.picks):
            pick.waveform_id.channel_code = "HHZ"
        out = wf.correlation_differential_times(named, st + self.beside(st, "HN"))
        pd.testing.assert_frame_equal(out, alone)

    def test_the_relocation_programs_take_it(self, data, tmp_path):
        """The columns come back from files; stations are at the sensor listed
        first."""
        noisy, *_, dt = data
        for name in ("dt.csv", "dt.parquet"):
            sio.write_differential_times(dt, tmp_path / name)
            back = sio.read_differential_times(tmp_path / name)
            for column in ("location", "channel"):
                assert back[column].tolist() == dt[column].tolist()
        inventory = make_synthetic(n_events=4, n_stations=4, seed=3).inventory
        one = channel_table(inventory)
        # An accelerometer 100 m away, which the data are not of.
        other = one["channel"].str.replace("HH", "HN")
        other = one.assign(channel=other, latitude=one["latitude"] + 1e-3)
        two = pd.concat([one, other], ignore_index=True)

        def relocated(program, stations, table):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                out = program.relocate(
                    to_tables(noisy), stations, DEFAULT_MODEL, differential_times=table
                ).catalog
            return out.origins[["event_id", "latitude", "longitude", "depth"]]

        for program in (hdd, grow):
            want = relocated(program, one, dt)
            pd.testing.assert_frame_equal(relocated(program, two, dt), want)


class TestUsableRecords:
    """Of overlapping records those that can be correlated are compared,
    whatever the order of the input."""

    @staticmethod
    def pulse(rate, before=10.0, after=10.0, late=0.0):
        """From ``before`` to ``after`` the pick (s), the pulse ``late``."""
        t = np.arange(round((before + after) * rate)) / rate - before - late
        return np.exp(-((t / 0.3) ** 2)) * np.cos(2 * np.pi * 5 * t), rate, before

    def pair(self, one, two):
        """Records of two events on a channel."""
        return single_picks([one, two])[1]

    def test_the_first_of_overlapping_records(self):
        """Of two of a channel that both hold the windows, the first listed."""
        slow, fast = (
            self.pair(self.pulse(rate, 10.0, after), self.pulse(rate, 10.0, after))
            for rate, after in ((100.0, 11.0), (250.0, 12.0))
        )
        cat, _ = single_picks([(np.zeros(9), 1.0, 10.0)] * 2)
        for first, second in ((slow, fast), (fast, slow)):
            want = wf.correlation_differential_times(cat, first)
            assert not wf.correlation_differential_times(cat, second).equals(want)
            out = wf.correlation_differential_times(cat, first + second)
            pd.testing.assert_frame_equal(out, want)

    def test_missing_samples(self):
        """In the window of one event they lose the pair, unless another record
        of the channel has them; elsewhere they don't matter."""
        cat, records = single_picks([self.pulse(250.0)] * 2)
        records[1].data[round((10 + 5.0) * 250)] = np.nan
        assert len(wf.correlation_differential_times(cat, records)) == 1
        records[1].data[round((10 + 0.5) * 250)] = np.nan
        with pytest.raises(ValueError, match=r"1 with missing samples$"):
            wf.correlation_differential_times(cat, records)
        other = self.pair(*[self.pulse(100.0, 10.0, 9.0)] * 2)
        for both in (records + other, other + records):
            out = wf.correlation_differential_times(cat, both)
            np.testing.assert_allclose(out["dt"], [0.0], atol=1e-3)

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


def test_missing_and_partial_waveforms():
    noisy, st, *_ = dataset_with_waveforms(n_events=3, n_stations=4, noise=0.0)
    full = wf.correlation_differential_times(noisy, st)
    # Gappy traces are split; a pick in a gap has no trace.
    gappy = st.copy()
    for tr in gappy:
        tr.data = np.ma.masked_array(tr.data, mask=np.zeros(len(tr.data), bool))
        tr.data.mask[:100] = True
    assert len(wf.correlation_differential_times(noisy, gappy)) == len(full)
    # Short traces: picks outside them.
    short = st.copy().trim(endtime=st[0].stats.starttime + 1)
    with pytest.raises(ValueError, match=r"none of the .* 8 without records of one"):
        wf.correlation_differential_times(noisy, short)
    # One trace with NaN.
    odd = st.copy()
    odd[0].data[:] = np.nan
    with pytest.warns(MissingWaveformWarning, match="with missing samples$"):
        part = wf.correlation_differential_times(noisy, odd)
    assert 0 < len(part) < len(full)
    # No pairs at all.
    with pytest.warns(EventSkippedWarning, match="catalog: it has fewer than two"):
        assert not len(wf.correlation_differential_times(noisy[:1], st))


def test_records_of_two_rates():
    """Are an error, which says what to do; so resampled, they are measured as well
    as others."""
    # Each event's records sampled from the wavelets at its own rate, for
    # 40.02 s: 4002 samples at 100 Hz are 1600.8 at 40 Hz, which Fourier
    # resampling to 1600 samples (ObsPy's) would stretch by 18 ms.
    noisy, mixed, exact, _ = dataset_with_waveforms(
        noise=0.0, pick_noise=0.03, seconds=40.02, rates={0: 40.0}
    )
    first = str(noisy[0].resource_id)
    message = r"waveforms: XX\.\w+\.\.HH has records of 40.0 and 100.0 Hz; resample"
    with pytest.raises(ValueError, match=message):
        wf.correlation_differential_times(noisy, mixed)
    one = seis.spool(mixed).resample(time=np.timedelta64(25, "ms"))
    out = wf.correlation_differential_times(noisy, one)
    truth = catalog_differential_times(exact)
    assert len(out) == len(truth)
    m = out.merge(truth, on=KEYS, suffixes=("", "_true"), validate="one_to_one")
    both = (m["event_id_1"] == first) | (m["event_id_2"] == first)
    assert both.sum() > 10
    # within a twentieth of a 40 Hz sample
    assert np.abs(m["dt"] - m["dt_true"]).max() < 0.00125
    assert (m["cc"] > 0.9).all()
    # Those of an event that is in no pair may have another.
    later = [ev.resource_id.id for ev in noisy][1:]
    wf.correlation_differential_times(to_tables(noisy).select(later), mixed)


@pytest.mark.parametrize("measured", [20.0001, 19.9999])
def test_a_pick_late_in_a_record_at_a_measured_rate(measured):
    """A digitizer that measures its rate states 20.0001 Hz, which is 20 Hz
    to `seis.core._lanes.same_rate()`: its pick stays where it is in the waveform,
    hours after the first sample."""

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
        )
    ]
    out = wf.correlation_differential_times(
        *single_picks(records), pre=1.0, post=2.0, max_lag=0.5
    )
    assert len(out) == 3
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
    assert f"{n_gap} without records of one instrument at both events" in message
    assert (
        f"{n_lost} with a pick at 1 station(s) without any record of the "
        f"components in the waveforms: XX.{lost}"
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
            noisy, flipped, max_lag=0.05, settings={"allow_negative": True}
        )
    assert len(both) > len(positive)
    assert (both["cc"] < -0.99).any()
    np.testing.assert_array_equal(both["weight"], both["cc"] ** 2)


def test_parameters_are_checked_before_the_catalog():
    with pytest.raises(ValueError, match="max_lag: must be"):
        wf.correlation_differential_times(None, [], max_lag=-1.0)
    with pytest.raises(ValueError, match="combine: must be one of"):
        wf.correlation_differential_times(None, [], settings={"combine": "max"})
    with pytest.raises(ValueError, match="not both be 0"):
        wf.correlation_differential_times(None, [], pre=0.0, post=0.0)


def test_max_lag_is_no_longer_than_the_window(data):
    """In samples or ms it finds delays all over a record. As long as the window it
    is taken, also where the sum of the two ends is rounded (0.7 + 0.1 < 0.8 and
    0.1 + 0.2 > 0.3)."""
    noisy, st, *_ = data
    wanted = r"max_lag: must be in s and at most .*window, .* = 1\.25 s, got 12$"
    with pytest.raises(ValueError, match=wanted):
        wf.correlation_differential_times(noisy, st, max_lag=12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for pre, post, max_lag in ((0.7, 0.1, 0.8), (0.1, 0.2, 0.1 + 0.2)):
            as_long = dict(pre=pre, post=post, max_lag=max_lag)
            assert len(wf.correlation_differential_times(noisy, st, **as_long))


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
    both = pd.concat([catalog_differential_times(catalog), dt], ignore_index=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        alone, mixed = (
            grow.relocate(
                to_tables(catalog),
                inv,
                DEFAULT_MODEL,
                differential_times=d,
                fill_cc=1.0,
            ).catalog.origins.query("preferred")
            for d in (dt, both)
        )
        relocated = hdd.relocate(
            catalog, inv, DEFAULT_MODEL, differential_times=dt
        ).catalog
        joined = hdd.relocate(
            to_tables(catalog), inv, DEFAULT_MODEL, differential_times=both
        ).catalog.origins
    assert len(alone) == len(catalog) and len(relocated) == len(catalog)
    # The measured times are used, alone and next to the catalog's.
    assert alone["n_dt_p"].sum() > 0
    counts = (t.set_index("event_id")["n_dt_p"].sort_index() for t in (mixed, alone))
    assert np.greater(*counts).any()
    # (HypoDD's comment has the number of each kind)
    used = joined["comments"].str[0].dropna()
    assert len(used) and not used.str.contains(r"\b0 P").any()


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

    bare = to_catalog(noisy)
    for event in bare:
        event.preferred_origin().arrivals = [
            Arrival(pick_id=p.resource_id, phase=p.phase_hint) for p in event.picks
        ]
        for p in event.picks:
            p.phase_hint = ""
    out = wf.correlation_differential_times(bare, st)
    assert len(out) > 50
    pd.testing.assert_frame_equal(out, wf.correlation_differential_times(noisy, st))
