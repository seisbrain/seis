"""The functions of `seis.dvv`: known changes, lags and dates, statuses,
errors and warnings."""

from __future__ import annotations

import warnings

import numpy as np
import obspy
import pandas as pd
import pytest
from seis._seis import dvv as _dvv

import seis
from seis import dvv, examples, pick
from seis.core import _lanes
from seis.warnings import FitFailedWarning, RiskySettingWarning

CHANGES = [0.004, -0.002, 0.0]
WINDOW = {"lag_min": 10.0, "lag_max": 60.0}
BAND = {"frequency_min": 0.5, "frequency_max": 2.0}

#: The options of a call of each method on the default pair, and the tolerance
#: on dv/v against the truth (noise 0.1).
CALLS = {
    "stretching": (BAND, 2e-4),
    "mwcs": ({"window_length": 10.0, **BAND}, 5e-4),
    "wcc": ({"window_length": 10.0, "max_dvv": 0.006}, 5e-4),
    "dtw": ({"max_dvv": 0.02}, 1e-3),
}

COLUMNS = {
    "stretching": ["dvv", "dvv_uncertainty", "cc", "status"],
    "mwcs": ["dvv", "dvv_uncertainty", "intercept", "coherence", "n_windows", "status"],
    "wcc": ["dvv", "dvv_uncertainty", "intercept", "cc", "n_windows", "status"],
    "dtw": ["dvv", "dvv_uncertainty", "intercept", "misfit", "status"],
}

#: The options and columns with another name in the bindings.
COMPILED = {"frequency_min": "freqmin", "frequency_max": "freqmax"}
COMPILED |= {"dvv_uncertainty": "dvv_error", "misfit": "distance"}

every_method = pytest.mark.parametrize("method", CALLS)


def run(method, reference, current, **options):
    given = WINDOW | CALLS[method][0] | options
    return getattr(dvv, method)(reference, current, **given)


def compiled(options: dict) -> dict:
    """The ``options`` as the bindings name them."""
    options = dict(options)
    window = options.pop("lag_min"), options.pop("lag_max")
    named = {COMPILED.get(name, name): value for name, value in options.items()}
    return {"lag_window": window} | named


def dated(patch, before=0.0) -> seis.Patch:
    """The positive lags as a record that starts ``before`` zero lag (s)."""
    seconds = np.timedelta64(round(before * 1e9), "ns")
    part = patch.select(lag_time=(-seconds, None))
    start = patch.get_coord("time_min").values - seconds
    return seis.Patch.from_timeseries(
        part.data, start=start, step=0.05, channel="XX.DVV..HHZ"
    )


def labelled(patch, labels, units=None, dims=("channel", "time")) -> seis.Patch:
    """The samples of ``patch`` at these labels along ``time``."""
    data = patch.data.reshape(-1, len(labels))
    return seis.Patch(data, {"time": seis.get_coord(labels, units=units)}, dims)


@pytest.fixture(scope="module")
def pair() -> tuple[seis.Patch, seis.Spool]:
    return examples.make_dvv_pair(CHANGES, noise_level=0.1, seed=4)


@every_method
@pytest.mark.parametrize("side", ["causal", "acausal", "both"])
def test_known_changes(pair, method, side):
    table = run(method, *pair, side=side)
    assert list(table) == ["seed_id", "time_min", "patch", *COLUMNS[method]]
    assert table.seed_id.tolist() == ["XX.DVV..HHZ"] * 3
    assert table.patch.tolist() == [0, 1, 2]
    days = pd.date_range("2020-01-02", periods=3).to_numpy("M8[ns]")
    np.testing.assert_array_equal(table.time_min, days)
    assert table.time_min.dtype == "datetime64[ns]" and (table.status == 0).all()
    np.testing.assert_allclose(table.dvv, CHANGES, atol=CALLS[method][1])
    assert (table.dvv_uncertainty > 0).all()


@every_method
def test_the_table_is_the_bindings(pair, method):
    """With each option and setting."""
    reference, current = pair
    options = {"side": "both", "max_dvv": 0.02}
    settings = {
        "stretching": {"n_stretch": 301},
        "mwcs": {"window_step": 4.0, "smoothing_half_window": 4, "min_coherence": 0.5}
        | {"max_delay_error": 0.05, "fit_intercept": False},
        "wcc": {"window_step": 4.0, "fit_intercept": False},
        "dtw": {"b": 3, "fit_intercept": False},
    }[method]
    options = WINDOW | CALLS[method][0] | options
    options.pop("settings", None)
    data = np.concatenate([patch.data for patch in current])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RiskySettingWarning)
        table = getattr(dvv, method)(reference, current, **options, settings=settings)
    function = getattr(_dvv, method)
    given = compiled(options) | settings
    want = function(reference.data[0], data, 20.0, -80.0, **given)
    for name in COLUMNS[method]:
        np.testing.assert_array_equal(table[name], want[COMPILED.get(name, name)])


def test_dtw_refuses_what_its_shifts_cannot_follow(pair):
    """It gave 0.002 for a change of 0.15, with status 0."""
    for b, largest in ((1, 0.5), (5, 0.2), (10, 0.1), (50, 0.02)):
        run("dtw", *pair, max_dvv=largest, settings={"b": b})
    said = r"^max_dvv: must be at most 1 / b, .* got 0\.2 with b 10; give a smaller b"
    with pytest.raises(ValueError, match=said):
        run("dtw", *pair, max_dvv=0.2)
    with pytest.raises(ValueError, match=r"got 0\.1 with b 50"):
        run("dtw", *pair, max_dvv=0.1, settings={"b": 50})


def test_the_settings_are_those_of_the_methods():
    for method in CALLS:
        for name in dvv.SETTINGS.keys() - _dvv.DEFAULTS[method].keys():
            with pytest.raises(ValueError, match=f"no '{name}'; there are"):
                run(method, None, None, settings={name: 7})


@every_method
def test_the_reference_has_no_error(pair, method):
    """Compared with itself it fits exactly, which says nothing of its error."""
    reference, current = pair
    table = run(method, reference, [reference, *current])
    assert table.dvv[0] == pytest.approx(0.0, abs=1e-8) and table.status[0] == 0
    assert table.dvv_uncertainty.isna().tolist() == [True, False, False, False]


class TestDates:
    """Waveforms with dates, such as records of earthquakes."""

    @every_method
    @pytest.mark.parametrize("side", ["both", None])
    @pytest.mark.parametrize("before", [0.0, 5.0, 70.0])
    def test_zero_lag(self, method, before, side):
        """Is so many seconds after the first sample. The coda is after it, which
        nobody has to say, however early the record begins."""
        reference, current = examples.make_dvv_pair(CHANGES, seed=4)
        half = reference.shape[1] // 2
        early = reference.data[:, :half]  # (nothing changes before the origin)
        current = [
            patch.update(data=np.hstack([early, patch.data[:, half:]]))
            for patch in current
        ]
        want = run(method, reference, current, side="causal")
        records = [dated(patch, before) for patch in current]
        options = {"zero_lag": before, "side": side}
        got = run(method, dated(reference, before), records, **options)
        np.testing.assert_allclose(got.dvv, want.dvv, atol=1e-8)
        early = want.time_min - pd.Timedelta(before, "s")
        assert got.time_min.tolist() == early.tolist()

    def test_it_must_be_given(self, pair):
        reference, current = pair
        with pytest.raises(ValueError, match="zero_lag: must be given for waveforms"):
            run("dtw", dated(reference), [dated(patch) for patch in current])
        with pytest.raises(ValueError, match="zero_lag: must not be given"):
            run("dtw", *pair, zero_lag=0.0)
        with pytest.raises(ValueError, match=r"^zero_lag: must be finite"):
            run("dtw", *map(dated, (reference, current[0])), zero_lag=np.nan)
        records = [dated(patch, 5.0) for patch in (reference, current[0])]
        for wrong in ({"side": "acausal"}, {"lag_min": 10.0, "lag_max": 90.0}):
            match = r"^lag_min and lag_max: .* from -5 to 80 s, not .*; change lag_min"
            with pytest.raises(ValueError, match=match):
                run("dtw", *records, zero_lag=5.0, **wrong)

    def test_kinds_of_waveforms(self, pair):
        """Streams, patches of several channels in either order, spools."""
        reference, current = dated(pair[0]), [dated(patch) for patch in pair[1]]
        want = run("mwcs", reference, current, zero_lag=0.0)
        traces = [patch.to_obspy()[0] for patch in current]
        together = seis.Patch(
            np.concatenate([patch.data for patch in current]),
            {"time": reference.get_coord("time")},
            ("channel", "time"),
        )
        for given in (
            obspy.Stream(traces),
            seis.spool(current),
            together,
            together.transpose("time", "channel"),
        ):
            got = run("mwcs", reference.to_obspy(), given, zero_lag=0.0)
            pd.testing.assert_frame_equal(got[COLUMNS["mwcs"]], want[COLUMNS["mwcs"]])
            whole = isinstance(given, seis.Patch)
            assert got.patch.tolist() == ([0, 0, 0] if whole else [0, 1, 2])

    def test_a_trace_with_a_gap(self, pair):
        """Each part has a row; neither is as long as the reference."""
        reference, current = (dated(p).to_obspy()[0] for p in (pair[0], pair[1][0]))
        split = current.copy()
        split.data = np.ma.masked_array(split.data, np.arange(len(split)) == 700)
        with pytest.warns(FitFailedWarning, match=r"2 of 3 .* a wcc dv/v: 2 sampling"):
            table = run("wcc", reference, [current, split], zero_lag=0.0)
        assert table.status.tolist() == [0, 6, 6] and table.patch.tolist() == [0, 1, 2]
        with pytest.raises(ValueError, match="one channel without gaps, got 2 records"):
            run("wcc", split, current, zero_lag=0.0)


class TestRows:
    def test_what_cannot_be_measured(self, pair):
        """Keeps its row, with the reason."""
        reference, current = pair
        bad = current[2].data.copy()
        bad[0, 2000] = np.nan
        given = [current[0], current[1].select(lag_time=(None, -1), samples=True)]
        given.append(current[2].update(data=bad))
        with pytest.warns(FitFailedWarning, match=r"2 of 3 current trace\(s\)") as said:
            table = run("wcc", reference, given)
        assert "1 sampling rate" in str(said[0].message)
        assert table.status.tolist() == [0, 6, 1]
        assert table.dvv.isna().tolist() == [False, True, True]
        assert table.n_windows.tolist()[1:] == [0, 0]
        assert set(table.status) <= set(dvv.STATUS)

    def test_nothing_to_measure(self, pair):
        """None at the lags of the reference is an error."""
        reference, current = pair
        half = reference.select(lag_time=(0, None))
        with pytest.raises(ValueError, match="none of its 3 waveforms has the"):
            run("dtw", half, current)

    def test_channels_of_the_correlations_of_records(self):
        """Straight from `Patch.correlate()`: impulses at a station, and at the
        sensors of another what the ground between makes of them."""
        reference, current = examples.make_dvv_pair(CHANGES, noise_level=0.05)
        npts = reference.shape[1]
        impulse = np.eye(1, npts, npts // 2)

        def correlate(*records):
            patch = seis.Patch(
                np.concatenate([impulse, *records]),
                {
                    "time": seis.get_coord(start="2024-01-01", step=0.05, shape=npts),
                    "channel": np.arange(len(records) + 1),
                    "station": ("channel", list("ABBB"[: len(records) + 1])),
                    "location": ("channel", ["", "00", "10", "20"][: len(records) + 1]),
                },
                ("channel", "time"),
                {"network": "XX"},
            )
            return patch.correlate(channel=0).select(channel=(1, None), samples=True)

        first, others = correlate(reference.data), correlate(*(p.data for p in current))
        table = run("stretching", first, others, side="both")
        np.testing.assert_allclose(table.dvv, CHANGES, atol=2e-4)
        assert table.seed_id.tolist() == ["XX.B.00.", "XX.B.10.", "XX.B.20."]
        assert (table.time_min == np.datetime64("2024-01-01")).all()
        turned = others.transpose(*reversed(others.dims))
        pd.testing.assert_frame_equal(
            run("stretching", first, turned, side="both"), table
        )

    def test_places_of_patches(self, pair):
        """A patch without samples counts."""
        reference, current = pair
        empty = current[1].select(lag_time=(0, 0), samples=True)
        table = run("stretching", reference, [current[0], empty, current[2]])
        assert table.patch.tolist() == [0, 2]


class TestStations:
    """The reference and the current waveforms are of the same stations."""

    @staticmethod
    def lags(source, seed_id) -> seis.Patch:
        """The lags of a source and a channel."""
        reference, _ = examples.make_dvv_pair()
        coords = {"source_seed_id": [source], "seed_id": [seed_id]}
        coords["lag_time"] = reference.get_coord("lag_time")
        data = reference.data[..., None]
        return seis.Patch(data, coords, ("seed_id", "lag_time", "source_seed_id"))

    @every_method
    def test_another_pair(self, method):
        """Is an error, and so is the same one with its lags turned round."""
        one = self.lags("XX.A..HHZ", "XX.B..HHZ")
        for source, station in ("AC", "CB", "BA"):
            other = self.lags(f"XX.{source}..HHZ", f"XX.{station}..HHZ")
            match = f"waveform 1 is of XX.{source} with XX.{station}, but .* XX.A with"
            with pytest.raises(ValueError, match=match):
                run(method, one, [one, other])

    def test_other_channels(self):
        """Of the same stations are fine, and so is what names no station."""
        one = self.lags("XX.A..HHZ", "XX.B..HHZ")
        nameless = labelled(one, one.get_coord("lag_time").values)
        given = [one, self.lags("XX.A.00.HHN", "XX.B.10.HHE"), nameless]
        assert (run("stretching", one, given).status == 0).all()
        assert (run("stretching", nameless, given).status == 0).all()

    def test_dates(self, pair):
        """The station of a record counts alone."""
        coda = dated(pair[0])
        time = coda.get_coord("time")
        other = seis.Patch.from_timeseries(
            coda.data, start=time.min(), step=0.05, channel="XX.B..HHZ"
        )
        with pytest.raises(ValueError, match=r"0 is of XX\.B, but .* of XX\.DVV;"):
            run("dtw", coda, other, zero_lag=0.0)


def test_a_reference_without_data():
    """The stack of a pair that no window held, and one with a sample missing."""
    reference, current = examples.make_dvv_pair()
    none = reference.update(data=np.full(reference.shape, np.nan))
    with pytest.raises(ValueError, match=r"^reference: all its .* one patch before"):
        run("dtw", none, current)
    data = reference.data.copy()
    data[0, 7] = np.nan
    with pytest.raises(ValueError, match="reference has non-finite samples"):
        run("dtw", reference.update(data=data), current)


class TestLags:
    """Zero lag is where the label is 0."""

    @every_method
    def test_both_sides(self, pair, method):
        """Unless one is named, or there is one alone."""
        whole = run(method, *pair)
        pd.testing.assert_frame_equal(run(method, *pair, side="both"), whole)
        for lags, side in (((0, None), "causal"), ((None, 0), "acausal")):
            half = [patch.select(lag_time=lags) for patch in (pair[0], *pair[1])]
            one = run(method, half[0], half[1:])
            pd.testing.assert_frame_equal(one, run(method, *pair, side=side))
            assert (one.dvv != whole.dvv)[:2].all()

    @every_method
    @pytest.mark.parametrize("cut", [0, 1])
    def test_a_step_of_no_whole_nanoseconds(self, method, cut):
        """The labels are rounded, zero lag is at its sample all the same."""
        pair = examples.make_dvv_pair(
            0.008, sampling_rate=30.0, duration=30.0, noise_level=0.2
        )
        part = slice(cut, 1801 - cut)
        given = [
            patch.select(lag_time=(part.start, part.stop), samples=True)
            for patch in (pair[0], *pair[1])
        ]
        options = CALLS[method][0] | {"lag_min": 2.0, "lag_max": 10.0, "max_dvv": 0.01}
        options.pop("settings", None)
        if "window_length" in options:
            options["window_length"] = 4.0
        for side in ("acausal", "both"):
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RiskySettingWarning)
                table = run(method, *given, side=side, **options, settings=None)
            traces = [patch.data[:, part] for patch in (pair[0], *pair[1])]
            start = (cut - 900) / 30.0
            want = getattr(_dvv, method)(
                traces[0][0], traces[1], 30.0, start, side=side, **compiled(options)
            )
            np.testing.assert_allclose(table.dvv, want["dvv"], rtol=1e-6)

    def test_kinds_of_labels(self, pair):
        """Time differences or numbers along ``time``."""
        reference, current = pair[0], pair[1][0]
        want = run("stretching", reference, current, side="both").dvv
        lags = reference.get_coord("lag_time").values
        seconds = lags / np.timedelta64(1, "s")
        # (a float32 spacing is known to 1e-8 of it: a sample less in the window)
        for labels, units, atol in (
            (lags, None, 0.0),
            (seconds, "s", 0.0),
            (seconds.astype("f4"), None, 2e-6),
        ):
            of = [labelled(patch, labels, units) for patch in (reference, current)]
            got = run("stretching", *of, side="both").dvv
            np.testing.assert_allclose(got, want, rtol=0.0, atol=atol)
        with pytest.raises(ValueError, match="must have lags or dates"):
            run("stretching", reference, dated(current))

    def test_whole_seconds(self):
        """Integers are seconds too."""
        patch = seis.Patch(np.zeros(101), {"time": np.arange(-50, 51)}, ("time",))
        lanes = _lanes.lanes(patch, lags=True)
        assert lanes.rate.tolist() == [1.0] and lanes.lag.tolist() == [True]
        assert lanes.start.tolist() == [-50 * 10**9]

    def test_lags_after_zero(self, pair):
        """A patch need not hold zero lag."""
        # (so that both have all the samples it reads)
        late = {"lag_min": 50.0, "lag_max": 60.0}
        want = run("stretching", *pair, side="causal", **late)
        second = np.timedelta64(1, "s")
        later = [p.select(lag_time=(5 * second, None)) for p in (pair[0], *pair[1])]
        got = run("stretching", later[0], later[1:], **late)
        np.testing.assert_allclose(got.dvv, want.dvv, atol=1e-9)

    def test_other_first_lags(self, pair):
        """A row whose lags begin elsewhere is not measured."""
        reference = pair[0]
        seconds = reference.get_coord("lag_time").values / np.timedelta64(1, "s")
        given = [labelled(reference, seconds + by) for by in (0.0, 1e-5, 0.05)]
        with pytest.warns(FitFailedWarning, match="1 of 3 .* or first lag"):
            table = run("stretching", labelled(reference, seconds), given)
        assert table.status.tolist() == [0, 0, 6]

    def test_rates_of_a_day(self):
        """Over a day, rates that differ in their last digits move the first
        lag by more than 1 % of a sample, and zero lag by nothing."""
        n = 20 * 86_400
        lags = np.arange(-n, n + 1)
        rng = np.random.default_rng(0)
        near = np.abs(lags) <= 3000
        fine = np.arange(-3300, 3301)
        noise = np.interp(fine, fine[::5], rng.normal(size=1321))

        def patch(step, change=0.0, shift=0):
            data = np.zeros(len(lags))
            data[near] = np.interp(lags[near] * (1 + change), fine, noise)
            start, step = (shift - n) * float(step), float(step)
            labels = seis.get_coord(start=start, step=step, shape=len(lags))
            return seis.Patch(data, {"time": labels}, ("time",))

        steps = (0.05, np.float32(0.05), 0.05 * (1 + 2e-7), 0.05 * (1 + 1e-6))
        current = [patch(step, 0.002) for step in steps]
        current += [patch(0.05, 0.002, 1), patch(0.05 * (1 + 2e-5), 0.002)]
        with pytest.warns(FitFailedWarning, match="2 of 6"):
            table = run("stretching", patch(0.05), current, lag_max=100, side="both")
        assert table.status.tolist() == [0, 0, 0, 0, 6, 6]
        np.testing.assert_allclose(table.dvv[:4], 0.002, atol=2e-4)

    def test_lags_beside_times(self):
        """With a ``time`` too, ``lag_time`` is a dimension as any other."""
        time = seis.get_coord(start="2024-01-01", step=0.01, shape=50)
        data = np.random.default_rng(0).normal(size=(3, 50))
        coords = {"lag_time": [0.0, 1.0, 2.0], "time": time}
        patch = seis.Patch(data, coords, ("lag_time", "time"))
        lanes = _lanes.lanes(patch, lags=True)
        assert not lanes.lag.any() and lanes.npts.tolist() == [50] * 3
        np.testing.assert_array_equal(lanes.data, data)

    def test_refused(self, pair):
        reference = pair[0]
        seconds = reference.get_coord("lag_time").values / np.timedelta64(1, "s")
        uneven = np.sort(np.random.default_rng(0).uniform(-80, 80, len(seconds)))
        one = reference.select(lag_time=(0, 1), samples=True)
        cases = {
            "its time is in ms, not in s": labelled(reference, seconds, "ms"),
            "its lags are not evenly spaced": labelled(reference, uneven),
            "its time is out of range": labelled(reference, seconds + 1e10),
            "its lags do not increase": labelled(reference, seconds[::-1]),
            "its time holds neither times nor lags": labelled(
                reference, [f"{k}" for k in range(len(seconds))]
            ),
            "one sample gives no sampling rate": labelled(one, seconds[:1]),
        }
        for match, bad in cases.items():
            with pytest.raises(ValueError, match=f"patch 0: {match}"):
                run("stretching", reference, bad)

    def test_several_sources(self, pair):
        times = seis.get_coord(start="2024-01-01", step=0.05, shape=500)
        data = np.random.default_rng(0).normal(size=(3, 500))
        coords = {"time": times, "channel": np.arange(3)}
        lags = seis.Patch(data, coords, ("channel", "time")).correlate(channel=None)
        with pytest.raises(ValueError, match=r"several sources .*: select one"):
            run("stretching", pair[0], lags)
        one = lags.select(source_channel=(0, 1), samples=True)
        assert len(_lanes.lanes(one, lags=True)) == 3

    def test_other_functions_want_times(self, pair):
        reference = pair[0]
        seconds = np.arange(reference.shape[1]) / 20.0
        with pytest.raises(ValueError, match="waveforms have time and at most one"):
            pick.trigger(reference, trigger_threshold=3.0, detrigger_threshold=1.0)
        with pytest.raises(ValueError, match="its time holds numbers, not times"):
            pick.trigger(
                labelled(reference, seconds),
                trigger_threshold=3.0,
                detrigger_threshold=1.0,
            )


def test_small_changes_by_stretching():
    """No change is no special point: with few samples in a period and some noise,
    one of 1e-4 is not made larger, and none scatters no more than others."""
    band = {"frequency_min": 4.0, "frequency_max": 8.0}
    for change in (0.0, 1e-4):
        pair = examples.make_dvv_pair([change] * 16, noise_level=0.2, **band)
        got = run("stretching", *pair, **band).dvv
        assert got.mean() == pytest.approx(change, abs=1e-5)
        assert got.std() < 2e-5


@pytest.mark.parametrize("side", ["causal", "both"])
def test_the_error_of_stretching_is_the_scatter(side):
    """Of a coda that decays to a twentieth over the lags."""
    pair = examples.make_dvv_pair([0.003] * 64, noise_level=0.2)
    table = run("stretching", *pair, side=side, lag_min=5.0, lag_max=75.0)
    assert 0.8 < table.dvv_uncertainty.mean() / table.dvv.std() < 1.5


def test_dtw_error_is_at_least_a_sample():
    """Shifts of whole samples say no more, and none at all is no exact 0."""
    changes = [0.0, 1e-5, 0.01]
    reference, current = examples.make_dvv_pair(changes, noise_level=1e-6)
    for side, span in (("causal", 50.0), ("both", 120.0)):
        out = run("dtw", reference, current, side=side)
        least = 1 / (20.0 * span)
        assert (out.dvv[:2] == 0).all() and (out.status == 0).all()
        np.testing.assert_allclose(out.dvv_uncertainty[:2], least, rtol=1e-9)
        assert out.dvv_uncertainty[2] >= least
        assert (abs(out.dvv - changes) <= 2 * out.dvv_uncertainty).all()


def test_dtw_in_noise():
    """The path of the defaults follows the coda, not the noise."""
    pair = examples.make_dvv_pair([0.003] * 8, noise_level=0.5)
    table = dvv.dtw(*pair, **WINDOW)
    np.testing.assert_allclose(table.dvv, 0.003, atol=2e-3)


def test_mwcs_settings(pair):
    strict = {"min_coherence": 1.0}  # above every window's: none fitted
    with pytest.warns(FitFailedWarning, match="too few usable windows"):
        table = run("mwcs", *pair, settings=strict)
    assert (table.status == 3).all() and (table.n_windows == 0).all()
    origin = run("mwcs", *pair, settings={"fit_intercept": False})
    assert (origin.intercept == 0.0).all()
    np.testing.assert_allclose(origin.dvv, CHANGES, atol=5e-4)


def test_wcc_says_which_max_dvv_is_safe():
    """Noisy 1 to 7 Hz correlations in windows of 4 s: without a bound the window
    at -8 s takes a peak 0.6 s away, and the sign of dv/v is wrong."""
    band = dict(frequency_min=1.0, frequency_max=7.0, duration=20.0)
    pair = examples.make_dvv_pair(-0.005, **band, noise_level=0.6, seed=7)
    options = dict(lag_min=2.0, lag_max=10.0, side="both", window_length=4.0)
    with pytest.warns(RiskySettingWarning, match="max_dvv=inf lets") as said:
        free = dvv.wcc(*pair, max_dvv=np.inf, **options)
    assert free.dvv[0] > 0.01
    named = float(str(said[0].message).split("; max_dvv=")[1].split()[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        safe = dvv.wcc(*pair, max_dvv=named, **options)
    assert safe.dvv[0] == pytest.approx(-0.005, abs=5e-4)
    # below the change no window is left
    with pytest.warns(FitFailedWarning, match="too few usable windows"):
        low = dvv.wcc(*pair, max_dvv=0.001, **options)
    assert low.status.tolist() == [3] and low.n_windows.tolist() == [0]
    # which is no news beside one that is measured
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        both = dvv.wcc(pair[0], [pair[0], *pair[1]], max_dvv=0.001, **options)
    assert both.status.tolist() == [0, 3]


def test_errors(pair):
    with pytest.raises(TypeError, match="cannot make a spool of float64"):
        run("wcc", pair[0].data, pair[1])
    with pytest.raises(ValueError, match="gaps, got 0 records"):
        run("wcc", [], pair[1])
    with pytest.raises(TypeError, match="required keyword-only argument: 'max_dvv'"):
        dvv.wcc(*pair, **WINDOW, window_length=10.0)
    # Checked before any waveform is read.
    for method, options, match in (
        ("stretching", {"settings": {"n_stretch": 2**61}}, "^n_stretch: must be in"),
        ("dtw", {"lag_min": 60.0, "lag_max": 10.0}, "^lag_min: must be below lag_max"),
        ("wcc", {"lag_min": -1.0}, "^lag_min: must be finite and not negative"),
        ("dtw", {"side": "left"}, "^side: must be one of"),
        ("wcc", {"max_dvv": 0.0}, "^max_dvv: must be positive"),
        ("mwcs", {"frequency_min": 3.0}, "frequency_max .* must be above"),
    ):
        with pytest.raises(ValueError, match=match):
            run(method, None, None, **options)


def test_example_pair():
    reference, current = examples.make_dvv_pair([0.01], noise_level=0.5)
    assert reference.shape == (1, 3201) and len(current) == 1
    rms = np.sqrt(np.mean(reference.data**2))
    _, clean = examples.make_dvv_pair([0.01])
    added = current[0].data - clean[0].data
    assert np.sqrt(np.mean(added**2)) == pytest.approx(0.5 * rms, rel=1e-9)
    # Negative lags have their own phases: the two sides differ.
    assert not np.allclose(reference.data[0, :1600][::-1], reference.data[0, 1601:])
