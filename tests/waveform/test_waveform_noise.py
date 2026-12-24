"""Ambient noise correlations: `reject_windows()`, `stack()` and the way from
records to a stack, against sums made by hand, ObsPy and known travel times."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from obspy.signal.cross_correlation import correlate
from seis._seis import patch as _bindings

import seis
import seis.warnings as sw
import seis.waveform as wf
from seis import dvv, surface

START = np.datetime64("2024-01-01", "ns")
SECOND = np.timedelta64(1, "s")
HOUR = np.timedelta64(3600, "s")


def record(data, station="A", start=START, step=0.1) -> seis.Patch:
    """The record of one channel."""
    ids = [f"XX.{station}..HHZ"]
    return seis.Patch.from_timeseries(data, start=start, step=step, channel=ids)


def noise(n_windows=6, stations="ABC", n=500, seed=0, dtype="f8") -> list[seis.Patch]:
    """Windows of noise, an hour apart."""
    rng = np.random.default_rng(seed)
    return [
        seis.Patch.from_timeseries(
            rng.normal(size=(len(stations), n)).astype(dtype),
            start=START + k * HOUR,
            step=0.1,
            channel=[f"XX.{station}..HHZ" for station in stations],
        )
        for k in range(n_windows)
    ]


def texts(said) -> list[str]:
    return [str(warning.message) for warning in said]


def changed(patch, change) -> seis.Patch:
    """The patch after ``change(data)``."""
    data = patch.data.copy()
    change(data)
    return patch.update(data=data)


class TestRejectWindows:
    def test_an_earthquake(self):
        """Takes the channel out of its window, and no more, without a warning."""
        windows = noise()

        def shake(data):
            data[1, 200:260] += 100 * np.hanning(60)

        windows[2] = changed(windows[2], shake)
        out = wf.reject_windows(windows)
        assert isinstance(out, seis.Spool) and out[2]._raw.is_pending
        for k, (got, given) in enumerate(zip(out, windows, strict=True)):
            assert got.dims == given.dims and dict(got.coords) == dict(given.coords)
            assert dict(got.attrs) == dict(given.attrs) and got.dtype == given.dtype
            rows = [0, 2] if k == 2 else [0, 1, 2]
            np.testing.assert_array_equal(got.data[rows], given.data[rows])
        assert np.isnan(out[2].data[1]).all()

    def test_the_usual_level_is_of_the_channel(self):
        """A loud station and an offset are no reason."""

        def louder(data):
            data[0] *= 1000
            data[1] += 1e6

        windows = [changed(patch, louder) for patch in noise(dtype="f4")]
        out = wf.reject_windows(windows, max_over_std=6.0)
        assert all(a == b for a, b in zip(out, windows, strict=True))
        # (the peaks of 500 samples are above 2.5 standard deviations)
        with pytest.warns(sw.MissingWaveformWarning, match=r"^no channel is left"):
            out = wf.reject_windows(windows, max_over_std=2.0)
        assert sum(np.isnan(patch.data).all(axis=1).sum() for patch in out) == 18

    def test_dead_and_broken(self):
        windows = noise(4)

        def dead(data):
            data[0], data[2, 7] = 5.0, np.nan

        windows[1] = changed(windows[1], dead)
        with pytest.warns(sw.MissingWaveformWarning) as said:
            out = wf.reject_windows(windows)
        (text,) = texts(said)
        assert text.startswith("2 channel(s)") and "all the same or not all" in text
        assert "XX.A..HHZ at 2024-01-01T01:00:00" in text
        lost = [np.isnan(patch.data).all(axis=1).tolist() for patch in out]
        assert lost == [[False] * 3, [True, False, True], [False] * 3, [False] * 3]

    def test_a_quiet_station(self):
        """Whose noise is of whole counts, many of them zero, is kept."""
        data = np.random.default_rng(4).normal(size=5000).round().astype("i4")
        assert (data == 0).mean() > 0.3
        windows = seis.spool(record(data)).chunk(time=100)
        assert all(
            a == b for a, b in zip(wf.reject_windows(windows), windows, strict=True)
        )

    @pytest.mark.parametrize("value", [0.0, 0.1, 1e-9])
    def test_constant_samples(self, value):
        """Are a dead channel, also where their mean is off by rounding."""
        dead = record(np.full(3000, value))
        with pytest.warns(sw.MissingWaveformWarning, match="^1 .* all the same"):
            assert np.isnan(wf.reject_windows(dead).data).all()

    def test_a_channel_that_is_left_alone(self):
        """Has the usual level that it had among others."""
        data = np.sin(np.arange(6000) * 0.1)
        data[5200:5300] += 100 * np.sin(np.arange(100))
        other = np.random.default_rng(0).normal(size=5000)
        windows = seis.Spool([record(data), record(other, "B")])
        windows = windows.chunk(time=100, align=True).concatenate(seed_id=None)
        assert [patch.shape[0] for patch in windows] == [2, 2, 2, 2, 2, 1]
        out = wf.reject_windows(windows)
        assert np.isnan(out[5].data).all()

    @pytest.mark.parametrize("turned", [False, True])
    def test_a_fibre(self, turned):
        """One patch, cut or not, of whole numbers and in either order."""
        data = np.random.default_rng(1).integers(-50, 50, (4, 3000), "i2")
        data[3, 1000:2000] = 5
        fibre = seis.Patch.from_timeseries(
            data, start=START, step=0.01, distance=np.arange(4) * 10.0
        )
        fibre = fibre.transpose("time", "distance") if turned else fibre
        windows = seis.spool(fibre).chunk(time=10)
        with pytest.warns(
            sw.MissingWaveformWarning, match=r": 30\.0 at 2024-01-01T00:"
        ):
            out = wf.reject_windows(windows)
        assert [patch.dtype for patch in out] == ["i2", "f8", "i2"]
        want = windows[1].data.astype("f8")
        want[(slice(None), 3) if turned else 3] = np.nan
        np.testing.assert_array_equal(out[1].data, want)
        whole = wf.reject_windows(fibre)
        assert isinstance(whole, seis.Patch) and whole.shape == fibre.shape

    def test_a_trace_and_no_samples(self):
        """A patch of time alone is one channel; one without samples stays as
        it is."""
        data = np.random.default_rng(2).normal(size=1000)
        data[700] = 300.0
        times = seis.get_coord(start=START, step=0.1, shape=1000)
        trace = seis.Patch(data, {"time": times}, ("time",))
        windows = seis.spool(trace).chunk(time=20)
        out = wf.reject_windows(windows)
        assert [np.isnan(p.data).all() for p in out] == [k == 3 for k in range(5)]
        nothing = noise(1)[0].select(time=(0, 0), samples=True)
        assert wf.reject_windows(nothing) == nothing

    def test_the_order_of_windows(self):
        """Changes nothing."""
        windows = noise()
        windows[4] = changed(windows[4], lambda data: data.__setitem__((0, 9), 1e3))
        out, back = (wf.reject_windows(w) for w in (windows, windows[::-1]))
        assert [a.data.tobytes() for a in out] == [b.data.tobytes() for b in back][::-1]

    def test_refused(self):
        for value in (0, -1.0, float("nan")):
            with pytest.raises(ValueError, match="max_over_std: must be above 0"):
                wf.reject_windows(noise(), max_over_std=value)
        assert len(wf.reject_windows([])) == 0


def pairs_of(patches) -> dict[tuple[str, str], list[tuple]]:
    """The finite correlations of each pair in ``patches``, with the first and
    the last sample they are of, in the order of time."""
    found: dict = {}
    for patch in sorted(patches, key=lambda p: p.coords["starttime"].values):
        a, b = (patch.get_array(n).tolist() for n in ("seed_id", "source_seed_id"))
        dates = [patch.coords[n].values for n in ("starttime", "endtime")]
        for i, one in enumerate(a):
            for j, other in enumerate(b):
                if np.isfinite(patch.data[i, :, j]).all():
                    kept = found.setdefault((one, other), [])
                    kept.append((patch.data[i, :, j].astype("f8"), *dates))
    return found


def check(stack, patches) -> None:
    """The stack is the mean of the correlations of each pair."""
    want = pairs_of(patches)
    assert stack.dims == ("seed_id", "lag_time", "source_seed_id")
    a, b = (stack.get_array(n).tolist() for n in ("seed_id", "source_seed_id"))
    count, start, end = (
        stack.get_array(n) for n in ("n_windows", "starttime", "endtime")
    )
    held = set()
    for i, one in enumerate(a):
        for j, other in enumerate(b):
            of = want.get((one, other), [])
            assert count[i, j] == len(of)
            if not of:
                assert np.isnan(stack.data[i, :, j]).all() and np.isnat(start[i, j])
                continue
            held.add((one, other))
            mean = np.mean([x for x, *_ in of], axis=0)
            np.testing.assert_allclose(stack.data[i, :, j], mean, atol=1e-6)
            assert start[i, j] == min(s for _, s, _ in of)
            assert end[i, j] == max(e for *_, e in of)
    assert held == set(want)


class TestStack:
    @pytest.fixture(scope="class")
    def windows(self) -> list[seis.Patch]:
        """Correlations of windows with different stations, in different
        orders, one of them dead."""
        stations = ["ABC", "CA", "ABC", "BDA", "ABC", "D", "CBAD"]
        windows = [
            noise(1, names, seed=k, dtype="f4")[0] for k, names in enumerate(stations)
        ]
        windows[2] = changed(windows[2], lambda data: data[1].fill(np.nan))
        out = []
        for k, patch in enumerate(windows):
            time = seis.get_coord(start=START + k * HOUR, step=0.1, shape=500)
            coords = {n: (patch.coords.dim_map[n], c) for n, c in patch.coords.items()}
            coords |= {"time": (("time",), time)}
            depth = [float(ord(x)) for x in stations[k]]
            coords |= {"depth": ("seed_id", seis.get_coord(depth, units="m"))}
            made = seis.Patch(patch.data, coords, patch.dims, dict(patch.attrs))
            out.append(made.correlate(seed_id=None, max_lag=2.0))
        return out

    def test_by_the_ids(self, windows):
        (stack,) = wf.stack(windows)
        check(stack, windows)
        assert stack.dtype == np.float32
        ids = stack.get_array("seed_id").tolist()
        assert ids == [f"XX.{name}..HHZ" for name in "ABCD"]
        # what lies along the channels goes with them
        assert stack.get_array("station").tolist() == list("ABCD")
        assert stack.get_array("depth").tolist() == [65, 66, 67, 68]
        assert stack.get_coord("depth").units == "m"
        assert stack.get_coord("lag_time") == windows[0].get_coord("lag_time")

    def test_the_order_of_windows(self, windows):
        """Changes no bit."""
        (stack,), (other,) = wf.stack(windows), wf.stack(windows[::-1])
        assert stack == other

    def test_all_alike(self):
        """Channels stay in their order, also those with one label."""
        spool = seis.Spool(noise(5, "CAB")).correlate(seed_id=None, normalize=True)
        (stack,) = wf.stack(spool)
        check(stack, list(spool))
        assert stack.get_array("station").tolist() == list("CAB")
        assert dict(stack.attrs) == {
            k: v for k, v in spool[0].attrs.items() if k != "data_id"
        }

    def test_a_label_of_two_channels(self):
        """Is refused: the pairs could not be told."""
        (patch,) = noise(1, "AB")
        coords = {"time": patch.get_coord("time"), "channel": ["HHZ", "HHZ"]}
        coded = seis.Patch(patch.data, coords, ("channel", "time"))
        lags = coded.correlate(channel=None)
        with pytest.raises(
            ValueError, match=r"^correlations\[0\]: .* HHZ twice; .* seed_id=None"
        ):
            wf.stack([lags, lags])

    def test_parts_of_a_fibre(self):
        """The distances of the sources are computed anew in each window, and
        so are off by rounding: they are the same channels."""
        data = np.random.default_rng(5).normal(size=(12, 2000))
        fibre = seis.Patch.from_timeseries(
            data, start=START, step=0.01, distance=np.arange(12) * 2.4
        )
        windows = seis.spool(fibre).chunk(time=10)
        parts = [
            window.select(distance=part, samples=True).correlate(
                distance=None, max_lag=0.1
            )
            for window, part in zip(windows, [(0, 8), (1, 12)], strict=True)
        ]
        labels = [set(p.get_array("source_distance").tolist()) for p in parts]
        assert len(labels[0] | labels[1]) > 12
        (stack,) = wf.stack(parts)
        assert stack.shape == (12, 21, 12)
        first, count = parts[0].get_array("source_distance"), np.ones((12, 12))
        np.testing.assert_array_equal(stack.get_array("source_distance")[:8], first)
        count[1:8, 1:8], count[0, 8:], count[8:, 0] = 2, 0, 0
        np.testing.assert_array_equal(stack.get_array("n_windows"), count)
        want = (parts[0].data[1:, :, 1:] + parts[1].data[:7, :, :7]) / 2
        np.testing.assert_allclose(stack.data[1:8, :, 1:8], want, atol=1e-12)

    @pytest.mark.parametrize(
        ("length", "step"), [(1, None), (2, None), (3, 1), (2, 3), (24, None)]
    )
    def test_periods(self, windows, length, step):
        """Start at multiples of the step; a window is in those it starts in."""
        options = {"window_length": length * 3600}
        if step is not None:
            options["window_step"] = step * 3600
        stacks = wf.stack(windows, **options)
        want = {}
        for n in range(24):
            first = START + n * (step or length) * HOUR
            starts = [p.coords["starttime"].values for p in windows]
            held = [
                patch
                for patch, start in zip(windows, starts, strict=True)
                if first <= start < first + length * HOUR
            ]
            if held:
                want[n] = held
        assert len(stacks) == len(want)
        for stack, held in zip(stacks, want.values(), strict=True):
            check(stack, held)

    def test_periods_from_1970(self):
        """Not from the first window."""
        hours = noise(5)[3:]
        stacks = wf.stack(
            seis.Spool(hours).correlate(seed_id=None), window_length=4 * 3600
        )
        starts = [stack.get_array("starttime")[0, 0] for stack in stacks]
        assert starts == [START + 3 * HOUR, START + 4 * HOUR]

    def test_stacks_of_stacks(self, windows):
        """Count as their windows; they can't be cut into periods."""
        (whole,) = wf.stack(windows)
        parts = wf.stack(windows, window_length=3 * 3600)
        (again,) = wf.stack(parts)
        np.testing.assert_allclose(again.data, whole.data, atol=1e-5)
        for name in ("n_windows", "starttime", "endtime"):
            np.testing.assert_array_equal(again.get_array(name), whole.get_array(name))
        with pytest.raises(
            ValueError, match=r"^window_length: .* got a stack in correlations\[0\]$"
        ):
            wf.stack(parts, window_length=6 * 3600)

    def test_a_turned_stack(self, windows):
        """Keeps its weights and dates."""
        turn = ("source_seed_id", "lag_time", "seed_id")
        parts = [
            part.transpose(*turn) for part in wf.stack(windows, window_length=2 * 3600)
        ]
        (stack,), (whole,) = wf.stack(parts), wf.stack(windows)
        assert stack.dims == turn
        np.testing.assert_allclose(stack.data, whole.data.transpose(2, 1, 0), atol=1e-5)
        for name in ("n_windows", "starttime", "endtime"):
            np.testing.assert_array_equal(
                stack.get_array(name), whole.get_array(name).T
            )

    def test_a_period_without_a_window(self):
        """Adds nothing to a stack of the periods."""
        windows = noise(3, "A")
        windows[0] = changed(windows[0], lambda data: data.fill(np.nan))
        lags = seis.Spool(windows).correlate(seed_id=None, max_lag=1.0)
        with pytest.warns(sw.MissingWaveformWarning) as said:
            parts = wf.stack(lags, window_length=3600)
        (text,) = texts(said)
        assert " in 1 of 3 periods, first from 2024-01-01T00:00:00 on: " in text
        assert [part.get_array("n_windows").item() for part in parts] == [0, 1, 1]
        assert np.isnat(parts[0].get_array("starttime")).all()
        (stack,), (want,) = wf.stack(parts), wf.stack(lags)
        np.testing.assert_allclose(stack.data, want.data)
        assert stack.get_array("n_windows").item() == 2

    def test_what_was_left_out_is_told(self, windows):
        """In one warning, and not of pairs that were never recorded together
        or that have a window left."""
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (stack,) = wf.stack(windows)
        assert (stack.get_array("n_windows") == 0).sum() == 0
        apart = [noise(1, names)[0].correlate(seed_id=None) for names in ("AB", "CD")]
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            (stack,) = wf.stack(apart)
            wf.stack([stack, stack])  # (nor when two stacks are stacked)
        assert (stack.get_array("n_windows") == 0).sum() == 8
        dead = changed(noise(1, "AB")[0], lambda data: data[0].fill(np.nan))
        with pytest.warns(sw.MissingWaveformWarning) as said:
            wf.stack([dead.correlate(seed_id=None), apart[1]])
        assert texts(said) == [
            "every window of some pairs was left out: their stacks are NaN, with "
            "n_windows 0"
        ]

    def test_no_dates(self):
        """Of records that have none, one stack alone."""
        coords = {"time": np.arange(500) * 0.1, "channel": [1, 2, 3]}
        lags = [
            seis.Patch(p.data, coords, ("channel", "time")).correlate(channel=1)
            for p in noise(2)
        ]
        assert "starttime" not in lags[0].coords
        (stack,) = wf.stack(lags)
        np.testing.assert_allclose(stack.data, (lags[0].data + lags[1].data) / 2)
        assert "starttime" not in stack.coords
        assert (stack.get_array("n_windows") == 2).all()
        with pytest.raises(ValueError, match=r"^window_length: .* no starttime"):
            wf.stack(lags, window_length=10)

    def test_refused(self, windows):
        with pytest.raises(ValueError, match=r"^window_step: needs the window_length"):
            wf.stack(windows, window_step=3600)
        for name in ("window_length", "window_step"):
            for value in (0, -1.0, np.inf, np.nan):
                with pytest.raises(ValueError, match=f"^{name}: must be above 0 s"):
                    wf.stack(windows, **{"window_length": 60.0, name: value})
        with pytest.raises(ValueError, match=r"^correlations\[1\]: .*seed_id, time$"):
            wf.stack([windows[0], noise(1)[0]])
        cut = windows[1].select(lag_time=(-SECOND, SECOND))
        with pytest.raises(ValueError, match=r"^correlations\[1\]: .* from -1 to 1 s"):
            wf.stack([windows[0], cut])
        with pytest.raises(ValueError, match=r"^correlations\[1\]: must have the dim"):
            wf.stack([windows[0], windows[1].transpose(*reversed(windows[1].dims))])
        assert len(wf.stack([])) == 0


@pytest.fixture(scope="module")
def network() -> tuple[list[seis.Patch], np.ndarray]:
    """Two hours at five stations of noise that comes from all sides at 2
    km/s, and the distances of the stations (m)."""
    rate, n, rng = 10.0, 72_000, np.random.default_rng(3)
    x, y = np.array([[0, 12, 5, -9, 3], [0, 2, 11, 6, -14]]) * 1e3
    f = np.fft.rfftfreq(n, 1 / rate)
    band = (f > 0.1) & (f < 1.0)
    spectra = np.zeros((5, len(f)), complex)
    for azimuth in np.linspace(0, 2 * np.pi, 90, endpoint=False):
        wave = rng.normal(size=(2, band.sum())).T @ [1, 1j]
        late = (x * np.cos(azimuth) + y * np.sin(azimuth)) / 2000.0
        spectra[:, band] += wave * np.exp(-2j * np.pi * f[band] * late[:, None])
    data = np.fft.irfft(spectra, n)
    data /= data.std()
    return [record(row, name) for row, name in zip(data, "ABCDE", strict=True)], (
        np.hypot(x - x[:, None], y - y[:, None])
    )


def arrivals(stack, distance) -> np.ndarray:
    """How far the largest sample of each pair farther apart than 9 km is from
    the time that the wave takes (s), for both sides."""
    lags = stack.get_array("lag_time") / SECOND
    off = []
    for i, j in np.argwhere(distance > 9e3):
        for side in (1, -1):
            there = side * lags > 1.0
            peak = lags[there][np.abs(stack.data[i, there, j]).argmax()]
            off.append(side * peak - distance[i, j] / 2000.0)
    return np.array(off)


class TestFromRecords:
    def test_arrivals(self, network):
        """From records with gaps and an earthquake, in any order, to the times
        that waves take from station to station."""
        records, distance = network
        gone = np.datetime64("2024-01-01T00:20:07", "ns")
        parts = [
            *records[:3],
            records[3].select(time=(None, gone)),
            records[3].select(time=(gone + 77 * SECOND, None)),
            changed(records[4], lambda data: data[0, 30_000:30_300].fill(300.0)),
        ]

        def stacked(parts):
            windows = seis.Spool(parts).chunk(time=600, align=True)
            windows = windows.concatenate(seed_id=None)
            assert len(windows) == 12
            windows = wf.reject_windows(windows)
            lags = (
                windows.detrend("time")
                .taper(time=0.05)
                .whiten(smooth_size=0.05, time=(0.1, 0.15, 0.8, 1.0))
                .normalize("time", norm="bit")
                .correlate(seed_id=None, max_lag=20.0)
            )
            (stack,) = wf.stack(lags)
            return stack

        stack = stacked(parts)
        count = stack.get_array("n_windows")
        assert (np.diag(count) == [12, 12, 12, 11, 11]).all()
        assert count[3, 4] == count[4, 3] == 10
        assert np.abs(arrivals(stack, distance)).max() < 0.35
        back = stacked(parts[::-1])
        assert back.get_array("seed_id").tolist() == (
            stack.get_array("seed_id").tolist()
        )
        np.testing.assert_array_equal(back.data, stack.data)
        # which dv/v and dispersion take as they are
        a = stack.select(source_seed_id="XX.A..HHZ", seed_id="XX.B..HHZ")
        table = dvv.stretching(
            a, a, lag_window=(8.0, 18.0), frequency_min=0.1, frequency_max=1.0
        )
        assert table["seed_id"].tolist() == ["XX.B..HHZ"]
        assert table["time_min"].tolist() == [START.astype("M8[us]").item()]
        assert abs(table["dvv"][0]) < 1e-6
        one = stack.select(source_seed_id="XX.A..HHZ")
        curves = surface.measure_dispersion(
            one.select(seed_id=["XX.B..HHZ"]), [2.0, 3.0], distance=distance[0, 1]
        )
        group = curves[curves["velocity_type"] == "group"]
        np.testing.assert_allclose(group["velocity"], 2000.0, rtol=0.15)

    @pytest.mark.parametrize("rate", [40.0, 100.0])
    @pytest.mark.parametrize("off", [1, 5, -1])
    def test_starts_microseconds_apart(self, rate, off):
        """As those of real records: nothing is lost of a pair, whichever file
        comes first, and its windows are in the periods they were cut for."""
        data = np.random.default_rng(8).normal(size=(2, int(40 * rate))).astype("f4")
        step = 1 / rate

        def stacks(off, turn=1, **options):
            late = START + np.timedelta64(off, "us")
            parts = [record(data[0], "A", step=step), record(data[1], "B", late, step)]
            windows = seis.Spool(parts[::turn]).chunk(time=2, align=True)
            windows = windows.concatenate(seed_id=None)
            assert [patch.shape[0] for patch in windows] == [2] * 20
            lags = windows.correlate(seed_id=None, max_lag=0.5)
            return wf.stack(lags, **options)

        ids = {"seed_id": "XX.A..HHZ", "source_seed_id": "XX.B..HHZ"}
        want = stacks(0, window_length=10)
        assert len(want) == 4
        for turn in (1, -1):
            got = stacks(off, turn, window_length=10)
            assert [(p.get_array("n_windows") == 5).all() for p in got] == [True] * 4
            for one, other in zip(got, want, strict=True):
                np.testing.assert_allclose(
                    one.select(**ids).data, other.select(**ids).data, rtol=1e-6
                )

    def test_a_late_clock(self, network):
        """Is told, by how much, with what to do; and that helps."""
        records, distance = network
        late = np.timedelta64(13, "ms")
        spectrum = np.fft.rfft(records[1].data)
        f = np.fft.rfftfreq(records[1].shape[-1], 0.1)
        # (the wave where the late samples are)
        data = np.fft.irfft(spectrum * np.exp(2j * np.pi * f * 0.013), 72_000)
        parts = [records[0], record(data[0], "B", START + late), *records[2:]]
        windows = seis.Spool(parts).chunk(time=600, align=True)
        with pytest.warns(sw.MissingWaveformWarning) as said:
            joined = windows.concatenate(seed_id=None)
        (text,) = texts(said)
        assert text.startswith("1 channel(s) in patches of their own")
        assert "interpolate" in text and "XX.B..HHZ (+13 ms)" in text
        assert sorted(patch.shape[0] for patch in joined)[::11] == [1, 1, 4]
        grid = seis.get_coord(start=START + SECOND, step=0.1, shape=71_990)
        parts[1] = parts[1].interpolate(time=grid, method="lanczos").load()
        windows = seis.Spool(parts).chunk(time=600, align=True)
        (stack,) = wf.stack(
            windows.concatenate(seed_id=None).correlate(seed_id=None, max_lag=20.0)
        )
        assert stack.shape[0] == 5
        assert np.abs(arrivals(stack, distance)).max() < 0.5


@pytest.mark.parametrize("normalize", [False, True])
def test_obspys_lags(normalize):
    """The correlations up to a lag are ObsPy's of as many samples."""
    (patch,) = noise(1, "AB", n=700)
    out = patch.correlate(seed_id="XX.A..HHZ", max_lag=3.0, normalize=normalize)
    how = "naive" if normalize else None
    want = correlate(patch.data[1], patch.data[0], 30, demean=False, normalize=how)
    np.testing.assert_allclose(out.data[1, :, 0], want, atol=1e-9)
    lags = out.get_array("lag_time") / SECOND
    np.testing.assert_allclose(lags, np.arange(-30, 31) * 0.1)
    assert out.coords["starttime"].values == START
    assert out.coords["endtime"].values == patch.get_array("time")[-1]


def test_nothing_is_read_before():
    """The steps between windows and stack wait."""
    windows = seis.Spool(noise()).chunk(time=20, align=True).concatenate(seed_id=None)
    lags = windows.whiten(time=None).correlate(seed_id=None, max_lag=1.0)
    assert isinstance(lags[0]._raw, _bindings.Patch) and lags[0]._raw.is_pending
