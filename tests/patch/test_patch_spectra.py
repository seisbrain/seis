"""Resampling, spectra, envelopes and correlations of `seis.Patch`: each
argument arrives, the results are NumPy's, SciPy's and DASCore's, and complex
samples go where others go."""

from __future__ import annotations

import pickle

import numpy as np
import pytest
import scipy.signal as sig
from patch_helpers import START, make_patch, numbered
from seis._seis import patch as _bindings

import seis
from seis import citations
from seis.core import _lanes

RATE = 100.0
SPEEDS = np.array([100.0, 250.0, 900.0])
SECOND = np.timedelta64(1, "s")


def waves(n=2000, dtype="f8") -> seis.Patch:
    """Three channels of noise at 100 Hz, 25 m apart."""
    coords = {
        "distance": seis.get_coord([0.0, 25.0, 50.0], units="m"),
        "time": seis.get_coord(start=START, step=0.01, shape=n),
    }
    data = np.random.default_rng(5).normal(size=(3, n)) * 100
    dims = ("distance", "time")
    return seis.Patch(data.astype(dtype), coords, dims, {"data_units": "m/s"})


def seconds(patch, name="time"):
    """The labels from the first one, in seconds."""
    labels = patch.get_array(name)
    return (labels - labels[0]) / SECOND if labels.dtype.kind in "mM" else labels


class TestSampling:
    def test_decimate(self):
        patch = waves()
        out = patch.decimate(time=4)
        assert out.shape == (3, 500)
        assert out.get_coord("time").step == np.timedelta64(40, "ms")
        expected = sig.decimate(patch.data, 4, axis=1, ftype="iir")
        np.testing.assert_allclose(out.data, expected, atol=1e-6)
        fir = patch.decimate("fir", time=4).data
        np.testing.assert_allclose(fir, sig.decimate(patch.data, 4, ftype="fir"))
        bare = patch.decimate(None, time=4)
        np.testing.assert_array_equal(bare.data, patch.data[:, ::4])
        for wrong in (0, 2.5, "4", True):
            with pytest.raises(ValueError, match=f"time: {wrong}"):
                patch.decimate(time=wrong)
        with pytest.raises(ValueError, match="filter_type"):
            patch.decimate("fft", time=4)
        with pytest.raises(ValueError, match="name one dimension"):
            patch.decimate(time=4, distance=2)

    def test_resample(self):
        n = 2000
        wave = np.sin(2 * np.pi * 5 * np.arange(n) / RATE)
        time = seis.get_coord(start=START, step=0.01, shape=n)
        patch = seis.Patch(wave, {"time": time}, "time")
        out = patch.resample(time=0.02)
        np.testing.assert_allclose(out.data, wave[::2], atol=1e-9)
        assert out.get_coord("time").step == np.timedelta64(20, "ms")
        assert patch.resample(time=(50.0, "Hz")) == out
        assert patch.resample(time=1000, samples=True) == out
        for wrong in (0, -0.01, (0, "Hz"), np.timedelta64(-1, "s")):
            with pytest.raises(ValueError, match=r"time: .* is not above 0"):
                patch.resample(time=wrong)
        uneven = seis.Patch(np.ones(3), {"time": START + np.array([0, 1, 3])}, "time")
        with pytest.raises(ValueError, match="Use interpolate with None"):
            uneven.resample(time=0.1)

    @pytest.mark.parametrize("given", [50, 25.0, 1000.0, (0.02, "Hz")])
    def test_a_rate_given_as_the_interval(self, given):
        """50 is 50 s: no sample is left of a record of 20 s, which is refused
        as a rate is written."""
        patch = waves()
        said = (
            r'leaves no sample of the record; a rate is written as time=\(50.0, "Hz"\)$'
        )
        with pytest.raises(ValueError, match=rf"^time: an interval of .* {said}"):
            patch.resample(time=given)
        with pytest.raises(ValueError, match=f"^patch 1: time: .* {said}"):
            seis.Spool([waves(200_000), patch]).resample(time=given)
        far = seis.Patch(np.ones(3), {"distance": [0.0, 1.0, 2.0]}, "distance")
        with pytest.raises(ValueError, match=r"^distance: .* sample of the record$"):
            far.resample(distance=100.0)
        # (one that leaves samples is right)
        assert patch.resample(time=5.0).shape == (3, 4)
        assert patch.resample(time=20.0).shape == (3, 1)

    @pytest.mark.parametrize(
        "ask",
        [
            lambda times: times,
            lambda times: list(times),
            lambda times: [str(t) for t in times],
            lambda times: times.astype("M8[ms]").astype("i8") / 1e3,
            lambda times: seis.get_coord(times),
        ],
    )
    def test_interpolate(self, ask):
        """At times in any form that `select` takes."""
        patch = waves()
        times = START + np.array([0, 250, 500, 1500], "m8[ms]") * 5
        out = patch.interpolate(time=ask(times))
        np.testing.assert_array_equal(out.get_array("time"), times)
        np.testing.assert_allclose(out.data, patch.data[:, [0, 125, 250, 750]])

    def test_interpolate_between(self):
        patch = waves()
        distance = np.array([0, 10, 50])
        out = patch.interpolate(distance=distance).data
        a, b, c = patch.data
        np.testing.assert_allclose(out, [a, a * 0.6 + b * 0.4, c])
        times = START + np.array([0, 1, 3, 4], "m8[s]")
        uneven = seis.Patch(np.array([0.0, 1, 3, 4]), {"time": times}, "time")
        np.testing.assert_allclose(
            uneven.interpolate(time=None).data, np.linspace(0, 4, 4)
        )
        for wrong in ([np.nan], [[1.0]], [True], np.datetime64("NaT", "ns"), "soon"):
            with pytest.raises(ValueError, match="time: "):
                patch.interpolate(time=wrong)
        for wrong in ([1e30], np.uint64(2**64 - 1)):
            with pytest.raises(ValueError, match=r"time: .* past what nano"):
                patch.interpolate(time=wrong)

    def test_interpolate_keeps_amplitudes(self):
        """With a Lanczos kernel, to 1 % up to 0.45 of the sampling rate."""
        t = np.arange(2000) / RATE
        frequency = np.array([[5.0], [20.0], [45.0]])
        data = 100 + np.sin(2 * np.pi * frequency * t)
        patch = seis.Patch(data, waves().coords, ("distance", "time"))
        # (20 samples from the ends; the places are neither even nor in order)
        rng = np.random.default_rng(1)
        times = START + rng.integers(200, 19_800, 500).astype("m8[ms]")
        want = 100 + np.sin(2 * np.pi * frequency * ((times - START) / SECOND))
        out = patch.interpolate(time=times, method="lanczos")
        np.testing.assert_array_equal(out.get_array("time"), times)
        assert (np.abs(out.data - want).max(axis=1) < [1e-4, 1e-3, 1e-2]).all()
        linear = patch.interpolate(time=times)
        assert np.abs(linear.data - want).max(axis=1)[1] > 0.1
        assert dict(out.coords) == dict(linear.coords) and out.dims == linear.dims
        (said,) = out.attrs["history"]
        assert said.replace("lanczos", "linear") == linear.attrs["history"][0] != said
        turned = patch.transpose().interpolate(time=times, method="lanczos")
        np.testing.assert_array_equal(turned.data, out.data.T)
        # At its own times, up to the ends, a patch stays what it is.
        noise = waves(dtype="f4")
        same = noise.interpolate(time=noise.get_array("time"), method="lanczos")
        assert same.data.dtype == np.float32
        np.testing.assert_allclose(same.data, noise.data, rtol=1e-6)
        none = patch.select(distance=(60, 70))
        assert none.interpolate(time=times, method="lanczos").shape == (0, 500)
        whole = patch.update(data=data.astype("i4"))
        assert whole.interpolate(time=times, method="lanczos").data.dtype == np.float64

    def test_interpolate_around_a_missing_sample(self):
        """Only what lies within the kernel's 20 samples of it is missing."""
        noise = np.random.default_rng(2).normal(size=(3, 1000)) + 50
        whole = seis.Patch(noise, waves(1000).coords, ("distance", "time"))
        data = noise.copy()
        data[0, 900], data[1] = np.nan, np.nan
        patch = whole.update(data=data)
        time = whole.get_array("time")[:-1] + np.timedelta64(2500, "us")
        want = whole.interpolate(time=time, method="lanczos").data
        got = patch.interpolate(time=time, method="lanczos").data
        gone = np.abs(np.arange(999) + 0.25 - 900) < 20
        assert gone.sum() == 40
        np.testing.assert_array_equal(np.isnan(got[0]), gone)
        np.testing.assert_allclose(got[0, ~gone], want[0, ~gone], atol=0.05)
        assert np.isnan(got[1]).all()
        np.testing.assert_array_equal(got[2], want[2])
        single = patch.update(data=data.astype("f4"))
        single = single.interpolate(time=time, method="lanczos").data
        assert np.isnan(single[1]).all() and not np.isnan(single[2]).any()

    def test_interpolate_waits(self, tmp_path):
        """On a lazy spool, whose refusal names the patch."""
        make_patch().to_obspy().write(tmp_path / "a.mseed", "MSEED")
        spool = seis.spool(tmp_path / "a.mseed")
        times = spool[0].get_array("time")[2:5]
        out = spool.interpolate(time=times, method="lanczos")
        assert out[0]._raw.is_pending and not spool[0]._raw.is_loaded
        want = spool[0].load().interpolate(time=times, method="lanczos")
        np.testing.assert_array_equal(out[0].data, want.data)
        with pytest.raises(ValueError, match=r"patch 0: interpolate: time goes .*past"):
            spool.interpolate(time=times + 1000 * SECOND, method="lanczos")

    def test_interpolate_refuses(self):
        patch = waves()
        with pytest.raises(ValueError, match="'linear' or 'lanczos', got 'cubic'"):
            patch.interpolate(time=None, method="cubic")
        for wrong in ([-1.0], [51.0]):
            with pytest.raises(ValueError, match=r"0\.0 to 50\.0"):
                patch.interpolate(distance=wrong, method="lanczos")
        uneven = seis.Patch(np.ones(3), {"time": START + np.array([0, 1, 3])}, "time")
        one = seis.Patch(np.ones(1), {"time": np.array([START])}, "time")
        for few in (uneven, one, patch.select(time=(0, 0), samples=True)):
            with pytest.raises(ValueError, match="time has no evenly spaced labels"):
                few.interpolate(time=[START], method="lanczos")

    def test_places_are_of_the_dimension(self):
        """In its units, and times only where its labels are."""
        patch = waves()
        for at in ((2500, "cm"), seis.get_coord([2500], units="cm"), [25], 25.0):
            out = patch.interpolate(distance=at)
            assert out.get_array("distance").tolist() == [25]
            np.testing.assert_allclose(out.data[0], patch.data[1])
            lags = patch.correlate(distance=at)
            assert lags.get_array("source_distance").tolist() == [25]
            np.testing.assert_array_equal(
                lags.data, patch.correlate(samples=True, distance=1).data
            )
        with pytest.raises(ValueError, match=r"distance: s cannot .* its m"):
            patch.interpolate(distance=(1, "s"))
        with pytest.raises(ValueError, match="distance: times are given"):
            patch.interpolate(distance=["2024-01-01"])
        coords = {"channel": ["A", "B", "C"], "time": patch.coords["time"]}
        named = seis.Patch(patch.data, coords, ("channel", "time"))
        lags = named.correlate(channel="B")
        assert lags.get_array("source_channel").tolist() == ["B"]
        with pytest.raises(ValueError, match="channel: its labels are text"):
            named.correlate(channel=1)
        assert named.correlate(samples=True, channel=1).shape[-1] == 1

    def test_lags_take_seconds(self):
        lags = waves().correlate(distance=0.0)
        out = lags.interpolate(lag_time=[-1, 0, 1]).data
        middle = lags.shape[1] // 2
        np.testing.assert_allclose(out, lags.data[:, middle + np.array([-100, 0, 100])])


class TestSpectra:
    def test_dft(self):
        patch = waves(n=1999)
        out = patch.dft("time", real=True, pad=False)
        assert out.dims == ("distance", "ft_time") and out.dtype == "c16"
        np.testing.assert_allclose(
            out.get_array("ft_time"), np.fft.rfftfreq(1999, 0.01)
        )
        np.testing.assert_allclose(out.data, np.fft.rfft(patch.data) * 0.01)
        assert _bindings.same_units(out.attrs["data_units"], "m")
        assert out == patch.dft("time", real="time", pad=False)
        both = patch.dft("time", pad=False)
        assert both == patch.dft("time", real=False, pad=False)
        assert both.shape == (3, 1999) and patch.dft("time").shape == (3, 2000)
        assert patch.dft().dims == ("ft_distance", "ft_time")
        with pytest.raises(TypeError, match="real: 3"):
            patch.dft("time", real=3)
        for dim in ("time", ["time"]):
            with pytest.raises(ValueError, match='real: "distance" is not one'):
                patch.dft(dim, real="distance")
        assert patch.dft(real="distance").shape[0] == 2

    def test_there_and_back(self):
        patch = waves(n=1999)
        for spectrum in (patch.dft("time", real=True), patch.dft(real="time")):
            back = spectrum.idft()
            assert back.dims == patch.dims and back.dtype == "f8"
            np.testing.assert_allclose(back.data, patch.data, atol=1e-9)
            assert back.coords["time"] == patch.coords["time"]
            assert back.attrs["data_units"] == "Hz * m"
        back = patch.dft("time").idft("ft_time")
        assert back.dtype == "c16"
        np.testing.assert_allclose(back.data, patch.data, atol=1e-9)

    def test_stft(self):
        patch = waves()
        out = patch.stft(time=2.0)
        assert out.dims == ("distance", "ft_time", "time")
        steps = np.diff(out.get_array("time"))
        assert (steps == SECOND).all()
        assert out.get_array("ft_time")[-1] == 50
        assert out == patch.stft("hann", (1.0, "s"), time=(2.0, "s"))
        # what the inverse needs is kept, and not shown
        assert "_tile_source_time" in out.coords
        for shown in (repr(out), repr(out.coords)):
            assert "ft_time" in shown
            assert "_tile" not in shown and "_stft" not in shown
        assert out == patch.stft("hann", 100, True, time=200)
        assert patch.stft(time=2.0, nfft=500).shape[1] == 251
        apart = patch.stft("boxcar", None, time=2.0)
        assert (np.diff(apart.get_array("time")) == 2 * SECOND).all()
        for spectra in (out, apart):
            back = spectra.istft()
            np.testing.assert_allclose(back.data, patch.data, atol=1e-9)
            assert back.coords["time"] == patch.coords["time"]
        with pytest.raises(ValueError, match="taper_window"):
            patch.stft("cosine", time=2.0)
        with pytest.raises(ValueError, match="overlap"):
            patch.stft(overlap="half", time=2.0)

    def test_analytic_signal(self):
        patch = waves()
        signal = patch.hilbert("time")
        np.testing.assert_allclose(signal.data, sig.hilbert(patch.data))
        np.testing.assert_allclose(patch.envelope("time").data, abs(signal.data))

    def test_whiten(self):
        """Even amplitudes and the phases there were; a channel that cannot
        be so is NaN alone."""
        patch = waves(dtype="f4")
        out = patch.whiten(time=None)
        assert out.dtype == "f4" and out.attrs["history"]
        spectrum, white = (np.fft.rfft(p.data[:, :]) for p in (patch, out))
        np.testing.assert_allclose(np.abs(white * 0.01), 1, atol=1e-3)
        np.testing.assert_allclose(np.angle(white / spectrum), 0, atol=1e-3)
        band = patch.whiten(smooth_size=2.0, time=(5.0, 10.0, 20.0, 30.0))
        f, spectrum = np.fft.rfftfreq(2000, 0.01), np.abs(np.fft.rfft(band.data))
        inside = (f > 10) & (f < 20)
        assert spectrum[:, (f < 4.9) | (f > 30.1)].max() < 0.01 * spectrum.max()
        assert spectrum[:, inside].mean() == pytest.approx(100.0, rel=0.1)
        assert patch.whiten(smooth_size=2.0, time=[5, 10, 20, 30]) == band
        data = patch.data.copy()
        data[0], data[2, 5] = 0, np.nan
        out = patch.update(data=data).whiten(smooth_size=2.0, time=None).data
        assert np.isnan(out[[0, 2]]).all()
        want = patch.whiten(smooth_size=2.0, time=None).data
        np.testing.assert_array_equal(out[1], want[1])
        for wrong in (5.0, (1.0,), (1.0, 2.0, 3.0), "all"):
            with pytest.raises(ValueError, match=r"^time: .* two or four frequencies"):
                patch.whiten(time=wrong)
        with pytest.raises(ValueError, match="too narrow"):
            patch.whiten(time=(5.0, 5.01))
        with pytest.raises(ValueError, match="water_level"):
            patch.whiten(smooth_size=2.0, water_level=2.0, time=None)
        with pytest.raises(ValueError, match="name one dimension"):
            patch.whiten()


class TestDetection:
    def test_stalta(self):
        data = np.r_[np.ones(500), np.full(500, 4.0)]
        patch = seis.Patch(data, {"time": waves(1000).coords["time"]}, "time")
        out = patch.stalta(time=(0.1, 1.0))
        assert np.isnan(out.data[:99]).all()
        np.testing.assert_allclose(out.data[[99, 499, 999]], 1)
        np.testing.assert_allclose(out.data[509], 4 / 1.3)
        np.testing.assert_array_equal(
            out.data, patch.stalta(samples=True, time=(10, 100)).data
        )
        for wrong in (1.0, (1.0, None), (1.0, "s")):
            with pytest.raises(ValueError, match="short and a long window"):
                patch.stalta(time=wrong)
        with pytest.raises(ValueError, match="long-term window must exceed"):
            patch.stalta(time=(1.0, 0.1))
        keys = {reference.key for reference in citations.of(seis.Patch.stalta)}
        assert {"allen1978", "withers1998"} <= keys

    def test_correlate(self):
        """Positive where the channel is later than the source."""
        pulse = np.zeros((3, 400))
        pulse[[0, 1, 2], [100, 110, 95]] = [1, 2, 3]
        patch = seis.Patch(pulse, waves(400).coords, ("distance", "time"))
        out = patch.correlate(distance=0.0)
        assert out.dims == ("distance", "lag_time", "source_distance")
        lags = out.get_array("lag_time") / SECOND
        np.testing.assert_allclose(
            lags[out.data[..., 0].argmax(axis=1)], [0, 0.1, -0.05]
        )
        np.testing.assert_allclose(out.data.max(axis=1)[:, 0], [1, 2, 3])
        for wrong in (1.9, [0.0], (1, "m"), START):
            with pytest.raises(ValueError, match=r"distance: .* is a whole number"):
                patch.correlate(samples=True, distance=wrong)
        unit = patch.correlate(distance=None, normalize=True)
        assert unit == patch.correlate(True, distance=None, normalize=True)
        assert unit.shape[-1] == 3
        np.testing.assert_allclose(unit.data.max(axis=1), 1)
        some = patch.correlate(distance=[0.0, 50.0])
        assert (some.get_array("source_distance") == [0, 50]).all()
        same = patch.correlate(True, lag_dim="time", distance=[0, 2])
        np.testing.assert_array_equal(same.data, some.data)
        # the dates that were correlated stay
        times = patch.get_array("time")
        for lags in (out, some, unit):
            assert lags.coords["starttime"].values == times[0]
            assert lags.coords["endtime"].values == times[-1]
            assert lags.coords.dim_map["starttime"] == ()
        along = patch.correlate(time=START, lag_dim="distance")
        assert "starttime" not in along.coords
        with pytest.raises(ValueError, match="lag_dim"):
            patch.correlate(distance=0.0, lag_dim="depth")
        # up to a lag, those are the lags there are
        for most in (0.25, (250, "ms"), np.timedelta64(250, "ms")):
            near = patch.correlate(distance=None, normalize=True, max_lag=most)
            want = unit.select(lag_time=(-0.25, 0.25))
            assert near.shape == (3, 51, 3) and near.coords == want.coords
            np.testing.assert_allclose(near.data, want.data, atol=1e-12)
        for wrong in (-1.0, float("nan")):
            with pytest.raises(ValueError, match="max_lag"):
                patch.correlate(distance=None, max_lag=wrong)
        with pytest.raises(ValueError, match=r"^distance: .*99.* for its labels"):
            patch.correlate(distance=99.0)
        blank = {"distance": seis.get_coord(shape=3), "time": patch.coords["time"]}
        blank = seis.Patch(patch.data, blank, patch.dims)
        with pytest.raises(ValueError, match=r"^distance has no labels, which"):
            blank.correlate(samples=True, distance=0)

    def test_a_source_in_seconds(self):
        """The sample of that time, not the one after it."""
        patch = numbered(make_patch())
        out = patch.correlate(time=1704067200.13)
        assert out == patch.correlate(time=START + np.timedelta64(130, "ms"))
        assert out == patch.correlate(time="2024-01-01T00:00:00.13")
        np.testing.assert_array_equal(
            out.data, patch.correlate(samples=True, time=13).data
        )


class TestDispersion:
    """The image of a line, whose values are DASCore's (`TestDascore`)."""

    def test_the_way_of_the_waves(self):
        """A wave shows in the image of its own direction, and in half its
        height in that of both."""
        x, t = np.arange(24)[:, None] * 25.0, np.arange(2000) / RATE
        late = t - 5.0 - x / 250.0
        data = np.exp(-((late / 0.05) ** 2))
        coords = {
            "distance": seis.get_coord(x[:, 0], units="m"),
            "time": seis.get_coord(start=START, step=0.01, shape=2000),
        }
        line = seis.Patch(data, coords, ("distance", "time"))
        up, down, both = (
            line.dispersion_phase_shift(
                SPEEDS, approx_freq=(2.0, 6.0), direction=direction
            )
            for direction in ("increasing", "decreasing", "both")
        )
        assert up.dims == ("velocity", "frequency")
        assert up.data[1].min() > 0.99 and up.data[[0, 2]].mean() < 0.4
        assert down.data.mean() < 0.4
        np.testing.assert_allclose(both.data, (up.data + down.data) / 2, atol=1e-12)
        assert up.attrs["line_length"] == 23 * 25.0
        assert up.attrs["line_spacing"] == 25.0
        # (the patch states no unit; the image states that it has none)
        assert up.attrs["data_units"] == "dimensionless"
        assert up.attrs["coherence"] is True

    @pytest.mark.parametrize("units", ["s", None])
    def test_lags_in_seconds(self, units):
        """Lags written as numbers are the lags they stand for."""
        patch, lag = waves(), np.arange(2000) * 0.01
        coords = [
            {"distance": patch.coords["distance"], "lag_time": labels}
            for labels in (
                seis.get_coord(lag - 10.0, units=units),
                (lag * 1e3).round().astype("timedelta64[ms]"),
            )
        ]
        got, expected = (
            seis.Patch(patch.data, held, tuple(held)).dispersion_phase_shift(
                SPEEDS, approx_freq=(2.0, 20.0)
            )
            for held in coords
        )
        np.testing.assert_allclose(got.data, expected.data, atol=1e-9)

    def test_each_part_of_a_spool(self):
        """A spool gives an image for each of its patches."""
        patch = waves()
        parts = seis.spool(patch).chunk(time=5.0)
        images = parts.dispersion_phase_shift(SPEEDS, approx_freq=(2.0, 20.0))
        assert len(images) == len(parts) == 4
        for image, part in zip(images, parts, strict=True):
            expected = part.dispersion_phase_shift(SPEEDS, approx_freq=(2.0, 20.0))
            np.testing.assert_array_equal(image.data, expected.data)

    @pytest.mark.parametrize(
        "change, words",
        [
            ({"phase_velocities": [200.0, 100.0]}, "phase_velocities: must be incr"),
            ({"phase_velocities": [0.0, 100.0]}, "phase_velocities"),
            ({"normalize": "max"}, "normalize: must be 'phase' or None"),
            ({"direction": "up"}, "direction"),
            ({"approx_resolution": "x"}, "approx_resolution"),
            ({"approx_freq": (30.0, 60.0)}, "Nyquist"),
            ({"time_dim": "lag_time"}, "lag_time"),
        ],
    )
    def test_refuses(self, change, words):
        given = {"phase_velocities": SPEEDS} | change
        with pytest.raises(ValueError, match=words):
            waves().dispersion_phase_shift(**given)


class TestSourcesOfText:
    """Along labels of text, such as SEED ids, in whatever order they are."""

    IDS = ("XX.B..HHZ", "XX.A..HHN", "XX.C..HHE")

    def patches(self, ids=IDS) -> tuple[seis.Patch, seis.Patch]:
        """Noise with these ids, and the same samples numbered."""
        data = np.random.default_rng(3).normal(size=(len(ids), 300))
        like = {"start": START, "step": 0.01}
        numbers = seis.Patch.from_timeseries(data, **like)
        return seis.Patch.from_timeseries(data, **like, channel=list(ids)), numbers

    @pytest.mark.parametrize(
        ("given", "samples", "at"),
        [
            (None, False, [0, 1, 2]),
            ("XX.A..HHN", False, [1]),
            (["XX.C..HHE", "XX.B..HHZ"], False, [2, 0]),
            (None, True, [0, 1, 2]),
            (1, True, [1]),
            ([2, 0], True, [2, 0]),
        ],
    )
    def test_the_samples_are_those_of_positions(self, given, samples, at):
        patch, numbers = self.patches()
        out = patch.correlate(samples, seed_id=given)
        assert out.dims == ("seed_id", "lag_time", "source_seed_id")
        np.testing.assert_array_equal(
            out.data, numbers.correlate(samples=True, channel=at).data
        )
        assert out.get_array("source_seed_id").tolist() == [self.IDS[k] for k in at]
        for name in ("seed_id", "station", "channel"):
            assert out.get_coord(name) == patch.get_coord(name)

    def test_a_label_of_the_patch(self):
        """As `get_array` gives it, not only as a string."""
        patch, _ = self.patches()
        label = patch.get_array("seed_id")[1]
        assert patch.correlate(seed_id=label) == patch.correlate(seed_id=self.IDS[1])

    def test_what_names_no_channel(self):
        patch, _ = self.patches()
        with pytest.raises(ValueError, match=r'seed_id: "XX\.A" is not one of its la'):
            patch.correlate(seed_id=[self.IDS[0], "XX.A"])
        with pytest.raises(ValueError, match="seed_id: its labels are text"):
            patch.correlate(seed_id=1)
        with pytest.raises(ValueError, match=r"seed_id: \[3\] is out of bounds"):
            patch.correlate(samples=True, seed_id=3)
        with pytest.raises(ValueError, match="seed_id: "):
            patch.correlate(samples=True, seed_id=self.IDS[0])

    @pytest.mark.parametrize("given", ["2020", ["NaT", "2019"], []])
    def test_names_that_read_as_times(self, given):
        """Names along a dimension of text, one patch or a spool's chain."""
        names = ["2019", "2020", "NaT"]
        patch, numbers = self.patches(names)
        out = patch.correlate(channel=given)
        at = [names.index(name) for name in np.atleast_1d(given)]
        sources = np.asarray(out.get_array("source_channel")).tolist()
        assert sources == [names[k] for k in at]
        there = numbers.correlate(samples=True, channel=np.array(at, dtype=int))
        np.testing.assert_array_equal(out.data, there.data)
        chain = seis.Spool([patch]).detrend("time").correlate(channel=given)
        assert chain[0] == patch.detrend("time").correlate(channel=given)

    def test_text_along_numbers(self):
        _, numbers = self.patches()
        with pytest.raises(ValueError, match=r'channel: \["2019"\] are neither num'):
            numbers.correlate(channel="2019")

    def test_a_label_of_two_channels(self):
        """Refused by its name; all channels and positions stay clear."""
        twice = [self.IDS[0], self.IDS[1], self.IDS[0]]
        patch, _ = self.patches(twice)
        match = r'seed_id: "XX\.B\.\.HHZ" labels several channels.*samples=True'
        for given in (twice[0], [twice[1], twice[0]]):
            with pytest.raises(ValueError, match=match):
                patch.correlate(seed_id=given)
        assert patch.correlate(seed_id=twice[1]).shape[-1] == 1
        whole = patch.correlate(seed_id=None)
        assert whole.get_array("source_seed_id").tolist() == twice
        last = patch.correlate(samples=True, seed_id=2)
        np.testing.assert_array_equal(last.data[..., 0], whole.data[..., 2])

    def test_a_spool(self):
        """Each patch finds the label where it has it."""
        patches = [self.patches(ids)[0] for ids in (self.IDS, self.IDS[::-1])]
        spool = seis.Spool(patches)
        for given in (self.IDS[0], None):
            out = spool.correlate(seed_id=given)
            assert list(out) == [p.correlate(seed_id=given) for p in patches]
        with pytest.raises(ValueError, match=r'patch 1: seed_id: "XX\.B\.\.HHZ" is n'):
            later = self.patches(["XX.D..HHZ"])[0]
            list(seis.Spool([patches[0], later]).correlate(seed_id=self.IDS[0]))

    def test_lags_go_into_the_next_step(self):
        patch, _ = self.patches()
        out = patch.correlate(seed_id=None)
        one = out.select(source_seed_id=self.IDS[2])
        assert _lanes.lanes(one, lags=True).ids == list(self.IDS)
        np.testing.assert_array_equal(one.data[..., 0], out.data[..., 2])


class TestComplex:
    """Complex samples are samples."""

    @pytest.mark.parametrize("dtype", ["c8", "c16"])
    def test_made_and_held(self, dtype):
        data = (np.arange(6.0) + 1j).astype(dtype).reshape(2, 3)
        patch = seis.Patch(data, {}, ("x", "y"))
        assert patch.dtype == dtype and np.shares_memory(patch.data, data)
        assert not patch.data.flags.writeable
        assert pickle.loads(pickle.dumps(patch)) == patch
        assert patch.transpose().data[2, 1] == data[1, 2]
        assert patch != seis.Patch(data.conj(), {}, ("x", "y"))
        assert seis.Patch.from_xarray(patch.to_xarray()) == patch
        assert np.dtype(dtype).name in repr(patch)
        # what the inverse needs lies along no dimension, so xarray has no place
        for spectrum in (waves().dft("time"), waves().stft(time=2.0)):
            there = spectrum.to_xarray()
            np.testing.assert_array_equal(there.data, spectrum.data)
            assert set(there.dims) == set(spectrum.dims) and "ft_time" in there.coords
        one = {"x": [1.0, 2.0], "depth": ((), np.array([5.0]))}
        one = seis.Patch(np.ones(2), one, "x").to_xarray()
        assert one.coords["depth"].item() == 5 and one.coords["depth"].dims == ()

    def test_single_stays_single(self):
        assert waves(dtype="f4").dft("time").dtype == "c8"

    def test_no_waveforms(self):
        """Refused, not stripped of their imaginary part."""
        patch = make_patch().hilbert("time")
        with pytest.raises(ValueError, match="to_obspy: the samples are complex"):
            patch.to_obspy()
        with pytest.raises(ValueError, match=r"patch 0 .*: its samples are complex"):
            _lanes.lanes(patch)


class TestDascore:
    """DASCore's data, attrs and coordinates, where it is installed."""

    @pytest.mark.parametrize(
        ("name", "args", "kwargs"),
        [
            ("decimate", (), {"time": 4}),
            ("decimate", ("fir",), {"time": 4}),
            ("resample", (), {"time": 0.02}),
            ("resample", (), {"time": 500, "samples": True}),
            ("interpolate", (), {"distance": np.array([0.0, 10.0])}),
            ("dft", ("time",), {"real": True}),
            ("dft", ("time",), {"pad": False}),
            ("stft", (), {"time": 2.0}),
            ("stft", ("hamming",), {"time": 2.0, "overlap": None}),
            ("hilbert", ("time",), {}),
            ("envelope", ("time",), {}),
            ("stalta", (), {"time": (0.5, 5.0)}),
            ("correlate", (), {"distance": 0.0}),
            ("correlate", (True,), {"distance": 1, "normalize": True}),
            ("dispersion_phase_shift", (SPEEDS,), {}),
            ("dispersion_phase_shift", (SPEEDS, 0.5, (2.0, 20.0)), {}),
            ("dispersion_phase_shift", (SPEEDS,), {"source_distance": 30.0}),
            ("dispersion_phase_shift", (SPEEDS,), {"normalize": None}),
        ],
    )
    def test_agrees(self, name, args, kwargs):
        pytest.importorskip("dascore")
        patch = waves()
        there = getattr(patch.to_dascore(), name)(*args, **kwargs)
        out = getattr(patch, name)(*args, **kwargs)
        np.testing.assert_allclose(
            out.data, there.data, rtol=0, atol=1e-9 * np.nanmax(abs(there.data))
        )
        back = seis.Patch.from_dascore(there)
        # (seis alone keeps the dates that were correlated)
        dates = {"starttime", "endtime"} if name == "correlate" else set()
        assert out.dims == back.dims and {*out.coords} == {*back.coords} | dates
        assert all(out.coords[c] == back.coords[c] for c in back.coords)
        assert out.attrs["history"] == back.attrs["history"]
        units = [p.attrs.get("data_units") for p in (out, back)]
        assert _bindings.same_units(*units)
